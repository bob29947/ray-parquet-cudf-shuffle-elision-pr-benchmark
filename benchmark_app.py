#!/usr/bin/env python3
"""One natural Ray Data application, run unchanged on both Ray wheels."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

from benchmark.contract import (
    GROUP_KEYS,
    MERCHANT_HASH_SIZE,
    PROJECTION,
    SEQUENCE_CHUNK_SIZE,
    SEQUENCE_LENGTH,
    OptimalCudfTokenizer,
    build_sequences_gpu,
)
from benchmark.digest import parquet_tensor_digest
from benchmark.plan_evidence import collect_plan_evidence
from benchmark.provenance import (
    file_inventory,
    parquet_input_manifest,
    runtime_provenance,
    sha256_file,
)


FAST_PATH_CONFIG = "parquet_range_map_groups_enabled"
MAP_GROUPS_PARTITION_CONFIG = "map_groups_partition_execution_enabled"
PACKED_TENSOR_CONFIG = "parquet_write_packed_tensors"
MIN_RAY_TEMP_FREE_BYTES = 128 * 1024**3


def parse_cpu_set(value: str) -> tuple[int, ...]:
    cpus: set[int] = set()
    for component in value.split(","):
        component = component.strip()
        if not component:
            continue
        if "-" in component:
            start_text, end_text = component.split("-", 1)
            start, end = int(start_text), int(end_text)
            if start < 0 or end < start:
                raise ValueError(f"invalid CPU range: {component!r}")
            cpus.update(range(start, end + 1))
        else:
            cpu = int(component)
            if cpu < 0:
                raise ValueError(f"invalid CPU id: {cpu}")
            cpus.add(cpu)
    if not cpus:
        raise ValueError("CPU set must not be empty")
    return tuple(sorted(cpus))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--shuffle", choices=("hash", "gpu"), required=True)
    parser.add_argument("--actors", type=int, default=4)
    parser.add_argument("--num-partitions", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=2_097_152)
    parser.add_argument("--num-cpus-per-worker", type=float, default=1.0)
    parser.add_argument("--num-gpus-per-worker", type=float, default=1.0)
    parser.add_argument("--cluster-cpus", type=int, default=64)
    parser.add_argument("--cluster-gpus", type=int, default=4)
    parser.add_argument("--cpu-set", default="0-63")
    parser.add_argument("--compression", choices=("none", "zstd"), default="zstd")
    parser.add_argument("--compression-level", type=int, default=1)
    parser.add_argument("--warmup-runs", type=int, default=0)
    parser.add_argument("--measured-runs", type=int, default=1)
    args = parser.parse_args(argv)
    for name in (
        "actors",
        "num_partitions",
        "batch_size",
        "measured_runs",
        "cluster_cpus",
        "cluster_gpus",
    ):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.warmup_runs < 0:
        parser.error("--warmup-runs must be nonnegative")
    if args.num_cpus_per_worker <= 0 or args.num_gpus_per_worker <= 0:
        parser.error("worker resource values must be positive")
    if args.compression_level < 0:
        parser.error("--compression-level must be nonnegative")
    try:
        cpu_ids = parse_cpu_set(args.cpu_set)
    except ValueError as error:
        parser.error(str(error))
    if len(cpu_ids) != args.cluster_cpus:
        parser.error("--cpu-set cardinality must equal --cluster-cpus")
    if args.actors != 4:
        parser.error("the canonical benchmark requires exactly four actors")
    if args.num_partitions < args.actors:
        parser.error("--num-partitions must be at least --actors")
    if args.num_partitions % args.actors != 0:
        parser.error("--num-partitions must be divisible by --actors")
    if args.cluster_cpus != 64 or args.cluster_gpus != 4:
        parser.error("the canonical benchmark requires exactly 64 CPUs and 4 GPUs")
    return args


def semantic_configuration(args: argparse.Namespace) -> dict[str, object]:
    return {
        "schema_version": 2,
        "input": str(Path(args.input).expanduser().resolve()),
        "projection": list(PROJECTION),
        "shuffle": args.shuffle,
        "actors": args.actors,
        "num_partitions": args.num_partitions,
        "batch_size": args.batch_size,
        "zero_copy_batch": {"map_batches": True, "map_groups": True},
        "num_cpus_per_worker": args.num_cpus_per_worker,
        "num_gpus_per_worker": args.num_gpus_per_worker,
        "cluster_cpus": args.cluster_cpus,
        "cluster_gpus": args.cluster_gpus,
        "cpu_set": args.cpu_set,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "merchant_hash_mode": "integer_mod",
        "merchant_hash_size": MERCHANT_HASH_SIZE,
        "sequence_length": SEQUENCE_LENGTH,
        "sequence_chunk_size": SEQUENCE_CHUNK_SIZE,
        "output_dtype": "uint16",
        "writer": {
            "format": "parquet",
            "compression": args.compression,
            "compression_level": (
                args.compression_level if args.compression != "none" else None
            ),
            "use_dictionary": False,
            "write_statistics": False,
        },
        "fast_path_config": {
            FAST_PATH_CONFIG: True,
            MAP_GROUPS_PARTITION_CONFIG: True,
            PACKED_TENSOR_CONFIG: True,
        },
    }


def configuration_digest(config: dict[str, object]) -> str:
    payload = json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def configure_data_context(args: argparse.Namespace):
    from ray.data.context import DataContext, ShuffleStrategy

    context = DataContext.get_current()
    context.shuffle_strategy = (
        ShuffleStrategy.HASH_SHUFFLE
        if args.shuffle == "hash"
        else ShuffleStrategy.GPU_SHUFFLE
    )
    if args.shuffle == "gpu":
        context.gpu_shuffle_num_actors = args.actors
    context.set_config(FAST_PATH_CONFIG, True)
    context.set_config(MAP_GROUPS_PARTITION_CONFIG, True)
    context.set_config(PACKED_TENSOR_CONFIG, True)
    return context


def build_pipeline(args: argparse.Namespace):
    import ray

    source = ray.data.read_parquet(args.input, columns=list(PROJECTION))
    tokenized = source.map_batches(
        OptimalCudfTokenizer,
        fn_constructor_kwargs={"merchant_hash_size": MERCHANT_HASH_SIZE},
        batch_size=args.batch_size,
        batch_format="cudf",
        compute=ray.data.ActorPoolStrategy(size=args.actors),
        num_cpus=args.num_cpus_per_worker,
        num_gpus=args.num_gpus_per_worker,
        zero_copy_batch=True,
        udf_modifying_row_count=False,
    )
    return tokenized.groupby(
        list(GROUP_KEYS), num_partitions=args.num_partitions
    ).map_groups(
        build_sequences_gpu,
        fn_kwargs={
            "sequence_length": SEQUENCE_LENGTH,
            "chunk_size": SEQUENCE_CHUNK_SIZE,
        },
        batch_format="cudf",
        compute=ray.data.TaskPoolStrategy(size=args.actors),
        num_cpus=args.num_cpus_per_worker,
        num_gpus=args.num_gpus_per_worker,
        zero_copy_batch=True,
    )


def run_pipeline(
    args: argparse.Namespace, output: Path, *, validate_output: bool = True
) -> dict[str, object]:
    started = time.perf_counter()
    dataset = build_pipeline(args)
    writer_args = {
        "mode": "overwrite",
        "compression": None if args.compression == "none" else args.compression,
        "use_dictionary": False,
        "write_statistics": False,
    }
    if args.compression != "none":
        writer_args["compression_level"] = args.compression_level
    dataset.write_parquet(str(output), **writer_args)
    elapsed = time.perf_counter() - started
    stats = dataset.stats()
    output_files = file_inventory(output)
    record = {
        "pipeline_elapsed_s": elapsed,
        "stats": stats,
        "physical_plan_evidence": collect_plan_evidence(dataset, stats),
        "output_inventory": output_files,
        "output_bytes": sum(int(item["bytes"]) for item in output_files),
    }
    if validate_output:
        record["logical_digest"] = parquet_tensor_digest(output)
    return record


def _atomic_json(path: Path, document: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _required_environment(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"{name} must be set by the benchmark harness")
    return value


def prepare_ray_storage(path: str | Path) -> dict[str, object]:
    # Preserve a short symlink spelling for Ray's AF_UNIX socket paths while
    # validating and recording the real storage target on the large artifact
    # filesystem. Resolving ``root`` before passing it to Ray can exceed Linux's
    # 107-byte socket-path limit even when the underlying filesystem is valid.
    root = Path(path).expanduser().absolute()
    root.mkdir(parents=True, exist_ok=True)
    resolved_root = root.resolve()
    usage = shutil.disk_usage(resolved_root)
    if usage.free < MIN_RAY_TEMP_FREE_BYTES:
        raise RuntimeError(
            "Ray temp/spill filesystem has insufficient free space: "
            f"{usage.free} < {MIN_RAY_TEMP_FREE_BYTES} bytes at {resolved_root}"
        )
    session = root / "session"
    spill = root / "spill"
    session.mkdir()
    spill.mkdir()
    return {
        "root": str(resolved_root),
        "socket_alias": str(root),
        "session": str(session),
        "spill": str(spill),
        "free_bytes_before": usage.free,
        "total_bytes": usage.total,
    }


def _validate_resources(
    args: argparse.Namespace, provenance: dict[str, object]
) -> None:
    resources = provenance["resources"]
    expected_affinity = list(parse_cpu_set(args.cpu_set))
    if resources["cpu_affinity"] != expected_affinity:
        raise RuntimeError(
            f"CPU affinity mismatch: {resources['cpu_affinity']} != {expected_affinity}"
        )
    if resources["cluster_cpu"] != float(args.cluster_cpus):
        raise RuntimeError("Ray did not expose exactly 64 CPUs")
    if resources["cluster_gpu"] != float(args.cluster_gpus):
        raise RuntimeError("Ray did not expose exactly 4 GPUs")
    visible = [
        item.strip()
        for item in str(resources["cuda_visible_devices"] or "").split(",")
        if item.strip()
    ]
    if len(visible) != args.cluster_gpus:
        raise RuntimeError(f"expected four visible GPU identifiers, got {visible}")
    gpu_inventory = resources["gpu_inventory"]
    if len(gpu_inventory) != args.cluster_gpus:
        raise RuntimeError(
            f"expected four selected GPU inventory rows, got {gpu_inventory}"
        )
    for gpu in gpu_inventory:
        if "V100" not in str(gpu["name"]) or int(gpu["memory_mib"]) < 32_000:
            raise RuntimeError(f"canonical benchmark requires 32-GiB V100 GPUs: {gpu}")


def main(argv: list[str] | None = None) -> int:
    process_started = time.perf_counter()
    args = parse_args(argv)
    output_root = (
        Path(_required_environment("BENCH_OUTPUT_PATH")).expanduser().resolve()
    )
    result_path = (
        Path(_required_environment("BENCH_RESULT_PATH")).expanduser().resolve()
    )
    expected_commit = _required_environment("BENCH_EXPECTED_RAY_COMMIT")
    expected_wheel_sha256 = _required_environment("BENCH_RAY_WHEEL_SHA256")
    environment_lock_path = _required_environment("BENCH_ENVIRONMENT_LOCK_PATH")
    environment_lock_sha256 = _required_environment("BENCH_ENVIRONMENT_LOCK_SHA256")
    runtime_lock_path = _required_environment("BENCH_RUNTIME_LOCK_PATH")
    runtime_lock_sha256 = _required_environment("BENCH_RUNTIME_LOCK_SHA256")
    application_argv_sha256 = _required_environment("BENCH_APPLICATION_ARGV_SHA256")
    retain_output = os.environ.get("BENCH_RETAIN_OUTPUT", "0") == "1"

    cpu_ids = parse_cpu_set(args.cpu_set)
    os.sched_setaffinity(0, cpu_ids)
    visible_gpus = [
        item.strip()
        for item in _required_environment("CUDA_VISIBLE_DEVICES").split(",")
        if item.strip()
    ]
    if len(visible_gpus) != args.cluster_gpus:
        raise RuntimeError("CUDA_VISIBLE_DEVICES must identify exactly four GPUs")

    import pyarrow as pa
    import ray

    ray_storage = prepare_ray_storage(_required_environment("BENCH_RAY_TEMP_PATH"))
    pa.set_cpu_count(args.cluster_cpus)
    ray_started = time.perf_counter()
    ray.init(
        num_cpus=args.cluster_cpus,
        num_gpus=args.cluster_gpus,
        include_dashboard=False,
        _temp_dir=ray_storage["session"],
        object_spilling_directory=ray_storage["spill"],
    )
    runtime_startup_s = time.perf_counter() - ray_started
    configure_data_context(args)

    config = semantic_configuration(args)
    input_manifest = parquet_input_manifest(args.input)
    provenance = runtime_provenance(
        ray,
        (Path(__file__), Path(__file__).with_name("benchmark")),
        expected_commit=expected_commit,
        expected_wheel_sha256=expected_wheel_sha256,
        environment_lock_path=environment_lock_path,
        environment_lock_sha256=environment_lock_sha256,
        runtime_lock_path=runtime_lock_path,
        runtime_lock_sha256=runtime_lock_sha256,
    )
    _validate_resources(args, provenance)
    result: dict[str, object] = {
        "schema_version": 2,
        "status": "running",
        "run_label": os.environ.get("BENCH_RUN_LABEL"),
        "application_source_sha256": sha256_file(Path(__file__)),
        "application_contract_sha256": sha256_file(
            Path(__file__).with_name("benchmark") / "contract.py"
        ),
        "application_argv_sha256": application_argv_sha256,
        "semantic_configuration": config,
        "semantic_configuration_sha256": configuration_digest(config),
        "input_manifest": input_manifest,
        "input_inventory_sha256": input_manifest["sha256"],
        "runtime_startup_s": runtime_startup_s,
        "ray_storage": ray_storage,
        "provenance": provenance,
        "warmups": [],
        "measurements": [],
    }
    try:
        for index in range(args.warmup_runs):
            path = output_root / f"warmup-{index:02d}"
            record = run_pipeline(args, path, validate_output=False)
            result["warmups"].append(record)
            shutil.rmtree(path)

        for index in range(args.measured_runs):
            path = output_root / f"measured-{index:02d}"
            elapsed_before_pipeline = time.perf_counter() - process_started
            record = run_pipeline(args, path)
            record["fresh_runtime_end_to_end_s"] = (
                elapsed_before_pipeline + float(record["pipeline_elapsed_s"])
                if args.warmup_runs == 0 and index == 0
                else None
            )
            record["output_retained"] = retain_output
            result["measurements"].append(record)
            if not retain_output:
                shutil.rmtree(path)
        result["status"] = "success"
        return 0
    except BaseException as error:
        result["status"] = "failed"
        result["error"] = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        result["process_elapsed_s"] = time.perf_counter() - process_started
        _atomic_json(result_path, result)
        ray.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
