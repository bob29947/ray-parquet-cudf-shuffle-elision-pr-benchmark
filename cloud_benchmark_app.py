#!/usr/bin/env python3
"""Exact-same-code four-node S3 benchmark for stock and modified Ray.

The first full train pipeline is the cold measurement.  Three more identical
pipelines run in the same driver process and Ray runtime and form the warm
steady-state cohort.  Output inspection and logical digests happen only after
all four timed pipelines finish.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any, Mapping

from benchmark.cloud_pair import (
    DEFAULT_EXPECTED_INPUT_ROWS,
    DEFAULT_EXPECTED_OUTPUT_ROWS,
)
from benchmark.cloud_storage import (
    inventory_sha256,
    join_s3_uri,
    list_s3_objects,
    parse_s3_uri,
    s3_output_inventory,
    s3_parquet_manifest,
)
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
    dependency_versions,
    installed_ray_identity,
    selected_gpu_inventory,
    sha256_file,
    source_bundle_digest,
    stable_digest,
    validate_ray_identity,
)


FAST_PATH_CONFIG = "parquet_range_map_groups_enabled"
MAP_GROUPS_PARTITION_CONFIG = "map_groups_partition_execution_enabled"
PACKED_TENSOR_CONFIG = "parquet_write_packed_tensors"
S3_ROW_GROUPS_PER_READ_CONFIG = "parquet_range_map_groups_s3_row_groups_per_read"
S3_KVIKIO_THREADS_CONFIG = "parquet_range_map_groups_s3_kvikio_num_threads"
S3_KVIKIO_TASK_SIZE_CONFIG = (
    "parquet_range_map_groups_s3_kvikio_task_size_bytes"
)
S3_ROW_GROUPS_PER_READ = 32
S3_KVIKIO_THREADS = 32
S3_KVIKIO_TASK_SIZE_BYTES = 16 * 1024**2
WARM_RUNS = 3


def _required_environment(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"{name} must be set by the cloud launcher")
    return value


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-uri", required=True)
    parser.add_argument("--shuffle", choices=("hash", "gpu"), default="hash")
    parser.add_argument("--actors", type=int, default=4)
    parser.add_argument("--num-partitions", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=2_097_152)
    parser.add_argument(
        "--zero-copy-batch",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable zero-copy input for the tokenizer map_batches call.",
    )
    parser.add_argument("--num-cpus-per-worker", type=float, default=1.0)
    parser.add_argument("--num-gpus-per-worker", type=float, default=1.0)
    parser.add_argument("--cluster-nodes", type=int, default=4)
    parser.add_argument("--cluster-cpus", type=int, default=64)
    parser.add_argument("--cluster-gpus", type=int, default=4)
    parser.add_argument("--compression", choices=("none", "zstd"), default="zstd")
    parser.add_argument("--compression-level", type=int, default=1)
    parser.add_argument(
        "--expected-input-rows",
        type=int,
        default=DEFAULT_EXPECTED_INPUT_ROWS,
    )
    parser.add_argument(
        "--expected-output-rows",
        type=int,
        default=DEFAULT_EXPECTED_OUTPUT_ROWS,
    )
    args = parser.parse_args(argv)

    try:
        parse_s3_uri(args.input_uri, require_key=True)
    except ValueError as error:
        parser.error(str(error))
    for name in (
        "actors",
        "num_partitions",
        "batch_size",
        "cluster_nodes",
        "cluster_cpus",
        "cluster_gpus",
        "expected_input_rows",
        "expected_output_rows",
    ):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.num_cpus_per_worker <= 0 or args.num_gpus_per_worker <= 0:
        parser.error("worker resource values must be positive")
    if args.compression_level < 0:
        parser.error("--compression-level must be nonnegative")
    if args.actors != 4 or args.cluster_gpus != 4:
        parser.error("the canonical cloud benchmark requires exactly four GPU actors")
    if args.cluster_nodes != 4 or args.cluster_cpus != 64:
        parser.error("the canonical cloud benchmark requires four nodes and 64 CPUs")
    if args.num_partitions < args.actors or args.num_partitions % args.actors:
        parser.error("--num-partitions must be a multiple of --actors")
    return args


def semantic_configuration(args: argparse.Namespace) -> dict[str, object]:
    return {
        "schema_version": 1,
        "input_uri": args.input_uri.rstrip("/"),
        "projection": list(PROJECTION),
        "shuffle": args.shuffle,
        "actors": args.actors,
        "actor_pool": {
            "size": args.actors,
            "max_tasks_in_flight_per_actor": 1,
        },
        "num_partitions": args.num_partitions,
        "batch_size": args.batch_size,
        "zero_copy_batch": {
            "map_batches": args.zero_copy_batch,
            "map_groups": True,
        },
        "num_cpus_per_worker": args.num_cpus_per_worker,
        "num_gpus_per_worker": args.num_gpus_per_worker,
        "cluster": {
            "nodes": args.cluster_nodes,
            "cpus": args.cluster_cpus,
            "gpus": args.cluster_gpus,
            "gpu_model": "NVIDIA L4",
            "instance_type": "g6.4xlarge",
        },
        "merchant_hash_mode": "integer_mod",
        "merchant_hash_size": MERCHANT_HASH_SIZE,
        "sequence_length": SEQUENCE_LENGTH,
        "sequence_chunk_size": SEQUENCE_CHUNK_SIZE,
        "output_dtype": "uint16",
        "measurements": {"cold": 1, "warm": WARM_RUNS},
        "expected_logical_counts": {
            "input_rows": args.expected_input_rows,
            "output_rows": args.expected_output_rows,
        },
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
            S3_ROW_GROUPS_PER_READ_CONFIG: S3_ROW_GROUPS_PER_READ,
            S3_KVIKIO_THREADS_CONFIG: S3_KVIKIO_THREADS,
            S3_KVIKIO_TASK_SIZE_CONFIG: S3_KVIKIO_TASK_SIZE_BYTES,
        },
    }


def configuration_digest(config: Mapping[str, object]) -> str:
    return stable_digest(config)


def configure_data_context(args: argparse.Namespace) -> None:
    from ray.data.context import DataContext, ShuffleStrategy

    context = DataContext.get_current()
    context.shuffle_strategy = (
        ShuffleStrategy.HASH_SHUFFLE
        if args.shuffle == "hash"
        else ShuffleStrategy.GPU_SHUFFLE
    )
    if args.shuffle == "gpu":
        context.gpu_shuffle_num_actors = args.actors
    # These arbitrary config keys are intentionally set on both installations.
    # Stock Ray accepts and ignores them; modified Ray may select the fast path.
    context.set_config(FAST_PATH_CONFIG, True)
    context.set_config(MAP_GROUPS_PARTITION_CONFIG, True)
    context.set_config(PACKED_TENSOR_CONFIG, True)
    context.set_config(S3_ROW_GROUPS_PER_READ_CONFIG, S3_ROW_GROUPS_PER_READ)
    context.set_config(S3_KVIKIO_THREADS_CONFIG, S3_KVIKIO_THREADS)
    context.set_config(S3_KVIKIO_TASK_SIZE_CONFIG, S3_KVIKIO_TASK_SIZE_BYTES)


def build_pipeline(args: argparse.Namespace):
    """The natural application flow, shared byte-for-byte by both Ray arms."""

    import ray

    source = ray.data.read_parquet(args.input_uri, columns=list(PROJECTION))
    tokenized = source.map_batches(
        OptimalCudfTokenizer,
        fn_constructor_kwargs={"merchant_hash_size": MERCHANT_HASH_SIZE},
        batch_size=args.batch_size,
        batch_format="cudf",
        compute=ray.data.ActorPoolStrategy(
            size=args.actors,
            max_tasks_in_flight_per_actor=1,
        ),
        num_cpus=args.num_cpus_per_worker,
        num_gpus=args.num_gpus_per_worker,
        zero_copy_batch=args.zero_copy_batch,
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


def run_timed_pipeline(
    args: argparse.Namespace,
    output_uri: str,
    *,
    phase: str,
    ordinal: int,
) -> dict[str, object]:
    # Include lazy dataset construction and any metadata planning in the
    # S3-to-S3 stopwatch, matching the natural user-visible pipeline boundary.
    started = time.perf_counter()
    dataset = build_pipeline(args)
    writer_args: dict[str, Any] = {
        "mode": "overwrite",
        "compression": None if args.compression == "none" else args.compression,
        "use_dictionary": False,
        "write_statistics": False,
    }
    if args.compression != "none":
        writer_args["compression_level"] = args.compression_level
    dataset.write_parquet(output_uri, **writer_args)
    elapsed = time.perf_counter() - started
    stats = dataset.stats()
    return {
        "phase": phase,
        "ordinal": ordinal,
        "output_uri": output_uri,
        "pipeline_elapsed_s": elapsed,
        "stats": stats,
        "physical_plan_evidence": collect_plan_evidence(dataset, stats),
    }


def _node_probe() -> dict[str, object]:
    import importlib.metadata
    import os
    import platform
    import ray
    import urllib.request

    token_request = urllib.request.Request(
        "http://169.254.169.254/latest/api/token",
        data=b"",
        method="PUT",
        headers={"X-aws-ec2-metadata-token-ttl-seconds": "60"},
    )
    with urllib.request.urlopen(token_request, timeout=5) as response:
        metadata_token = response.read().decode()

    def metadata(path: str) -> str:
        request = urllib.request.Request(
            f"http://169.254.169.254/latest/meta-data/{path}",
            headers={"X-aws-ec2-metadata-token": metadata_token},
        )
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.read().decode()

    distributions = sorted(
        {
            (
                str(distribution.metadata.get("Name") or "").lower(),
                str(distribution.version),
            )
            for distribution in importlib.metadata.distributions()
            if str(distribution.metadata.get("Name") or "").lower() != "ray"
        }
    )
    return {
        "node_id": ray.get_runtime_context().get_node_id(),
        "hostname": platform.node(),
        "python_version": platform.python_version(),
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "ec2": {
            "instance_id": metadata("instance-id"),
            "instance_type": metadata("instance-type"),
            "ami_id": metadata("ami-id"),
            "availability_zone": metadata("placement/availability-zone"),
        },
        "ray_version": ray.__version__,
        "ray_commit": ray.__commit__,
        "ray_installation": installed_ray_identity(),
        "dependencies": dependency_versions(),
        "non_ray_distributions": [
            {"name": name, "version": version} for name, version in distributions
        ],
        "gpu_inventory": selected_gpu_inventory(),
    }


def cluster_shape_preflight(
    ray_module: Any,
    *,
    expected_nodes: int,
    expected_cpus: int,
    expected_gpus: int,
) -> dict[str, object]:
    """Validate scheduler resources without launching a Ray worker task."""

    alive = [node for node in ray_module.nodes() if node.get("Alive")]
    resources = {
        str(key): float(value)
        for key, value in ray_module.cluster_resources().items()
    }
    if len(alive) != expected_nodes:
        raise RuntimeError(f"expected {expected_nodes} live nodes, got {len(alive)}")
    if resources.get("CPU") != float(expected_cpus):
        raise RuntimeError(f"expected {expected_cpus} CPUs, got {resources.get('CPU')}")
    if resources.get("GPU") != float(expected_gpus):
        raise RuntimeError(f"expected {expected_gpus} GPUs, got {resources.get('GPU')}")

    node_resources = []
    for node in sorted(alive, key=lambda item: str(item["NodeID"])):
        available = node.get("Resources", {})
        if float(available.get("CPU", 0)) < 16 or float(available.get("GPU", 0)) != 1:
            raise RuntimeError(f"node is not a g6.4xlarge-shaped Ray node: {available}")
        node_resources.append(
            {
                "node_id": str(node["NodeID"]),
                "node_manager_address": str(node.get("NodeManagerAddress", "")),
                "resources": {
                    str(key): float(value) for key, value in available.items()
                },
            }
        )
    return {
        "cluster_resources": resources,
        "nodes": node_resources,
    }


def cluster_inventory(
    ray_module: Any,
    *,
    expected_nodes: int,
    expected_cpus: int,
    expected_gpus: int,
    expected_commit: str,
    expected_wheel_sha256: str,
) -> dict[str, object]:
    shape = cluster_shape_preflight(
        ray_module,
        expected_nodes=expected_nodes,
        expected_cpus=expected_cpus,
        expected_gpus=expected_gpus,
    )

    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    remote_probe = ray_module.remote(num_cpus=0, num_gpus=1)(_node_probe)
    refs = []
    for node in shape["nodes"]:
        refs.append(
            remote_probe.options(
                scheduling_strategy=NodeAffinitySchedulingStrategy(
                    node_id=str(node["node_id"]), soft=False
                )
            ).remote()
        )
    probes = ray_module.get(refs)
    for probe in probes:
        if str(probe["ray_commit"]).lower() != expected_commit.lower():
            raise RuntimeError(f"node Ray commit mismatch: {probe['ray_commit']}")
        installed_sha = probe["ray_installation"].get("archive_sha256")
        if str(installed_sha).lower() != expected_wheel_sha256.lower():
            raise RuntimeError(f"node wheel hash mismatch: {installed_sha}")
        gpu_rows = probe["gpu_inventory"]
        if len(gpu_rows) != 1 or "L4" not in str(gpu_rows[0]["name"]):
            raise RuntimeError(f"node does not expose one NVIDIA L4: {gpu_rows}")
        if int(gpu_rows[0]["memory_mib"]) < 22_000:
            raise RuntimeError(f"L4 memory is unexpectedly small: {gpu_rows[0]}")
        ec2 = probe["ec2"]
        if ec2["instance_type"] != "g6.4xlarge":
            raise RuntimeError(f"unexpected EC2 instance type: {ec2}")
        if ec2["ami_id"] != "ami-0784c1a0dc19c0265":
            raise RuntimeError(f"unexpected EC2 AMI: {ec2}")
        if ec2["availability_zone"] != "us-west-2d":
            raise RuntimeError(f"unexpected EC2 availability zone: {ec2}")
    return {
        **shape,
        "node_probes": probes,
        "shape_sha256": stable_digest(
            {
                "resources": {
                    "CPU": shape["cluster_resources"]["CPU"],
                    "GPU": shape["cluster_resources"]["GPU"],
                },
                "node_resources": [
                    {
                        "CPU": item["resources"].get("CPU"),
                        "GPU": item["resources"].get("GPU"),
                    }
                    for item in shape["nodes"]
                ],
                "gpu_names": [
                    probe["gpu_inventory"][0]["name"] for probe in probes
                ],
                "gpu_memory_mib": [
                    probe["gpu_inventory"][0]["memory_mib"] for probe in probes
                ],
                "gpu_driver_versions": [
                    probe["gpu_inventory"][0]["driver_version"] for probe in probes
                ],
                "instance_types": [probe["ec2"]["instance_type"] for probe in probes],
                "ami_ids": [probe["ec2"]["ami_id"] for probe in probes],
                "availability_zones": [
                    probe["ec2"]["availability_zone"] for probe in probes
                ],
            }
        ),
    }


def _object_identity(inventory: list[Mapping[str, object]]) -> list[dict[str, object]]:
    return [
        {
            key: item[key]
            for key in ("uri", "bytes", "etag", "last_modified")
        }
        for item in inventory
    ]


def _atomic_json(path: Path, document: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _warm_distribution(records: list[Mapping[str, object]]) -> dict[str, float]:
    values = [float(record["pipeline_elapsed_s"]) for record in records]
    return {
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
    }


def main(argv: list[str] | None = None) -> int:
    process_started = time.perf_counter()
    args = parse_args(argv)
    output_root = _required_environment("BENCH_OUTPUT_URI").rstrip("/")
    parse_s3_uri(output_root, require_key=True)
    result_path = Path(_required_environment("BENCH_RESULT_PATH")).resolve()
    expected_commit = _required_environment("BENCH_EXPECTED_RAY_COMMIT")
    expected_wheel_sha256 = _required_environment("BENCH_RAY_WHEEL_SHA256")
    expected_argv_sha256 = _required_environment("BENCH_APPLICATION_ARGV_SHA256")

    actual_argv = [str(Path(__file__).resolve()), *(argv if argv is not None else os.sys.argv[1:])]
    actual_argv_sha256 = hashlib.sha256(
        json.dumps(actual_argv, separators=(",", ":")).encode()
    ).hexdigest()
    if actual_argv_sha256 != expected_argv_sha256:
        raise RuntimeError("application argv differs from the launcher-reviewed argv")

    existing_outputs = list_s3_objects(output_root)
    if existing_outputs:
        raise RuntimeError(f"output prefix is not empty: {output_root}")
    input_objects_before = [
        item
        for item in list_s3_objects(args.input_uri)
        if str(item["uri"]).lower().endswith(".parquet")
    ]
    input_identity_before = _object_identity(input_objects_before)
    if not input_objects_before:
        raise RuntimeError(f"input prefix contains no Parquet objects: {args.input_uri}")

    import ray

    ray_started = time.perf_counter()
    ray.init(address="auto")
    runtime_startup_s = time.perf_counter() - ray_started
    configure_data_context(args)
    driver_ray_identity = validate_ray_identity(
        ray,
        expected_commit=expected_commit,
        expected_wheel_sha256=expected_wheel_sha256,
    )
    shape_preflight = cluster_shape_preflight(
        ray,
        expected_nodes=args.cluster_nodes,
        expected_cpus=args.cluster_cpus,
        expected_gpus=args.cluster_gpus,
    )

    config = semantic_configuration(args)
    records: list[dict[str, object]] = []
    result: dict[str, object] = {
        "schema_version": 1,
        "status": "running",
        "run_label": os.environ.get("BENCH_RUN_LABEL"),
        "application_source_sha256": sha256_file(__file__),
        "application_contract_sha256": sha256_file(
            Path(__file__).with_name("benchmark") / "contract.py"
        ),
        "application_bundle_sha256": source_bundle_digest(
            (Path(__file__), Path(__file__).with_name("benchmark"))
        ),
        "application_argv": actual_argv,
        "application_argv_sha256": actual_argv_sha256,
        "semantic_configuration": config,
        "semantic_configuration_sha256": configuration_digest(config),
        "output_root": output_root,
        "runtime_startup_s": runtime_startup_s,
        "ray_identity": driver_ray_identity,
        "ray_wheel_sha256": expected_wheel_sha256,
        "cluster_shape_preflight": shape_preflight,
        "input_object_identity_before": input_identity_before,
        "input_object_identity_before_sha256": stable_digest(input_identity_before),
        "measurements": records,
    }
    try:
        records.append(
            run_timed_pipeline(
                args,
                join_s3_uri(output_root, "cold"),
                phase="cold",
                ordinal=0,
            )
        )
        result["cold_process_end_to_end_s"] = time.perf_counter() - process_started
        for ordinal in range(WARM_RUNS):
            records.append(
                run_timed_pipeline(
                    args,
                    join_s3_uri(output_root, f"warm-{ordinal:02d}"),
                    phase="warm",
                    ordinal=ordinal,
                )
            )

        validation_started = time.perf_counter()
        result["cluster_inventory"] = cluster_inventory(
            ray,
            expected_nodes=args.cluster_nodes,
            expected_cpus=args.cluster_cpus,
            expected_gpus=args.cluster_gpus,
            expected_commit=expected_commit,
            expected_wheel_sha256=expected_wheel_sha256,
        )
        input_manifest = s3_parquet_manifest(args.input_uri)
        input_identity_after = _object_identity(input_manifest["files"])
        if input_identity_after != input_identity_before:
            raise RuntimeError("S3 input object identity changed during the benchmark")
        if int(input_manifest["num_rows"]) != args.expected_input_rows:
            raise RuntimeError(
                f"expected {args.expected_input_rows} input rows, "
                f"got {input_manifest['num_rows']}"
            )
        for record in records:
            output_inventory = s3_output_inventory(str(record["output_uri"]))
            logical_digest = parquet_tensor_digest(str(record["output_uri"]))
            if int(logical_digest["rows"]) != args.expected_output_rows:
                raise RuntimeError(
                    f"expected {args.expected_output_rows} sequences, "
                    f"got {logical_digest['rows']}"
                )
            record["output_inventory"] = output_inventory
            record["output_inventory_sha256"] = inventory_sha256(output_inventory)
            record["output_bytes"] = sum(
                int(item["bytes"]) for item in output_inventory
            )
            record["logical_digest"] = logical_digest
        digest_identities = {
            (record["logical_digest"]["sha256"], record["logical_digest"]["rows"])
            for record in records
        }
        if len(digest_identities) != 1:
            raise RuntimeError(f"cold/warm logical outputs differ: {digest_identities}")
        result["input_manifest"] = input_manifest
        result["input_inventory_sha256"] = input_manifest["sha256"]
        result["cold_pipeline_elapsed_s"] = records[0]["pipeline_elapsed_s"]
        result["warm_pipeline_elapsed_s"] = _warm_distribution(records[1:])
        result["post_timing_validation_s"] = time.perf_counter() - validation_started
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
