#!/usr/bin/env python3
"""Run the real Parquet -> GPU tokenize -> group -> sequence -> Parquet pipeline."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import inspect
import json
import os
import sys
import time
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np

from workload import (
    GROUP_KEYS,
    MERCHANT_HASH_SIZE,
    PROJECTION,
    SEQUENCE_CHUNK_SIZE,
    SEQUENCE_LENGTH,
    OptimalCudfTokenizer,
    build_sequences_gpu,
    build_sequences_partition_gpu,
)


OPT_IN_PARAMETER = "parquet_cudf_shuffle_elision"
FAST_OPERATOR = "parquetcudfshuffleelision"
SHUFFLE_BYTES_PER_INPUT_ROW = 42.0
PEAK_GPU_BYTES_PER_INPUT_ROW = 512.0
GPU_MEMORY_BYTES = 24 * 1024**3


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Local path or s3:// URI")
    parser.add_argument("--output", required=True, help="Local path or s3:// URI")
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--phase", choices=("fresh", "cold", "warm"), required=True)
    parser.add_argument("--cohort", required=True)
    parser.add_argument("--trial-index", type=int, default=0)
    parser.add_argument("--expected-ray-commit")
    parser.add_argument("--ray-wheel-sha256")
    parser.add_argument("--actors", type=int, default=4)
    parser.add_argument("--num-partitions", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=1_048_576)
    parser.add_argument("--num-cpus-per-worker", type=float, default=1.0)
    parser.add_argument("--num-gpus-per-worker", type=float, default=1.0)
    parser.add_argument("--cluster-cpus", type=int, default=64)
    parser.add_argument("--cluster-gpus", type=int, default=4)
    parser.add_argument("--ray-address", default=None)
    parser.add_argument("--ray-temp-dir", type=Path)
    parser.add_argument("--write-complete-marker", type=Path)
    parser.add_argument("--compression", choices=("none", "zstd"), default="zstd")
    parser.add_argument("--compression-level", type=int, default=1)
    args = parser.parse_args(argv)
    for name in (
        "actors",
        "num_partitions",
        "batch_size",
        "cluster_cpus",
        "cluster_gpus",
    ):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.num_partitions % args.actors:
        parser.error("--num-partitions must be divisible by --actors")
    if args.num_cpus_per_worker <= 0 or args.num_gpus_per_worker <= 0:
        parser.error("worker resources must be positive")
    if args.compression_level < 0:
        parser.error("--compression-level must be nonnegative")
    if args.trial_index < 0:
        parser.error("--trial-index must be nonnegative")
    if args.ray_wheel_sha256 and (
        len(args.ray_wheel_sha256) != 64
        or any(
            character not in "0123456789abcdef" for character in args.ray_wheel_sha256
        )
    ):
        parser.error("--ray-wheel-sha256 must be a lowercase SHA-256 digest")
    return args


def semantic_configuration(args: argparse.Namespace) -> dict[str, object]:
    """Settings that must be identical for stock and candidate Ray."""
    return {
        "input": args.input.rstrip("/"),
        "projection": list(PROJECTION),
        "group_keys": list(GROUP_KEYS),
        "actors": args.actors,
        "num_partitions": args.num_partitions,
        "batch_size": args.batch_size,
        "worker_resources": {
            "num_cpus": args.num_cpus_per_worker,
            "num_gpus": args.num_gpus_per_worker,
        },
        "cluster_resources": {
            "num_cpus": args.cluster_cpus,
            "num_gpus": args.cluster_gpus,
        },
        "merchant_hash_size": MERCHANT_HASH_SIZE,
        "sequence_length": SEQUENCE_LENGTH,
        "sequence_chunk_size": SEQUENCE_CHUNK_SIZE,
        "shuffle": "hash",
        "writer": {
            "format": "parquet",
            "compression": args.compression,
            "compression_level": (
                args.compression_level if args.compression != "none" else None
            ),
            "use_dictionary": False,
            "write_statistics": False,
        },
    }


def optimizer_kwargs(ray_data: object, map_groups: object) -> dict[str, object]:
    """Return the explicit opt-in only when this Ray exposes the named API."""
    if OPT_IN_PARAMETER not in inspect.signature(map_groups).parameters:
        return {}
    config_type = getattr(ray_data, "ParquetCudfShuffleElisionConfig", None)
    if config_type is None:
        raise RuntimeError(
            f"map_groups exposes {OPT_IN_PARAMETER!r}, but ray.data does not export "
            "ParquetCudfShuffleElisionConfig"
        )
    return {
        OPT_IN_PARAMETER: config_type(
            partition_fn=build_sequences_partition_gpu,
            shuffle_bytes_per_input_row=SHUFFLE_BYTES_PER_INPUT_ROW,
            peak_gpu_bytes_per_input_row=PEAK_GPU_BYTES_PER_INPUT_ROW,
            gpu_memory_bytes=GPU_MEMORY_BYTES,
        )
    }


def build_pipeline(args: argparse.Namespace):
    """Build the same natural application pipeline on both Ray versions."""
    import ray.data as ray_data
    from ray.data.context import DataContext, ShuffleStrategy

    DataContext.get_current().shuffle_strategy = ShuffleStrategy.HASH_SHUFFLE
    source = ray_data.read_parquet(args.input, columns=list(PROJECTION))
    tokenized = source.map_batches(
        OptimalCudfTokenizer,
        fn_constructor_kwargs={"merchant_hash_size": MERCHANT_HASH_SIZE},
        batch_size=args.batch_size,
        batch_format="cudf",
        compute=ray_data.ActorPoolStrategy(
            size=args.actors,
            max_tasks_in_flight_per_actor=1,
        ),
        num_cpus=args.num_cpus_per_worker,
        num_gpus=args.num_gpus_per_worker,
        zero_copy_batch=True,
        udf_modifying_row_count=False,
    )
    grouped = tokenized.groupby(list(GROUP_KEYS), num_partitions=args.num_partitions)
    map_groups_kwargs = {
        "fn_kwargs": {
            "sequence_length": SEQUENCE_LENGTH,
            "chunk_size": SEQUENCE_CHUNK_SIZE,
        },
        "batch_format": "cudf",
        "compute": ray_data.TaskPoolStrategy(size=args.actors),
        "num_cpus": args.num_cpus_per_worker,
        "num_gpus": args.num_gpus_per_worker,
        "zero_copy_batch": True,
    }
    map_groups_kwargs.update(optimizer_kwargs(ray_data, grouped.map_groups))
    return grouped.map_groups(build_sequences_gpu, **map_groups_kwargs)


def _walk_summaries(summary: object) -> Iterable[object]:
    yield summary
    for parent in getattr(summary, "parents", ()) or ():
        yield from _walk_summaries(parent)


def plan_evidence(dataset: object, stats: str) -> dict[str, object]:
    names: list[str] = []
    try:
        for summary in _walk_summaries(dataset.get_stats_summary()):
            names.extend(
                str(operator.operator_name)
                for operator in (getattr(summary, "operators_stats", ()) or ())
            )
        source = "stats_summary"
    except (AttributeError, RuntimeError, TypeError, ValueError):
        for line in stats.splitlines():
            if "Operator " in line and ":" in line:
                names.append(line.split(":", 1)[0].split(maxsplit=2)[-1].strip())
        source = "stats_text"
    normalized = [name.replace("_", "").replace("-", "").lower() for name in names]
    optimized = [name for name in normalized if FAST_OPERATOR in name]
    exchanges = [
        name
        for name in normalized
        if "hashshuffle" in name
        or "gpushuffle" in name
        or name.startswith("shuffle(")
        or name.startswith("repartition(")
    ]
    return {
        "source": source,
        "operator_names": names,
        "optimizer_operator_count": len(optimized),
        "exchange_operator_names": exchanges,
    }


def _tensor_metadata(field: object) -> tuple[tuple[int, ...] | None, object | None]:
    field_type = getattr(field, "type", None)
    shape = getattr(field_type, "shape", None)
    dtype = getattr(field_type, "value_type", None)
    metadata = {
        (key.decode() if isinstance(key, bytes) else str(key)): (
            value.decode() if isinstance(value, bytes) else str(value)
        )
        for key, value in (getattr(field, "metadata", None) or {}).items()
    }
    if shape is None and "ray.data.fixed_size_binary_tensor.shape" in metadata:
        shape = tuple(json.loads(metadata["ray.data.fixed_size_binary_tensor.shape"]))
    if dtype is None:
        dtype = metadata.get("ray.data.fixed_size_binary_tensor.dtype")
    if dtype is not None and not isinstance(dtype, str):
        try:
            dtype = dtype.to_pandas_dtype()
        except (AttributeError, TypeError):
            dtype = str(dtype)
    return (tuple(shape) if shape is not None else None), dtype


def _array_values(array: object) -> Iterable[object]:
    try:
        values = array.to_numpy(zero_copy_only=False)
    except (AttributeError, TypeError, ValueError):
        values = None
    if isinstance(values, np.ndarray) and values.ndim >= 2:
        yield from values
    else:
        yield from array.to_pylist()


def parquet_digest(output: str) -> dict[str, object]:
    """Validate and order-independently hash every uint16[4096] output row."""
    import pyarrow.dataset as pads

    dataset = pads.dataset(output, format="parquet")
    shape, dtype = _tensor_metadata(dataset.schema.field("input_ids"))
    expected_shape = (SEQUENCE_LENGTH,)
    expected_dtype = np.dtype("uint16")
    if shape != expected_shape or np.dtype(dtype) != expected_dtype:
        raise ValueError(
            f"input_ids must be uint16[{SEQUENCE_LENGTH}], got dtype={dtype}, shape={shape}"
        )
    rows: list[bytes] = []
    for batch in dataset.scanner(columns=["input_ids"], batch_size=4096).to_batches():
        for value in _array_values(batch.column(0)):
            array = np.asarray(value, dtype="<u2")
            if array.shape != expected_shape:
                raise ValueError(f"unexpected tensor row shape: {array.shape}")
            rows.append(hashlib.sha256(array.tobytes(order="C")).digest())
    digest = hashlib.sha256()
    digest.update(b"ray-parquet-range-map-groups-canonical-v1\0")
    digest.update(len(rows).to_bytes(8, "little"))
    for row_hash in sorted(rows):
        digest.update(row_hash)
    return {
        "algorithm": "sha256-sorted-row-sha256-v1",
        "rows": len(rows),
        "sha256": digest.hexdigest(),
        "dtype": "uint16",
        "shape": [SEQUENCE_LENGTH],
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def input_identity(uri: str) -> list[dict[str, object]]:
    """Return a stable size/mtime inventory for a local or S3 Parquet input."""
    import pyarrow.fs as pafs

    normalized = uri if "://" in uri else str(Path(uri).expanduser().resolve())
    filesystem, path = pafs.FileSystem.from_uri(normalized)
    info = filesystem.get_file_info(path)
    items = (
        [info]
        if info.is_file
        else filesystem.get_file_info(pafs.FileSelector(path, recursive=True))
    )
    return sorted(
        [
            {
                "path": item.path,
                "bytes": item.size,
                "mtime_ns": item.mtime_ns,
            }
            for item in items
            if item.is_file and item.path.endswith(".parquet")
        ],
        key=lambda item: str(item["path"]),
    )


def dependency_versions() -> dict[str, str]:
    candidates = {
        "numpy": ("numpy",),
        "scipy": ("scipy",),
        "pandas": ("pandas",),
        "pyarrow": ("pyarrow",),
        "fsspec": ("fsspec",),
        "s3fs": ("s3fs",),
        "boto3": ("boto3",),
        "botocore": ("botocore",),
        "cudf": ("cudf-cu12", "cudf"),
        "cupy": ("cupy-cuda12x", "cupy"),
        "kvikio": ("kvikio-cu12", "kvikio"),
        "rmm": ("rmm-cu12", "rmm"),
    }
    versions = {}
    for logical_name, names in candidates.items():
        for distribution in names:
            try:
                versions[logical_name] = importlib.metadata.version(distribution)
                break
            except importlib.metadata.PackageNotFoundError:
                continue
        else:
            versions[logical_name] = "not-installed"
    return versions


def installed_ray_wheel_sha256() -> str | None:
    direct_url = importlib.metadata.distribution("ray").read_text("direct_url.json")
    if not direct_url:
        return None
    archive = json.loads(direct_url).get("archive_info", {})
    digest = archive.get("hashes", {}).get("sha256")
    if digest is None and str(archive.get("hash", "")).startswith("sha256="):
        digest = str(archive["hash"]).removeprefix("sha256=")
    return str(digest) if digest else None


def _write_json(path: Path, document: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main(argv: list[str] | None = None) -> int:
    process_started_at_unix_ns = time.time_ns()
    args = parse_args(argv)
    import ray
    from ray.data.grouped_data import GroupedData

    init_kwargs: dict[str, object] = {}
    if args.ray_address:
        init_kwargs["address"] = args.ray_address
    else:
        init_kwargs.update(num_cpus=args.cluster_cpus, num_gpus=args.cluster_gpus)
        if args.ray_temp_dir:
            args.ray_temp_dir.mkdir(parents=True, exist_ok=True)
            init_kwargs["_temp_dir"] = str(args.ray_temp_dir.absolute())
    ray.init(**init_kwargs)
    if (
        args.expected_ray_commit
        and getattr(ray, "__commit__", None) != args.expected_ray_commit
    ):
        raise RuntimeError(
            f"expected Ray commit {args.expected_ray_commit}, got "
            f"{getattr(ray, '__commit__', None)}"
        )
    installed_wheel_sha256 = installed_ray_wheel_sha256()
    if args.ray_wheel_sha256 and installed_wheel_sha256 != args.ray_wheel_sha256:
        raise RuntimeError(
            f"expected Ray wheel {args.ray_wheel_sha256}, got {installed_wheel_sha256}"
        )
    input_before = input_identity(args.input)
    if not input_before:
        raise RuntimeError(f"input contains no Parquet files: {args.input}")
    started = time.perf_counter()
    try:
        dataset = build_pipeline(args)
        writer_args: dict[str, object] = {
            "mode": "overwrite",
            "compression": None if args.compression == "none" else args.compression,
            "use_dictionary": False,
            "write_statistics": False,
        }
        if args.compression != "none":
            writer_args["compression_level"] = args.compression_level
        dataset.write_parquet(args.output, **writer_args)
        elapsed = time.perf_counter() - started
        if args.write_complete_marker:
            args.write_complete_marker.parent.mkdir(parents=True, exist_ok=True)
            args.write_complete_marker.touch()
        stats = dataset.stats()
        input_after = input_identity(args.input)
        if input_after != input_before:
            raise RuntimeError("input identity changed while the pipeline was running")
        logical_digest = parquet_digest(args.output)
        process_completed_at_unix_ns = time.time_ns()
        result = {
            "schema_version": 1,
            "label": args.label,
            "phase": args.phase,
            "cohort": args.cohort,
            "trial_index": args.trial_index,
            "started_at_unix_ns": process_started_at_unix_ns,
            "completed_at_unix_ns": process_completed_at_unix_ns,
            "semantic_configuration": semantic_configuration(args),
            "input_identity": input_before,
            "optimizer_api_supported": OPT_IN_PARAMETER
            in inspect.signature(GroupedData.map_groups).parameters,
            "pipeline_elapsed_s": elapsed,
            "logical_digest": logical_digest,
            "plan": plan_evidence(dataset, stats),
            "stats": stats,
            "runtime": {
                "python": sys.executable,
                "ray_version": ray.__version__,
                "ray_commit": getattr(ray, "__commit__", None),
                "ray_wheel_sha256": installed_wheel_sha256,
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            },
            "dependencies": dependency_versions(),
            "source_sha256": {
                name: _sha256(Path(__file__).with_name(name))
                for name in ("pipeline.py", "workload.py")
            },
        }
        _write_json(args.result, result)
    finally:
        ray.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
