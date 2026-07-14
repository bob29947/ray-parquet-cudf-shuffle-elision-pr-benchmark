#!/usr/bin/env python3
"""Run the shared new-API pipeline on candidate or modified Ray."""

from __future__ import annotations

import argparse

from pipeline_common import build_tokenized, run_pipeline
from pipeline_compat import partition_preservation_kwargs
from workload import GROUP_KEYS, IdentityCudfMap, build_sequences_partition_gpu


def _identity_map(dataset, args, compatibility_kwargs):
    import ray.data as ray_data

    return dataset.map_batches(
        IdentityCudfMap,
        batch_size=args.batch_size,
        batch_format="cudf",
        compute=ray_data.ActorPoolStrategy(size=args.actors),
        num_cpus=args.num_cpus_per_worker,
        num_gpus=args.num_gpus_per_worker,
        **compatibility_kwargs,
    )


def build_pipeline(args: argparse.Namespace):
    compatibility_kwargs = partition_preservation_kwargs()
    tokenized = build_tokenized(
        args,
        map_batches_compat_kwargs=compatibility_kwargs,
    )
    extra_maps = getattr(args, "gpu_map_count", 1) - 1
    for _ in range(extra_maps):
        tokenized = _identity_map(tokenized, args, compatibility_kwargs)
    grouped = tokenized.groupby(
        list(GROUP_KEYS), num_partitions=args.num_partitions
    )
    return grouped.map_group_partitions(build_sequences_partition_gpu)


def main(argv: list[str] | None = None) -> int:
    return run_pipeline(
        build_pipeline,
        execution_api="map_group_partitions",
        enable_gpu_operator_fusion=True,
        argv=argv,
    )


if __name__ == "__main__":
    raise SystemExit(main())
