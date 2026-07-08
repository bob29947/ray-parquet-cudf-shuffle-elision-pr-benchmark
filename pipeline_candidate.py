#!/usr/bin/env python3
"""Run the explicit partition-UDF pipeline on the candidate Ray build."""

from __future__ import annotations

import argparse

from pipeline_common import build_tokenized, run_pipeline
from workload import GROUP_KEYS, build_sequences_partition_gpu


def build_pipeline(args: argparse.Namespace):
    tokenized = build_tokenized(args)
    grouped = tokenized.groupby(
        list(GROUP_KEYS), num_partitions=args.num_partitions
    )
    return grouped.map_group_partitions(build_sequences_partition_gpu)


def main(argv: list[str] | None = None) -> int:
    return run_pipeline(
        build_pipeline,
        execution_api="map_group_partitions",
        argv=argv,
    )


if __name__ == "__main__":
    raise SystemExit(main())
