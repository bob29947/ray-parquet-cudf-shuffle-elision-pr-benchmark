#!/usr/bin/env python3
"""Build a deterministic larger Parquet corpus with disjoint grouping keys."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark.contract import PROJECTION  # noqa: E402
from benchmark.provenance import parquet_input_manifest  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--copies", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.copies < 1:
        parser.error("--copies must be positive")
    return args


def integral_user_bounds(parquet_file: pq.ParquetFile) -> tuple[int, int]:
    user_index = parquet_file.schema_arrow.get_field_index("User")
    if user_index < 0 or not pa.types.is_integer(
        parquet_file.schema_arrow.field(user_index).type
    ):
        raise ValueError("source User column must have an integral Arrow type")

    lower: int | None = None
    upper: int | None = None
    for row_group_index in range(parquet_file.metadata.num_row_groups):
        column = parquet_file.metadata.row_group(row_group_index).column(user_index)
        statistics = column.statistics
        if (
            statistics is None
            or not statistics.has_min_max
            or statistics.null_count not in (0, None)
        ):
            raise ValueError(
                f"row group {row_group_index} lacks exact non-null User bounds"
            )
        row_min = int(statistics.min)
        row_max = int(statistics.max)
        lower = row_min if lower is None else min(lower, row_min)
        upper = row_max if upper is None else max(upper, row_max)
    if lower is None or upper is None or upper < lower:
        raise ValueError("source contains no valid User range")
    return lower, upper


def write_copy(
    source: pq.ParquetFile,
    destination: Path,
    *,
    user_shift: int,
) -> None:
    source_schema = source.schema_arrow
    user_index = source_schema.get_field_index("User")
    with pq.ParquetWriter(
        destination,
        source_schema,
        compression="snappy",
        use_dictionary=True,
        write_statistics=True,
        version="2.6",
    ) as writer:
        for row_group_index in range(source.metadata.num_row_groups):
            table = source.read_row_group(
                row_group_index,
                use_threads=True,
            )
            if user_shift:
                shifted = pc.add(
                    table.column(user_index),
                    pa.scalar(user_shift, type=source_schema.field(user_index).type),
                )
                table = table.set_column(user_index, "User", shifted)
            writer.write_table(table, row_group_size=table.num_rows)


def main() -> None:
    args = parse_args()
    source_path = args.source.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    if output.exists():
        if not args.force:
            raise FileExistsError(f"output already exists: {output}")
        shutil.rmtree(output)

    temporary = output.with_name(f".{output.name}.partial-{os.getpid()}")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)

    source = pq.ParquetFile(source_path)
    user_min, user_max = integral_user_bounds(source)
    user_stride = user_max - user_min + 1
    files = []
    try:
        for copy_index in range(args.copies):
            destination = temporary / f"part-{copy_index:05d}.parquet"
            user_shift = copy_index * user_stride
            write_copy(source, destination, user_shift=user_shift)
            files.append(
                {
                    "path": destination.name,
                    "copy_index": copy_index,
                    "user_shift": user_shift,
                    "user_min": user_min + user_shift,
                    "user_max": user_max + user_shift,
                }
            )

        manifest = {
            "schema_version": 1,
            "source": str(source_path),
            "source_rows": source.metadata.num_rows,
            "source_row_groups": source.metadata.num_row_groups,
            "source_columns": source.schema_arrow.names,
            "projection": list(PROJECTION),
            "copies": args.copies,
            "rows": source.metadata.num_rows * args.copies,
            "row_groups": source.metadata.num_row_groups * args.copies,
            "user_stride": user_stride,
            "files": files,
        }
        (temporary / "_scaled-corpus.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary.rename(output)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise

    realized = parquet_input_manifest(output)
    print(
        json.dumps(
            {
                **manifest,
                "output": str(output),
                "realized_manifest": realized,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
