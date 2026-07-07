#!/usr/bin/env python3
"""Aggregate validated 2x/3x/4x cold artifacts into marginal throughput."""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path
from typing import Mapping, Sequence


ARMS = ("stock", "candidate")
ROWS_PER_COPY = 191_957_576
OUTPUT_ROWS_PER_COPY = 614_874
EXPECTED_PARTITIONS = {2: 8, 3: 12, 4: 16}


def _load(path: Path) -> dict[str, object]:
    document = json.loads(path.read_text())
    if not isinstance(document, dict):
        raise ValueError(f"expected JSON object: {path}")
    return document


def _point(copies: int, artifact: Path) -> dict[str, object]:
    summary = _load(artifact / "summary.json")
    if summary.get("validated") is not True:
        raise AssertionError(f"x{copies} artifact is not validated")
    cold = summary.get("phases", {}).get("cold")
    if not isinstance(cold, Mapping):
        raise AssertionError(f"x{copies} has no validated cold measurement")
    configurations = summary["semantic_configurations"]
    partitions = {
        int(configurations[arm]["num_partitions"]) for arm in ARMS
    }
    if partitions != {EXPECTED_PARTITIONS[copies]}:
        raise AssertionError(
            f"x{copies} must use {EXPECTED_PARTITIONS[copies]} partitions"
        )
    expected_output_rows = OUTPUT_ROWS_PER_COPY * copies
    digest = summary["logical_digest"]
    if int(digest["rows"]) != expected_output_rows:
        raise AssertionError(
            f"x{copies} expected {expected_output_rows} output rows, "
            f"got {digest['rows']}"
        )
    seconds = {
        arm: float(cold["seconds"][arm]["median"]) for arm in ARMS
    }
    batches = {
        arm: int(configurations[arm]["batch_size"]) for arm in ARMS
    }
    return {
        "copies": copies,
        "artifact": str(artifact.resolve()),
        "input_rows": ROWS_PER_COPY * copies,
        "output_rows": expected_output_rows,
        "num_partitions": EXPECTED_PARTITIONS[copies],
        "cold_pipeline_seconds": seconds,
        "total_speedup": seconds["stock"] / seconds["candidate"],
        "batch_sizes": batches,
        "logical_digest": digest,
        "provenance": summary["provenance"],
    }


def _interval(
    lower: Mapping[str, object], upper: Mapping[str, object]
) -> dict[str, object]:
    low_copies = int(lower["copies"])
    high_copies = int(upper["copies"])
    delta_copies = high_copies - low_copies
    if delta_copies <= 0:
        raise AssertionError("scale points must be strictly increasing")
    batch_changes = {
        arm: (
            int(lower["batch_sizes"][arm]),
            int(upper["batch_sizes"][arm]),
        )
        for arm in ARMS
        if lower["batch_sizes"][arm] != upper["batch_sizes"][arm]
    }
    result: dict[str, object] = {
        "name": f"{low_copies}x_to_{high_copies}x",
        "delta_copies": delta_copies,
        "delta_rows": ROWS_PER_COPY * delta_copies,
        "comparable": not batch_changes,
    }
    if batch_changes:
        result["reason"] = {
            "batch_size_changed": {
                arm: {"from": values[0], "to": values[1]}
                for arm, values in batch_changes.items()
            }
        }
        return result
    deltas = {
        arm: float(upper["cold_pipeline_seconds"][arm])
        - float(lower["cold_pipeline_seconds"][arm])
        for arm in ARMS
    }
    if any(value <= 0 for value in deltas.values()):
        result["comparable"] = False
        result["reason"] = {"non_positive_delta_seconds": deltas}
        return result
    result.update(
        delta_seconds=deltas,
        seconds_per_copy={arm: deltas[arm] / delta_copies for arm in ARMS},
        copies_per_second={arm: delta_copies / deltas[arm] for arm in ARMS},
        rows_per_second={
            arm: (ROWS_PER_COPY * delta_copies) / deltas[arm] for arm in ARMS
        },
        marginal_speedup=deltas["stock"] / deltas["candidate"],
    )
    return result


def summarize(artifacts: Mapping[int, Path]) -> dict[str, object]:
    points = [_point(copies, artifacts[copies]) for copies in (2, 3, 4)]
    for arm in ARMS:
        identities = {
            json.dumps(point["provenance"][arm], sort_keys=True) for point in points
        }
        if len(identities) != 1:
            raise AssertionError(f"{arm} Ray provenance changed across scales")
    if any(point["batch_sizes"]["candidate"] != 2_097_152 for point in points):
        raise AssertionError("candidate batch size must remain 2097152")
    if points[1]["batch_sizes"]["stock"] != points[2]["batch_sizes"]["stock"]:
        raise AssertionError("stock x3/x4 batch sizes must match")
    intervals = [
        _interval(points[0], points[1]),
        _interval(points[1], points[2]),
        _interval(points[0], points[2]),
    ]
    primary = next(item for item in intervals if item["name"] == "3x_to_4x")
    if not primary["comparable"]:
        raise AssertionError("primary 3x-to-4x interval is not comparable")
    return {
        "schema_version": 1,
        "validated": True,
        "measurement": {
            "metric": "pipeline_elapsed_s",
            "phase": "cold",
            "samples_per_arm_per_scale": 1,
        },
        "unit_dataset": {
            "input_rows": ROWS_PER_COPY,
            "output_rows": OUTPUT_ROWS_PER_COPY,
        },
        "points": points,
        "intervals": intervals,
        "primary_interval": "3x_to_4x",
    }


def _report(summary: Mapping[str, object]) -> str:
    points = {int(point["copies"]): point for point in summary["points"]}
    primary = next(
        item
        for item in summary["intervals"]
        if item["name"] == summary["primary_interval"]
    )
    lines = [
        "# Cold marginal-throughput result",
        "",
        "| Scale | Stock cold | Candidate cold | Total speedup |",
        "|---|---:|---:|---:|",
    ]
    for copies in (2, 3, 4):
        point = points[copies]
        lines.append(
            f"| {copies}x | {point['cold_pipeline_seconds']['stock']:.3f} s | "
            f"{point['cold_pipeline_seconds']['candidate']:.3f} s | "
            f"{point['total_speedup']:.3f}x |"
        )
    lines.extend(
        [
            "",
            "Primary 3x→4x marginal result:",
            "",
            f"- Stock additional-copy time: {primary['delta_seconds']['stock']:.3f} s",
            "- Candidate additional-copy time: "
            f"{primary['delta_seconds']['candidate']:.3f} s",
            "- Stock throughput: "
            f"{primary['rows_per_second']['stock'] / 1e6:.3f} M rows/s",
            "- Candidate throughput: "
            f"{primary['rows_per_second']['candidate'] / 1e6:.3f} M rows/s",
            f"- Marginal speedup: {primary['marginal_speedup']:.3f}x",
            "",
            "Each scale has one fresh-cluster cold observation; no statistical "
            "confidence claim is made.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--x2-artifact", type=Path, required=True)
    parser.add_argument("--x3-artifact", type=Path, required=True)
    parser.add_argument("--x4-artifact", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    artifacts = {
        2: args.x2_artifact.resolve(),
        3: args.x3_artifact.resolve(),
        4: args.x4_artifact.resolve(),
    }
    summary = summarize(artifacts)
    destination = args.artifact_root.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(
        tempfile.mkdtemp(
            prefix=f".{destination.name}-", dir=destination.parent
        )
    )
    try:
        (stage / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n"
        )
        (stage / "REPORT.md").write_text(_report(summary))
        evidence = stage / "evidence"
        for copies, source in artifacts.items():
            target = evidence / f"x{copies}"
            target.mkdir(parents=True)
            for relative in ("summary.json", "manifest.json", "cloud-manifest.json"):
                path = source / relative
                if path.is_file():
                    shutil.copy2(path, target / relative)
            for arm in ARMS:
                results = sorted((source / arm).glob("*.json"))
                cold = [path for path in results if _load(path).get("phase") == "cold"]
                if len(cold) != 1:
                    raise AssertionError(
                        f"x{copies}/{arm} must contain exactly one cold result"
                    )
                shutil.copy2(cold[0], target / f"{arm}-cold.json")
        manifest = {
            "schema_version": 1,
            "inputs": {f"x{copies}": str(path) for copies, path in artifacts.items()},
            "summary": "summary.json",
            "report": "REPORT.md",
        }
        (stage / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )
        backup = destination.with_name(f".{destination.name}-previous")
        shutil.rmtree(backup, ignore_errors=True)
        if destination.exists():
            destination.replace(backup)
        stage.replace(destination)
        shutil.rmtree(backup, ignore_errors=True)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
