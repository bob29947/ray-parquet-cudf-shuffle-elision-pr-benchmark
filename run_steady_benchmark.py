#!/usr/bin/env python3
"""Run a focused exact-same-code hash benchmark on one scaled input.

The required/default cohort starts from a fresh Ray runtime. Multiple range
waves inside the scaled pipeline amortize worker initialization without paying
for a separate full-corpus warmup. Pass ``--include-warm`` to add an optional
one-warmup comparison.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import statistics
from pathlib import Path
from typing import Mapping, Sequence

from benchmark.harness import (
    BASE_COMMIT,
    CANONICAL_ENVIRONMENT_LOCK_SHA256,
    CANONICAL_RUNTIME_LOCK_SHA256,
    VERSIONS,
    _measurement,
    _run_trial,
    alternating_schedule,
    application_argv,
    assert_cohort_identity,
    assert_constant_run_fingerprints,
    assert_result_plan,
    assert_runtime_identity,
    assert_same_output,
    validate_hashed_runtime_lock,
    validate_realized_environment_lock,
)
from benchmark.provenance import parquet_input_manifest, sha256_file
from benchmark_app import parse_cpu_set


PHASE_WARMUP_RUNS = {"fresh": 0, "warm": 1}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-python", type=Path, required=True)
    parser.add_argument("--optimized-python", type=Path, required=True)
    parser.add_argument("--base-wheel", type=Path, required=True)
    parser.add_argument("--optimized-wheel", type=Path, required=True)
    parser.add_argument("--optimized-commit", required=True)
    parser.add_argument("--environment-lock", type=Path, required=True)
    parser.add_argument("--runtime-lock", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--actors", type=int, default=4)
    parser.add_argument("--num-partitions", type=int)
    parser.add_argument("--batch-size", type=int, default=2_097_152)
    parser.add_argument("--cpu-set", default="0-63")
    parser.add_argument("--gpu-devices", default="0,1,2,3")
    parser.add_argument("--compression", choices=("none", "zstd"), default="zstd")
    parser.add_argument("--compression-level", type=int, default=1)
    parser.add_argument(
        "--include-warm",
        action="store_true",
        help="also run a measured cohort after one full-corpus warmup",
    )
    args = parser.parse_args(argv)

    if args.repetitions < 3:
        parser.error("--repetitions must be at least 3")
    if args.actors != 4:
        parser.error("the steady benchmark requires exactly four actors")
    if args.num_partitions is None:
        args.num_partitions = args.actors
    if args.num_partitions < args.actors:
        parser.error("--num-partitions must be at least --actors")
    if args.num_partitions % args.actors != 0:
        parser.error("--num-partitions must be divisible by --actors")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.compression_level < 0:
        parser.error("--compression-level must be nonnegative")
    if not re.fullmatch(r"[0-9a-fA-F]{40}", args.optimized_commit):
        parser.error("--optimized-commit must be a full 40-character Git SHA")
    try:
        cpu_ids = parse_cpu_set(args.cpu_set)
    except ValueError as error:
        parser.error(str(error))
    if len(cpu_ids) != 64:
        parser.error("--cpu-set must identify exactly 64 CPUs")
    if len([item for item in args.gpu_devices.split(",") if item.strip()]) != 4:
        parser.error("--gpu-devices must identify exactly four GPUs")
    return args


def _distribution(values: Sequence[float]) -> dict[str, float]:
    if not values:
        raise AssertionError("cannot summarize an empty metric")
    return {
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
    }


def _result_label(result: Mapping[str, object]) -> str:
    """Return the application-recorded label, with legacy fixture fallback."""

    label = result.get("run_label")
    if not isinstance(label, str) or not label:
        label = result.get("trial_id")
    if not isinstance(label, str) or not label:
        raise AssertionError("result has no valid run_label")
    return label


def _result_version(result: Mapping[str, object]) -> str:
    label = _result_label(result)
    for version in VERSIONS:
        if label.endswith(f"-{version}"):
            return version
    raise AssertionError(f"run label does not identify a Ray version: {label}")


def _result_for_shared_plan_gate(
    result: Mapping[str, object],
) -> Mapping[str, object]:
    """Adapt persisted app JSON to the shared harness's legacy identifier key."""

    adapted = dict(result)
    adapted["trial_id"] = _result_label(result)
    return adapted


def _metric_comparison(
    results: Sequence[Mapping[str, object]],
    *,
    metric: str,
    input_rows: int,
) -> dict[str, object]:
    times: dict[str, list[float]] = {version: [] for version in VERSIONS}
    for result in results:
        value = _measurement(result).get(metric)
        if value is None:
            raise AssertionError(f"result has no {metric}: {_result_label(result)}")
        elapsed = float(value)
        if elapsed <= 0:
            raise AssertionError(f"{metric} must be positive")
        times[_result_version(result)].append(elapsed)

    seconds = {version: _distribution(values) for version, values in times.items()}
    throughputs = {
        version: _distribution([input_rows / elapsed for elapsed in values])
        for version, values in times.items()
    }
    return {
        "base": {
            "seconds": seconds["base"],
            "input_rows_per_second": throughputs["base"],
        },
        "optimized": {
            "seconds": seconds["optimized"],
            "input_rows_per_second": throughputs["optimized"],
        },
        "speedup": (seconds["base"]["median"] / seconds["optimized"]["median"]),
    }


def _assert_scaled_worker_plan(result: Mapping[str, object]) -> None:
    if _result_version(result) != "optimized":
        return
    configuration = result["semantic_configuration"]
    actors = int(configuration["actors"])
    partitions = int(configuration["num_partitions"])
    evidence = _measurement(result)["physical_plan_evidence"]
    metrics = evidence.get("parquet_range_map_groups_plan")
    if not isinstance(metrics, Mapping):
        raise AssertionError("optimized result has no structured range-plan metrics")
    if int(metrics.get("worker_concurrency", -1)) != actors:
        raise AssertionError(
            f"fast path worker concurrency is not the configured {actors} actors"
        )
    if partitions > actors:
        expected_ranges_per_worker = (partitions + actors - 1) // actors
        if metrics.get("execution_backend") != "actor_pool":
            raise AssertionError("scaled fast path did not use its reusable actor pool")
        if metrics.get("actor_reuse_enabled") is not True:
            raise AssertionError("scaled fast path did not enable actor reuse")
        if int(metrics.get("max_ranges_per_worker", -1)) != expected_ranges_per_worker:
            raise AssertionError(
                "scaled fast path reported the wrong maximum ranges per worker"
            )


def summarize_steady_results(
    results: Sequence[Mapping[str, object]],
    *,
    repetitions: int,
) -> dict[str, object]:
    if repetitions < 3:
        raise ValueError("repetitions must be at least 3")
    values = list(results)
    assert_constant_run_fingerprints(values)

    rows = {int(result["input_manifest"]["num_rows"]) for result in values}
    if len(rows) != 1:
        raise AssertionError(f"input row counts differ across trials: {sorted(rows)}")
    input_rows = rows.pop()
    if input_rows <= 0:
        raise AssertionError("input must contain at least one row")

    cohorts: dict[str, list[Mapping[str, object]]] = {}
    for phase in PHASE_WARMUP_RUNS:
        cohort = [result for result in values if f"-{phase}-" in _result_label(result)]
        if phase == "warm" and not cohort:
            continue
        for version in VERSIONS:
            count = sum(_result_version(result) == version for result in cohort)
            if count != repetitions:
                raise AssertionError(
                    f"expected {repetitions} {phase}/{version} trials, got {count}"
                )
        assert_cohort_identity(cohort)
        for result in cohort:
            if result["semantic_configuration"].get("shuffle") != "hash":
                raise AssertionError("steady benchmark only accepts hash trials")
            assert_result_plan(_result_for_shared_plan_gate(result))
            _assert_scaled_worker_plan(result)
        cohorts[phase] = cohort
    if sum(len(cohort) for cohort in cohorts.values()) != len(values):
        raise AssertionError("result collection contains an unknown benchmark phase")

    digest = assert_same_output(values)
    if int(digest["rows"]) <= 0:
        raise AssertionError("logical output must contain at least one tensor")

    comparisons = {
        "scaled_pipeline": _metric_comparison(
            cohorts["fresh"],
            metric="pipeline_elapsed_s",
            input_rows=input_rows,
        ),
        "fresh_runtime_end_to_end": _metric_comparison(
            cohorts["fresh"],
            metric="fresh_runtime_end_to_end_s",
            input_rows=input_rows,
        ),
    }
    if "warm" in cohorts:
        comparisons["warm_pipeline"] = _metric_comparison(
            cohorts["warm"],
            metric="pipeline_elapsed_s",
            input_rows=input_rows,
        )

    return {
        "schema_version": 1,
        "input_rows": input_rows,
        "logical_digest": digest,
        "comparisons": comparisons,
        "gates": {
            "same_application_and_arguments": True,
            "same_input_and_environment": True,
            "runtime_identity_verified": True,
            "physical_plans_verified": True,
            "scaled_worker_reuse_verified": True,
            "logical_outputs_identical": True,
        },
    }


def _copy_validated_lock(source: Path, destination: Path, expected_sha256: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source.resolve(), destination)
    if sha256_file(destination) != expected_sha256:
        raise RuntimeError(f"copied lock changed unexpectedly: {destination}")


def _atomic_json(path: Path, document: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    root = Path(__file__).resolve().parent
    app = root / "benchmark_app.py"
    application_sha256 = sha256_file(app)
    input_path = args.input.expanduser().resolve()
    if not input_path.is_dir():
        raise ValueError(f"scaled input must be a directory: {input_path}")
    input_manifest = parquet_input_manifest(input_path)

    environment_lock_sha256 = validate_realized_environment_lock(args.environment_lock)
    if environment_lock_sha256 != CANONICAL_ENVIRONMENT_LOCK_SHA256:
        raise ValueError("environment lock does not match the canonical lock")
    runtime_lock_sha256 = validate_hashed_runtime_lock(args.runtime_lock)
    if runtime_lock_sha256 != CANONICAL_RUNTIME_LOCK_SHA256:
        raise ValueError("runtime lock does not match the canonical lock")

    artifact_root = args.artifact_root.expanduser().resolve()
    copied_environment_lock = artifact_root / "provenance" / "environment.lock"
    copied_runtime_lock = artifact_root / "provenance" / "runtime.lock"
    _copy_validated_lock(
        args.environment_lock, copied_environment_lock, environment_lock_sha256
    )
    _copy_validated_lock(args.runtime_lock, copied_runtime_lock, runtime_lock_sha256)

    pythons = {
        "base": args.base_python.expanduser().resolve(),
        "optimized": args.optimized_python.expanduser().resolve(),
    }
    wheel_paths = {
        "base": args.base_wheel.expanduser().resolve(),
        "optimized": args.optimized_wheel.expanduser().resolve(),
    }
    wheels = {version: sha256_file(path) for version, path in wheel_paths.items()}
    commits = {"base": BASE_COMMIT, "optimized": args.optimized_commit}

    schedule = alternating_schedule(args.repetitions)
    results: list[dict[str, object]] = []
    argv_sha256: dict[str, str] = {}
    phases = {"fresh": PHASE_WARMUP_RUNS["fresh"]}
    if args.include_warm:
        phases["warm"] = PHASE_WARMUP_RUNS["warm"]
    for phase, warmup_runs in phases.items():
        app_argv = application_argv(
            app,
            input_path=input_path,
            shuffle="hash",
            actors=args.actors,
            num_partitions=args.num_partitions,
            batch_size=args.batch_size,
            warmup_runs=warmup_runs,
            cpu_set=args.cpu_set,
            compression=args.compression,
            compression_level=args.compression_level,
        )
        argv_sha256[phase] = hashlib.sha256(
            json.dumps(app_argv, separators=(",", ":")).encode()
        ).hexdigest()
        cohort = []
        for ordinal, version in enumerate(schedule):
            trial_id = f"steady-hash-{phase}-{ordinal:02d}-{version}"
            result = _run_trial(
                python=pythons[version],
                argv=app_argv,
                trial_id=trial_id,
                wheel_sha256=wheels[version],
                expected_commit=commits[version],
                environment_lock_path=copied_environment_lock,
                environment_lock_sha256=environment_lock_sha256,
                runtime_lock_path=copied_runtime_lock,
                runtime_lock_sha256=runtime_lock_sha256,
                gpu_devices=args.gpu_devices,
                artifact_root=artifact_root,
            )
            assert_runtime_identity(
                result,
                expected_commit=commits[version],
                expected_wheel_sha256=wheels[version],
                environment_lock_sha256=environment_lock_sha256,
                runtime_lock_sha256=runtime_lock_sha256,
            )
            if result.get("application_source_sha256") != application_sha256:
                raise AssertionError("trial executed an unexpected application source")
            if result.get("application_argv_sha256") != argv_sha256[phase]:
                raise AssertionError("trial executed unexpected application arguments")
            if result.get("input_inventory_sha256") != input_manifest["sha256"]:
                raise AssertionError(
                    "trial input manifest differs from runner manifest"
                )
            cohort.append(result)
            results.append(result)
        assert_cohort_identity(cohort)

    summary = summarize_steady_results(results, repetitions=args.repetitions)
    reference = results[0]
    provenance = reference["provenance"]
    summary.update(
        {
            "input": str(input_path),
            "input_manifest": input_manifest,
            "actors": args.actors,
            "num_partitions": args.num_partitions,
            "batch_size": args.batch_size,
            "repetitions": args.repetitions,
            "include_warm": args.include_warm,
            "application_sha256": application_sha256,
            "application_contract_sha256": reference["application_contract_sha256"],
            "application_argv_sha256": argv_sha256,
            "source_bundle_sha256": provenance["source_bundle_sha256"],
            "environment_fingerprint": provenance["environment_fingerprint"],
            "resource_fingerprint": provenance["resource_fingerprint"],
            "base_commit": BASE_COMMIT,
            "optimized_commit": args.optimized_commit,
            "base_wheel_sha256": wheels["base"],
            "optimized_wheel_sha256": wheels["optimized"],
            "environment_lock_sha256": environment_lock_sha256,
            "runtime_lock_sha256": runtime_lock_sha256,
        }
    )
    summary_path = artifact_root / "results" / "steady-summary.json"
    _atomic_json(summary_path, summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
