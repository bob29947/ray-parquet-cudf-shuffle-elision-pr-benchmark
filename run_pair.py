#!/usr/bin/env python3
"""Run or compare tuned, equivalent pipelines on stock and candidate Ray."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Iterator, Mapping, Sequence


VERSIONS = ("stock", "candidate")
PIPELINE_ENTRYPOINTS = {
    "stock": "pipeline_stock.py",
    "candidate": "pipeline_candidate.py",
}
EXPECTED_OUTPUT_ROWS = 1_229_748
EXPECTED_OUTPUT_SHA256 = (
    "cd440f692ed6e69f3980600a73afdb730b29ec67a8725bfbb484cc0b15edec85"
)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _benchmark_provenance() -> dict[str, str]:
    """Return one clean benchmark source identity for the complete run."""
    root = Path(__file__).resolve().parent

    def git(*args: str) -> str:
        completed = subprocess.run(
            ["git", *args],
            cwd=root,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        if completed.returncode:
            raise RuntimeError(
                f"benchmark Git inspection failed: {completed.stdout.strip()}"
            )
        return completed.stdout.strip()

    status = git("status", "--porcelain=v1", "--untracked-files=normal")
    if status:
        raise RuntimeError(
            "benchmark checkout must be clean before a measured run:\n" + status
        )
    commit = git("rev-parse", "HEAD")
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise RuntimeError(f"benchmark Git commit is invalid: {commit!r}")
    return {
        "git_commit": commit,
        "run_pair_sha256": _file_sha256(Path(__file__)),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifact-root",
        type=Path,
        default=Path(__file__).with_name("artifacts") / "current",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser("run", help="run an alternating local pair")
    run.add_argument("--stock-python", type=Path, required=True)
    run.add_argument("--candidate-python", type=Path, required=True)
    run.add_argument("--stock-commit", required=True)
    run.add_argument("--candidate-commit", required=True)
    run.add_argument("--input", required=True)
    run.add_argument("--output-root", required=True)
    run.add_argument("--repetitions", type=int, default=3)
    run.add_argument("--actors", type=int, default=4)
    run.add_argument("--num-partitions", type=int, default=8)
    run.add_argument("--stock-batch-size", type=int, default=1_048_576)
    run.add_argument("--candidate-batch-size", type=int, default=2_097_152)
    run.add_argument("--cluster-cpus", type=int, default=64)
    run.add_argument("--cluster-gpus", type=int, default=4)
    run.add_argument("--gpu-devices", default="0,1,2,3")
    run.add_argument("--compression", choices=("none", "zstd"), default="zstd")
    run.add_argument("--compression-level", type=int, default=1)

    compare = subparsers.add_parser(
        "compare", help="validate result JSON copied from two cloud clusters"
    )
    compare.add_argument("--stock-result", type=Path, action="append", required=True)
    compare.add_argument(
        "--candidate-result", type=Path, action="append", required=True
    )
    compare.add_argument(
        "--cold-only",
        action="store_true",
        help="validate one fresh cold result per arm without a speed threshold",
    )
    compare.add_argument("--expected-output-rows", type=int)
    compare.add_argument("--expected-output-sha256")
    compare.add_argument("--benchmark-commit", required=True)
    compare.add_argument("--run-pair-sha256", required=True)
    args = parser.parse_args(argv)
    if args.command == "run":
        if args.repetitions < 1:
            parser.error("--repetitions must be positive")
        for option in (
            "actors",
            "num_partitions",
            "stock_batch_size",
            "candidate_batch_size",
            "cluster_cpus",
            "cluster_gpus",
        ):
            if getattr(args, option) < 1:
                parser.error(f"--{option.replace('_', '-')} must be positive")
        if args.num_partitions % args.actors:
            parser.error("--num-partitions must be divisible by --actors")
        if args.compression_level < 0:
            parser.error("--compression-level must be nonnegative")
        if args.stock_commit == args.candidate_commit:
            parser.error("stock and candidate commits must differ")
        for option in ("stock_commit", "candidate_commit"):
            if not re.fullmatch(r"[0-9a-f]{40}", getattr(args, option)):
                parser.error(
                    f"--{option.replace('_', '-')} must be a 40-character Git SHA"
                )
        if (
            len([item for item in args.gpu_devices.split(",") if item])
            != args.cluster_gpus
        ):
            parser.error("--gpu-devices count must equal --cluster-gpus")
    else:
        if not re.fullmatch(r"[0-9a-f]{40}", args.benchmark_commit):
            parser.error("--benchmark-commit must be a 40-character Git SHA")
        if not re.fullmatch(r"[0-9a-f]{64}", args.run_pair_sha256):
            parser.error("--run-pair-sha256 must be a lowercase SHA-256 digest")
        if len(args.stock_result) != len(args.candidate_result):
            parser.error(
                "cloud comparison requires equal stock and candidate result counts"
            )
        if args.cold_only:
            if args.expected_output_rows is None or args.expected_output_rows < 1:
                parser.error(
                    "--cold-only requires positive --expected-output-rows"
                )
        else:
            if args.expected_output_rows is None:
                args.expected_output_rows = EXPECTED_OUTPUT_ROWS
            elif (
                args.expected_output_rows != EXPECTED_OUTPUT_ROWS
                and args.expected_output_sha256 is None
            ):
                parser.error(
                    "scaled non-cold comparison requires --expected-output-sha256"
                )
            if args.expected_output_sha256 is None:
                args.expected_output_sha256 = EXPECTED_OUTPUT_SHA256
        if args.expected_output_sha256 is not None and (
            not isinstance(args.expected_output_sha256, str)
            or not re.fullmatch(r"[0-9a-f]{64}", args.expected_output_sha256)
        ):
            parser.error(
                "--expected-output-sha256 must be a lowercase SHA-256 digest"
            )
    return args


def _load(path: Path) -> dict[str, object]:
    document = json.loads(path.read_text())
    if not isinstance(document, dict):
        raise ValueError(f"result is not a JSON object: {path}")
    return document


def _distribution(values: Sequence[float]) -> dict[str, float]:
    if not values or any(value <= 0 for value in values):
        raise AssertionError("elapsed times must be positive")
    return {
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
    }


def _timing_comparison(
    values: Mapping[str, Sequence[float]],
) -> dict[str, object]:
    timing = {name: _distribution(values[name]) for name in VERSIONS}
    return {
        "seconds": timing,
        "speedup": timing["stock"]["median"] / timing["candidate"]["median"],
    }


def validate_and_summarize(
    results: Mapping[str, Sequence[Mapping[str, object]]],
    *,
    expected_output_rows: int = EXPECTED_OUTPUT_ROWS,
    expected_output_sha256: str | None = EXPECTED_OUTPUT_SHA256,
    expected_benchmark_commit: str | None = None,
    expected_run_pair_sha256: str | None = None,
) -> dict[str, object]:
    """Enforce fairness, output equality, and the expected physical plans."""
    if set(results) != set(VERSIONS) or any(not results[name] for name in VERSIONS):
        raise AssertionError("both stock and candidate results are required")
    flattened = [result for name in VERSIONS for result in results[name]]
    arm_configurations = {}
    shared_configurations = set()
    for name in VERSIONS:
        configurations = {
            json.dumps(result["semantic_configuration"], sort_keys=True)
            for result in results[name]
        }
        if len(configurations) != 1:
            raise AssertionError(f"{name} semantic configuration changed across trials")
        configuration = dict(results[name][0]["semantic_configuration"])
        arm_configurations[name] = configuration
        shared_configuration = dict(configuration)
        shared_configuration.pop("batch_size", None)
        shared_configurations.add(json.dumps(shared_configuration, sort_keys=True))
    if len(shared_configurations) != 1:
        raise AssertionError(
            "stock and candidate semantic configurations differ beyond batch_size"
        )
    sources = {
        json.dumps(result["source_sha256"], sort_keys=True) for result in flattened
    }
    if len(sources) != 1:
        raise AssertionError("stock and candidate did not run identical source files")
    benchmark_provenances = {
        json.dumps(result.get("benchmark_provenance"), sort_keys=True)
        for result in flattened
    }
    if len(benchmark_provenances) != 1:
        raise AssertionError("benchmark provenance differs across results")
    benchmark_provenance = json.loads(next(iter(benchmark_provenances)))
    if not isinstance(benchmark_provenance, dict):
        raise AssertionError("results must record benchmark provenance")
    benchmark_commit = benchmark_provenance.get("git_commit")
    run_pair_sha256 = benchmark_provenance.get("run_pair_sha256")
    if not isinstance(benchmark_commit, str) or not re.fullmatch(
        r"[0-9a-f]{40}", benchmark_commit
    ):
        raise AssertionError("results must identify one benchmark Git commit")
    if not isinstance(run_pair_sha256, str) or not re.fullmatch(
        r"[0-9a-f]{64}", run_pair_sha256
    ):
        raise AssertionError("results must identify one run_pair.py SHA-256")
    if (
        expected_benchmark_commit is not None
        and benchmark_commit != expected_benchmark_commit
    ):
        raise AssertionError("result benchmark commit differs from the expected commit")
    if (
        expected_run_pair_sha256 is not None
        and run_pair_sha256 != expected_run_pair_sha256
    ):
        raise AssertionError("result run_pair.py hash differs from the expected hash")
    dependencies = {
        json.dumps(result["dependencies"], sort_keys=True) for result in flattened
    }
    if len(dependencies) != 1:
        raise AssertionError("stock and candidate dependency versions differ")
    inputs = {
        json.dumps(result["input_identity"], sort_keys=True) for result in flattened
    }
    if len(inputs) != 1:
        raise AssertionError("benchmark input identity differs across runs")
    digests = {
        json.dumps(result["logical_digest"], sort_keys=True) for result in flattened
    }
    if len(digests) != 1:
        raise AssertionError("stock and candidate outputs differ")
    digest = flattened[0]["logical_digest"]
    expected_digest_contract = {
        "algorithm": "sha256-sorted-row-sha256-v1",
        "dtype": "uint16",
        "shape": [4096],
    }
    for field, expected in expected_digest_contract.items():
        if digest.get(field) != expected:
            raise AssertionError(
                f"logical digest {field} must be {expected!r}, got "
                f"{digest.get(field)!r}"
            )
    if int(digest["rows"]) != expected_output_rows:
        raise AssertionError(
            f"expected {expected_output_rows} output rows, got {digest['rows']}"
        )
    if (
        expected_output_sha256 is not None
        and digest.get("sha256") != expected_output_sha256
    ):
        raise AssertionError("output does not match the canonical logical digest")

    for result in results["stock"]:
        if result.get("execution_api") != "map_groups":
            raise AssertionError("stock result did not use map_groups")
        if result.get("map_group_partitions_api_supported") is not False:
            raise AssertionError("stock Ray unexpectedly exposes the candidate API")
        plan = result["plan"]
        if int(plan["optimizer_operator_count"]) != 0:
            raise AssertionError("stock Ray unexpectedly selected the optimizer")
        exchange_names = [
            str(name).replace("_", "").replace("-", "").lower()
            for name in plan["exchange_operator_names"]
        ]
        if not any("hashshuffle" in name for name in exchange_names):
            raise AssertionError("stock Ray did not execute its hash shuffle")
    for result in results["candidate"]:
        if result.get("execution_api") != "map_group_partitions":
            raise AssertionError(
                "candidate result did not use map_group_partitions"
            )
        if result.get("map_group_partitions_api_supported") is not True:
            raise AssertionError("candidate Ray does not expose the optimizer API")
        plan = result["plan"]
        if int(plan["optimizer_operator_count"]) != 1:
            raise AssertionError(
                "candidate did not execute exactly one optimized operator"
            )
        if plan["exchange_operator_names"]:
            raise AssertionError("candidate executed a shuffle or repartition")

    elapsed = {
        name: [float(result["pipeline_elapsed_s"]) for result in results[name]]
        for name in VERSIONS
    }
    pipeline_timing = _timing_comparison(elapsed)
    process_values = {
        name: [
            float(result["process_end_to_end_s"])
            for result in results[name]
            if "process_end_to_end_s" in result
        ]
        for name in VERSIONS
    }
    process_timing = None
    if any(process_values.values()):
        if any(len(process_values[name]) != len(results[name]) for name in VERSIONS):
            raise AssertionError(
                "process E2E timing is missing from some local results"
            )
        process_timing = _timing_comparison(process_values)
    phases = {str(result.get("phase", "fresh")) for result in flattened}
    timing_by_phase = {}
    for phase in sorted(phases):
        phase_values = {
            name: [
                float(result["pipeline_elapsed_s"])
                for result in results[name]
                if result.get("phase", "fresh") == phase
            ]
            for name in VERSIONS
        }
        if any(not values for values in phase_values.values()):
            raise AssertionError(f"phase {phase!r} is missing from one benchmark arm")
        timing_by_phase[phase] = _timing_comparison(phase_values)
    timing_by_cohort = {}
    cohorts = {str(result.get("cohort", "local")) for result in flattened}
    for cohort in sorted(cohorts):
        cohort_values = {
            name: [
                float(result["pipeline_elapsed_s"])
                for result in results[name]
                if result.get("cohort", "local") == cohort
            ]
            for name in VERSIONS
        }
        if any(not values for values in cohort_values.values()):
            raise AssertionError(f"cohort {cohort!r} is missing from one benchmark arm")
        timing_by_cohort[cohort] = _timing_comparison(cohort_values)
    timing_by_cohort_phase = {}
    for cohort in sorted(cohorts):
        timing_by_cohort_phase[cohort] = {}
        for phase in sorted(phases):
            values = {
                name: [
                    float(result["pipeline_elapsed_s"])
                    for result in results[name]
                    if result.get("cohort", "local") == cohort
                    and result.get("phase", "fresh") == phase
                ]
                for name in VERSIONS
            }
            if all(values.values()):
                timing_by_cohort_phase[cohort][phase] = _timing_comparison(values)
    provenance = {}
    for name in VERSIONS:
        interpreters = sorted(
            {
                str(result.get("runtime", {}).get("python"))
                for result in results[name]
                if result.get("runtime", {}).get("python")
            }
        )
        commits = sorted(
            {
                str(result.get("runtime", {}).get("ray_commit"))
                for result in results[name]
                if result.get("runtime", {}).get("ray_commit")
            }
        )
        wheel_hashes = sorted(
            {
                str(result.get("runtime", {}).get("ray_wheel_sha256"))
                for result in results[name]
                if result.get("runtime", {}).get("ray_wheel_sha256")
            }
        )
        if len(interpreters) != 1:
            raise AssertionError(f"{name} results must identify one Python interpreter")
        if len(commits) != 1 or not commits[0] or commits[0] == "None":
            raise AssertionError(f"{name} results must identify one Ray commit")
        if (
            len(wheel_hashes) != 1
            or len(wheel_hashes[0]) != 64
            or not re.fullmatch(r"[0-9a-f]{64}", wheel_hashes[0])
        ):
            raise AssertionError(f"{name} results must identify one Ray wheel SHA-256")
        python_runtimes = {
            json.dumps(
                {
                    field: result.get("runtime", {}).get(field)
                    for field in (
                        "python_implementation",
                        "python_version",
                        "python_cache_tag",
                    )
                },
                sort_keys=True,
            )
            for result in results[name]
        }
        if len(python_runtimes) != 1:
            raise AssertionError(f"{name} Python runtime changed across trials")
        python_runtime = json.loads(next(iter(python_runtimes)))
        if any(not python_runtime.get(field) for field in python_runtime):
            raise AssertionError(f"{name} results must identify the Python runtime")
        provenance[name] = {
            "python": interpreters[0],
            "python_runtime": python_runtime,
            "ray_commit": commits[0],
            "ray_wheel_sha256": wheel_hashes[0],
        }
    if provenance["stock"]["python_runtime"] != provenance["candidate"][
        "python_runtime"
    ]:
        raise AssertionError("stock and candidate Python runtimes differ")
    if provenance["stock"]["ray_commit"] == provenance["candidate"]["ray_commit"]:
        raise AssertionError("stock and candidate must use different Ray commits")
    if (
        provenance["stock"]["ray_wheel_sha256"]
        == provenance["candidate"]["ray_wheel_sha256"]
    ):
        raise AssertionError("stock and candidate must use different Ray wheels")
    batch_sizes = {
        name: arm_configurations[name]["batch_size"] for name in VERSIONS
    }
    summary = {
        "schema_version": 1,
        "validated": True,
        "runs_per_arm": len(results["stock"]),
        "logical_digest": digest,
        "output_validation": {
            "expected_rows": expected_output_rows,
            "expected_sha256": expected_output_sha256,
            "expected_sha256_enforced": expected_output_sha256 is not None,
        },
        "semantic_configurations": arm_configurations,
        "batch_sizes": batch_sizes,
        "timing_comparison_mode": (
            "common-batch-size"
            if len(set(batch_sizes.values())) == 1
            else "tuned-arm-batch-sizes"
        ),
        "pipeline": pipeline_timing,
        "phases": timing_by_phase,
        "cohorts": timing_by_cohort,
        "cohort_phases": timing_by_cohort_phase,
        "provenance": provenance,
        "benchmark_provenance": benchmark_provenance,
    }
    if process_timing is not None:
        summary["process_end_to_end"] = process_timing
    return summary


def _validate_cloud_layout(
    results: Mapping[str, Sequence[Mapping[str, object]]],
    *,
    cold_only: bool = False,
) -> None:
    """Prove the fresh-cluster cohort, its order, and wheel provenance."""
    expected_cohorts = {"stock-first"}
    labels = [str(result.get("label")) for name in VERSIONS for result in results[name]]
    if len(labels) != len(set(labels)) or "None" in labels:
        raise AssertionError("cloud result labels must be present and unique")
    expected_phases = ["cold"] if cold_only else ["cold", "warm", "warm", "warm"]
    expected_trials = list(range(len(expected_phases)))
    for name in VERSIONS:
        if len(results[name]) != len(expected_phases):
            raise AssertionError(
                f"{name} must contain exactly {len(expected_phases)} cloud results"
            )
        for result in results[name]:
            missing = {
                dependency
                for dependency in (
                    "boto3",
                    "botocore",
                    "cudf",
                    "cupy",
                    "kvikio",
                    "pyarrow",
                    "rmm",
                )
                if result.get("dependencies", {}).get(dependency)
                in (
                    None,
                    "not-installed",
                )
            }
            if missing:
                raise AssertionError(
                    f"{name} cloud environment is missing {sorted(missing)}"
                )
        if {result.get("cohort") for result in results[name]} != expected_cohorts:
            raise AssertionError(f"{name} results must contain the stock-first cohort")
        for cohort in expected_cohorts:
            cohort_results = sorted(
                (result for result in results[name] if result.get("cohort") == cohort),
                key=lambda result: int(result.get("trial_index", -1)),
            )
            if [
                int(result.get("trial_index", -1)) for result in cohort_results
            ] != expected_trials:
                raise AssertionError(
                    f"{name}/{cohort} must contain trials {expected_trials}"
                )
            if [result.get("phase") for result in cohort_results] != expected_phases:
                raise AssertionError(
                    f"{name}/{cohort} must contain phases {expected_phases}"
                )
            previous_completed = None
            for result in cohort_results:
                started = int(result.get("started_at_unix_ns", 0))
                completed = int(result.get("completed_at_unix_ns", 0))
                if started <= 0 or completed <= started:
                    raise AssertionError("cloud result has an invalid timing window")
                orchestrator = result.get("orchestrator", {})
                orchestrator_started = int(orchestrator.get("started_at_unix_ns", 0))
                orchestrator_completed = int(
                    orchestrator.get("completed_at_unix_ns", 0)
                )
                expected_ordinal = int(name == "candidate")
                if (
                    int(orchestrator.get("arm_ordinal", -1)) != expected_ordinal
                    or orchestrator_started <= 0
                    or orchestrator_completed <= orchestrator_started
                ):
                    raise AssertionError(
                        "cloud result has invalid orchestrator evidence"
                    )
                if (
                    previous_completed is not None
                    and orchestrator_started <= previous_completed
                ):
                    raise AssertionError(
                        f"{name}/{cohort} trials overlap or are reordered"
                    )
                previous_completed = orchestrator_completed
        commits = {
            result.get("runtime", {}).get("ray_commit") for result in results[name]
        }
        wheels = {
            result.get("runtime", {}).get("ray_wheel_sha256")
            for result in results[name]
        }
        if len(commits) != 1 or None in commits:
            raise AssertionError(f"{name} results do not identify one Ray commit")
        if len(wheels) != 1 or None in wheels or len(str(next(iter(wheels)))) != 64:
            raise AssertionError(
                f"{name} results do not identify one Ray wheel SHA-256"
            )
    stock_commit = results["stock"][0]["runtime"]["ray_commit"]
    candidate_commit = results["candidate"][0]["runtime"]["ray_commit"]
    if stock_commit == candidate_commit:
        raise AssertionError(
            "stock and candidate must be committed, distinct Ray revisions"
        )
    stock_wheel = results["stock"][0]["runtime"]["ray_wheel_sha256"]
    candidate_wheel = results["candidate"][0]["runtime"]["ray_wheel_sha256"]
    if stock_wheel == candidate_wheel:
        raise AssertionError("stock and candidate wheel SHA-256 values must differ")
    for cohort, first, second in (("stock-first", "stock", "candidate"),):
        first_completed = max(
            int(result["orchestrator"]["completed_at_unix_ns"])
            for result in results[first]
            if result["cohort"] == cohort
        )
        second_started = min(
            int(result["orchestrator"]["started_at_unix_ns"])
            for result in results[second]
            if result["cohort"] == cohort
        )
        if second_started <= first_completed:
            raise AssertionError(f"{cohort} did not execute {first} before {second}")


def _output_path(root: str, label: str) -> str:
    if root.startswith("s3://"):
        return f"{root.rstrip('/')}/{label}"
    return str((Path(root).expanduser().resolve() / label))


def _child_env() -> dict[str, str]:
    """Return a deterministic child environment without Ray import overrides."""
    env = os.environ.copy()
    for name in ("PYTHONPATH", "PYTHONHOME", "RAY_ADDRESS"):
        env.pop(name, None)
    env.update(PYTHONHASHSEED="0", PYTHONNOUSERSITE="1")
    return env


def _probe_python(python: Path) -> dict[str, object]:
    """Inspect a Ray environment before launching an expensive GPU trial."""
    code = r'''
import importlib.metadata
import json
import platform
import sys

import ray
from ray.data.grouped_data import GroupedData

direct_url = importlib.metadata.distribution("ray").read_text("direct_url.json")
archive = json.loads(direct_url).get("archive_info", {}) if direct_url else {}
wheel_sha256 = archive.get("hashes", {}).get("sha256")
if wheel_sha256 is None and str(archive.get("hash", "")).startswith("sha256="):
    wheel_sha256 = str(archive["hash"]).removeprefix("sha256=")
document = {
    "python": sys.executable,
    "python_implementation": platform.python_implementation(),
    "python_version": sys.version,
    "python_cache_tag": sys.implementation.cache_tag,
    "sys_prefix": sys.prefix,
    "ray_file": ray.__file__,
    "ray_commit": getattr(ray, "__commit__", None),
    "ray_wheel_sha256": wheel_sha256,
    "map_group_partitions_api_supported": hasattr(
        GroupedData, "map_group_partitions"
    ),
}
print("RAY_BENCHMARK_PROBE=" + json.dumps(document, sort_keys=True))
'''
    completed = subprocess.run(
        [str(python.expanduser().absolute()), "-c", code],
        env=_child_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    marker = "RAY_BENCHMARK_PROBE="
    line = next(
        (line for line in completed.stdout.splitlines() if line.startswith(marker)),
        None,
    )
    if completed.returncode or line is None:
        raise RuntimeError(
            f"Ray preflight failed for {python} with exit code "
            f"{completed.returncode}:\n{completed.stdout}"
        )
    document = json.loads(line.removeprefix(marker))
    if not isinstance(document, dict):
        raise RuntimeError(f"invalid Ray preflight document from {python}")
    return document


def _preflight_local(args: argparse.Namespace) -> dict[str, dict[str, object]]:
    configured = {
        "stock": args.stock_python.expanduser().absolute(),
        "candidate": args.candidate_python.expanduser().absolute(),
    }
    if configured["stock"] == configured["candidate"]:
        raise ValueError("stock and candidate must use different Python interpreters")
    for name, interpreter in configured.items():
        if not interpreter.is_file():
            raise ValueError(f"{name} Python does not exist: {interpreter}")

    probes = {
        name: _probe_python(interpreter)
        for name, interpreter in configured.items()
    }
    expected_commits = {
        "stock": args.stock_commit,
        "candidate": args.candidate_commit,
    }
    for name, probe in probes.items():
        reported = Path(str(probe.get("python", ""))).absolute()
        if reported != configured[name]:
            raise RuntimeError(
                f"{name} preflight reported interpreter {reported}, "
                f"expected {configured[name]}"
            )
        if probe.get("ray_commit") != expected_commits[name]:
            raise RuntimeError(
                f"{name} expected Ray commit {expected_commits[name]}, "
                f"got {probe.get('ray_commit')}"
            )
        wheel_hash = str(probe.get("ray_wheel_sha256") or "")
        if not re.fullmatch(r"[0-9a-f]{64}", wheel_hash):
            raise RuntimeError(f"{name} Ray is not installed from an identified wheel")
        ray_file = Path(str(probe.get("ray_file", ""))).resolve()
        prefix = Path(str(probe.get("sys_prefix", ""))).resolve()
        if not ray_file.is_relative_to(prefix):
            raise RuntimeError(
                f"{name} imported Ray outside its environment: {ray_file}"
            )
        expected_api = name == "candidate"
        if probe.get("map_group_partitions_api_supported") is not expected_api:
            raise RuntimeError(
                f"{name} map_group_partitions API support was "
                f"{probe.get('map_group_partitions_api_supported')!r}, "
                f"expected {expected_api!r}"
            )
        for field in (
            "python_implementation",
            "python_version",
            "python_cache_tag",
        ):
            if not probe.get(field):
                raise RuntimeError(f"{name} preflight did not report {field}")
    for field in ("sys_prefix", "ray_file", "ray_wheel_sha256"):
        if probes["stock"].get(field) == probes["candidate"].get(field):
            raise RuntimeError(f"stock and candidate preflights share {field}")
    for field in (
        "python_implementation",
        "python_version",
        "python_cache_tag",
    ):
        if probes["stock"].get(field) != probes["candidate"].get(field):
            raise RuntimeError(f"stock and candidate preflights differ in {field}")
    return probes


@contextlib.contextmanager
def _short_ray_temp(target: Path) -> Iterator[Path]:
    """Expose a /raid-backed runtime through a Unix-socket-safe path."""
    target.mkdir(parents=True, exist_ok=True)
    parent = Path(tempfile.mkdtemp(prefix="ray-benchmark-"))
    link = parent / "r"
    link.symlink_to(target.resolve(), target_is_directory=True)
    try:
        yield link
    finally:
        shutil.rmtree(parent, ignore_errors=True)


def _elapsed_to_marker(started_at_unix_ns: int, marker: Path) -> float:
    try:
        completed_at_unix_ns = marker.stat().st_mtime_ns
    except FileNotFoundError as error:
        raise RuntimeError("pipeline did not record write completion") from error
    elapsed = (completed_at_unix_ns - started_at_unix_ns) / 1_000_000_000
    if elapsed <= 0:
        raise RuntimeError("pipeline write-completion marker predates process start")
    return elapsed


def _run_one(
    *,
    python: Path,
    version: str,
    ordinal: int,
    args: argparse.Namespace,
    stage: Path,
    preflight: Mapping[str, object],
    batch_size: int,
    benchmark_provenance: Mapping[str, str],
) -> dict[str, object]:
    label = f"{ordinal:02d}-{version}"
    result_path = stage / version / f"{ordinal:02d}.json"
    log_path = stage / version / f"{ordinal:02d}.log"
    output = _output_path(args.output_root, label)
    runtime = stage / ".runtime" / label
    write_complete_marker = runtime / "write-complete"
    command = [
        str(python.expanduser().absolute()),
        str(Path(__file__).with_name(PIPELINE_ENTRYPOINTS[version])),
        "--input",
        args.input,
        "--output",
        output,
        "--result",
        str(result_path),
        "--label",
        label,
        "--phase",
        "fresh",
        "--cohort",
        "local",
        "--trial-index",
        str(ordinal // len(VERSIONS)),
        "--expected-ray-commit",
        str(preflight["ray_commit"]),
        "--ray-wheel-sha256",
        str(preflight["ray_wheel_sha256"]),
        "--benchmark-commit",
        benchmark_provenance["git_commit"],
        "--run-pair-sha256",
        benchmark_provenance["run_pair_sha256"],
        "--actors",
        str(args.actors),
        "--num-partitions",
        str(args.num_partitions),
        "--batch-size",
        str(batch_size),
        "--cluster-cpus",
        str(args.cluster_cpus),
        "--cluster-gpus",
        str(args.cluster_gpus),
        "--ray-temp-dir",
        str(runtime),
        "--write-complete-marker",
        str(write_complete_marker),
        "--compression",
        args.compression,
        "--compression-level",
        str(args.compression_level),
    ]
    env = _child_env()
    env["CUDA_VISIBLE_DEVICES"] = args.gpu_devices
    result_path.parent.mkdir(parents=True, exist_ok=True)
    with _short_ray_temp(runtime) as short_runtime:
        command[command.index("--ray-temp-dir") + 1] = str(short_runtime)
        with log_path.open("w") as log:
            process_started_at_unix_ns = time.time_ns()
            completed = subprocess.run(
                command,
                cwd=Path(__file__).parent,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
        process_end_to_end_s = (
            _elapsed_to_marker(process_started_at_unix_ns, write_complete_marker)
            if completed.returncode == 0
            else None
        )
    shutil.rmtree(runtime, ignore_errors=True)
    if not output.startswith("s3://"):
        shutil.rmtree(output, ignore_errors=True)
    if completed.returncode:
        tail = "\n".join(log_path.read_text(errors="replace").splitlines()[-40:])
        raise RuntimeError(
            f"{version} pipeline failed with exit code {completed.returncode}\n{tail}"
        )
    result = _load(result_path)
    if result.get("benchmark_provenance") != benchmark_provenance:
        raise RuntimeError(
            f"{version} result benchmark provenance drifted from the clean preflight"
        )
    configured_python = str(python.expanduser().absolute())
    reported_python = str(
        Path(result.get("runtime", {}).get("python", "")).absolute()
    )
    if reported_python != configured_python:
        raise RuntimeError(
            f"{version} reported interpreter {reported_python}, "
            f"expected {configured_python}"
        )
    runtime = result.get("runtime", {})
    for field in (
        "ray_commit",
        "ray_wheel_sha256",
        "python_implementation",
        "python_version",
        "python_cache_tag",
    ):
        if runtime.get(field) != preflight.get(field):
            raise RuntimeError(
                f"{version} runtime {field} drifted from its preflight"
            )
    for field in ("sys_prefix", "ray_file"):
        if Path(str(runtime.get(field, ""))).resolve() != Path(
            str(preflight.get(field, ""))
        ).resolve():
            raise RuntimeError(
                f"{version} runtime {field} drifted from its preflight"
            )
    result["process_end_to_end_s"] = process_end_to_end_s
    result_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def _clean_staging(parent: Path) -> None:
    for path in parent.glob(".current-staging-*"):
        shutil.rmtree(path, ignore_errors=True)


def _promote(stage: Path, destination: Path) -> None:
    backup = destination.with_name(".current-previous")
    shutil.rmtree(backup, ignore_errors=True)
    if destination.exists():
        destination.replace(backup)
    try:
        stage.replace(destination)
    except BaseException:
        if backup.exists() and not destination.exists():
            backup.replace(destination)
        raise
    shutil.rmtree(backup, ignore_errors=True)


def _run_local(args: argparse.Namespace, stage: Path) -> dict[str, object]:
    benchmark_provenance = _benchmark_provenance()
    preflights = _preflight_local(args)
    results: dict[str, list[dict[str, object]]] = {name: [] for name in VERSIONS}
    schedule = []
    batch_sizes = {
        "stock": args.stock_batch_size,
        "candidate": args.candidate_batch_size,
    }
    ordinal = 0
    for repetition in range(args.repetitions):
        order = VERSIONS if repetition % 2 == 0 else tuple(reversed(VERSIONS))
        for version in order:
            schedule.append(version)
            python = args.stock_python if version == "stock" else args.candidate_python
            results[version].append(
                _run_one(
                    python=python,
                    version=version,
                    ordinal=ordinal,
                    args=args,
                    stage=stage,
                    preflight=preflights[version],
                    batch_size=batch_sizes[version],
                    benchmark_provenance=benchmark_provenance,
                )
            )
            ordinal += 1
    shutil.rmtree(stage / ".runtime", ignore_errors=True)
    summary = validate_and_summarize(
        results,
        expected_benchmark_commit=benchmark_provenance["git_commit"],
        expected_run_pair_sha256=benchmark_provenance["run_pair_sha256"],
    )
    if summary["batch_sizes"] != batch_sizes:
        raise RuntimeError("pipeline batch sizes drifted from the runner configuration")
    summary["schedule"] = schedule
    summary["configured_batch_sizes"] = batch_sizes
    summary["preflight"] = preflights
    return summary


def _compare_cloud(args: argparse.Namespace, stage: Path) -> dict[str, object]:
    results: dict[str, list[dict[str, object]]] = {name: [] for name in VERSIONS}
    for version, paths in (
        ("stock", args.stock_result),
        ("candidate", args.candidate_result),
    ):
        destination = stage / version
        destination.mkdir(parents=True, exist_ok=True)
        for ordinal, path in enumerate(paths):
            copied = destination / f"{ordinal:02d}.json"
            shutil.copy2(path, copied)
            results[version].append(_load(copied))
    _validate_cloud_layout(results, cold_only=args.cold_only)
    summary = validate_and_summarize(
        results,
        expected_output_rows=args.expected_output_rows,
        expected_output_sha256=args.expected_output_sha256,
        expected_benchmark_commit=args.benchmark_commit,
        expected_run_pair_sha256=args.run_pair_sha256,
    )
    summary["cloud_validation_mode"] = (
        "cold-only" if args.cold_only else "cold-warm"
    )
    summary["performance_gate_enforced"] = False
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    destination = args.artifact_root.expanduser().resolve()
    parent = destination.parent
    parent.mkdir(parents=True, exist_ok=True)
    backup = destination.with_name(".current-previous")
    if backup.exists() and destination.exists():
        shutil.rmtree(backup)
    elif backup.exists():
        backup.replace(destination)
    _clean_staging(parent)
    stage = parent / f".current-staging-{os.getpid()}"
    stage.mkdir()
    try:
        summary = (
            _run_local(args, stage)
            if args.command == "run"
            else _compare_cloud(args, stage)
        )
        (stage / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n"
        )
        manifest = {
            "schema_version": 1,
            "command": args.command,
            "argv": list(sys.argv[1:] if argv is None else argv),
            "summary": "summary.json",
            "benchmark_provenance": summary["benchmark_provenance"],
        }
        (stage / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )
        _promote(stage, destination)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
