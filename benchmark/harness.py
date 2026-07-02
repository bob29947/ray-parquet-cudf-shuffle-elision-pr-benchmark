"""Paired benchmark orchestration and fail-closed acceptance gates."""

from __future__ import annotations

import argparse
import hashlib
import json
import numbers
import os
import re
import shutil
import statistics
import subprocess
from pathlib import Path
from typing import Iterable, Mapping

from .digest import EXPECTED_TENSOR_BYTES, EXPECTED_TENSOR_DTYPE, EXPECTED_TENSOR_SHAPE
from .plan_evidence import assert_control_plan, assert_fast_plan
from .provenance import parse_hashed_runtime_lock, sha256_file


BASE_COMMIT = "85bdbaa879fc6a78c5d80256bb677fe2fb297430"
CANONICAL_ENVIRONMENT_LOCK_SHA256 = (
    "0d7b5ce80139b104fc40d1901d57c7afb2974861e502267980b37ebea02f9c1c"
)
CANONICAL_RUNTIME_LOCK_SHA256 = (
    "a9ccb950e57b81ce37448733a94992ea384ca470017be249588bdc3ef45da4ed"
)
LOCKED_RUNTIME_DISTRIBUTIONS = {
    "attrs",
    "certifi",
    "charset-normalizer",
    "click",
    "filelock",
    "grpcio",
    "idna",
    "jsonschema",
    "jsonschema-specifications",
    "msgpack",
    "protobuf",
    "pyyaml",
    "referencing",
    "requests",
    "rpds-py",
    "urllib3",
}
VERSIONS = ("base", "optimized")
SHUFFLES = ("hash", "gpu")
PHASES = ("fresh", "warm")
EXPECTED_V3_ROWS = {
    "train": 191_957_576,
    "val": 24_031_181,
    "test": 24_011_243,
}
EXPECTED_V3_SEQUENCES = {"train": 614_874, "val": 81_993, "test": 82_794}


def alternating_schedule(repetitions: int) -> list[str]:
    """Return counterbalanced AB/BA ordering with at least three trials per arm."""
    if repetitions < 3:
        raise ValueError("repetitions must be at least 3")
    schedule: list[str] = []
    for index in range(repetitions):
        schedule.extend(VERSIONS if index % 2 == 0 else reversed(VERSIONS))
    return schedule


def resolve_split_inputs(input_root: str | Path) -> dict[str, Path]:
    """Accept either ``split/`` directories or ``split.parquet`` files."""
    root = Path(input_root).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"input root is not a directory: {root}")
    resolved: dict[str, Path] = {}
    for split in EXPECTED_V3_ROWS:
        candidates = [root / split, root / f"{split}.parquet"]
        existing = [candidate for candidate in candidates if candidate.exists()]
        if len(existing) != 1:
            raise ValueError(
                f"expected exactly one input for {split!r}; found {existing}"
            )
        resolved[split] = existing[0]
    return resolved


def validate_realized_environment_lock(path: str | Path) -> str:
    """Require a solver-realized Conda explicit lock and return its SHA-256."""
    lock_path = Path(path).expanduser().resolve()
    if not lock_path.is_file():
        raise ValueError(f"realized environment lock does not exist: {lock_path}")
    text = lock_path.read_text()
    stripped_lines = [line.strip() for line in text.splitlines()]
    meaningful = [line for line in stripped_lines if line and not line.startswith("#")]
    if not meaningful or meaningful[0] != "@EXPLICIT":
        raise ValueError(
            "--environment-lock must be a realized `conda list --explicit` file; "
            "the reviewed environment YAML is not sufficient"
        )
    package_urls = [line for line in meaningful[1:] if "://" in line]
    if not package_urls:
        raise ValueError("realized environment lock contains no package URLs")
    return sha256_file(lock_path)


def validate_hashed_runtime_lock(path: str | Path) -> str:
    lock_path = Path(path).expanduser().resolve()
    if not lock_path.is_file():
        raise ValueError(f"runtime dependency lock does not exist: {lock_path}")
    requirements = parse_hashed_runtime_lock(lock_path)
    if set(requirements) != LOCKED_RUNTIME_DISTRIBUTIONS:
        raise ValueError(
            "runtime dependency lock has the wrong distribution set: "
            f"missing={sorted(LOCKED_RUNTIME_DISTRIBUTIONS - set(requirements))}, "
            f"extra={sorted(set(requirements) - LOCKED_RUNTIME_DISTRIBUTIONS)}"
        )
    return sha256_file(lock_path)


def application_argv(
    app: Path,
    *,
    input_path: Path,
    shuffle: str,
    actors: int,
    num_partitions: int | None = None,
    batch_size: int,
    warmup_runs: int,
    cpu_set: str = "0-63",
    compression: str = "zstd",
    compression_level: int = 1,
) -> list[str]:
    if shuffle not in SHUFFLES:
        raise ValueError(f"unknown shuffle: {shuffle}")
    if num_partitions is None:
        num_partitions = actors
    if num_partitions < actors:
        raise ValueError("num_partitions must be at least actors")
    if num_partitions % actors != 0:
        raise ValueError("num_partitions must be divisible by actors")
    return [
        str(app),
        "--input",
        str(input_path),
        "--shuffle",
        shuffle,
        "--actors",
        str(actors),
        "--num-partitions",
        str(num_partitions),
        "--batch-size",
        str(batch_size),
        "--num-cpus-per-worker",
        "1",
        "--num-gpus-per-worker",
        "1",
        "--cluster-cpus",
        "64",
        "--cluster-gpus",
        "4",
        "--cpu-set",
        cpu_set,
        "--compression",
        compression,
        "--compression-level",
        str(compression_level),
        "--warmup-runs",
        str(warmup_runs),
        "--measured-runs",
        "1",
    ]


def _trial_id(shuffle: str, phase: str, ordinal: int, version: str) -> str:
    return f"{shuffle}-{phase}-{ordinal:02d}-{version}"


def _clean_environment(python: Path) -> dict[str, str]:
    environment = os.environ.copy()
    for key in ("PYTHONPATH", "PYTHONHOME", "RAY_ADDRESS", "RAY_TMPDIR"):
        environment.pop(key, None)
    prefix = python.resolve().parent.parent
    existing_path = environment.get("PATH", "")
    environment["CONDA_PREFIX"] = str(prefix)
    environment["CONDA_DEFAULT_ENV"] = prefix.name
    environment["PATH"] = os.pathsep.join(
        item for item in (str(prefix / "bin"), existing_path) if item
    )
    environment["PYTHONNOUSERSITE"] = "1"
    environment["PYTHONHASHSEED"] = "0"
    return environment


def _create_short_ray_alias(
    target: Path, trial_id: str, *, alias_root: Path = Path("/tmp")
) -> Path:
    """Create a short pathname to artifact-backed storage for Ray sockets."""
    suffix = hashlib.sha256(f"{target.resolve()}\0{trial_id}".encode()).hexdigest()[:16]
    alias = alias_root / f"ray-bench-{suffix}"
    if alias.is_symlink():
        if alias.resolve() != target.resolve():
            raise RuntimeError(f"stale Ray temp alias points elsewhere: {alias}")
        alias.unlink()
    elif alias.exists():
        raise RuntimeError(f"Ray temp alias path is not a symlink: {alias}")
    alias.symlink_to(target, target_is_directory=True)
    return alias


def _ray_log_source(ray_temp: Path) -> Path | None:
    """Locate the real Ray session after its short socket alias is removed."""
    session_root = ray_temp / "session"
    sessions = [
        path
        for path in session_root.glob("session_*")
        if path.is_dir() and not path.is_symlink()
    ]
    if not sessions:
        return None
    return max(sessions, key=lambda path: path.stat().st_mtime_ns) / "logs"


def _run_trial(
    *,
    python: Path,
    argv: list[str],
    trial_id: str,
    wheel_sha256: str,
    expected_commit: str,
    environment_lock_path: Path,
    environment_lock_sha256: str,
    runtime_lock_path: Path,
    runtime_lock_sha256: str,
    gpu_devices: str,
    artifact_root: Path,
) -> dict[str, object]:
    results = artifact_root / "results"
    logs = artifact_root / "logs"
    outputs = artifact_root / "outputs"
    for directory in (results, logs, outputs):
        directory.mkdir(parents=True, exist_ok=True)
    ray_temp = artifact_root / "ray-runtime" / trial_id
    if ray_temp.exists():
        shutil.rmtree(ray_temp)
    process_temp = ray_temp / "process-tmp"
    process_temp.mkdir(parents=True)
    ray_alias = _create_short_ray_alias(ray_temp, trial_id)
    result_path = results / f"{trial_id}.json"
    result_path.unlink(missing_ok=True)
    argv_sha256 = hashlib.sha256(
        json.dumps(argv, separators=(",", ":")).encode()
    ).hexdigest()
    environment = _clean_environment(python)
    environment.update(
        {
            "BENCH_RUN_LABEL": trial_id,
            "BENCH_RESULT_PATH": str(result_path),
            "BENCH_OUTPUT_PATH": str(outputs / trial_id),
            "BENCH_RETAIN_OUTPUT": "0",
            "BENCH_RAY_WHEEL_SHA256": wheel_sha256,
            "BENCH_EXPECTED_RAY_COMMIT": expected_commit,
            "BENCH_ENVIRONMENT_LOCK_PATH": str(environment_lock_path),
            "BENCH_ENVIRONMENT_LOCK_SHA256": environment_lock_sha256,
            "BENCH_RUNTIME_LOCK_PATH": str(runtime_lock_path),
            "BENCH_RUNTIME_LOCK_SHA256": runtime_lock_sha256,
            "BENCH_RAY_TEMP_PATH": str(ray_alias),
            "BENCH_APPLICATION_ARGV_SHA256": argv_sha256,
            "CUDA_VISIBLE_DEVICES": gpu_devices,
            "TMPDIR": str(ray_alias / "process-tmp"),
            "TEMP": str(ray_alias / "process-tmp"),
            "TMP": str(ray_alias / "process-tmp"),
        }
    )
    try:
        completed = subprocess.run(
            [str(python), *argv],
            env=environment,
            text=True,
            capture_output=True,
            check=False,
        )
    finally:
        ray_alias.unlink(missing_ok=True)
    (logs / f"{trial_id}.stdout.log").write_text(completed.stdout)
    (logs / f"{trial_id}.stderr.log").write_text(completed.stderr)
    ray_log_source = _ray_log_source(ray_temp)
    if ray_log_source is not None and ray_log_source.is_dir():
        shutil.copytree(
            ray_log_source,
            logs / "ray" / trial_id,
            dirs_exist_ok=True,
        )
    if not result_path.exists():
        raise RuntimeError(
            f"{trial_id} exited {completed.returncode} without a result; "
            f"see {logs / f'{trial_id}.stderr.log'}"
        )
    document = json.loads(result_path.read_text())
    if completed.returncode or document.get("status") != "success":
        raise RuntimeError(
            f"{trial_id} failed (exit={completed.returncode}): {document.get('error')}"
        )
    document["trial_id"] = trial_id
    shutil.rmtree(ray_temp)
    return document


def _measurement(result: Mapping[str, object]) -> Mapping[str, object]:
    measurements = result.get("measurements")
    if not isinstance(measurements, list) or len(measurements) != 1:
        raise ValueError("each harness trial must contain exactly one measurement")
    return measurements[0]


def _version(result: Mapping[str, object]) -> str:
    trial_id = str(result["trial_id"])
    for version in VERSIONS:
        if trial_id.endswith(f"-{version}"):
            return version
    raise ValueError(f"trial id does not identify a version: {trial_id}")


def assert_same_workload(
    left: Mapping[str, object], right: Mapping[str, object]
) -> None:
    for key in (
        "application_source_sha256",
        "application_contract_sha256",
        "application_argv_sha256",
        "semantic_configuration_sha256",
        "input_inventory_sha256",
    ):
        if left.get(key) != right.get(key):
            raise AssertionError(
                f"paired runs differ in {key}: {left.get(key)} != {right.get(key)}"
            )
    left_provenance = left["provenance"]
    right_provenance = right["provenance"]
    for key in (
        "source_bundle_sha256",
        "environment_fingerprint",
        "resource_fingerprint",
    ):
        if left_provenance.get(key) != right_provenance.get(key):
            raise AssertionError(f"paired runs differ in provenance {key}")


def assert_cohort_identity(results: Iterable[Mapping[str, object]]) -> None:
    values = list(results)
    if not values:
        raise AssertionError("empty result cohort")
    reference = values[0]
    for result in values[1:]:
        assert_same_workload(reference, result)


def assert_constant_run_fingerprints(
    results: Iterable[Mapping[str, object]],
) -> None:
    """Reject drift between cohorts while permitting intentional app arguments."""
    values = list(results)
    if not values:
        raise AssertionError("empty result collection")
    reference = values[0]
    for result in values[1:]:
        for key in (
            "application_source_sha256",
            "application_contract_sha256",
            "input_inventory_sha256",
        ):
            if result.get(key) != reference.get(key):
                raise AssertionError(f"run collection differs in {key}")
        for key in (
            "source_bundle_sha256",
            "environment_fingerprint",
            "resource_fingerprint",
        ):
            if result["provenance"].get(key) != reference["provenance"].get(key):
                raise AssertionError(f"run collection differs in provenance {key}")


def assert_runtime_identity(
    result: Mapping[str, object],
    *,
    expected_commit: str,
    expected_wheel_sha256: str,
    environment_lock_sha256: str,
    runtime_lock_sha256: str,
) -> None:
    provenance = result["provenance"]
    commit = str(provenance.get("ray_commit") or "")
    if not commit.lower().startswith(expected_commit.lower()):
        raise AssertionError(
            f"runtime commit {commit!r} != expected {expected_commit!r}"
        )
    if provenance.get("ray_wheel_sha256") != expected_wheel_sha256:
        raise AssertionError("result records the wrong Ray wheel hash")
    installation = provenance.get("ray_installation") or {}
    if installation.get("archive_sha256") != expected_wheel_sha256:
        raise AssertionError(
            "PEP 610 installed wheel hash does not match supplied wheel"
        )
    environment = provenance.get("environment") or {}
    if environment.get("environment_lock_sha256") != environment_lock_sha256:
        raise AssertionError("result records the wrong realized environment lock")
    if environment.get("runtime_lock_sha256") != runtime_lock_sha256:
        raise AssertionError("result records the wrong hashed runtime dependency lock")
    conda_validation = environment.get("conda_lock_validation") or {}
    if conda_validation.get("matched") is not True:
        raise AssertionError(
            "installed Conda records were not validated against the lock"
        )
    pip_runtime = environment.get("pip_runtime") or {}
    records = pip_runtime.get("distributions") or ()
    names = {record.get("name") for record in records if isinstance(record, Mapping)}
    if (
        int(pip_runtime.get("count", 0)) != len(LOCKED_RUNTIME_DISTRIBUTIONS)
        or names != LOCKED_RUNTIME_DISTRIBUTIONS
    ):
        raise AssertionError("installed pip runtime dependencies were not validated")


def assert_same_output(results: Iterable[Mapping[str, object]]) -> dict[str, object]:
    expected: dict[str, object] | None = None
    for result in results:
        observed = dict(_measurement(result)["logical_digest"])
        if observed.get("shape") != list(EXPECTED_TENSOR_SHAPE):
            raise AssertionError(f"wrong tensor shape in digest: {observed}")
        if observed.get("dtype") != EXPECTED_TENSOR_DTYPE.name:
            raise AssertionError(f"wrong tensor dtype in digest: {observed}")
        if int(observed.get("row_bytes", -1)) != EXPECTED_TENSOR_BYTES:
            raise AssertionError(f"wrong tensor byte width in digest: {observed}")
        if expected is None:
            expected = observed
        elif observed != expected:
            raise AssertionError(f"logical output mismatch: {observed} != {expected}")
    if expected is None:
        raise AssertionError("no results to validate")
    return expected


def assert_result_plan(
    result: Mapping[str, object], expected_partitions: int | None = None
) -> None:
    evidence = _measurement(result).get("physical_plan_evidence")
    if not isinstance(evidence, Mapping):
        raise AssertionError("result has no structured physical-plan evidence")
    configuration = result["semantic_configuration"]
    shuffle = str(configuration["shuffle"])
    if expected_partitions is None:
        try:
            configured_partitions = configuration["num_partitions"]
        except (KeyError, TypeError) as error:
            raise AssertionError(
                "result semantic configuration has no valid num_partitions"
            ) from error
        if (
            isinstance(configured_partitions, bool)
            or not isinstance(configured_partitions, numbers.Integral)
            or configured_partitions <= 0
        ):
            raise AssertionError(
                "result semantic configuration has no valid num_partitions"
            )
        expected_partitions = int(configured_partitions)
    if _version(result) == "base":
        assert_control_plan(evidence, shuffle)
    else:
        assert_fast_plan(evidence, expected_partitions)


def _phase_results(
    results: Iterable[Mapping[str, object]], shuffle: str, phase: str
) -> list[Mapping[str, object]]:
    return [
        result
        for result in results
        if result["semantic_configuration"]["shuffle"] == shuffle
        and f"-{phase}-" in str(result["trial_id"])
    ]


def summarize(
    results: list[Mapping[str, object]], *, repetitions: int = 3
) -> dict[str, object]:
    if repetitions < 3:
        raise ValueError("repetitions must be at least 3")
    assert_constant_run_fingerprints(results)
    for shuffle in SHUFFLES:
        for phase in PHASES:
            cohort = _phase_results(results, shuffle, phase)
            for version in VERSIONS:
                count = sum(_version(result) == version for result in cohort)
                if count != repetitions:
                    raise AssertionError(
                        f"expected {repetitions} {shuffle}/{phase}/{version} trials, got {count}"
                    )
            assert_cohort_identity(cohort)
            for result in cohort:
                assert_result_plan(result)

    digest = assert_same_output(results)
    summary: dict[str, object] = {"logical_digest": digest, "comparisons": {}}
    for shuffle in SHUFFLES:
        summary["comparisons"][shuffle] = {}
        for phase in PHASES:
            selected = _phase_results(results, shuffle, phase)
            times: dict[str, list[float]] = {version: [] for version in VERSIONS}
            for result in selected:
                measurement = _measurement(result)
                metric = (
                    measurement["fresh_runtime_end_to_end_s"]
                    if phase == "fresh"
                    else measurement["pipeline_elapsed_s"]
                )
                times[_version(result)].append(float(metric))
            medians = {
                version: statistics.median(values) for version, values in times.items()
            }
            summary["comparisons"][shuffle][phase] = {
                "base_s": {
                    "median": medians["base"],
                    "min": min(times["base"]),
                    "max": max(times["base"]),
                },
                "optimized_s": {
                    "median": medians["optimized"],
                    "min": min(times["optimized"]),
                    "max": max(times["optimized"]),
                },
                "speedup": medians["base"] / medians["optimized"],
            }
    warm_hash = summary["comparisons"]["hash"]["warm"]["speedup"]
    warm_gpu = summary["comparisons"]["gpu"]["warm"]["speedup"]
    summary["acceptance"] = {
        "identity_verified": True,
        "resources_verified": True,
        "physical_plans_verified": True,
        "outputs_verified": True,
        "hash_at_least_10x": warm_hash >= 10.0,
        "gpu_at_least_2x": warm_gpu >= 2.0,
        "passed": warm_hash >= 10.0 and warm_gpu >= 2.0,
    }
    return summary


def render_report(summary: Mapping[str, object]) -> str:
    lines = [
        "# Metadata-aware GPU map_groups benchmark",
        "",
        "Every pair used the same source, semantic arguments, input manifest, "
        "dependency lock, 64-CPU affinity, and four selected V100 GPUs.",
        "",
        "| Shuffle control | Phase | Base median (s) | Optimized median (s) | Speedup |",
        "|---|---:|---:|---:|---:|",
    ]
    for shuffle in SHUFFLES:
        for phase in PHASES:
            item = summary["comparisons"][shuffle][phase]
            lines.append(
                f"| {shuffle} | {phase} | {item['base_s']['median']:.3f} | "
                f"{item['optimized_s']['median']:.3f} | {item['speedup']:.2f}x |"
            )
    lines.extend(
        [
            "",
            f"Train logical rows: {summary['logical_digest']['rows']}",
            f"Train logical digest: `{summary['logical_digest']['sha256']}`",
            "",
            "Full v3 train, val, and test raw-row counts, sequence counts, strict "
            "uint16 tensor contracts, and logical digests were validated.",
            "",
            f"Acceptance: **{'PASS' if summary['acceptance']['passed'] else 'FAIL'}**",
            "",
            "The historical direct-actor 37.6x result is not included in these paired backend comparisons.",
        ]
    )
    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-python", type=Path, required=True)
    parser.add_argument("--optimized-python", type=Path, required=True)
    parser.add_argument("--base-wheel", type=Path, required=True)
    parser.add_argument("--optimized-wheel", type=Path, required=True)
    parser.add_argument("--optimized-commit", required=True)
    parser.add_argument("--environment-lock", type=Path, required=True)
    parser.add_argument("--runtime-lock", type=Path, required=True)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, default=Path("artifacts"))
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--actors", type=int, default=4)
    parser.add_argument("--num-partitions", type=int)
    parser.add_argument("--batch-size", type=int, default=2_097_152)
    parser.add_argument("--cpu-set", default="0-63")
    parser.add_argument("--gpu-devices", default="0,1,2,3")
    args = parser.parse_args(argv)
    if args.repetitions < 3:
        parser.error("--repetitions must be at least 3")
    if args.actors != 4:
        parser.error("the canonical benchmark requires exactly four actors")
    if args.num_partitions is None:
        args.num_partitions = args.actors
    if args.num_partitions < args.actors:
        parser.error("--num-partitions must be at least --actors")
    if args.num_partitions % args.actors != 0:
        parser.error("--num-partitions must be divisible by --actors")
    if not re.fullmatch(r"[0-9a-fA-F]{40}", args.optimized_commit):
        parser.error("--optimized-commit must be a full 40-character Git SHA")
    if len([item for item in args.gpu_devices.split(",") if item.strip()]) != 4:
        parser.error("--gpu-devices must identify exactly four GPUs")
    return args


def _validate_split_results(
    split: str, results: list[Mapping[str, object]]
) -> dict[str, object]:
    assert_constant_run_fingerprints(results)
    expected_rows = EXPECTED_V3_ROWS[split]
    for result in results:
        actual_rows = int(result["input_manifest"]["num_rows"])
        if actual_rows != expected_rows:
            raise AssertionError(
                f"{split} raw rows {actual_rows} != expected {expected_rows}"
            )
    digest = assert_same_output(results)
    expected_sequences = EXPECTED_V3_SEQUENCES[split]
    if int(digest["rows"]) != expected_sequences:
        raise AssertionError(
            f"{split} sequences {digest['rows']} != expected {expected_sequences}"
        )
    return digest


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    app = root / "benchmark_app.py"
    artifact_root = args.artifact_root.resolve()
    split_inputs = resolve_split_inputs(args.input_root)
    environment_lock_sha256 = validate_realized_environment_lock(args.environment_lock)
    if environment_lock_sha256 != CANONICAL_ENVIRONMENT_LOCK_SHA256:
        raise ValueError(
            "environment lock does not match the GPU-smoke-tested canonical lock: "
            f"{environment_lock_sha256} != {CANONICAL_ENVIRONMENT_LOCK_SHA256}"
        )
    runtime_lock_sha256 = validate_hashed_runtime_lock(args.runtime_lock)
    if runtime_lock_sha256 != CANONICAL_RUNTIME_LOCK_SHA256:
        raise ValueError(
            "runtime lock does not match the reviewed canonical lock: "
            f"{runtime_lock_sha256} != {CANONICAL_RUNTIME_LOCK_SHA256}"
        )
    provenance_dir = artifact_root / "provenance"
    provenance_dir.mkdir(parents=True, exist_ok=True)
    copied_lock = provenance_dir / "environment.explicit.lock"
    shutil.copyfile(args.environment_lock.resolve(), copied_lock)
    if sha256_file(copied_lock) != environment_lock_sha256:
        raise RuntimeError("copied environment lock hash changed unexpectedly")
    copied_runtime_lock = provenance_dir / "ray-runtime.requirements.lock"
    shutil.copyfile(args.runtime_lock.resolve(), copied_runtime_lock)
    if sha256_file(copied_runtime_lock) != runtime_lock_sha256:
        raise RuntimeError("copied runtime dependency lock hash changed unexpectedly")
    pythons = {
        "base": args.base_python.resolve(),
        "optimized": args.optimized_python.resolve(),
    }
    wheel_paths = {
        "base": args.base_wheel.resolve(),
        "optimized": args.optimized_wheel.resolve(),
    }
    wheels = {version: sha256_file(path) for version, path in wheel_paths.items()}
    commits = {"base": BASE_COMMIT, "optimized": args.optimized_commit}

    def run(version: str, app_argv: list[str], trial_id: str) -> dict[str, object]:
        result = _run_trial(
            python=pythons[version],
            argv=app_argv,
            trial_id=trial_id,
            wheel_sha256=wheels[version],
            expected_commit=commits[version],
            environment_lock_path=copied_lock,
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
        return result

    train_results: list[dict[str, object]] = []
    schedule = alternating_schedule(args.repetitions)
    for shuffle in SHUFFLES:
        for phase, warmups in (("fresh", 0), ("warm", 1)):
            app_argv = application_argv(
                app,
                input_path=split_inputs["train"],
                shuffle=shuffle,
                actors=args.actors,
                num_partitions=args.num_partitions,
                batch_size=args.batch_size,
                warmup_runs=warmups,
                cpu_set=args.cpu_set,
            )
            for ordinal, version in enumerate(schedule):
                train_results.append(
                    run(version, app_argv, _trial_id(shuffle, phase, ordinal, version))
                )

    summary = summarize(train_results, repetitions=args.repetitions)
    summary["split_validation"] = {
        "train": _validate_split_results("train", train_results)
    }
    for split in ("val", "test"):
        split_results: list[dict[str, object]] = []
        for shuffle in SHUFFLES:
            app_argv = application_argv(
                app,
                input_path=split_inputs[split],
                shuffle=shuffle,
                actors=args.actors,
                num_partitions=args.num_partitions,
                batch_size=args.batch_size,
                warmup_runs=0,
                cpu_set=args.cpu_set,
            )
            for ordinal, version in enumerate(VERSIONS):
                result = run(
                    version,
                    app_argv,
                    f"validate-{split}-{shuffle}-{ordinal:02d}-{version}",
                )
                assert_result_plan(result)
                split_results.append(result)
            assert_same_workload(split_results[-2], split_results[-1])
        summary["split_validation"][split] = _validate_split_results(
            split, split_results
        )

    summary.update(
        {
            "application_sha256": sha256_file(app),
            "base_wheel_sha256": wheels["base"],
            "optimized_wheel_sha256": wheels["optimized"],
            "base_commit": BASE_COMMIT,
            "optimized_commit": args.optimized_commit,
            "environment_lock_sha256": environment_lock_sha256,
            "runtime_lock_sha256": runtime_lock_sha256,
        }
    )
    summary_path = artifact_root / "results" / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    (artifact_root / "REPORT.md").write_text(render_report(summary))
    return 0 if summary["acceptance"]["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
