import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from benchmark.harness import (
    LOCKED_RUNTIME_DISTRIBUTIONS,
    _clean_environment,
    _run_trial,
    alternating_schedule,
    application_argv,
    assert_cohort_identity,
    assert_constant_run_fingerprints,
    assert_result_plan,
    assert_runtime_identity,
    parse_args as parse_harness_args,
    render_report,
    resolve_split_inputs,
    summarize,
    validate_hashed_runtime_lock,
    validate_realized_environment_lock,
)


def _plan(version, shuffle, num_partitions=4):
    if version == "optimized":
        return {
            "source": "stats_summary",
            "operator_names": [
                f"ParquetRangeMapGroups(User, partitions={num_partitions})"
            ],
            "parquet_range_map_groups_plan": {
                "selected": True,
                "num_partitions": num_partitions,
            },
        }
    name = (
        "Shuffle(key_columns=('User', 'Card'))"
        if shuffle == "hash"
        else "GPUShuffle(key_columns=('User', 'Card'))"
    )
    return {
        "source": "stats_summary",
        "operator_names": [name],
        "parquet_range_map_groups_plan": None,
    }


def _result(
    version,
    shuffle,
    phase,
    ordinal,
    elapsed,
    digest="same",
    num_partitions=4,
):
    wheel = f"{version}-wheel"
    return {
        "trial_id": f"{shuffle}-{phase}-{ordinal:02d}-{version}",
        "semantic_configuration": {
            "shuffle": shuffle,
            "num_partitions": num_partitions,
        },
        "application_source_sha256": "application-source",
        "application_contract_sha256": "application-contract",
        "application_argv_sha256": f"argv-{shuffle}-{phase}",
        "semantic_configuration_sha256": f"config-{shuffle}",
        "input_inventory_sha256": "input",
        "input_manifest": {"num_rows": 1},
        "provenance": {
            "source_bundle_sha256": "source",
            "environment_fingerprint": "environment",
            "resource_fingerprint": "resources",
            "ray_commit": "base" if version == "base" else "optimized",
            "ray_wheel_sha256": wheel,
            "ray_installation": {"archive_sha256": wheel},
            "environment": {
                "environment_lock_sha256": "lock",
                "runtime_lock_sha256": "runtime-lock",
                "conda_lock_validation": {"matched": True},
                "pip_runtime": {
                    "count": len(LOCKED_RUNTIME_DISTRIBUTIONS),
                    "distributions": [
                        {"name": name}
                        for name in sorted(LOCKED_RUNTIME_DISTRIBUTIONS)
                    ],
                },
            },
        },
        "measurements": [
            {
                "pipeline_elapsed_s": elapsed,
                "fresh_runtime_end_to_end_s": elapsed,
                "physical_plan_evidence": _plan(
                    version, shuffle, num_partitions=num_partitions
                ),
                "logical_digest": {
                    "algorithm": "test",
                    "rows": 2,
                    "sha256": digest,
                    "shape": [4096],
                    "row_bytes": 8192,
                    "dtype": "uint16",
                },
            }
        ],
    }


def _all_results():
    results = []
    schedule = alternating_schedule(3)
    for shuffle, base, optimized in (("hash", 100.0, 5.0), ("gpu", 20.0, 5.0)):
        for phase in ("fresh", "warm"):
            per_version = {"base": 0, "optimized": 0}
            for ordinal, version in enumerate(schedule):
                elapsed = base if version == "base" else optimized
                results.append(
                    _result(version, shuffle, phase, ordinal, elapsed)
                )
                per_version[version] += 1
    return results


class HarnessTest(unittest.TestCase):
    def test_trial_uses_artifact_temp_preserves_logs_and_cleans_success(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            observed = {}

            def run(command, *, env, **kwargs):
                observed.update(env)
                observed["resolved_tmpdir"] = str(Path(env["TMPDIR"]).resolve())
                result = Path(env["BENCH_RESULT_PATH"])
                result.parent.mkdir(parents=True, exist_ok=True)
                result.write_text('{"status": "success"}\n')
                ray_logs = (
                    Path(env["BENCH_RAY_TEMP_PATH"])
                    / "session"
                    / "session_latest"
                    / "logs"
                )
                ray_logs.mkdir(parents=True)
                (ray_logs / "raylet.out").write_text("test log\n")
                return SimpleNamespace(returncode=0, stdout="out", stderr="")

            with patch("benchmark.harness.subprocess.run", side_effect=run):
                _run_trial(
                    python=root / "env" / "bin" / "python",
                    argv=["benchmark_app.py"],
                    trial_id="test-trial",
                    wheel_sha256="wheel",
                    expected_commit="commit",
                    environment_lock_path=root / "conda.lock",
                    environment_lock_sha256="conda-sha",
                    runtime_lock_path=root / "runtime.lock",
                    runtime_lock_sha256="runtime-sha",
                    gpu_devices="0,1,2,3",
                    artifact_root=root / "artifacts",
                )
            self.assertFalse(
                (root / "artifacts" / "ray-runtime" / "test-trial").exists()
            )
            self.assertTrue(
                (root / "artifacts" / "logs" / "ray" / "test-trial" / "raylet.out").is_file()
            )
            self.assertTrue(observed["BENCH_RAY_TEMP_PATH"].startswith("/tmp/ray-bench-"))
            self.assertTrue(
                observed["resolved_tmpdir"].startswith(str(root / "artifacts"))
            )
            self.assertFalse(Path(observed["BENCH_RAY_TEMP_PATH"]).exists())

    def test_trial_environment_uses_supplied_python_prefix(self):
        environment = _clean_environment(Path("/opt/benchmark-base/bin/python"))
        self.assertEqual(environment["CONDA_PREFIX"], "/opt/benchmark-base")
        self.assertEqual(environment["CONDA_DEFAULT_ENV"], "benchmark-base")
        self.assertEqual(
            environment["PATH"].split(os.pathsep)[0],
            "/opt/benchmark-base/bin",
        )
        self.assertNotIn("PYTHONPATH", environment)

    def test_alternating_schedule_requires_three_and_is_balanced(self):
        self.assertEqual(
            alternating_schedule(3),
            ["base", "optimized", "optimized", "base", "base", "optimized"],
        )
        with self.assertRaisesRegex(ValueError, "at least 3"):
            alternating_schedule(2)

    def test_application_arguments_have_fixed_resources_and_no_version_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            argv = application_argv(
                root / "benchmark_app.py",
                input_path=root / "input",
                shuffle="hash",
                actors=4,
                batch_size=32,
                warmup_runs=1,
            )
        self.assertNotIn("base", argv)
        self.assertNotIn("optimized", argv)
        self.assertIn("64", argv)
        self.assertIn("0-63", argv)
        self.assertEqual(argv[argv.index("--num-partitions") + 1], "4")

    def test_application_arguments_allow_more_partitions_than_workers(self):
        argv = application_argv(
            Path("benchmark_app.py"),
            input_path=Path("input"),
            shuffle="hash",
            actors=4,
            num_partitions=8,
            batch_size=32,
            warmup_runs=1,
        )
        self.assertEqual(argv[argv.index("--num-partitions") + 1], "8")
        for invalid in (2, 6):
            with self.assertRaisesRegex(ValueError, "num_partitions"):
                application_argv(
                    Path("benchmark_app.py"),
                    input_path=Path("input"),
                    shuffle="hash",
                    actors=4,
                    num_partitions=invalid,
                    batch_size=32,
                    warmup_runs=1,
                )

    def test_result_plan_uses_recorded_partition_count(self):
        result = _result(
            "optimized", "hash", "fresh", 0, 1.0, num_partitions=8
        )
        assert_result_plan(result)
        result["measurements"][0]["physical_plan_evidence"] = _plan(
            "optimized", "hash", num_partitions=4
        )
        with self.assertRaisesRegex(AssertionError, "8"):
            assert_result_plan(result)

    def test_harness_partition_parser_defaults_and_validates(self):
        required = [
            "--base-python",
            "base-python",
            "--optimized-python",
            "optimized-python",
            "--base-wheel",
            "base.whl",
            "--optimized-wheel",
            "optimized.whl",
            "--optimized-commit",
            "a" * 40,
            "--environment-lock",
            "environment.lock",
            "--runtime-lock",
            "runtime.lock",
            "--input-root",
            "input",
        ]
        self.assertEqual(parse_harness_args(required).num_partitions, 4)
        self.assertEqual(
            parse_harness_args([*required, "--num-partitions", "8"]).num_partitions,
            8,
        )
        for invalid in (2, 6):
            with self.assertRaises(SystemExit):
                parse_harness_args(
                    [*required, "--num-partitions", str(invalid)]
                )

    def test_summary_enforces_plans_correctness_and_speed_gates(self):
        summary = summarize(_all_results(), repetitions=3)
        self.assertTrue(summary["acceptance"]["passed"])
        self.assertEqual(summary["comparisons"]["hash"]["warm"]["speedup"], 20.0)
        self.assertIn("historical direct-actor 37.6x", render_report(summary))

    def test_speed_threshold_failure_cannot_report_acceptance(self):
        results = _all_results()
        for result in results:
            if (
                result["semantic_configuration"]["shuffle"] == "hash"
                and "-warm-" in result["trial_id"]
                and result["trial_id"].endswith("-base")
            ):
                result["measurements"][0]["pipeline_elapsed_s"] = 40.0
        summary = summarize(results, repetitions=3)
        self.assertFalse(summary["acceptance"]["hash_at_least_10x"])
        self.assertFalse(summary["acceptance"]["passed"])

    def test_every_cohort_result_is_compared(self):
        results = [_result("base", "hash", "warm", 0, 1.0)]
        results.extend(_result("optimized", "hash", "warm", index, 1.0) for index in range(2))
        results[-1]["provenance"]["environment_fingerprint"] = "drifted"
        with self.assertRaisesRegex(AssertionError, "environment_fingerprint"):
            assert_cohort_identity(results)

    def test_cross_cohort_source_and_dependency_drift_is_rejected(self):
        results = _all_results()
        results[-1]["application_source_sha256"] = "changed"
        with self.assertRaisesRegex(AssertionError, "application_source_sha256"):
            assert_constant_run_fingerprints(results)
        results[-1]["application_source_sha256"] = "application-source"
        results[-1]["provenance"]["environment_fingerprint"] = "changed"
        with self.assertRaisesRegex(AssertionError, "environment_fingerprint"):
            assert_constant_run_fingerprints(results)

    def test_runtime_identity_requires_pep610_wheel_hash(self):
        result = _result("base", "hash", "fresh", 0, 1.0)
        assert_runtime_identity(
            result,
            expected_commit="base",
            expected_wheel_sha256="base-wheel",
            environment_lock_sha256="lock",
            runtime_lock_sha256="runtime-lock",
        )
        result["provenance"]["ray_installation"]["archive_sha256"] = "wrong"
        with self.assertRaisesRegex(AssertionError, "PEP 610"):
            assert_runtime_identity(
                result,
                expected_commit="base",
                expected_wheel_sha256="base-wheel",
                environment_lock_sha256="lock",
                runtime_lock_sha256="runtime-lock",
            )

    def test_runtime_lock_requires_exact_hashes_and_core_ray_dependencies(self):
        with tempfile.TemporaryDirectory() as directory:
            lock = Path(directory) / "runtime.lock"
            lock.write_text(
                "--only-binary=:all:\n"
                + "\n".join(
                    f"{name}==1 --hash=sha256:{'a' * 64}"
                    for name in sorted(LOCKED_RUNTIME_DISTRIBUTIONS)
                )
                + "\n"
            )
            self.assertEqual(len(validate_hashed_runtime_lock(lock)), 64)
            lock.write_text("click>=7\n")
            with self.assertRaisesRegex(ValueError, "exactly pinned"):
                validate_hashed_runtime_lock(lock)

    def test_realized_lock_is_required(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = root / "environment.yml"
            spec.write_text("dependencies:\n  - python=3.11\n")
            with self.assertRaisesRegex(ValueError, "conda list --explicit"):
                validate_realized_environment_lock(spec)
            lock = root / "explicit.lock"
            lock.write_text(
                "# platform: linux-64\n@EXPLICIT\n"
                "https://conda.example/packages/python-3.11.conda#abc\n"
            )
            self.assertEqual(len(validate_realized_environment_lock(lock)), 64)

    def test_split_discovery_supports_directories_and_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "train").mkdir()
            (root / "val.parquet").touch()
            (root / "test").mkdir()
            resolved = resolve_split_inputs(root)
            self.assertEqual(resolved["train"], (root / "train").resolve())
            self.assertEqual(resolved["val"], (root / "val.parquet").resolve())

    def test_summary_rejects_missing_repetition(self):
        results = _all_results()
        results.pop()
        with self.assertRaisesRegex(AssertionError, "expected 3"):
            summarize(results, repetitions=3)
