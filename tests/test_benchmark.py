from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

import pipeline
import run_cloud
import run_pair
import workload


class _Config:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class _RayData:
    ParquetCudfShuffleElisionConfig = _Config


def _stock_map_groups(fn, **kwargs):
    return fn, kwargs


def _candidate_map_groups(fn, *, parquet_cudf_shuffle_elision=None, **kwargs):
    return fn, parquet_cudf_shuffle_elision, kwargs


def _result(version: str, elapsed: float) -> dict[str, object]:
    candidate = version == "candidate"
    return {
        "semantic_configuration": {
            "input": "same",
            "actors": 4,
            "batch_size": 1_048_576,
        },
        "source_sha256": {"pipeline.py": "a", "workload.py": "b"},
        "dependencies": {"numpy": "same"},
        "input_identity": [{"path": "input.parquet", "bytes": 10}],
        "logical_digest": {
            "rows": run_pair.EXPECTED_OUTPUT_ROWS,
            "sha256": run_pair.EXPECTED_OUTPUT_SHA256,
        },
        "optimizer_api_supported": candidate,
        "phase": "fresh",
        "cohort": "local",
        "pipeline_elapsed_s": elapsed,
        "plan": {
            "optimizer_operator_count": 1 if candidate else 0,
            "exchange_operator_names": [] if candidate else ["hashshuffle"],
        },
    }


def _cloud_results() -> dict[str, list[dict[str, object]]]:
    results = {"stock": [], "candidate": []}
    clock = 1_000_000_000
    for cohort, order in run_cloud.COHORTS:
        for arm_ordinal, version in enumerate(order):
            for trial in range(4):
                result = _result(version, 100.0 if version == "stock" else 10.0)
                result["dependencies"] = {
                    name: "same"
                    for name in (
                        "boto3",
                        "botocore",
                        "cudf",
                        "cupy",
                        "kvikio",
                        "pyarrow",
                        "rmm",
                    )
                }
                result.update(
                    label=f"{cohort}-{version}-{trial}",
                    cohort=cohort,
                    phase="cold" if trial == 0 else "warm",
                    trial_index=trial,
                    started_at_unix_ns=clock,
                    completed_at_unix_ns=clock + 100,
                    runtime={
                        "ray_commit": "s" * 40 if version == "stock" else "c" * 40,
                        "ray_wheel_sha256": "1" * 64
                        if version == "stock"
                        else "2" * 64,
                    },
                    orchestrator={
                        "arm_ordinal": arm_ordinal,
                        "started_at_unix_ns": clock,
                        "completed_at_unix_ns": clock + 100,
                    },
                )
                clock += 1_000
                results[version].append(result)
    return results


class BenchmarkTest(unittest.TestCase):
    def test_capability_detection_is_named_not_version_based(self):
        self.assertEqual(pipeline.optimizer_kwargs(_RayData, _stock_map_groups), {})
        kwargs = pipeline.optimizer_kwargs(_RayData, _candidate_map_groups)
        config = kwargs[pipeline.OPT_IN_PARAMETER]
        self.assertIs(
            config.kwargs["partition_fn"], workload.build_sequences_partition_gpu
        )
        self.assertEqual(config.kwargs["shuffle_bytes_per_input_row"], 42.0)
        self.assertEqual(config.kwargs["peak_gpu_bytes_per_input_row"], 512.0)
        self.assertEqual(config.kwargs["gpu_memory_bytes"], 24 * 1024**3)

    def test_workload_has_no_hidden_ray_contract_attributes(self):
        self.assertFalse(
            any(
                name.startswith("__ray_data_")
                for name in vars(workload.OptimalCudfTokenizer)
            )
        )
        self.assertFalse(
            any(
                name.startswith("__ray_data_")
                for name in vars(workload.build_sequences_gpu)
            )
        )

    def test_cpu_sequence_reference(self):
        rows = np.arange(36, dtype=np.uint16).reshape(3, 12)
        output = workload.build_sequences_reference(
            rows, np.array([3, 1, 2]), sequence_length=40, chunk_size=2
        )
        self.assertEqual(output.shape, (2, 40))
        self.assertEqual(output.dtype, np.uint16)
        self.assertEqual(output[0, 0], workload.BOS_TOKEN_ID)

    def test_input_identity_ignores_non_parquet_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "part.parquet").write_bytes(b"parquet")
            (root / "_SUCCESS").write_text("")
            identity = pipeline.input_identity(str(root))
            self.assertEqual(len(identity), 1)
            self.assertTrue(identity[0]["path"].endswith("part.parquet"))

    def test_plan_evidence_recognizes_stable_operator_name(self):
        class Operator:
            operator_name = "ParquetCudfShuffleElision"

        class Summary:
            operators_stats = [Operator()]
            parents = []

        class Dataset:
            @staticmethod
            def get_stats_summary():
                return Summary()

        evidence = pipeline.plan_evidence(Dataset(), "")
        self.assertEqual(evidence["optimizer_operator_count"], 1)
        self.assertEqual(evidence["exchange_operator_names"], [])

    def test_pair_validation_checks_plans_and_outputs(self):
        summary = run_pair.validate_and_summarize(
            {
                "stock": [_result("stock", 80.0), _result("stock", 82.0)],
                "candidate": [
                    _result("candidate", 10.0),
                    _result("candidate", 11.0),
                ],
            }
        )
        self.assertTrue(summary["validated"])
        self.assertGreater(summary["pipeline"]["speedup"], 7.0)

    def test_pair_validation_rejects_semantic_drift(self):
        stock = _result("stock", 80.0)
        candidate = _result("candidate", 10.0)
        candidate["semantic_configuration"] = {"input": "different"}
        with self.assertRaisesRegex(AssertionError, "semantic configurations differ"):
            run_pair.validate_and_summarize(
                {"stock": [stock], "candidate": [candidate]}
            )

    def test_pair_validation_records_batch_only_stock_fallback(self):
        stock = _result("stock", 80.0)
        candidate = _result("candidate", 10.0)
        stock["semantic_configuration"]["batch_size"] = 524_288
        summary = run_pair.validate_and_summarize(
            {"stock": [stock], "candidate": [candidate]}
        )
        self.assertEqual(
            summary["semantic_configurations"]["stock"]["batch_size"], 524_288
        )
        self.assertEqual(
            summary["semantic_configurations"]["candidate"]["batch_size"],
            1_048_576,
        )

    def test_pair_validation_rejects_noncanonical_output(self):
        for field, value, message in (
            ("rows", run_pair.EXPECTED_OUTPUT_ROWS - 1, "expected 1229748"),
            ("sha256", "wrong", "canonical logical digest"),
        ):
            stock = _result("stock", 80.0)
            candidate = _result("candidate", 10.0)
            stock["logical_digest"][field] = value
            candidate["logical_digest"][field] = value
            with self.assertRaisesRegex(AssertionError, message):
                run_pair.validate_and_summarize(
                    {"stock": [stock], "candidate": [candidate]}
                )

    def test_promote_keeps_only_current(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / "current"
            destination.mkdir()
            (destination / "old.json").write_text("{}")
            stage = root / ".current-staging-1"
            stage.mkdir()
            (stage / "summary.json").write_text(json.dumps({"new": True}))
            run_pair._promote(stage, destination)
            self.assertEqual(
                json.loads((destination / "summary.json").read_text()), {"new": True}
            )
            self.assertEqual(sorted(path.name for path in root.iterdir()), ["current"])

    def test_short_ray_temp_uses_and_removes_a_symlink(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / ("long-runtime-path-" * 5)
            with run_pair._short_ray_temp(target) as link:
                parent = link.parent
                self.assertTrue(link.is_symlink())
                self.assertEqual(link.resolve(), target.resolve())
                self.assertNotEqual(link.absolute(), target.resolve())
                self.assertLess(len(str(link / "session" / "sockets" / "raylet")), 107)
            self.assertFalse(parent.exists())

    def test_elapsed_to_marker_excludes_later_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / "write-complete"
            started_at_unix_ns = time.time_ns() - 1_000_000_000
            marker.touch()
            elapsed = run_pair._elapsed_to_marker(started_at_unix_ns, marker)
            self.assertGreater(elapsed, 0)
            with self.assertRaisesRegex(RuntimeError, "did not record"):
                run_pair._elapsed_to_marker(started_at_unix_ns, marker.parent / "none")

    def test_local_acceptance_gates_pass_and_fail(self):
        passing = {
            "pipeline": {
                "seconds": {"stock": {"median": 123.0}, "candidate": {"median": 16.0}},
                "speedup": 7.5,
            },
            "process_end_to_end": {
                "seconds": {"stock": {"median": 128.0}, "candidate": {"median": 21.0}},
                "speedup": 6.0,
            },
        }
        run_pair.assert_local_acceptance(passing)
        for path, value in (
            (("pipeline", "seconds", "candidate", "median"), 16.5),
            (("process_end_to_end", "seconds", "candidate", "median"), 22.0),
            (("pipeline", "speedup"), 7.3),
            (("process_end_to_end", "speedup"), 5.7),
        ):
            failing = json.loads(json.dumps(passing))
            target = failing
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = value
            with self.assertRaises(AssertionError):
                run_pair.assert_local_acceptance(failing)

    def test_cloud_acceptance_gates_pass_and_fail(self):
        passing = {
            "phases": {"cold": {"speedup": 5.0}, "warm": {"speedup": 6.0}},
            "cohort_phases": {
                cohort: {
                    "cold": {"speedup": 5.0},
                    "warm": {"speedup": 6.0},
                }
                for cohort in ("stock-first", "candidate-first")
            },
        }
        run_pair.assert_cloud_acceptance(passing)
        for phase in ("cold", "warm"):
            failing = json.loads(json.dumps(passing))
            failing["phases"][phase]["speedup"] = 4.99
            with self.assertRaisesRegex(AssertionError, phase):
                run_pair.assert_cloud_acceptance(failing)
        failing = json.loads(json.dumps(passing))
        failing["cohort_phases"]["stock-first"]["cold"]["speedup"] = 4.99
        with self.assertRaisesRegex(AssertionError, "stock-first cold"):
            run_pair.assert_cloud_acceptance(failing)

    def test_cloud_layout_proves_reversed_order_and_wheel_identity(self):
        results = _cloud_results()
        run_pair._validate_cloud_layout(results)
        candidate_completed = max(
            result["orchestrator"]["completed_at_unix_ns"]
            for result in results["candidate"]
            if result["cohort"] == "candidate-first"
        )
        results["stock"][4]["orchestrator"]["started_at_unix_ns"] = (
            candidate_completed - 50
        )
        results["stock"][4]["orchestrator"]["completed_at_unix_ns"] = (
            candidate_completed + 50
        )
        with self.assertRaisesRegex(AssertionError, "candidate-first"):
            run_pair._validate_cloud_layout(results)

    def test_cloud_summary_keeps_phase_by_cohort(self):
        summary = run_pair.validate_and_summarize(_cloud_results())
        self.assertEqual(
            summary["cohort_phases"]["stock-first"]["warm"]["speedup"], 10.0
        )
        run_pair.assert_cloud_acceptance(summary)

    def test_cluster_template_uses_one_explicit_cloud_requirements_file(self):
        cluster = Path("cluster.yaml").read_text()
        self.assertIn("environment/cloud-py311.requirements.txt", cluster)
        self.assertNotIn("cudf-cu12==", cluster)
        requirements = Path("environment/cloud-py311.requirements.txt").read_text()
        self.assertIn("cudf-cu12==25.10.0", requirements)
        self.assertIn("kvikio-cu12==25.10.0", requirements)

    def test_cloud_runner_rejects_cross_revision_overlay_wheel(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            wheel = root / "ray-cp311.whl"
            wheel.write_bytes(b"wheel")
            (root / "overlay-report.json").write_text(
                json.dumps({"base_commit": "old", "head_commit": "new"})
            )
            with self.assertRaisesRegex(ValueError, "Python overlay"):
                run_cloud._reject_overlay_wheel(wheel)

    def test_cloud_mount_contains_only_runtime_files(self):
        self.assertTrue(
            run_cloud.REMOTE_RESULTS.startswith(run_cloud.REMOTE_ROOT + "/")
        )
        with tempfile.TemporaryDirectory() as directory:
            destination = run_cloud._stage_benchmark_source(Path(directory) / "mount")
            files = sorted(
                str(path.relative_to(destination))
                for path in destination.rglob("*")
                if path.is_file()
            )
            self.assertEqual(files, sorted(run_cloud.BENCHMARK_FILES))


if __name__ == "__main__":
    unittest.main()
