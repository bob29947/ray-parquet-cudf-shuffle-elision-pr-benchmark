from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import pipeline
import run_cloud
import run_pair
import summarize_slope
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
            "algorithm": "sha256-sorted-row-sha256-v1",
            "dtype": "uint16",
            "rows": run_pair.EXPECTED_OUTPUT_ROWS,
            "sha256": run_pair.EXPECTED_OUTPUT_SHA256,
            "shape": [4096],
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


def _cold_cloud_results() -> dict[str, list[dict[str, object]]]:
    results = _cloud_results()
    return {name: [values[0]] for name, values in results.items()}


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
                for cohort in ("stock-first",)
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

    def test_cloud_layout_proves_stock_first_order_and_wheel_identity(self):
        results = _cloud_results()
        run_pair._validate_cloud_layout(results)
        stock_completed = max(
            result["orchestrator"]["completed_at_unix_ns"]
            for result in results["stock"]
        )
        results["candidate"][0]["orchestrator"]["started_at_unix_ns"] = (
            stock_completed - 50
        )
        results["candidate"][0]["orchestrator"]["completed_at_unix_ns"] = (
            stock_completed + 50
        )
        with self.assertRaisesRegex(AssertionError, "stock-first"):
            run_pair._validate_cloud_layout(results)

    def test_cloud_summary_keeps_phase_by_cohort(self):
        summary = run_pair.validate_and_summarize(_cloud_results())
        self.assertEqual(
            summary["cohort_phases"]["stock-first"]["warm"]["speedup"], 10.0
        )
        run_pair.assert_cloud_acceptance(summary)

    def test_cold_cloud_layout_and_dynamic_output_contract(self):
        results = _cold_cloud_results()
        for values in results.values():
            values[0]["logical_digest"] = {
                "algorithm": "sha256-sorted-row-sha256-v1",
                "dtype": "uint16",
                "rows": 1_844_622,
                "sha256": "a" * 64,
                "shape": [4096],
            }
        run_pair._validate_cloud_layout(results, cold_only=True)
        summary = run_pair.validate_and_summarize(
            results,
            expected_output_rows=1_844_622,
            expected_output_sha256=None,
        )
        self.assertFalse(summary["output_validation"]["expected_sha256_enforced"])
        with self.assertRaisesRegex(AssertionError, "canonical logical digest"):
            run_pair.validate_and_summarize(
                results,
                expected_output_rows=1_844_622,
                expected_output_sha256="b" * 64,
            )
        results["candidate"][0]["phase"] = "warm"
        with self.assertRaisesRegex(AssertionError, "phases"):
            run_pair._validate_cloud_layout(results, cold_only=True)

    def test_cold_compare_parser_requires_scaled_row_contract(self):
        with self.assertRaises(SystemExit):
            run_pair.parse_args(
                [
                    "compare",
                    "--cold-only",
                    "--stock-result",
                    "stock.json",
                    "--candidate-result",
                    "candidate.json",
                ]
            )
        args = run_pair.parse_args(
            [
                "compare",
                "--cold-only",
                "--expected-output-rows",
                "1844622",
                "--stock-result",
                "stock.json",
                "--candidate-result",
                "candidate.json",
            ]
        )
        self.assertTrue(args.cold_only)
        self.assertIsNone(args.expected_output_sha256)

    def test_cloud_command_forwards_partitions_and_matches_only_known_error(self):
        command = run_cloud._pipeline_command(
            input_uri="s3://bucket/input",
            output_uri="s3://bucket/output",
            result_path="/tmp/result.json",
            label="cold",
            phase="cold",
            cohort="stock-first",
            trial=0,
            commit="a" * 40,
            wheel_sha256="b" * 64,
            batch_size=1_048_576,
            num_partitions=12,
        )
        self.assertIn("--num-partitions 12", command)
        known = " ".join(
            (
                "MapBatches(OptimalCudfTokenizer)",
                "cudf.DataFrame.from_arrow",
                "cudaErrorInvalidValue",
            )
        )
        self.assertTrue(run_cloud._is_stock_cuda_read_error(known))
        self.assertFalse(run_cloud._is_stock_cuda_read_error("cudaErrorInvalidValue"))
        with self.assertRaisesRegex(ValueError, "unsafe cluster name"):
            run_cloud._terminate_cluster_backstop("unrelated-cluster")

    def test_cloud_command_retains_partial_log_when_interrupted(self):
        with tempfile.TemporaryDirectory() as directory:
            log_path = Path(directory) / "command.log"

            def interrupt(_argv, **kwargs):
                kwargs["stdout"].write("partial cloud command output\n")
                kwargs["stdout"].flush()
                raise KeyboardInterrupt

            with mock.patch.object(
                run_cloud.subprocess, "run", side_effect=interrupt
            ):
                with self.assertRaises(KeyboardInterrupt):
                    run_cloud._run(
                        ["cloud-command"], log_path=log_path, timeout_seconds=1
                    )
            self.assertEqual(
                log_path.read_text(), "partial cloud command output\n"
            )

    def test_teardown_backstop_reaps_instances_that_appear_late(self):
        def response(*instance_ids):
            if not instance_ids:
                return {"Reservations": []}
            return {
                "Reservations": [
                    {
                        "Instances": [
                            {"InstanceId": instance_id}
                            for instance_id in instance_ids
                        ]
                    }
                ]
            }

        client = mock.Mock()
        client.describe_instances.side_effect = [
            response("i-initial"),
            response(),
            response("i-late"),
            response(),
            response(),
            response(),
        ]
        evidence = run_cloud._terminate_cluster_backstop(
            "ray-elision-unit-late-instance",
            timeout_seconds=60,
            poll_interval_seconds=1,
            stable_empty_observations=3,
            _client=client,
            _sleep=lambda _: None,
            _monotonic=lambda: 0.0,
        )
        self.assertEqual(
            client.terminate_instances.call_args_list,
            [
                mock.call(InstanceIds=["i-initial"]),
                mock.call(InstanceIds=["i-late"]),
            ],
        )
        self.assertEqual(
            evidence["terminated_instance_ids"], ["i-initial", "i-late"]
        )
        self.assertEqual(evidence["stable_empty_observations"], 3)

    def test_launch_arm_marks_teardown_failure_as_failed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "cluster.yaml"
            config.write_text("cluster")
            attempt_root = root / "attempt"

            def fake_run(command, **_kwargs):
                words = [str(item) for item in command]
                if "rsync-down" in words:
                    destination = Path(words[-1])
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    if words[-2].endswith("preflight.json"):
                        destination.write_text(
                            json.dumps(
                                {
                                    "status": "success",
                                    "nodes": [{"node": index} for index in range(4)],
                                }
                            )
                        )
                    else:
                        destination.write_text("{}")
                return mock.Mock(returncode=0, stdout="")

            with (
                mock.patch.object(run_cloud, "_run", side_effect=fake_run),
                mock.patch.object(
                    run_cloud,
                    "_terminate_cluster_backstop",
                    side_effect=RuntimeError("termination waiter failed"),
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "could not prove teardown"):
                    run_cloud._launch_arm(
                        ray_cli=Path("ray"),
                        config=config,
                        cluster_name="ray-elision-unit-teardown",
                        cohort="stock-first",
                        arm="stock",
                        arm_ordinal=0,
                        attempt_index=0,
                        input_uri="s3://bucket/input.parquet",
                        output_root="s3://bucket/output/run",
                        commit="s" * 40,
                        wheel_sha256="1" * 64,
                        batch_size=1_048_576,
                        num_partitions=12,
                        cold_only=True,
                        attempt_root=attempt_root,
                    )
            attempt = json.loads((attempt_root / "attempt.json").read_text())
            self.assertEqual(attempt["status"], "failed")
            self.assertIn("could not prove teardown", attempt["teardown_error"])
            self.assertNotEqual(attempt.get("status"), "success")

    def test_cloud_publication_requires_verified_output_cleanup(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pair_root = root / "validated-pair"
            pair_root.mkdir()
            (pair_root / "summary.json").write_text("{}")
            destination = root / "destination"
            destination.mkdir()
            (destination / "old.json").write_text("{}")
            plan = root / "plan.json"
            plan.write_text("{}")
            attempts = root / "attempts"
            attempts.mkdir()
            preflight = root / "preflight.json"
            preflight.write_text("{}")
            with (
                mock.patch.object(
                    run_cloud,
                    "_delete_s3_prefix",
                    side_effect=RuntimeError("cleanup failed"),
                ),
                mock.patch.object(run_pair, "_promote") as promote,
            ):
                with self.assertRaisesRegex(RuntimeError, "cleanup failed"):
                    run_cloud._publish_validated_cloud_evidence(
                        pair_root,
                        destination,
                        run_output="s3://bucket/output/run",
                        cloud_manifest={"run_id": "unit"},
                        plan_path=plan,
                        attempts_path=attempts,
                        preflights=[("stock-first", "stock", preflight)],
                    )
            promote.assert_not_called()
            self.assertTrue((destination / "old.json").exists())
            self.assertFalse((pair_root / "cloud-manifest.json").exists())

    def test_candidate_only_failure_summary_uses_durable_relative_result(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stage = root / "stage"
            result_path = stage / "attempts" / "candidate-a0" / "0.json"
            result_path.parent.mkdir(parents=True)
            result = _result("candidate", 10.0)
            result["runtime"] = {"ray_commit": "c" * 40}
            result_path.write_text(json.dumps(result))
            relative_result = result_path.relative_to(stage).as_posix()
            partial = run_cloud._candidate_partial_summary(
                result_path,
                expected_rows=run_pair.EXPECTED_OUTPUT_ROWS,
                expected_sha256=run_pair.EXPECTED_OUTPUT_SHA256,
                result_reference=relative_result,
            )
            (stage / "partial-summary.json").write_text(json.dumps(partial))
            failure_root = run_cloud._preserve_failed_run(
                stage, root / "artifacts", "unit"
            )
            retained = json.loads((failure_root / "partial-summary.json").read_text())
            self.assertEqual(retained["result"], relative_result)
            self.assertTrue((failure_root / retained["result"]).exists())

    def test_cloud_runner_retries_known_stock_failure_on_fresh_attempt(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stock_wheel = root / "stock-cp311.whl"
            candidate_wheel = root / "candidate-cp311.whl"
            stock_wheel.write_bytes(b"stock")
            candidate_wheel.write_bytes(b"candidate")
            cluster_template = Path(run_cloud.ROOT) / "cluster.yaml"
            launched = []

            def fake_stage(destination):
                destination.mkdir(parents=True)
                return destination

            def fake_launch(**kwargs):
                launched.append(
                    (
                        kwargs["arm"],
                        kwargs["attempt_index"],
                        kwargs["batch_size"],
                        kwargs["cluster_name"],
                    )
                )
                if kwargs["arm"] == "stock" and kwargs["attempt_index"] == 0:
                    output = " ".join(
                        (
                            "MapBatches(OptimalCudfTokenizer)",
                            "cudf.DataFrame.from_arrow",
                            "cudaErrorInvalidValue",
                        )
                    )
                    raise run_cloud.PipelineExecutionError(
                        1, root / "stock-primary.log", output
                    )
                result = root / f"{kwargs['arm']}-{kwargs['attempt_index']}.json"
                preflight = root / f"{kwargs['arm']}-{kwargs['attempt_index']}-pre.json"
                return [result], preflight

            argv = [
                "--stock-wheel",
                str(stock_wheel),
                "--candidate-wheel",
                str(candidate_wheel),
                "--stock-commit",
                "s" * 40,
                "--candidate-commit",
                "c" * 40,
                "--input",
                "s3://bucket/input.parquet",
                "--output-root",
                "s3://bucket/output",
                "--run-id",
                "unit-fallback",
                "--artifact-root",
                str(root / "artifact"),
                "--cluster-template",
                str(cluster_template),
                "--plan-path",
                str(root / "plan.json"),
                "--cold-only",
                "--num-partitions",
                "12",
                "--expected-output-rows",
                "1844622",
                "--stock-batch-size",
                "1048576",
                "--stock-fallback-batch-size",
                "524288",
                "--candidate-batch-size",
                "2097152",
            ]
            with (
                mock.patch.object(run_cloud, "ROOT", root),
                mock.patch.object(run_cloud, "_delete_s3_prefix"),
                mock.patch.object(
                    run_cloud, "_stage_benchmark_source", side_effect=fake_stage
                ),
                mock.patch.object(run_cloud, "_launch_arm", side_effect=fake_launch),
                mock.patch.object(run_pair, "main", return_value=0),
                mock.patch.object(
                    run_cloud, "_publish_validated_cloud_evidence"
                ) as publish,
            ):
                self.assertEqual(run_cloud.main(argv), 0)
            self.assertEqual(
                [(arm, attempt, batch) for arm, attempt, batch, _ in launched],
                [
                    ("stock", 0, 1_048_576),
                    ("stock", 1, 524_288),
                    ("candidate", 0, 2_097_152),
                ],
            )
            self.assertEqual(len({cluster for *_, cluster in launched}), 3)
            manifest = publish.call_args.kwargs["cloud_manifest"]
            self.assertTrue(manifest["fallback"]["used"])
            self.assertEqual(manifest["selected_batch_sizes"]["stock"], 524_288)

    def test_cloud_plan_only_has_no_cloud_mutation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stock = root / "stock-cp311.whl"
            candidate = root / "candidate-cp311.whl"
            stock.write_bytes(b"stock")
            candidate.write_bytes(b"candidate")
            plan = root / "plan.json"
            argv = [
                "--stock-wheel",
                str(stock),
                "--candidate-wheel",
                str(candidate),
                "--stock-commit",
                "s" * 40,
                "--candidate-commit",
                "c" * 40,
                "--input",
                "s3://bucket/input/file.parquet",
                "--output-root",
                "s3://bucket/output/prefix",
                "--run-id",
                "unit-plan-only",
                "--artifact-root",
                str(root / "artifacts"),
                "--cold-only",
                "--num-partitions",
                "12",
                "--expected-output-rows",
                "1844622",
                "--stock-fallback-batch-size",
                "524288",
                "--plan-only",
                "--plan-path",
                str(plan),
            ]
            with mock.patch.object(run_cloud, "_delete_s3_prefix") as delete:
                self.assertEqual(run_cloud.main(argv), 0)
            delete.assert_not_called()
            document = json.loads(plan.read_text())
            self.assertEqual(document["num_partitions"], 12)
            self.assertEqual(len(document["attempts"]), 3)
            self.assertFalse(
                (Path(run_cloud.ROOT) / ".cloud-run-unit-plan-only").exists()
            )

    def test_marginal_interval_and_batch_comparability(self):
        lower = {
            "copies": 3,
            "batch_sizes": {"stock": 1_048_576, "candidate": 2_097_152},
            "cold_pipeline_seconds": {"stock": 140.0, "candidate": 24.0},
        }
        upper = {
            "copies": 4,
            "batch_sizes": {"stock": 1_048_576, "candidate": 2_097_152},
            "cold_pipeline_seconds": {"stock": 170.0, "candidate": 27.0},
        }
        interval = summarize_slope._interval(lower, upper)
        self.assertTrue(interval["comparable"])
        self.assertEqual(interval["delta_seconds"]["stock"], 30.0)
        self.assertEqual(interval["marginal_speedup"], 10.0)
        upper["batch_sizes"]["stock"] = 524_288
        changed = summarize_slope._interval(lower, upper)
        self.assertFalse(changed["comparable"])
        self.assertIn("batch_size_changed", changed["reason"])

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
