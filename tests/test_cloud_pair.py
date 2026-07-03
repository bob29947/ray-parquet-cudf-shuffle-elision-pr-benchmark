import copy
import unittest

from benchmark.cloud_pair import (
    application_argv,
    argv_sha256,
    compare_pair,
    pair_comparison_contract,
)
from benchmark.provenance import stable_digest


BASE_COMMIT = "a" * 40
OPTIMIZED_COMMIT = "b" * 40
BASE_WHEEL = "c" * 64
OPTIMIZED_WHEEL = "d" * 64


def _evidence(version):
    if version == "base":
        return {
            "operator_names": ["Shuffle(key_columns=('User', 'Card'))"],
            "parquet_range_map_groups_plan": None,
        }
    return {
        "operator_names": ["ParquetRangeMapGroups(User, partitions=4)"],
        "parquet_range_map_groups_plan": {"selected": True, "num_partitions": 4},
    }


def _result(version, times, *, batch_size=2_097_152, zero_copy_batch=True):
    commit = BASE_COMMIT if version == "base" else OPTIMIZED_COMMIT
    wheel = BASE_WHEEL if version == "base" else OPTIMIZED_WHEEL
    phases = ("cold", "warm", "warm", "warm")
    records = []
    for ordinal, (phase, elapsed) in enumerate(zip(phases, times)):
        records.append(
            {
                "phase": phase,
                "ordinal": 0 if phase == "cold" else ordinal - 1,
                "pipeline_elapsed_s": elapsed,
                "physical_plan_evidence": _evidence(version),
                "logical_digest": {
                    "algorithm": "sha256-sorted-row-sha256-v1",
                    "rows": 614_874,
                    "sha256": "e" * 64,
                    "shape": [4096],
                    "dtype": "uint16",
                },
            }
        )
    argv = application_argv(
        "/home/ray/benchmark/cloud_benchmark_app.py",
        input_uri="s3://bucket/train.parquet",
        batch_size=batch_size,
        zero_copy_batch=zero_copy_batch,
    )
    configuration = {
        "input_uri": "s3://bucket/train.parquet",
        "projection": ["User", "Card", "Amount"],
        "shuffle": "hash",
        "actors": 4,
        "num_partitions": 4,
        "batch_size": batch_size,
        "zero_copy_batch": {
            "map_batches": zero_copy_batch,
            "map_groups": True,
        },
        "resources": {"cpus_per_worker": 1, "gpus_per_worker": 1},
        "callable_contract": {"merchant_hash_mode": "integer_mod"},
        "writer": {"format": "parquet", "compression": "zstd"},
    }
    return {
        "status": "success",
        "application_source_sha256": "source",
        "application_contract_sha256": "contract",
        "application_bundle_sha256": "bundle",
        "application_argv": argv,
        "application_argv_sha256": argv_sha256(argv),
        "semantic_configuration_sha256": stable_digest(configuration),
        "semantic_configuration": configuration,
        "output_root": "s3://bucket/output/cohort",
        "input_inventory_sha256": "input",
        "input_object_identity_before_sha256": "objects",
        "cold_process_end_to_end_s": times[0] + 5.0,
        "ray_identity": {"commit": commit},
        "ray_wheel_sha256": wheel,
        "cluster_inventory": {
            "shape_sha256": "shape",
            "node_probes": [
                {
                    "python_version": "3.11.9",
                    "dependencies": {"cudf": "25.10.0"},
                    "non_ray_distributions": [
                        {"name": "cudf-cu12", "version": "25.10.0"}
                    ],
                }
                for _ in range(4)
            ],
        },
        "measurements": records,
    }


class CloudPairTest(unittest.TestCase):
    def test_application_argv_is_operationally_version_neutral(self):
        argv = application_argv(
            "/home/ray/benchmark/cloud_benchmark_app.py",
            input_uri="s3://bucket/train.parquet/",
        )
        self.assertNotIn("base", argv)
        self.assertNotIn("optimized", argv)
        self.assertEqual(argv[2], "s3://bucket/train.parquet")
        self.assertEqual(
            argv[argv.index("--expected-input-rows") + 1], "191957576"
        )
        self.assertEqual(
            argv[argv.index("--expected-output-rows") + 1], "614874"
        )
        self.assertIn("--zero-copy-batch", argv)
        self.assertEqual(len(argv_sha256(argv)), 64)

    def test_application_argv_records_scaled_validation_contract(self):
        argv = application_argv(
            "/home/ray/benchmark/cloud_benchmark_app.py",
            input_uri="s3://bucket/steady-v3-x4",
            num_partitions=16,
            expected_input_rows=767_830_304,
            expected_output_rows=2_459_496,
        )
        self.assertEqual(argv[argv.index("--num-partitions") + 1], "16")
        self.assertEqual(
            argv[argv.index("--expected-input-rows") + 1], "767830304"
        )
        self.assertEqual(
            argv[argv.index("--expected-output-rows") + 1], "2459496"
        )
        with self.assertRaisesRegex(ValueError, "must be positive"):
            application_argv(
                "/home/ray/benchmark/cloud_benchmark_app.py",
                input_uri="s3://bucket/data",
                expected_input_rows=0,
            )

    def test_pair_reports_cold_and_three_run_warm_distribution(self):
        summary = compare_pair(
            _result("base", (100.0, 90.0, 80.0, 85.0)),
            _result("optimized", (10.0, 9.0, 8.0, 8.5)),
            expected_base_commit=BASE_COMMIT,
            expected_optimized_commit=OPTIMIZED_COMMIT,
            expected_base_wheel_sha256=BASE_WHEEL,
            expected_optimized_wheel_sha256=OPTIMIZED_WHEEL,
        )
        self.assertEqual(
            summary["speedup"],
            {
                "cold": 10.0,
                "cold_process_end_to_end": 7.0,
                "warm_median": 10.0,
            },
        )
        self.assertEqual(
            summary["base"]["warm_pipeline_elapsed_s"],
            {"median": 85.0, "min": 80.0, "max": 90.0},
        )

    def test_pair_rejects_application_or_logical_differences(self):
        base = _result("base", (100.0, 90.0, 80.0, 85.0))
        optimized = _result("optimized", (10.0, 9.0, 8.0, 8.5))
        optimized["application_argv_sha256"] = "different"
        with self.assertRaisesRegex(AssertionError, "argv hash"):
            compare_pair(
                base,
                optimized,
                expected_base_commit=BASE_COMMIT,
                expected_optimized_commit=OPTIMIZED_COMMIT,
                expected_base_wheel_sha256=BASE_WHEEL,
                expected_optimized_wheel_sha256=OPTIMIZED_WHEEL,
            )

    def test_stability_tuned_pair_allows_only_declared_tokenizer_settings(self):
        contract = pair_comparison_contract(
            mode="stability-tuned",
            base_batch_size=262_144,
            optimized_batch_size=2_097_152,
            base_zero_copy_batch=False,
            optimized_zero_copy_batch=True,
            rationale=(
                "Stock Ray exceeds stable GPU memory at the optimized batch size; "
                "use the largest independently stable tokenizer batch in each arm."
            ),
        )
        base = _result(
            "base",
            (100.0, 90.0, 80.0, 85.0),
            batch_size=262_144,
            zero_copy_batch=False,
        )
        optimized = _result(
            "optimized",
            (10.0, 9.0, 8.0, 8.5),
            batch_size=2_097_152,
            zero_copy_batch=True,
        )
        summary = compare_pair(
            base,
            optimized,
            expected_base_commit=BASE_COMMIT,
            expected_optimized_commit=OPTIMIZED_COMMIT,
            expected_base_wheel_sha256=BASE_WHEEL,
            expected_optimized_wheel_sha256=OPTIMIZED_WHEEL,
            comparison_contract=contract,
        )
        self.assertEqual(summary["comparison_mode"], "stability-tuned")
        self.assertFalse(summary["same_application_argv"])
        self.assertFalse(summary["same_semantic_configuration"])
        self.assertEqual(set(summary["application_argv_sha256"]), {"base", "optimized"})
        self.assertEqual(
            summary["semantic_configuration"]["base"]["batch_size"], 262_144
        )

    def test_stability_tuned_pair_rejects_every_undeclared_difference(self):
        contract = pair_comparison_contract(
            mode="stability-tuned",
            base_batch_size=262_144,
            optimized_batch_size=2_097_152,
            base_zero_copy_batch=True,
            optimized_zero_copy_batch=True,
            rationale="Use the largest stable batch independently measured per arm.",
        )
        base = _result("base", (100.0, 90.0, 80.0, 85.0), batch_size=262_144)
        optimized = _result("optimized", (10.0, 9.0, 8.0, 8.5), batch_size=2_097_152)
        optimized["semantic_configuration"]["writer"]["compression"] = "none"
        optimized["semantic_configuration_sha256"] = stable_digest(
            optimized["semantic_configuration"]
        )
        with self.assertRaisesRegex(AssertionError, "do not exactly match"):
            compare_pair(
                base,
                optimized,
                expected_base_commit=BASE_COMMIT,
                expected_optimized_commit=OPTIMIZED_COMMIT,
                expected_base_wheel_sha256=BASE_WHEEL,
                expected_optimized_wheel_sha256=OPTIMIZED_WHEEL,
                comparison_contract=contract,
            )

        optimized = _result("optimized", (10.0, 9.0, 8.0, 8.5), batch_size=2_097_152)
        argv = copy.copy(optimized["application_argv"])
        argv[argv.index("--compression") + 1] = "none"
        optimized["application_argv"] = argv
        optimized["application_argv_sha256"] = argv_sha256(argv)
        with self.assertRaisesRegex(AssertionError, "undeclared application argv"):
            compare_pair(
                base,
                optimized,
                expected_base_commit=BASE_COMMIT,
                expected_optimized_commit=OPTIMIZED_COMMIT,
                expected_base_wheel_sha256=BASE_WHEEL,
                expected_optimized_wheel_sha256=OPTIMIZED_WHEEL,
                comparison_contract=contract,
            )

    def test_stability_tuned_contract_requires_rationale_and_real_difference(self):
        with self.assertRaisesRegex(ValueError, "nonempty rationale"):
            pair_comparison_contract(
                mode="stability-tuned",
                base_batch_size=262_144,
                optimized_batch_size=2_097_152,
                base_zero_copy_batch=True,
                optimized_zero_copy_batch=True,
                rationale="  ",
            )
        with self.assertRaisesRegex(ValueError, "at least one"):
            pair_comparison_contract(
                mode="stability-tuned",
                base_batch_size=2_097_152,
                optimized_batch_size=2_097_152,
                base_zero_copy_batch=True,
                optimized_zero_copy_batch=True,
                rationale="A rationale cannot justify an identical configuration.",
            )


if __name__ == "__main__":
    unittest.main()
