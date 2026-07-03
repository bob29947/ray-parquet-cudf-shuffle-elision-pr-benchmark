import unittest

from benchmark.cloud_pair import application_argv, argv_sha256, compare_pair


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


def _result(version, times):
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
    return {
        "status": "success",
        "application_source_sha256": "source",
        "application_contract_sha256": "contract",
        "application_bundle_sha256": "bundle",
        "application_argv_sha256": "argv",
        "semantic_configuration_sha256": "config",
        "semantic_configuration": {"shuffle": "hash", "num_partitions": 4},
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
        with self.assertRaisesRegex(AssertionError, "application_argv_sha256"):
            compare_pair(
                base,
                optimized,
                expected_base_commit=BASE_COMMIT,
                expected_optimized_commit=OPTIMIZED_COMMIT,
                expected_base_wheel_sha256=BASE_WHEEL,
                expected_optimized_wheel_sha256=OPTIMIZED_WHEEL,
            )


if __name__ == "__main__":
    unittest.main()
