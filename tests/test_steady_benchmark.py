import unittest

from run_steady_benchmark import parse_args, summarize_steady_results


def _plan(version, partitions):
    if version == "optimized":
        return {
            "source": "stats_summary",
            "operator_names": [f"ParquetRangeMapGroups(User, partitions={partitions})"],
            "parquet_range_map_groups_plan": {
                "selected": True,
                "num_partitions": partitions,
                "execution_backend": ("actor_pool" if partitions > 4 else "task_pool"),
                "worker_concurrency": 4,
                "actor_reuse_enabled": partitions > 4,
                "max_ranges_per_worker": (partitions + 3) // 4,
            },
        }
    return {
        "source": "stats_summary",
        "operator_names": ["Shuffle(key_columns=('User', 'Card'))"],
        "parquet_range_map_groups_plan": None,
    }


def _result(version, phase, ordinal, pipeline, end_to_end, partitions=8):
    return {
        "run_label": f"steady-hash-{phase}-{ordinal:02d}-{version}",
        "semantic_configuration": {
            "shuffle": "hash",
            "actors": 4,
            "num_partitions": partitions,
        },
        "application_source_sha256": "application",
        "application_contract_sha256": "contract",
        "application_argv_sha256": f"argv-{phase}",
        "semantic_configuration_sha256": "configuration",
        "input_inventory_sha256": "input",
        "input_manifest": {"num_rows": 1_000},
        "provenance": {
            "source_bundle_sha256": "source",
            "environment_fingerprint": "environment",
            "resource_fingerprint": "resources",
        },
        "measurements": [
            {
                "pipeline_elapsed_s": pipeline,
                "fresh_runtime_end_to_end_s": end_to_end,
                "physical_plan_evidence": _plan(version, partitions),
                "logical_digest": {
                    "algorithm": "test",
                    "rows": 5,
                    "sha256": "same",
                    "shape": [4096],
                    "row_bytes": 8192,
                    "dtype": "uint16",
                },
            }
        ],
    }


def _results(*, include_warm=False):
    results = []
    schedule = ("base", "optimized", "optimized", "base", "base", "optimized")
    phases = ("fresh", "warm") if include_warm else ("fresh",)
    for phase in phases:
        for ordinal, version in enumerate(schedule):
            pipeline = 100.0 if version == "base" else 10.0
            end_to_end = (
                (120.0 if version == "base" else 20.0) if phase == "fresh" else None
            )
            results.append(_result(version, phase, ordinal, pipeline, end_to_end))
    return results


class SteadyBenchmarkTest(unittest.TestCase):
    def test_parser_accepts_scaled_partition_multiple(self):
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
            "--input",
            "input",
            "--artifact-root",
            "artifacts",
        ]
        self.assertEqual(parse_args(required).num_partitions, 4)
        self.assertEqual(
            parse_args([*required, "--num-partitions", "8"]).num_partitions,
            8,
        )
        self.assertFalse(parse_args(required).include_warm)
        self.assertTrue(parse_args([*required, "--include-warm"]).include_warm)
        for invalid in (2, 6):
            with self.assertRaises(SystemExit):
                parse_args([*required, "--num-partitions", str(invalid)])

    def test_summary_reports_pipeline_e2e_throughput_and_speedup(self):
        summary = summarize_steady_results(_results(), repetitions=3)
        comparisons = summary["comparisons"]
        self.assertEqual(comparisons["scaled_pipeline"]["speedup"], 10.0)
        self.assertEqual(comparisons["fresh_runtime_end_to_end"]["speedup"], 6.0)
        self.assertNotIn("warm_pipeline", comparisons)
        self.assertEqual(
            comparisons["scaled_pipeline"]["base"]["input_rows_per_second"]["median"],
            10.0,
        )

    def test_summary_conditionally_reports_warm_pipeline(self):
        summary = summarize_steady_results(_results(include_warm=True), repetitions=3)
        self.assertEqual(summary["comparisons"]["warm_pipeline"]["speedup"], 10.0)

    def test_summary_rejects_plan_partition_mismatch(self):
        results = _results()
        optimized = next(
            result for result in results if result["run_label"].endswith("optimized")
        )
        optimized["measurements"][0]["physical_plan_evidence"] = _plan("optimized", 4)
        with self.assertRaisesRegex(AssertionError, "8"):
            summarize_steady_results(results, repetitions=3)

    def test_summary_rejects_application_argument_drift(self):
        results = _results()
        results[-1]["application_argv_sha256"] = "different"
        with self.assertRaisesRegex(AssertionError, "application_argv_sha256"):
            summarize_steady_results(results, repetitions=3)

    def test_summary_requires_scaled_actor_reuse(self):
        results = _results()
        optimized = next(
            result for result in results if result["run_label"].endswith("optimized")
        )
        plan = optimized["measurements"][0]["physical_plan_evidence"][
            "parquet_range_map_groups_plan"
        ]
        plan["actor_reuse_enabled"] = False
        with self.assertRaisesRegex(AssertionError, "actor reuse"):
            summarize_steady_results(results, repetitions=3)

    def test_summary_accepts_legacy_trial_id_fixture(self):
        results = _results()
        for result in results:
            result["trial_id"] = result.pop("run_label")
        summary = summarize_steady_results(results, repetitions=3)
        self.assertEqual(summary["comparisons"]["scaled_pipeline"]["speedup"], 10.0)

    def test_summary_prefers_real_run_label_over_legacy_trial_id(self):
        results = _results()
        for result in results:
            result["trial_id"] = "legacy-label-with-no-version"
        summary = summarize_steady_results(results, repetitions=3)
        self.assertEqual(summary["comparisons"]["scaled_pipeline"]["speedup"], 10.0)


if __name__ == "__main__":
    unittest.main()
