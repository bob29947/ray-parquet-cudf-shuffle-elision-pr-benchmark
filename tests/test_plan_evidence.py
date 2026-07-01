import unittest

from benchmark.plan_evidence import (
    assert_control_plan,
    assert_fast_plan,
    collect_plan_evidence,
    evidence_from_stats_summary,
    evidence_from_stats_text,
)


class _Operator:
    def __init__(self, name):
        self.operator_name = name


class _Summary:
    def __init__(self, names, *, extra=None, parents=None):
        self.operator_name = ""
        self.base_name = "test"
        self.operators_stats = [_Operator(name) for name in names]
        self.extra_metrics = extra or {}
        self.parents = parents or []


class PlanEvidenceTest(unittest.TestCase):
    def test_fused_name_may_describe_both_user_callables(self):
        evidence = {
            "operator_names": [
                "ParquetRangeMapGroups(OptimalCudfTokenizer -> build_sequences_gpu)"
            ],
            "parquet_range_map_groups_plan": {
                "selected": True,
                "num_partitions": 4,
            },
        }
        assert_fast_plan(evidence, 4)

    def test_fast_operator_name_without_parentheses_is_supported(self):
        evidence = {
            "operator_names": ["ParquetRangeMapGroups"],
            "parquet_range_map_groups_plan": {
                "selected": True,
                "num_partitions": 4,
            },
        }
        assert_fast_plan(evidence, 4)

    def test_structured_fast_plan_and_metrics(self):
        summary = _Summary(
            ["ParquetRangeMapGroups(User, partitions=4)"],
            extra={
                "parquet_range_map_groups_plan": {
                    "selected": True,
                    "num_partitions": 4,
                }
            },
        )
        evidence = evidence_from_stats_summary(summary)
        assert_fast_plan(evidence, 4)

    def test_fast_plan_rejects_hidden_shuffle(self):
        summary = _Summary(
            ["ParquetRangeMapGroups(User, partitions=4)", "Shuffle(key_columns=User)"],
            extra={"parquet_range_map_groups_plan": {"selected": True}},
        )
        with self.assertRaisesRegex(AssertionError, "exchange"):
            assert_fast_plan(evidence_from_stats_summary(summary), 4)

    def test_fast_plan_rejects_unfused_user_stage(self):
        summary = _Summary(
            [
                "ParquetRangeMapGroups(User, partitions=4)",
                "MapBatches(build_sequences_gpu)",
            ],
            extra={"parquet_range_map_groups_plan": {"selected": True}},
        )
        with self.assertRaisesRegex(AssertionError, "exchange"):
            assert_fast_plan(evidence_from_stats_summary(summary), 4)

    def test_control_plan_names_match_current_ray(self):
        assert_control_plan(
            evidence_from_stats_summary(_Summary(["Shuffle(key_columns=('User',))"])),
            "hash",
        )
        assert_control_plan(
            evidence_from_stats_summary(_Summary(["GPUShuffle(key_columns=('User',))"])),
            "gpu",
        )

    def test_text_fallback_extracts_executed_operator(self):
        evidence = evidence_from_stats_text(
            "Operator 0 ReadParquet: 1 tasks executed\n"
            "Operator 1 ParquetRangeMapGroups(User, partitions=4): 4 tasks executed\n"
        )
        self.assertEqual(evidence["source"], "stats_text_fallback")
        assert_fast_plan(evidence, 4)

    def test_collector_falls_back_when_stats_summary_api_is_absent(self):
        evidence = collect_plan_evidence(
            object(),
            "Operator 0 GPUShuffle(key_columns=('User',)): 4 tasks executed\n",
        )
        self.assertEqual(evidence["source"], "stats_text_fallback")
        assert_control_plan(evidence, "gpu")
