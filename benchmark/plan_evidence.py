"""Structured evidence for the physical operators that actually executed."""

from __future__ import annotations

import json
import re
from typing import Any, Iterable, Mapping


_OPERATOR_LINE = re.compile(
    r"^(?:\s*)(?:Operator|Suboperator)\s+\d+\s+(.+?):(?:\s|$)", re.MULTILINE
)


def _json_safe(value: object) -> object:
    return json.loads(json.dumps(value, default=str))


def _walk_summaries(summary: object) -> Iterable[object]:
    yield summary
    for parent in getattr(summary, "parents", ()) or ():
        yield from _walk_summaries(parent)


def _selected_fast_metrics(extra_metrics: object) -> dict[str, object] | None:
    if isinstance(extra_metrics, Mapping):
        direct = extra_metrics.get("parquet_range_map_groups_plan")
        if isinstance(direct, Mapping):
            return dict(direct)
        for value in extra_metrics.values():
            found = _selected_fast_metrics(value)
            if found is not None:
                return found
    elif isinstance(extra_metrics, (list, tuple)):
        for value in extra_metrics:
            found = _selected_fast_metrics(value)
            if found is not None:
                return found
    return None


def evidence_from_stats_summary(summary: object) -> dict[str, object]:
    operator_names: list[str] = []
    summaries: list[dict[str, object]] = []
    selected_metrics = None
    for item in _walk_summaries(summary):
        names = [
            str(getattr(operator, "operator_name"))
            for operator in (getattr(item, "operators_stats", ()) or ())
        ]
        operator_names.extend(names)
        extra = _json_safe(getattr(item, "extra_metrics", {}) or {})
        if selected_metrics is None:
            selected_metrics = _selected_fast_metrics(extra)
        summaries.append(
            {
                "base_name": str(getattr(item, "base_name", "")),
                "operator_names": names,
                "extra_metrics": extra,
            }
        )
    return {
        "source": "stats_summary",
        "operator_names": operator_names,
        "summaries": summaries,
        "parquet_range_map_groups_plan": selected_metrics,
    }


def evidence_from_stats_text(stats_text: str) -> dict[str, object]:
    names = [match.group(1).strip() for match in _OPERATOR_LINE.finditer(stats_text)]
    selected = None
    if any(_is_fast_operator_name(name) for name in names):
        # Old Ray stats APIs don't expose extra metrics structurally. Exact
        # executed operator identity is the strongest available fallback.
        selected = {"selected": True, "evidence": "executed_operator_name"}
    return {
        "source": "stats_text_fallback",
        "operator_names": names,
        "summaries": [],
        "parquet_range_map_groups_plan": selected,
    }


def collect_plan_evidence(dataset: object, stats_text: str) -> dict[str, object]:
    try:
        getter = getattr(dataset, "get_stats_summary")
        return evidence_from_stats_summary(getter())
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return evidence_from_stats_text(stats_text)


def _normalized_names(evidence: Mapping[str, object]) -> list[str]:
    return [str(name).lower() for name in evidence.get("operator_names", ())]


def _is_fast_operator_name(name: str) -> bool:
    normalized = name.strip().lower()
    return normalized == "parquetrangemapgroups" or normalized.startswith(
        "parquetrangemapgroups("
    )


def assert_control_plan(evidence: Mapping[str, object], shuffle: str) -> None:
    names = _normalized_names(evidence)
    has_fast = any(_is_fast_operator_name(name) for name in names)
    if has_fast:
        raise AssertionError("base control unexpectedly selected the range fast path")
    if shuffle == "hash":
        has_hash = any(
            "hashshuffle" in name
            or name.startswith("shuffle(")
            or "->shuffle(" in name
            for name in names
        )
        if not has_hash or any("gpushuffle" in name for name in names):
            raise AssertionError(
                f"base hash control did not execute CPU hash shuffle: {names}"
            )
    elif shuffle == "gpu":
        if not any("gpushuffle" in name for name in names):
            raise AssertionError(
                f"base GPU control did not execute GPU shuffle: {names}"
            )
        cpu_shuffle = [
            name
            for name in names
            if "hashshuffle" in name
            or ("shuffle" in name and "gpushuffle" not in name)
        ]
        if cpu_shuffle:
            raise AssertionError(
                f"base GPU control also executed CPU shuffle: {cpu_shuffle}"
            )
    else:
        raise ValueError(f"unknown shuffle control: {shuffle!r}")


def assert_fast_plan(evidence: Mapping[str, object], expected_partitions: int) -> None:
    names = _normalized_names(evidence)
    fast_names = [name for name in names if _is_fast_operator_name(name)]
    if len(fast_names) != 1:
        raise AssertionError(
            f"optimized run must execute exactly one range fast operator: {names}"
        )
    forbidden = []
    for name in names:
        is_fast = _is_fast_operator_name(name)
        if (
            "shuffle" in name
            or name == "sort"
            or name.startswith("sort(")
            or "->sort" in name
            or name == "repartition"
            or name.startswith("repartition(")
            or "->repartition" in name
            or ("optimalcudftokenizer" in name and not is_fast)
            or ("build_sequences_gpu" in name and not is_fast)
            or ("mapgroups" in name and not is_fast)
        ):
            forbidden.append(name)
    if forbidden:
        raise AssertionError(
            f"optimized fast path executed an exchange or unfused user stage: {forbidden}"
        )
    metrics = evidence.get("parquet_range_map_groups_plan")
    if not isinstance(metrics, Mapping) or metrics.get("selected") is not True:
        raise AssertionError("optimized stats do not prove fast-path selection")
    partitions = metrics.get("num_partitions")
    if partitions is not None and int(partitions) != expected_partitions:
        raise AssertionError(
            f"fast path used {partitions} partitions, expected {expected_partitions}"
        )
