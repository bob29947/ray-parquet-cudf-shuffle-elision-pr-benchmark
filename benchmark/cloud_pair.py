"""Fail-closed comparison gates for the four-node cloud benchmark."""

from __future__ import annotations

import hashlib
import json
import statistics
from pathlib import Path
from typing import Mapping, Sequence

from .plan_evidence import assert_control_plan, assert_fast_plan
from .provenance import stable_digest


VERSIONS = ("base", "optimized")
EXPECTED_PHASES = ("cold", "warm", "warm", "warm")
DEFAULT_EXPECTED_INPUT_ROWS = 191_957_576
DEFAULT_EXPECTED_OUTPUT_ROWS = 614_874


def application_argv(
    app: str | Path,
    *,
    input_uri: str,
    shuffle: str = "hash",
    actors: int = 4,
    num_partitions: int = 4,
    batch_size: int = 2_097_152,
    compression: str = "zstd",
    compression_level: int = 1,
    expected_input_rows: int = DEFAULT_EXPECTED_INPUT_ROWS,
    expected_output_rows: int = DEFAULT_EXPECTED_OUTPUT_ROWS,
) -> list[str]:
    if shuffle not in {"hash", "gpu"}:
        raise ValueError(f"unsupported shuffle: {shuffle}")
    if actors != 4:
        raise ValueError("the canonical cloud benchmark requires four actors")
    if num_partitions < actors or num_partitions % actors:
        raise ValueError("num_partitions must be a multiple of actors")
    if expected_input_rows < 1 or expected_output_rows < 1:
        raise ValueError("expected input and output row counts must be positive")
    return [
        str(app),
        "--input-uri",
        input_uri.rstrip("/"),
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
        "--cluster-nodes",
        "4",
        "--cluster-cpus",
        "64",
        "--cluster-gpus",
        "4",
        "--compression",
        compression,
        "--compression-level",
        str(compression_level),
        "--expected-input-rows",
        str(expected_input_rows),
        "--expected-output-rows",
        str(expected_output_rows),
    ]


def argv_sha256(argv: Sequence[str]) -> str:
    return hashlib.sha256(
        json.dumps(list(argv), separators=(",", ":")).encode()
    ).hexdigest()


def _measurement_times(result: Mapping[str, object]) -> tuple[float, list[float]]:
    records = result.get("measurements")
    if not isinstance(records, list) or len(records) != 4:
        raise AssertionError("each arm must contain one cold and three warm records")
    phases = tuple(str(record.get("phase")) for record in records)
    if phases != EXPECTED_PHASES:
        raise AssertionError(f"unexpected phase order: {phases}")
    cold = float(records[0]["pipeline_elapsed_s"])
    warm = [float(record["pipeline_elapsed_s"]) for record in records[1:]]
    if cold <= 0 or any(value <= 0 for value in warm):
        raise AssertionError("pipeline measurements must be positive")
    return cold, warm


def _distribution(values: Sequence[float]) -> dict[str, float]:
    return {
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
    }


def _logical_identity(record: Mapping[str, object]) -> tuple[object, ...]:
    digest = record.get("logical_digest")
    if not isinstance(digest, Mapping):
        raise AssertionError("measurement has no canonical logical digest")
    return (
        digest.get("algorithm"),
        int(digest.get("rows", -1)),
        digest.get("sha256"),
        tuple(digest.get("shape", ())),
        digest.get("dtype"),
    )


def _dependency_identity(result: Mapping[str, object]) -> str:
    inventory = result["cluster_inventory"]
    probes = inventory["node_probes"]
    identities = [
        {
            "python_version": probe["python_version"],
            "dependencies": probe["dependencies"],
            "non_ray_distributions": probe["non_ray_distributions"],
        }
        for probe in probes
    ]
    if any(identity != identities[0] for identity in identities[1:]):
        raise AssertionError("dependencies differ across nodes in one arm")
    return stable_digest(identities[0])


def compare_pair(
    base: Mapping[str, object],
    optimized: Mapping[str, object],
    *,
    expected_base_commit: str,
    expected_optimized_commit: str,
    expected_base_wheel_sha256: str,
    expected_optimized_wheel_sha256: str,
) -> dict[str, object]:
    """Validate a paired run and return its cold/warm timing summary."""

    results = {"base": base, "optimized": optimized}
    for version, result in results.items():
        if result.get("status") != "success":
            raise AssertionError(f"{version} arm did not succeed")

    equal_fields = (
        "application_source_sha256",
        "application_contract_sha256",
        "application_bundle_sha256",
        "application_argv_sha256",
        "semantic_configuration_sha256",
        "semantic_configuration",
        "output_root",
        "input_inventory_sha256",
        "input_object_identity_before_sha256",
    )
    for field in equal_fields:
        if base.get(field) != optimized.get(field):
            raise AssertionError(f"paired arms differ in {field}")

    expected_ray = {
        "base": (expected_base_commit, expected_base_wheel_sha256),
        "optimized": (expected_optimized_commit, expected_optimized_wheel_sha256),
    }
    for version, result in results.items():
        commit, wheel_sha256 = expected_ray[version]
        identity = result["ray_identity"]
        if str(identity.get("commit", "")).lower() != commit.lower():
            raise AssertionError(f"{version} Ray commit is not the requested commit")
        if str(result.get("ray_wheel_sha256", "")).lower() != wheel_sha256.lower():
            raise AssertionError(f"{version} Ray wheel hash is not the supplied wheel")

    if _dependency_identity(base) != _dependency_identity(optimized):
        raise AssertionError("paired arms have different non-Ray dependencies")
    if (
        base["cluster_inventory"]["shape_sha256"]
        != optimized["cluster_inventory"]["shape_sha256"]
    ):
        raise AssertionError("paired arms have different cluster hardware shapes")

    all_records = [
        record
        for result in results.values()
        for record in result["measurements"]
    ]
    logical_identities = {_logical_identity(record) for record in all_records}
    if len(logical_identities) != 1:
        raise AssertionError("cold/warm or base/optimized logical outputs differ")

    configuration = base["semantic_configuration"]
    shuffle = str(configuration["shuffle"])
    partitions = int(configuration["num_partitions"])
    for record in base["measurements"]:
        assert_control_plan(record["physical_plan_evidence"], shuffle)
    for record in optimized["measurements"]:
        assert_fast_plan(record["physical_plan_evidence"], partitions)

    base_cold, base_warm = _measurement_times(base)
    optimized_cold, optimized_warm = _measurement_times(optimized)
    base_process_cold = float(base["cold_process_end_to_end_s"])
    optimized_process_cold = float(optimized["cold_process_end_to_end_s"])
    if base_process_cold <= 0 or optimized_process_cold <= 0:
        raise AssertionError("cold process end-to-end measurements must be positive")
    base_warm_distribution = _distribution(base_warm)
    optimized_warm_distribution = _distribution(optimized_warm)
    return {
        "schema_version": 1,
        "status": "success",
        "same_application_source": True,
        "same_application_argv": True,
        "same_semantic_configuration": True,
        "same_non_ray_dependencies": True,
        "same_cluster_hardware_shape": True,
        "same_input_inventory": True,
        "same_logical_output": True,
        "base": {
            "ray_commit": expected_base_commit,
            "ray_wheel_sha256": expected_base_wheel_sha256,
            "cold_pipeline_elapsed_s": base_cold,
            "cold_process_end_to_end_s": base_process_cold,
            "warm_pipeline_elapsed_s": base_warm_distribution,
        },
        "optimized": {
            "ray_commit": expected_optimized_commit,
            "ray_wheel_sha256": expected_optimized_wheel_sha256,
            "cold_pipeline_elapsed_s": optimized_cold,
            "cold_process_end_to_end_s": optimized_process_cold,
            "warm_pipeline_elapsed_s": optimized_warm_distribution,
        },
        "speedup": {
            "cold": base_cold / optimized_cold,
            "cold_process_end_to_end": base_process_cold / optimized_process_cold,
            "warm_median": (
                base_warm_distribution["median"]
                / optimized_warm_distribution["median"]
            ),
        },
        "logical_output": {
            "algorithm": next(iter(logical_identities))[0],
            "rows": next(iter(logical_identities))[1],
            "sha256": next(iter(logical_identities))[2],
        },
    }
