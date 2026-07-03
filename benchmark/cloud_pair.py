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
PAIR_MODES = ("exact", "stability-tuned")
_TUNABLE_ARGV = ("--batch-size", "--zero-copy-batch/--no-zero-copy-batch")
_TUNABLE_CONFIG_PATHS = (
    "batch_size",
    "zero_copy_batch.map_batches",
)


def pair_comparison_contract(
    *,
    mode: str,
    base_batch_size: int,
    optimized_batch_size: int,
    base_zero_copy_batch: bool,
    optimized_zero_copy_batch: bool,
    rationale: str | None = None,
) -> dict[str, object]:
    """Build the fail-closed contract reviewed before either cloud arm runs."""

    if mode not in PAIR_MODES:
        raise ValueError(f"unsupported pair mode: {mode}")
    values = {
        "base": {
            "batch_size": base_batch_size,
            "tokenizer_zero_copy_batch": base_zero_copy_batch,
        },
        "optimized": {
            "batch_size": optimized_batch_size,
            "tokenizer_zero_copy_batch": optimized_zero_copy_batch,
        },
    }
    for version, arm in values.items():
        batch_size = arm["batch_size"]
        zero_copy = arm["tokenizer_zero_copy_batch"]
        if isinstance(batch_size, bool) or not isinstance(batch_size, int):
            raise ValueError(f"{version} batch_size must be an integer")
        if batch_size < 1:
            raise ValueError(f"{version} batch_size must be positive")
        if not isinstance(zero_copy, bool):
            raise ValueError(f"{version} tokenizer_zero_copy_batch must be boolean")

    normalized_rationale = (rationale or "").strip()
    if mode == "exact":
        if values["base"] != values["optimized"]:
            raise ValueError("exact mode requires identical per-arm tokenizer settings")
        if normalized_rationale:
            raise ValueError("exact mode does not accept a tuning rationale")
        allowed_argv: list[str] = []
        allowed_config: list[str] = []
    else:
        if not normalized_rationale:
            raise ValueError("stability-tuned mode requires a nonempty rationale")
        if values["base"] == values["optimized"]:
            raise ValueError(
                "stability-tuned mode requires at least one per-arm difference"
            )
        allowed_argv = list(_TUNABLE_ARGV)
        allowed_config = list(_TUNABLE_CONFIG_PATHS)

    return {
        "schema_version": 1,
        "mode": mode,
        "rationale": normalized_rationale or None,
        "allowed_differences": {
            "application_argv": allowed_argv,
            "semantic_configuration": allowed_config,
        },
        "arms": values,
    }


def application_argv(
    app: str | Path,
    *,
    input_uri: str,
    shuffle: str = "hash",
    actors: int = 4,
    num_partitions: int = 4,
    batch_size: int = 2_097_152,
    zero_copy_batch: bool = True,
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
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if not isinstance(zero_copy_batch, bool):
        raise ValueError("zero_copy_batch must be boolean")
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
        "--zero-copy-batch" if zero_copy_batch else "--no-zero-copy-batch",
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


def _validated_contract(
    comparison_contract: Mapping[str, object] | None,
) -> dict[str, object]:
    if comparison_contract is None:
        return {"mode": "exact"}
    if set(comparison_contract) != {
        "schema_version",
        "mode",
        "rationale",
        "allowed_differences",
        "arms",
    }:
        raise AssertionError("comparison contract has unexpected or missing fields")
    if comparison_contract.get("schema_version") != 1:
        raise AssertionError("unsupported comparison contract schema")
    mode = str(comparison_contract.get("mode"))
    arms = comparison_contract.get("arms")
    if not isinstance(arms, Mapping) or set(arms) != set(VERSIONS):
        raise AssertionError("comparison contract must declare both arms")
    for version in VERSIONS:
        arm = arms[version]
        if not isinstance(arm, Mapping) or set(arm) != {
            "batch_size",
            "tokenizer_zero_copy_batch",
        }:
            raise AssertionError(f"comparison contract has invalid {version} arm")
    try:
        canonical = pair_comparison_contract(
            mode=mode,
            base_batch_size=arms["base"]["batch_size"],
            optimized_batch_size=arms["optimized"]["batch_size"],
            base_zero_copy_batch=arms["base"]["tokenizer_zero_copy_batch"],
            optimized_zero_copy_batch=arms["optimized"]["tokenizer_zero_copy_batch"],
            rationale=comparison_contract.get("rationale"),
        )
    except (TypeError, ValueError) as error:
        raise AssertionError(f"invalid comparison contract: {error}") from error
    if dict(comparison_contract) != canonical:
        raise AssertionError("comparison contract is not canonical")
    return canonical


def _argv_tuning(argv: object) -> tuple[list[str], dict[str, object]]:
    if not isinstance(argv, list) or not all(isinstance(item, str) for item in argv):
        raise AssertionError("application_argv must be a list of strings")
    normalized: list[str] = []
    batch_size: int | None = None
    zero_copy_batch: bool | None = None
    index = 0
    while index < len(argv):
        item = argv[index]
        if item == "--batch-size":
            if batch_size is not None or index + 1 >= len(argv):
                raise AssertionError("application argv has an invalid --batch-size")
            try:
                batch_size = int(argv[index + 1])
            except ValueError as error:
                raise AssertionError(
                    "application argv batch size is not an integer"
                ) from error
            if batch_size < 1:
                raise AssertionError("application argv batch size must be positive")
            index += 2
            continue
        if item in {"--zero-copy-batch", "--no-zero-copy-batch"}:
            if zero_copy_batch is not None:
                raise AssertionError("application argv repeats the zero-copy flag")
            zero_copy_batch = item == "--zero-copy-batch"
            index += 1
            continue
        normalized.append(item)
        index += 1
    if batch_size is None or zero_copy_batch is None:
        raise AssertionError(
            "application argv must explicitly declare batch size and zero-copy mode"
        )
    return normalized, {
        "batch_size": batch_size,
        "tokenizer_zero_copy_batch": zero_copy_batch,
    }


def _config_differences(
    left: object,
    right: object,
    *,
    prefix: str = "",
) -> set[str]:
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        differences: set[str] = set()
        for key in set(left) | set(right):
            path = f"{prefix}.{key}" if prefix else str(key)
            if key not in left or key not in right:
                differences.add(path)
            else:
                differences.update(
                    _config_differences(left[key], right[key], prefix=path)
                )
        return differences
    if left != right:
        return {prefix}
    return set()


def _declared_config_values(
    configuration: object,
    *,
    version: str,
    declaration: Mapping[str, object],
) -> dict[str, object]:
    if not isinstance(configuration, Mapping):
        raise AssertionError(f"{version} semantic_configuration is not a mapping")
    zero_copy = configuration.get("zero_copy_batch")
    if not isinstance(zero_copy, Mapping):
        raise AssertionError(f"{version} zero_copy_batch configuration is invalid")
    if zero_copy.get("map_groups") is not True:
        raise AssertionError(
            f"{version} map_groups zero_copy_batch must remain enabled"
        )
    actual = {
        "batch_size": configuration.get("batch_size"),
        "tokenizer_zero_copy_batch": zero_copy.get("map_batches"),
    }
    if actual != dict(declaration):
        raise AssertionError(
            f"{version} semantic configuration does not match its declaration"
        )
    return actual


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
    comparison_contract: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Validate a paired run and return its cold/warm timing summary."""

    contract = _validated_contract(comparison_contract)
    mode = str(contract["mode"])
    results = {"base": base, "optimized": optimized}
    for version, result in results.items():
        if result.get("status") != "success":
            raise AssertionError(f"{version} arm did not succeed")

    equal_fields = (
        "application_source_sha256",
        "application_contract_sha256",
        "application_bundle_sha256",
        "output_root",
        "input_inventory_sha256",
        "input_object_identity_before_sha256",
    )
    for field in equal_fields:
        if base.get(field) != optimized.get(field):
            raise AssertionError(f"paired arms differ in {field}")

    arm_argv: dict[str, list[str]] = {}
    arm_argv_tuning: dict[str, dict[str, object]] = {}
    normalized_argv: dict[str, list[str]] = {}
    arm_configuration: dict[str, Mapping[str, object]] = {}
    declarations = contract.get("arms")
    for version, result in results.items():
        argv = result.get("application_argv")
        normalized, argv_tuning = _argv_tuning(argv)
        arm_argv[version] = list(argv)
        normalized_argv[version] = normalized
        arm_argv_tuning[version] = argv_tuning
        if result.get("application_argv_sha256") != argv_sha256(arm_argv[version]):
            raise AssertionError(f"{version} application argv hash is inconsistent")

        configuration = result.get("semantic_configuration")
        if not isinstance(configuration, Mapping):
            raise AssertionError(f"{version} semantic configuration is invalid")
        arm_configuration[version] = configuration
        if result.get("semantic_configuration_sha256") != stable_digest(configuration):
            raise AssertionError(
                f"{version} semantic configuration hash is inconsistent"
            )

        if declarations is not None:
            declaration = declarations[version]
            if argv_tuning != dict(declaration):
                raise AssertionError(
                    f"{version} application argv does not match its declaration"
                )
            _declared_config_values(
                configuration,
                version=version,
                declaration=declaration,
            )

    if normalized_argv["base"] != normalized_argv["optimized"]:
        raise AssertionError("paired arms have undeclared application argv differences")
    argv_equal = arm_argv["base"] == arm_argv["optimized"]
    configuration_differences = _config_differences(
        arm_configuration["base"], arm_configuration["optimized"]
    )
    configurations_equal = not configuration_differences
    if mode == "exact":
        if not argv_equal:
            raise AssertionError("paired arms differ in application_argv")
        if not configurations_equal:
            raise AssertionError("paired arms differ in semantic_configuration")
    else:
        expected_differences = set()
        if (
            arm_argv_tuning["base"]["batch_size"]
            != arm_argv_tuning["optimized"]["batch_size"]
        ):
            expected_differences.add("batch_size")
        if (
            arm_argv_tuning["base"]["tokenizer_zero_copy_batch"]
            != arm_argv_tuning["optimized"]["tokenizer_zero_copy_batch"]
        ):
            expected_differences.add("zero_copy_batch.map_batches")
        if configuration_differences != expected_differences:
            raise AssertionError(
                "semantic configuration differences do not exactly match the "
                f"reviewed tuning contract: {sorted(configuration_differences)}"
            )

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

    configuration = arm_configuration["base"]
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
        "schema_version": 2,
        "status": "success",
        "comparison_mode": mode,
        "comparison_contract": contract if comparison_contract is not None else None,
        "same_application_source": True,
        "same_application_argv": argv_equal,
        "same_semantic_configuration": configurations_equal,
        "only_reviewed_configuration_differences": True,
        "same_non_ray_dependencies": True,
        "same_cluster_hardware_shape": True,
        "same_input_inventory": True,
        "same_logical_output": True,
        "application_argv": arm_argv,
        "application_argv_sha256": {
            version: results[version]["application_argv_sha256"] for version in VERSIONS
        },
        "semantic_configuration": {
            version: dict(arm_configuration[version]) for version in VERSIONS
        },
        "semantic_configuration_sha256": {
            version: results[version]["semantic_configuration_sha256"]
            for version in VERSIONS
        },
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
