#!/usr/bin/env python3
"""Render and optionally execute the exact-same-code four-node AWS pair.

Dry-run is the default.  Pass ``--execute`` only after inspecting ``plan.json``;
execution launches and terminates one fresh four-node cluster per Ray wheel.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence

from benchmark.cloud_pair import (
    DEFAULT_EXPECTED_INPUT_ROWS,
    DEFAULT_EXPECTED_OUTPUT_ROWS,
    PAIR_MODES,
    application_argv,
    argv_sha256,
    compare_pair,
    pair_comparison_contract,
)
from benchmark.cloud_storage import join_s3_uri, list_s3_objects, parse_s3_uri
from benchmark.provenance import sha256_file, stable_digest
from cloud_benchmark_app import (
    parse_args as parse_cloud_application_args,
    semantic_configuration as cloud_semantic_configuration,
)


BASE_COMMIT = "85bdbaa879fc6a78c5d80256bb677fe2fb297430"
DEFAULT_INPUT_URI = (
    "s3://bobbwang-tfm-gpu-e2e/tfm_try_2/input/temporal_split_v3/train.parquet"
)
DEFAULT_OUTPUT_ROOT = (
    "s3://bobbwang-tfm-gpu-e2e/ray-parquet-metadata-optimizer-benchmark/cloud"
)
REMOTE_ROOT = "/home/ray/benchmark"
REMOTE_RESULTS = f"{REMOTE_ROOT}/results"
RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
CLUSTER_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
CP310_WHEEL_RE = re.compile(r"-cp310-cp310-(?:linux|manylinux)[^/]*\.whl$")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    provided_argv = list(argv) if argv is not None else sys.argv[1:]
    root = Path(__file__).resolve().parent
    parser.add_argument("--base-wheel", type=Path, required=True)
    parser.add_argument("--optimized-wheel", type=Path, required=True)
    parser.add_argument("--base-commit", default=BASE_COMMIT)
    parser.add_argument("--optimized-commit", required=True)
    parser.add_argument("--input-uri", default=DEFAULT_INPUT_URI)
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--run-id",
        default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
    )
    parser.add_argument("--shuffle", choices=("hash", "gpu"), default="hash")
    parser.add_argument("--actors", type=int, default=4)
    parser.add_argument("--num-partitions", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=2_097_152)
    parser.add_argument("--pair-mode", choices=PAIR_MODES, default="exact")
    parser.add_argument("--base-batch-size", type=int)
    parser.add_argument("--optimized-batch-size", type=int)
    parser.add_argument(
        "--base-zero-copy-batch",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument(
        "--optimized-zero-copy-batch",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument("--stability-tuning-rationale")
    parser.add_argument("--compression", choices=("none", "zstd"), default="zstd")
    parser.add_argument("--compression-level", type=int, default=1)
    parser.add_argument(
        "--expected-input-rows",
        type=int,
        default=DEFAULT_EXPECTED_INPUT_ROWS,
    )
    parser.add_argument(
        "--expected-output-rows",
        type=int,
        default=DEFAULT_EXPECTED_OUTPUT_ROWS,
    )
    parser.add_argument(
        "--cluster-template",
        type=Path,
        default=root / "cluster" / "ray-data-g6-4xl4.yaml",
    )
    parser.add_argument("--ray-cli", type=Path, default=Path("ray"))
    parser.add_argument("--artifact-root", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(provided_argv)

    if not RUN_ID_RE.fullmatch(args.run_id):
        parser.error("--run-id must be 1-64 shell-safe characters")
    for name in ("base_commit", "optimized_commit"):
        if not re.fullmatch(r"[0-9a-fA-F]{40}", getattr(args, name)):
            parser.error(f"--{name.replace('_', '-')} must be a full Git SHA")
    parse_s3_uri(args.input_uri, require_key=True)
    parse_s3_uri(args.output_root, require_key=True)
    for name in ("base_wheel", "optimized_wheel", "cluster_template"):
        path = getattr(args, name).expanduser().resolve()
        if not path.is_file():
            parser.error(f"--{name.replace('_', '-')} does not exist: {path}")
        setattr(args, name, path)
    for wheel in (args.base_wheel, args.optimized_wheel):
        if CP310_WHEEL_RE.search(wheel.name) is None:
            parser.error(
                "the audited g6 template uses Python 3.10; both Ray wheels must "
                f"be cp310 builds, got {wheel.name}"
            )
    if args.artifact_root is None:
        args.artifact_root = root / "artifacts" / "cloud" / args.run_id
    else:
        args.artifact_root = args.artifact_root.expanduser().resolve()
    if args.actors != 4:
        parser.error("the canonical cloud benchmark requires four actors")
    if args.num_partitions < args.actors or args.num_partitions % args.actors:
        parser.error("--num-partitions must be a multiple of --actors")
    if args.expected_input_rows < 1 or args.expected_output_rows < 1:
        parser.error("expected input and output row counts must be positive")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    per_arm = (
        args.base_batch_size,
        args.optimized_batch_size,
        args.base_zero_copy_batch,
        args.optimized_zero_copy_batch,
    )
    if args.pair_mode == "exact":
        if any(value is not None for value in per_arm):
            parser.error(
                "per-arm tokenizer settings require --pair-mode stability-tuned"
            )
        if args.stability_tuning_rationale is not None:
            parser.error("a tuning rationale requires --pair-mode stability-tuned")
        args.comparison_contract = pair_comparison_contract(
            mode="exact",
            base_batch_size=args.batch_size,
            optimized_batch_size=args.batch_size,
            base_zero_copy_batch=True,
            optimized_zero_copy_batch=True,
        )
    else:
        if "--batch-size" in provided_argv:
            parser.error(
                "stability-tuned mode requires per-arm batch sizes; remove --batch-size"
            )
        if any(value is None for value in per_arm):
            parser.error(
                "stability-tuned mode requires explicit base/optimized batch sizes "
                "and zero-copy flags"
            )
        try:
            args.comparison_contract = pair_comparison_contract(
                mode="stability-tuned",
                base_batch_size=args.base_batch_size,
                optimized_batch_size=args.optimized_batch_size,
                base_zero_copy_batch=args.base_zero_copy_batch,
                optimized_zero_copy_batch=args.optimized_zero_copy_batch,
                rationale=args.stability_tuning_rationale,
            )
        except ValueError as error:
            parser.error(str(error))
    return args


def _atomic_json(path: Path, document: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _copy_code_bundle(root: Path, destination: Path) -> None:
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True)
    for name in (
        "cloud_benchmark_app.py",
        "cloud_cluster_wait.py",
        "cloud_s3_kvikio_smoke.py",
    ):
        shutil.copy2(root / name, destination / name)
    shutil.copytree(
        root / "benchmark",
        destination / "benchmark",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )


def render_cluster_config(
    template: str,
    *,
    cluster_name: str,
    code_bundle: Path,
    wheel_bundle: Path,
    wheel_name: str,
) -> str:
    replacements = {
        "__CLUSTER_NAME__": cluster_name,
        "__CODE_BUNDLE__": str(code_bundle),
        "__WHEEL_BUNDLE__": str(wheel_bundle),
        "__RAY_WHEEL_FILE__": wheel_name,
    }
    rendered = template
    for token, value in replacements.items():
        if token not in rendered:
            raise ValueError(f"cluster template is missing token {token}")
        rendered = rendered.replace(token, value)
    leftovers = sorted(set(re.findall(r"__[A-Z0-9_]+__", rendered)))
    if leftovers:
        raise ValueError(f"unrendered cluster-template tokens: {leftovers}")
    return rendered


def _run(
    command: Sequence[str],
    *,
    log_path: Path,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    completed = subprocess.run(
        [str(item) for item in command],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    log_path.write_text(completed.stdout)
    if check and completed.returncode:
        raise RuntimeError(
            f"command failed with {completed.returncode}; see {log_path}: "
            + shlex.join([str(item) for item in command])
        )
    return completed


def _delete_s3_prefix(prefix_uri: str) -> None:
    location = parse_s3_uri(prefix_uri, require_key=True)
    # Never permit the benchmark cleanup helper to target a shallow prefix.
    if len([piece for piece in location.key.split("/") if piece]) < 3:
        raise ValueError(f"refusing to clean shallow S3 prefix: {prefix_uri}")
    import boto3

    client = boto3.client("s3")
    objects = list_s3_objects(prefix_uri, s3_client=client)
    keys = [parse_s3_uri(str(item["uri"]), require_key=True).key for item in objects]
    for offset in range(0, len(keys), 1_000):
        response = client.delete_objects(
            Bucket=location.bucket,
            Delete={
                "Objects": [{"Key": key} for key in keys[offset : offset + 1_000]],
                "Quiet": True,
            },
        )
        if response.get("Errors"):
            raise RuntimeError(f"S3 cleanup failed: {response['Errors']}")
    remaining = list_s3_objects(prefix_uri, s3_client=client)
    if remaining:
        raise RuntimeError(f"S3 cleanup left {len(remaining)} objects at {prefix_uri}")


def _terminate_cluster_backstop(cluster_name: str) -> dict[str, object]:
    """Prove that no billable instances remain for one exact cluster tag."""

    if not CLUSTER_NAME_RE.fullmatch(cluster_name):
        raise ValueError(f"unsafe cluster name for teardown: {cluster_name!r}")
    import boto3

    client = boto3.client("ec2", region_name="us-west-2")
    response = client.describe_instances(
        Filters=[
            {"Name": "tag:ray-cluster-name", "Values": [cluster_name]},
            {
                "Name": "instance-state-name",
                "Values": [
                    "pending",
                    "running",
                    "stopping",
                    "stopped",
                    "shutting-down",
                ],
            },
        ]
    )
    instance_ids = sorted(
        instance["InstanceId"]
        for reservation in response.get("Reservations", ())
        for instance in reservation.get("Instances", ())
    )
    if instance_ids:
        client.terminate_instances(InstanceIds=instance_ids)
        client.get_waiter("instance_terminated").wait(InstanceIds=instance_ids)
    verification = client.describe_instances(
        Filters=[
            {"Name": "tag:ray-cluster-name", "Values": [cluster_name]},
            {
                "Name": "instance-state-name",
                "Values": ["pending", "running", "stopping", "stopped"],
            },
        ]
    )
    remaining = [
        instance["InstanceId"]
        for reservation in verification.get("Reservations", ())
        for instance in reservation.get("Instances", ())
    ]
    if remaining:
        raise RuntimeError(f"cluster teardown left instances running: {remaining}")
    return {"cluster_name": cluster_name, "terminated_instance_ids": instance_ids}


def _remote_command(
    *,
    argv: Sequence[str],
    output_uri: str,
    result_path: str,
    run_label: str,
    commit: str,
    wheel_sha256: str,
    application_argv_sha256: str,
) -> str:
    environment = {
        "BENCH_OUTPUT_URI": output_uri,
        "BENCH_RESULT_PATH": result_path,
        "BENCH_RUN_LABEL": run_label,
        "BENCH_EXPECTED_RAY_COMMIT": commit,
        "BENCH_RAY_WHEEL_SHA256": wheel_sha256,
        "BENCH_APPLICATION_ARGV_SHA256": application_argv_sha256,
        "PYTHONHASHSEED": "0",
        "PYTHONNOUSERSITE": "1",
    }
    assignments = " ".join(
        f"{key}={shlex.quote(value)}" for key, value in environment.items()
    )
    return (
        f"cd {shlex.quote(REMOTE_ROOT)} && {assignments} "
        + shlex.join(["python", "-u", *argv])
    )


def _launch_arm(
    *,
    ray_cli: Path,
    config: Path,
    cluster_name: str,
    version: str,
    remote_command: str,
    smoke_input_uri: str,
    artifact_root: Path,
) -> dict[str, object]:
    arm_root = artifact_root / version
    arm_root.mkdir(parents=True, exist_ok=True)
    launched = False
    try:
        launched = True
        _run(
            (ray_cli, "up", config, "-y"),
            log_path=arm_root / "ray-up.log",
        )
        _run(
            (ray_cli, "exec", config, f"mkdir -p {REMOTE_RESULTS}"),
            log_path=arm_root / "mkdir.log",
        )
        wait_command = (
            f"cd {REMOTE_ROOT} && python -u cloud_cluster_wait.py "
            f"--output {REMOTE_RESULTS}/cluster-wait.json"
        )
        _run(
            (ray_cli, "exec", config, wait_command),
            log_path=arm_root / "cluster-wait.log",
        )
        smoke_command = (
            f"cd {REMOTE_ROOT} && python -u cloud_s3_kvikio_smoke.py "
            f"--input-uri {shlex.quote(smoke_input_uri)} "
            f"--output {REMOTE_RESULTS}/s3-kvikio-smoke.json"
        )
        _run(
            (ray_cli, "exec", config, smoke_command),
            log_path=arm_root / "s3-kvikio-smoke.log",
        )
        completed = _run(
            (ray_cli, "exec", config, remote_command),
            log_path=arm_root / "benchmark.log",
            check=False,
        )
        _run(
            (ray_cli, "rsync-down", config, f"{REMOTE_RESULTS}/", f"{arm_root}/"),
            log_path=arm_root / "rsync-down.log",
        )
        result_path = arm_root / "result.json"
        if not result_path.is_file():
            raise RuntimeError(f"{version} produced no result JSON")
        result = json.loads(result_path.read_text())
        if completed.returncode or result.get("status") != "success":
            raise RuntimeError(
                f"{version} benchmark failed (exit={completed.returncode}): "
                f"{result.get('error')}"
            )
        return result
    finally:
        if launched:
            down = _run(
                (ray_cli, "down", config, "-y"),
                log_path=arm_root / "ray-down.log",
                check=False,
            )
            try:
                teardown = _terminate_cluster_backstop(cluster_name)
                teardown["ray_down_returncode"] = down.returncode
                _atomic_json(arm_root / "teardown.json", teardown)
            except BaseException as teardown_error:
                (arm_root / "teardown-error.txt").write_text(
                    f"{type(teardown_error).__name__}: {teardown_error}\n"
                )
                raise RuntimeError(
                    f"could not prove teardown for {cluster_name}; see "
                    f"{arm_root / 'teardown-error.txt'}"
                ) from teardown_error


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    root = Path(__file__).resolve().parent
    artifact_root = args.artifact_root
    if artifact_root.exists() and any(artifact_root.iterdir()):
        raise RuntimeError(f"artifact root is not empty: {artifact_root}")
    artifact_root.mkdir(parents=True, exist_ok=True)

    code_bundle = artifact_root / "bundles" / "code"
    _copy_code_bundle(root, code_bundle)
    template = args.cluster_template.read_text()
    cohort_output_uri = join_s3_uri(args.output_root, args.run_id)
    remote_app = f"{REMOTE_ROOT}/cloud_benchmark_app.py"
    comparison_contract = args.comparison_contract
    arm_settings = comparison_contract["arms"]
    app_argv = {
        version: application_argv(
            remote_app,
            input_uri=args.input_uri,
            shuffle=args.shuffle,
            actors=args.actors,
            num_partitions=args.num_partitions,
            batch_size=arm_settings[version]["batch_size"],
            zero_copy_batch=arm_settings[version]["tokenizer_zero_copy_batch"],
            compression=args.compression,
            compression_level=args.compression_level,
            expected_input_rows=args.expected_input_rows,
            expected_output_rows=args.expected_output_rows,
        )
        for version in ("base", "optimized")
    }
    app_argv_sha256 = {
        version: argv_sha256(value) for version, value in app_argv.items()
    }
    expected_semantic_configuration = {
        version: cloud_semantic_configuration(
            parse_cloud_application_args(app_argv[version][1:])
        )
        for version in ("base", "optimized")
    }
    expected_semantic_configuration_sha256 = {
        version: stable_digest(configuration)
        for version, configuration in expected_semantic_configuration.items()
    }

    wheels = {"base": args.base_wheel, "optimized": args.optimized_wheel}
    commits = {"base": args.base_commit, "optimized": args.optimized_commit}
    wheel_sha256 = {version: sha256_file(path) for version, path in wheels.items()}
    configs: dict[str, Path] = {}
    cluster_names: dict[str, str] = {}
    rendered_sha256: dict[str, str] = {}
    for version in ("base", "optimized"):
        wheel_bundle = artifact_root / "bundles" / version / "wheel"
        wheel_bundle.mkdir(parents=True)
        shutil.copy2(wheels[version], wheel_bundle / wheels[version].name)
        cluster_name = f"ray-range-g6-{args.run_id}-{version}"
        cluster_names[version] = cluster_name
        rendered = render_cluster_config(
            template,
            cluster_name=cluster_name,
            code_bundle=code_bundle,
            wheel_bundle=wheel_bundle,
            wheel_name=wheels[version].name,
        )
        config = artifact_root / "clusters" / f"{version}.yaml"
        config.parent.mkdir(parents=True, exist_ok=True)
        config.write_text(rendered)
        configs[version] = config
        rendered_sha256[version] = hashlib.sha256(rendered.encode()).hexdigest()

    plan: dict[str, object] = {
        "schema_version": 2,
        "status": "planned",
        "execute": args.execute,
        "run_id": args.run_id,
        "input_uri": args.input_uri.rstrip("/"),
        "expected_logical_counts": {
            "input_rows": args.expected_input_rows,
            "output_rows": args.expected_output_rows,
        },
        "cohort_output_uri": cohort_output_uri,
        "comparison_contract": comparison_contract,
        "application_argv_by_arm": app_argv,
        "application_argv_sha256_by_arm": app_argv_sha256,
        "semantic_configuration_by_arm": expected_semantic_configuration,
        "semantic_configuration_sha256_by_arm": (
            expected_semantic_configuration_sha256
        ),
        "application_source_sha256": sha256_file(root / "cloud_benchmark_app.py"),
        "application_contract_sha256": sha256_file(root / "benchmark" / "contract.py"),
        "cluster_template": str(args.cluster_template),
        "cluster_template_sha256": sha256_file(args.cluster_template),
        "cluster_shape": {
            "instance_type": "g6.4xlarge",
            "nodes": 4,
            "cpus": 64,
            "gpus": 4,
            "gpu_model": "NVIDIA L4",
        },
        "arms": {
            version: {
                "ray_commit": commits[version],
                "ray_wheel": str(wheels[version]),
                "ray_wheel_sha256": wheel_sha256[version],
                "cluster_config": str(configs[version]),
                "rendered_cluster_config_sha256": rendered_sha256[version],
                "application_argv": app_argv[version],
                "application_argv_sha256": app_argv_sha256[version],
                "semantic_configuration": expected_semantic_configuration[version],
                "semantic_configuration_sha256": (
                    expected_semantic_configuration_sha256[version]
                ),
                "declared_tokenizer_configuration": arm_settings[version],
            }
            for version in ("base", "optimized")
        },
        "fairness_gates": {
            "fresh_cluster_per_arm": True,
            "same_application_source": True,
            "same_application_argv": args.pair_mode == "exact",
            "same_semantic_configuration": args.pair_mode == "exact",
            "only_reviewed_configuration_differences": True,
            "required_tuning_rationale": args.pair_mode == "stability-tuned",
            "same_output_prefix_after_cleanup": True,
            "cold_first_then_three_warm": True,
            "validation_after_all_timing": True,
            "same_per_node_s3_kvikio_smoke": True,
        },
    }
    if args.pair_mode == "exact":
        # Preserve the original plan fields for exact-mode consumers.
        plan["application_argv"] = app_argv["base"]
        plan["application_argv_sha256"] = app_argv_sha256["base"]
    plan["plan_sha256"] = stable_digest(plan)
    _atomic_json(artifact_root / "plan.json", plan)
    if not args.execute:
        print(f"Dry-run plan written to {artifact_root / 'plan.json'}")
        return 0

    results: dict[str, Mapping[str, object]] = {}
    for version in ("base", "optimized"):
        _delete_s3_prefix(cohort_output_uri)
        remote_command = _remote_command(
            argv=app_argv[version],
            output_uri=cohort_output_uri,
            result_path=f"{REMOTE_RESULTS}/result.json",
            run_label=f"{args.run_id}-{version}",
            commit=commits[version],
            wheel_sha256=wheel_sha256[version],
            application_argv_sha256=app_argv_sha256[version],
        )
        results[version] = _launch_arm(
            ray_cli=args.ray_cli,
            config=configs[version],
            cluster_name=cluster_names[version],
            version=version,
            remote_command=remote_command,
            smoke_input_uri=args.input_uri,
            artifact_root=artifact_root,
        )

    summary = compare_pair(
        results["base"],
        results["optimized"],
        expected_base_commit=args.base_commit,
        expected_optimized_commit=args.optimized_commit,
        expected_base_wheel_sha256=wheel_sha256["base"],
        expected_optimized_wheel_sha256=wheel_sha256["optimized"],
        comparison_contract=comparison_contract,
    )
    summary["plan_sha256"] = plan["plan_sha256"]
    _atomic_json(artifact_root / "summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
