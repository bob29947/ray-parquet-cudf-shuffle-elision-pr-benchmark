#!/usr/bin/env python3
"""Run one fresh stock-to-candidate S3 cohort and retain its validated result."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path
from typing import Callable, Mapping, Sequence

import run_pair


ROOT = Path(__file__).resolve().parent
REMOTE_ROOT = "/home/ray/benchmark"
REMOTE_RESULTS = f"{REMOTE_ROOT}/results"
COHORTS = (("stock-first", ("stock", "candidate")),)
CLUSTER_NAME_RE = re.compile(r"ray-elision-[a-z0-9-]+")
CUDA_READ_ERROR_MARKERS = (
    "MapBatches(OptimalCudfTokenizer)",
    "cudaErrorInvalidValue",
)
BENCHMARK_FILES = (
    "pipeline.py",
    "workload.py",
    "run_pair.py",
    "run_cloud.py",
    "environment/cloud-py311.requirements.txt",
)


class PipelineExecutionError(RuntimeError):
    def __init__(self, returncode: int, log_path: Path, output: str):
        super().__init__(
            f"pipeline failed with exit code {returncode}; see {log_path}"
        )
        self.returncode = returncode
        self.log_path = log_path
        self.output = output


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, document: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _run(
    command: Sequence[object],
    *,
    check: bool = True,
    log_path: Path | None = None,
    timeout_seconds: float | None = None,
) -> subprocess.CompletedProcess[str]:
    print("+", shlex.join(str(item) for item in command), flush=True)
    argv = [str(item) for item in command]
    if log_path is None:
        completed = subprocess.run(
            argv,
            check=False,
            text=True,
            timeout=timeout_seconds,
        )
    else:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", encoding="utf-8") as log_stream:
            completed = subprocess.run(
                argv,
                check=False,
                text=True,
                stdout=log_stream,
                stderr=subprocess.STDOUT,
                timeout=timeout_seconds,
            )
        output = log_path.read_text(errors="replace")
        completed.stdout = output
        if output:
            print(output, end="" if output.endswith("\n") else "\n", flush=True)
    if check and completed.returncode:
        location = f"; see {log_path}" if log_path is not None else ""
        raise RuntimeError(
            f"command failed with exit code {completed.returncode}{location}"
        )
    return completed


def _is_stock_cuda_read_error(output: str) -> bool:
    return (
        all(marker in output for marker in CUDA_READ_ERROR_MARKERS)
        and (
            "cudf.DataFrame.from_arrow" in output
            or "pylibcudf.column.Column.from_arrow" in output
        )
    )


def _render_config(
    template: str,
    *,
    cluster_name: str,
    benchmark_directory: Path,
    wheel_directory: Path,
    wheel_name: str,
) -> str:
    replacements = {
        "__CLUSTER_NAME__": cluster_name,
        "__BENCHMARK_DIRECTORY__": str(benchmark_directory),
        "__RAY_WHEEL_DIRECTORY__": str(wheel_directory),
        "__RAY_WHEEL_FILE__": wheel_name,
    }
    for token, value in replacements.items():
        if token not in template:
            raise ValueError(f"cluster template is missing {token}")
        template = template.replace(token, value)
    leftovers = re.findall(r"__[A-Z0-9_]+__", template)
    if leftovers:
        raise ValueError(f"unrendered cluster placeholders: {sorted(set(leftovers))}")
    return template


def _stage_benchmark_source(destination: Path) -> Path:
    for relative in BENCHMARK_FILES:
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, target)
    return destination


def _join_s3(root: str, *pieces: object) -> str:
    return "/".join([root.rstrip("/"), *(str(piece).strip("/") for piece in pieces)])


def _delete_s3_prefix(uri: str) -> None:
    parsed = urllib.parse.urlsplit(uri)
    pieces = [piece for piece in parsed.path.split("/") if piece]
    if parsed.scheme != "s3" or not parsed.netloc or len(pieces) < 3:
        raise ValueError(f"refusing to clean unsafe S3 prefix: {uri!r}")
    import boto3

    client = boto3.client("s3")
    prefix = "/".join(pieces).rstrip("/") + "/"
    paginator = client.get_paginator("list_objects_v2")
    batch = []
    for page in paginator.paginate(Bucket=parsed.netloc, Prefix=prefix):
        for item in page.get("Contents", ()):
            batch.append({"Key": item["Key"]})
            if len(batch) == 1_000:
                response = client.delete_objects(
                    Bucket=parsed.netloc, Delete={"Objects": batch, "Quiet": True}
                )
                if response.get("Errors"):
                    raise RuntimeError(f"S3 cleanup failed: {response['Errors']}")
                batch = []
    if batch:
        response = client.delete_objects(
            Bucket=parsed.netloc, Delete={"Objects": batch, "Quiet": True}
        )
        if response.get("Errors"):
            raise RuntimeError(f"S3 cleanup failed: {response['Errors']}")
    remaining = client.list_objects_v2(Bucket=parsed.netloc, Prefix=prefix, MaxKeys=1)
    if remaining.get("KeyCount"):
        raise RuntimeError(f"S3 cleanup left objects below {uri}")


def _terminate_cluster_backstop(
    cluster_name: str,
    *,
    timeout_seconds: float = 900.0,
    poll_interval_seconds: float = 5.0,
    stable_empty_observations: int = 3,
    _client: object | None = None,
    _sleep: Callable[[float], None] | None = None,
    _monotonic: Callable[[], float] | None = None,
) -> dict[str, object]:
    """Terminate an exact-tag instance set until it is stably empty."""
    if not CLUSTER_NAME_RE.fullmatch(cluster_name):
        raise ValueError(f"unsafe cluster name for teardown: {cluster_name!r}")
    if (
        timeout_seconds <= 0
        or poll_interval_seconds <= 0
        or stable_empty_observations < 2
    ):
        raise ValueError("teardown polling bounds must be positive and stable")
    if _client is None:
        import boto3

        client = boto3.client("ec2", region_name="us-west-2")
    else:
        client = _client
    sleep = _sleep or time.sleep
    monotonic = _monotonic or time.monotonic
    filters = [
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
    deadline = monotonic() + timeout_seconds
    termination_requested: set[str] = set()
    empty_observations = 0
    observations = 0
    current_ids: list[str] = []
    while True:
        response = client.describe_instances(Filters=filters)
        observations += 1
        current_ids = sorted(
            instance["InstanceId"]
            for reservation in response.get("Reservations", ())
            for instance in reservation.get("Instances", ())
        )
        if current_ids:
            empty_observations = 0
            new_ids = sorted(set(current_ids) - termination_requested)
            if new_ids:
                client.terminate_instances(InstanceIds=new_ids)
                termination_requested.update(new_ids)
        else:
            empty_observations += 1
            if empty_observations >= stable_empty_observations:
                return {
                    "cluster_name": cluster_name,
                    "terminated_instance_ids": sorted(termination_requested),
                    "poll_observations": observations,
                    "stable_empty_observations": empty_observations,
                }
        now = monotonic()
        if now >= deadline:
            raise RuntimeError(
                "cluster teardown did not become stably empty within "
                f"{timeout_seconds:g}s; current={current_ids}, "
                f"termination_requested={sorted(termination_requested)}"
            )
        sleep(min(poll_interval_seconds, deadline - now))


def _reject_overlay_wheel(path: Path) -> None:
    report_path = path.parent / "overlay-report.json"
    if not report_path.exists():
        return
    report = json.loads(report_path.read_text())
    if report.get("base_commit") != report.get("head_commit"):
        raise ValueError(
            f"{path} is a Python overlay across Ray revisions; build a full wheel"
        )


def _preflight(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(description="Wait for and probe one cloud cluster")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout-seconds", type=float, default=1_800)
    args = parser.parse_args(argv)

    import ray
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    ray.init(address="auto")
    deadline = time.monotonic() + args.timeout_seconds
    while True:
        alive = sorted(
            (node for node in ray.nodes() if node.get("Alive")),
            key=lambda node: str(node["NodeID"]),
        )
        resources = ray.cluster_resources()
        shape = {
            "alive_nodes": len(alive),
            "cpus": float(resources.get("CPU", 0)),
            "gpus": float(resources.get("GPU", 0)),
        }
        if shape == {"alive_nodes": 4, "cpus": 64.0, "gpus": 4.0}:
            break
        if time.monotonic() >= deadline:
            raise TimeoutError(f"cluster never reached 4 nodes/64 CPUs/4 GPUs: {shape}")
        time.sleep(5)

    @ray.remote(num_cpus=0, num_gpus=1)
    def probe(input_uri: str) -> dict[str, object]:
        import platform

        import botocore.session

        session = botocore.session.get_session()
        credentials = session.get_credentials()
        if credentials is None:
            raise RuntimeError("instance-role credentials are unavailable")
        frozen = credentials.get_frozen_credentials()
        os.environ.update(
            AWS_ACCESS_KEY_ID=frozen.access_key,
            AWS_SECRET_ACCESS_KEY=frozen.secret_key,
            AWS_DEFAULT_REGION="us-west-2",
            AWS_REGION="us-west-2",
            KVIKIO_NTHREADS="32",
            KVIKIO_TASK_SIZE=str(16 * 1024**2),
        )
        if frozen.token:
            os.environ["AWS_SESSION_TOKEN"] = frozen.token

        import cudf
        import kvikio
        import kvikio.defaults as defaults
        from kvikio.remote_file import is_remote_file_available

        if not is_remote_file_available():
            raise RuntimeError("KvikIO remote I/O is unavailable")
        defaults.set({"num_threads": 32, "task_size": 16 * 1024**2})
        applied = (int(defaults.get("num_threads")), int(defaults.get("task_size")))
        if applied != (32, 16 * 1024**2):
            raise RuntimeError(f"KvikIO rejected its configuration: {applied}")
        cudf.set_option("kvikio_remote_io", True)
        frame = cudf.read_parquet(
            input_uri,
            columns=["User", "Card"],
            row_groups=[0],
            engine="cudf",
            dataset_kwargs={"partitioning": None},
            use_pandas_metadata=False,
            categorical_partitions=False,
        )
        if not len(frame) or not cudf.get_option("kvikio_remote_io"):
            raise RuntimeError("native KvikIO smoke read failed")
        return {
            "hostname": platform.node(),
            "rows": len(frame),
            "kvikio_version": getattr(kvikio, "__version__", "unknown"),
            "num_threads": int(defaults.get("num_threads")),
            "task_size": int(defaults.get("task_size")),
            "kvikio_remote_io": True,
        }

    probes = [
        probe.options(
            scheduling_strategy=NodeAffinitySchedulingStrategy(
                node_id=str(node["NodeID"]), soft=False
            )
        ).remote(args.input)
        for node in alive
    ]
    nodes = ray.get(probes)
    if (
        len(nodes) != 4
        or len({node["hostname"] for node in nodes}) != 4
        or len({node["rows"] for node in nodes}) != 1
    ):
        raise RuntimeError(f"per-node KvikIO probes disagree: {nodes}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"status": "success", "cluster": shape, "nodes": nodes}, indent=2)
        + "\n"
    )
    ray.shutdown()
    return 0


def _pipeline_command(
    *,
    input_uri: str,
    output_uri: str,
    result_path: str,
    label: str,
    phase: str,
    cohort: str,
    trial: int,
    commit: str,
    wheel_sha256: str,
    batch_size: int,
    num_partitions: int,
) -> str:
    argv = [
        "python",
        "-u",
        "pipeline.py",
        "--input",
        input_uri,
        "--output",
        output_uri,
        "--result",
        result_path,
        "--label",
        label,
        "--phase",
        phase,
        "--cohort",
        cohort,
        "--trial-index",
        str(trial),
        "--expected-ray-commit",
        commit,
        "--ray-wheel-sha256",
        wheel_sha256,
        "--ray-address",
        "auto",
        "--batch-size",
        str(batch_size),
        "--num-partitions",
        str(num_partitions),
    ]
    return f"cd {REMOTE_ROOT} && PYTHONHASHSEED=0 PYTHONNOUSERSITE=1 {shlex.join(argv)}"


def _launch_arm(
    *,
    ray_cli: Path,
    config: Path,
    cluster_name: str,
    cohort: str,
    arm: str,
    arm_ordinal: int,
    attempt_index: int,
    input_uri: str,
    output_root: str,
    commit: str,
    wheel_sha256: str,
    batch_size: int,
    num_partitions: int,
    cold_only: bool,
    attempt_root: Path,
) -> tuple[list[Path], Path]:
    remote = f"{REMOTE_RESULTS}/{cohort}-{arm}-a{attempt_index}"
    attempt_root.mkdir(parents=True)
    shutil.copy2(config, attempt_root / "cluster.yaml")
    _write_json(
        attempt_root / "attempt.json",
        {
            "arm": arm,
            "attempt_index": attempt_index,
            "batch_size": batch_size,
            "cluster_name": cluster_name,
            "cohort": cohort,
            "cold_only": cold_only,
            "input": input_uri,
            "num_partitions": num_partitions,
            "status": "started",
        },
    )

    def record_failure(error: BaseException, *, teardown: bool = False) -> None:
        attempt = json.loads((attempt_root / "attempt.json").read_text())
        attempt["status"] = "failed"
        prefix = "teardown_" if teardown else ""
        attempt[f"{prefix}error_type"] = type(error).__name__
        attempt[f"{prefix}error"] = str(error)
        if not teardown and isinstance(error, PipelineExecutionError):
            attempt["stock_cuda_read_error"] = _is_stock_cuda_read_error(
                error.output
            )
        _write_json(attempt_root / "attempt.json", attempt)

    failure: BaseException | None = None
    launched = False
    try:
        launched = True
        _run(
            [
                ray_cli,
                "up",
                "-y",
                "--no-config-cache",
                "--log-style",
                "record",
                "--log-color",
                "false",
                config,
            ],
            log_path=attempt_root / "ray-up.log",
            timeout_seconds=1_800,
        )
        _run(
            [
                ray_cli,
                "exec",
                "--no-config-cache",
                "--run-env",
                "docker",
                "--log-style",
                "record",
                "--log-color",
                "false",
                config,
                (
                    f"mkdir -p {remote} && cd {REMOTE_ROOT} && "
                    "python -u run_cloud.py _preflight "
                    f"--input {shlex.quote(input_uri)} "
                    f"--output {remote}/preflight.json"
                ),
            ],
            log_path=attempt_root / "preflight.log",
            timeout_seconds=2_100,
        )
        preflight = attempt_root / "preflight.json"
        _run(
            [
                ray_cli,
                "rsync-down",
                "--log-style",
                "record",
                "--log-color",
                "false",
                config,
                f"{remote}/preflight.json",
                preflight,
            ],
            log_path=attempt_root / "preflight-rsync.log",
            timeout_seconds=600,
        )
        document = json.loads(preflight.read_text())
        if document.get("status") != "success" or len(document.get("nodes", ())) != 4:
            raise RuntimeError("cluster preflight did not prove four KvikIO nodes")

        results = []
        trial_count = 1 if cold_only else 4
        for trial in range(trial_count):
            phase = "cold" if trial == 0 else "warm"
            label = f"{cohort}-{arm}-a{attempt_index}-{trial}"
            remote_result = f"{remote}/{trial}.json"
            command = _pipeline_command(
                input_uri=input_uri,
                output_uri=_join_s3(
                    output_root, cohort, arm, f"a{attempt_index}", trial
                ),
                result_path=remote_result,
                label=label,
                phase=phase,
                cohort=cohort,
                trial=trial,
                commit=commit,
                wheel_sha256=wheel_sha256,
                batch_size=batch_size,
                num_partitions=num_partitions,
            )
            orchestrator_started_at_unix_ns = time.time_ns()
            pipeline_log = attempt_root / f"pipeline-{trial}.log"
            completed = _run(
                [
                    ray_cli,
                    "exec",
                    "--no-config-cache",
                    "--run-env",
                    "docker",
                    "--log-style",
                    "record",
                    "--log-color",
                    "false",
                    config,
                    command,
                ],
                check=False,
                log_path=pipeline_log,
                timeout_seconds=7_200,
            )
            if completed.returncode:
                raise PipelineExecutionError(
                    completed.returncode, pipeline_log, completed.stdout or ""
                )
            orchestrator_completed_at_unix_ns = time.time_ns()
            local_result = attempt_root / f"{trial}.json"
            _run(
                [
                    ray_cli,
                    "rsync-down",
                    "--log-style",
                    "record",
                    "--log-color",
                    "false",
                    config,
                    remote_result,
                    local_result,
                ],
                log_path=attempt_root / f"result-{trial}-rsync.log",
                timeout_seconds=600,
            )
            document = json.loads(local_result.read_text())
            document["orchestrator"] = {
                "arm_ordinal": arm_ordinal,
                "started_at_unix_ns": orchestrator_started_at_unix_ns,
                "completed_at_unix_ns": orchestrator_completed_at_unix_ns,
            }
            local_result.write_text(
                json.dumps(document, indent=2, sort_keys=True) + "\n"
            )
            results.append(local_result)
    except BaseException as error:
        failure = error
        record_failure(error)
        raise
    finally:
        if launched:
            down = None
            down_error = None
            try:
                down = _run(
                    [
                        ray_cli,
                        "down",
                        "-y",
                        "--log-style",
                        "record",
                        "--log-color",
                        "false",
                        config,
                    ],
                    check=False,
                    log_path=attempt_root / "ray-down.log",
                    timeout_seconds=300,
                )
            except BaseException as error:
                down_error = error
                (attempt_root / "ray-down-error.txt").write_text(
                    f"{type(error).__name__}: {error}\n"
                )
            try:
                teardown = _terminate_cluster_backstop(cluster_name)
                teardown["ray_down_returncode"] = (
                    down.returncode if down is not None else None
                )
                teardown["ray_down_error"] = (
                    f"{type(down_error).__name__}: {down_error}"
                    if down_error is not None
                    else None
                )
                _write_json(attempt_root / "teardown.json", teardown)
            except BaseException as teardown_error:
                (attempt_root / "teardown-error.txt").write_text(
                    f"{type(teardown_error).__name__}: {teardown_error}\n"
                )
                reported_error = RuntimeError(
                    f"could not prove teardown for {cluster_name}; see "
                    f"{attempt_root / 'teardown-error.txt'}"
                )
                record_failure(reported_error, teardown=True)
                raise reported_error from teardown_error
            if down_error is not None and failure is None:
                reported_error = RuntimeError(
                    "ray down failed even though the exact-tag backstop completed"
                )
                record_failure(reported_error, teardown=True)
                raise reported_error from down_error
            if down is not None and down.returncode and failure is None:
                reported_error = RuntimeError(
                    "ray down failed even though the exact-tag backstop completed"
                )
                record_failure(reported_error, teardown=True)
                raise reported_error
    attempt = json.loads((attempt_root / "attempt.json").read_text())
    attempt["status"] = "success"
    _write_json(attempt_root / "attempt.json", attempt)
    return results, preflight


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock-wheel", type=Path, required=True)
    parser.add_argument("--candidate-wheel", type=Path, required=True)
    parser.add_argument("--stock-commit", required=True)
    parser.add_argument("--candidate-commit", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--stock-batch-size", type=int, default=1_048_576)
    parser.add_argument("--stock-fallback-batch-size", type=int)
    parser.add_argument("--candidate-batch-size", type=int, default=1_048_576)
    parser.add_argument("--num-partitions", type=int, default=8)
    parser.add_argument("--cold-only", action="store_true")
    parser.add_argument("--expected-output-rows", type=int)
    parser.add_argument("--expected-output-sha256")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--plan-path", type=Path)
    parser.add_argument(
        "--run-id", default=time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    )
    parser.add_argument(
        "--ray-cli",
        type=Path,
        default=Path(
            shutil.which("ray") or Path(sys.executable).with_name("ray")
        ),
    )
    parser.add_argument("--cluster-template", type=Path, default=ROOT / "cluster.yaml")
    parser.add_argument(
        "--artifact-root", type=Path, default=ROOT / "artifacts/current"
    )
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,40}", args.run_id):
        parser.error("--run-id must contain only lowercase letters, digits, and dashes")
    for wheel in (args.stock_wheel, args.candidate_wheel):
        if not wheel.is_file() or "cp311" not in wheel.name:
            parser.error(f"expected an existing cp311 wheel: {wheel}")
        try:
            _reject_overlay_wheel(wheel)
        except (ValueError, json.JSONDecodeError) as error:
            parser.error(str(error))
    if args.stock_commit == args.candidate_commit:
        parser.error("stock and candidate commits must differ")
    if not args.input.startswith("s3://") or not args.output_root.startswith("s3://"):
        parser.error("cloud input and output must be s3:// URIs")
    if args.stock_batch_size < 1 or args.candidate_batch_size < 1:
        parser.error("cloud batch sizes must be positive")
    if args.stock_fallback_batch_size is not None and (
        args.stock_fallback_batch_size < 1
        or args.stock_fallback_batch_size >= args.stock_batch_size
    ):
        parser.error(
            "--stock-fallback-batch-size must be positive and smaller than "
            "--stock-batch-size"
        )
    if args.stock_fallback_batch_size is not None and not args.cold_only:
        parser.error("--stock-fallback-batch-size requires --cold-only")
    if args.num_partitions < 1 or args.num_partitions % 4:
        parser.error("--num-partitions must be positive and divisible by four")
    if args.cold_only:
        if args.expected_output_rows is None or args.expected_output_rows < 1:
            parser.error("--cold-only requires positive --expected-output-rows")
    elif args.expected_output_rows is not None:
        parser.error("scaled expected-output options require --cold-only")
    if args.expected_output_sha256 is not None and not re.fullmatch(
        r"[0-9a-f]{64}", args.expected_output_sha256
    ):
        parser.error(
            "--expected-output-sha256 must be a lowercase SHA-256 digest"
        )
    return args


def _plan_document(
    args: argparse.Namespace,
    *,
    commits: Mapping[str, str],
    hashes: Mapping[str, str],
    stage: Path,
) -> dict[str, object]:
    template = args.cluster_template.read_text()
    benchmark_directory = stage / "benchmark"
    attempts = []
    for cohort, order in COHORTS:
        for arm_ordinal, arm in enumerate(order):
            batches = [
                args.stock_batch_size if arm == "stock" else args.candidate_batch_size
            ]
            if arm == "stock" and args.stock_fallback_batch_size is not None:
                batches.append(args.stock_fallback_batch_size)
            for attempt_index, batch_size in enumerate(batches):
                cluster_name = (
                    f"ray-elision-{args.run_id}-{cohort[:2]}-{arm[0]}-a{attempt_index}"
                )
                wheel = args.stock_wheel if arm == "stock" else args.candidate_wheel
                wheel_directory = stage / "wheels" / arm
                rendered = _render_config(
                    template,
                    cluster_name=cluster_name,
                    benchmark_directory=benchmark_directory,
                    wheel_directory=wheel_directory,
                    wheel_name=wheel.name,
                )
                attempts.append(
                    {
                        "arm": arm,
                        "arm_ordinal": arm_ordinal,
                        "attempt_index": attempt_index,
                        "batch_size": batch_size,
                        "cluster_name": cluster_name,
                        "cohort": cohort,
                        "config_sha256": hashlib.sha256(rendered.encode()).hexdigest(),
                    }
                )
    return {
        "schema_version": 1,
        "run_id": args.run_id,
        "plan_only": args.plan_only,
        "cold_only": args.cold_only,
        "trial_phases": (
            ["cold"] if args.cold_only else ["cold", "warm", "warm", "warm"]
        ),
        "input": args.input,
        "output": _join_s3(args.output_root, args.run_id),
        "artifact_root": str(args.artifact_root.resolve()),
        "num_partitions": args.num_partitions,
        "expected_output_rows": args.expected_output_rows,
        "expected_output_sha256": args.expected_output_sha256,
        "commits": dict(commits),
        "wheel_sha256": dict(hashes),
        "cluster_template_sha256": _sha256(args.cluster_template),
        "stage": str(stage),
        "attempts": attempts,
    }


def _preserve_failed_run(stage: Path, destination: Path, run_id: str) -> Path:
    failure_root = destination.with_name(f"{destination.name}-failed-{run_id}")
    if failure_root.exists():
        raise RuntimeError(f"failure evidence already exists: {failure_root}")
    failure_root.mkdir(parents=True)
    for name in (
        "plan.json",
        "partial-summary.json",
        "run-error.txt",
        "cleanup-error.txt",
        "validated-pair",
        "attempts",
        "clusters",
    ):
        source = stage / name
        if source.is_dir():
            shutil.copytree(source, failure_root / name)
        elif source.is_file():
            shutil.copy2(source, failure_root / name)
    return failure_root


def _candidate_partial_summary(
    result_path: Path,
    *,
    expected_rows: int,
    expected_sha256: str | None,
    result_reference: str | None = None,
) -> dict[str, object]:
    result = json.loads(result_path.read_text())
    digest = result["logical_digest"]
    expected_contract = {
        "algorithm": "sha256-sorted-row-sha256-v1",
        "dtype": "uint16",
        "shape": [4096],
        "rows": expected_rows,
    }
    for field, expected in expected_contract.items():
        if digest.get(field) != expected:
            raise AssertionError(
                f"candidate-only digest {field} must be {expected!r}"
            )
    if expected_sha256 is not None and digest.get("sha256") != expected_sha256:
        raise AssertionError("candidate-only output missed the canonical digest")
    plan = result["plan"]
    if (
        result.get("optimizer_api_supported") is not True
        or int(plan["optimizer_operator_count"]) != 1
        or plan["exchange_operator_names"]
    ):
        raise AssertionError("candidate-only result did not use shuffle elision")
    return {
        "schema_version": 1,
        "validated_candidate_only": True,
        "paired": False,
        "pipeline_elapsed_s": float(result["pipeline_elapsed_s"]),
        "logical_digest": digest,
        "semantic_configuration": result["semantic_configuration"],
        "plan": plan,
        "runtime": result["runtime"],
        "result": result_reference or str(result_path),
    }


def _publish_validated_cloud_evidence(
    pair_root: Path,
    destination: Path,
    *,
    run_output: str,
    cloud_manifest: Mapping[str, object],
    plan_path: Path,
    attempts_path: Path,
    preflights: Sequence[tuple[str, str, Path]],
) -> None:
    """Publish only after the run-specific S3 prefix is verified empty."""
    preflight_root = pair_root / "preflight"
    preflight_root.mkdir()
    for cohort, arm, path in preflights:
        shutil.copy2(path, preflight_root / f"{cohort}-{arm}.json")
    shutil.copy2(plan_path, pair_root / "plan.json")
    shutil.copytree(attempts_path, pair_root / "attempts")
    _delete_s3_prefix(run_output)
    finalized_manifest = dict(cloud_manifest)
    finalized_manifest.update(
        output_cleaned=run_output,
        output_cleanup_verified=True,
    )
    _write_json(pair_root / "cloud-manifest.json", finalized_manifest)
    run_pair._promote(pair_root, destination)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    wheels = {
        "stock": args.stock_wheel.resolve(),
        "candidate": args.candidate_wheel.resolve(),
    }
    commits = {"stock": args.stock_commit, "candidate": args.candidate_commit}
    batch_sizes = {
        "stock": args.stock_batch_size,
        "candidate": args.candidate_batch_size,
    }
    hashes = {name: _sha256(path) for name, path in wheels.items()}
    if hashes["stock"] == hashes["candidate"]:
        raise ValueError("stock and candidate wheels are byte-identical")
    stage = ROOT / f".cloud-run-{args.run_id}"
    plan = _plan_document(args, commits=commits, hashes=hashes, stage=stage)
    plan_path = args.plan_path or ROOT / "artifacts" / "plans" / f"{args.run_id}.json"
    _write_json(plan_path, plan)
    if args.plan_only:
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0
    if stage.exists():
        raise RuntimeError(f"deterministic cloud stage already exists: {stage}")
    failure_root = args.artifact_root.resolve().with_name(
        f"{args.artifact_root.resolve().name}-failed-{args.run_id}"
    )
    if failure_root.exists():
        raise RuntimeError(f"failure evidence already exists: {failure_root}")

    run_output = _join_s3(args.output_root, args.run_id)
    _delete_s3_prefix(run_output)
    stage.mkdir()
    _write_json(stage / "plan.json", plan)
    benchmark_directory = _stage_benchmark_source(stage / "benchmark")
    stock_results: list[Path] = []
    candidate_results: list[Path] = []
    preflights: list[tuple[str, str, Path]] = []
    config_hashes = {}
    selected_batch_sizes = {}
    fallback = {
        "configured": args.stock_fallback_batch_size is not None,
        "used": False,
        "reason": None,
    }
    terminal_errors = {}
    succeeded = False
    output_cleanup_verified = False
    preserved_failure_root: Path | None = None
    try:
        template = args.cluster_template.read_text()
        for cohort, order in COHORTS:
            for arm_ordinal, arm in enumerate(order):
                wheel_directory = stage / "wheels" / arm
                wheel_directory.mkdir(parents=True, exist_ok=True)
                mounted_wheel = wheel_directory / wheels[arm].name
                if not mounted_wheel.exists():
                    shutil.copy2(wheels[arm], mounted_wheel)
                attempt_batches = [batch_sizes[arm]]
                if arm == "stock" and args.stock_fallback_batch_size is not None:
                    attempt_batches.append(args.stock_fallback_batch_size)
                arm_succeeded = False
                for attempt_index, batch_size in enumerate(attempt_batches):
                    cluster_name = (
                        f"ray-elision-{args.run_id}-{cohort[:2]}-"
                        f"{arm[0]}-a{attempt_index}"
                    )
                    rendered = _render_config(
                        template,
                        cluster_name=cluster_name,
                        benchmark_directory=benchmark_directory,
                        wheel_directory=wheel_directory,
                        wheel_name=mounted_wheel.name,
                    )
                    config = (
                        stage / "clusters" / f"{cohort}-{arm}-a{attempt_index}.yaml"
                    )
                    config.parent.mkdir(parents=True, exist_ok=True)
                    config.write_text(rendered)
                    key = f"{cohort}/{arm}/a{attempt_index}"
                    config_hashes[key] = hashlib.sha256(rendered.encode()).hexdigest()
                    expected_hash = next(
                        item["config_sha256"]
                        for item in plan["attempts"]
                        if item["cohort"] == cohort
                        and item["arm"] == arm
                        and item["attempt_index"] == attempt_index
                    )
                    if config_hashes[key] != expected_hash:
                        raise RuntimeError("rendered cluster config drifted from plan")
                    attempt_root = (
                        stage
                        / "attempts"
                        / f"{arm}-a{attempt_index}-b{batch_size}"
                    )
                    try:
                        results, preflight = _launch_arm(
                            ray_cli=args.ray_cli,
                            config=config,
                            cluster_name=cluster_name,
                            cohort=cohort,
                            arm=arm,
                            arm_ordinal=arm_ordinal,
                            attempt_index=attempt_index,
                            input_uri=args.input,
                            output_root=run_output,
                            commit=commits[arm],
                            wheel_sha256=hashes[arm],
                            batch_size=batch_size,
                            num_partitions=args.num_partitions,
                            cold_only=args.cold_only,
                            attempt_root=attempt_root,
                        )
                    except PipelineExecutionError as error:
                        known_stock_error = (
                            arm == "stock"
                            and _is_stock_cuda_read_error(error.output)
                        )
                        can_retry = (
                            known_stock_error
                            and attempt_index == 0
                            and len(attempt_batches) == 2
                        )
                        if can_retry:
                            fallback.update(
                                used=True,
                                reason="stock_arrow_to_cudf_cudaErrorInvalidValue",
                            )
                            continue
                        terminal_known_stock_error = (
                            known_stock_error
                            and args.cold_only
                            and attempt_index == len(attempt_batches) - 1
                        )
                        if not terminal_known_stock_error:
                            raise
                        terminal_errors[arm] = {
                            "error": str(error),
                            "attempt_index": attempt_index,
                            "batch_size": batch_size,
                            "reason": "stock_arrow_to_cudf_cudaErrorInvalidValue",
                        }
                        break
                    selected_batch_sizes[arm] = batch_size
                    arm_succeeded = True
                    break
                if not arm_succeeded and arm not in terminal_errors:
                    raise RuntimeError(f"no successful {arm} cloud attempt")
                if not arm_succeeded:
                    continue
                (stock_results if arm == "stock" else candidate_results).extend(results)
                preflights.append((cohort, arm, preflight))

        if terminal_errors:
            if len(candidate_results) != 1:
                raise RuntimeError(
                    "stock failed and candidate evidence was not completed"
                )
            partial = _candidate_partial_summary(
                candidate_results[0],
                expected_rows=args.expected_output_rows,
                expected_sha256=args.expected_output_sha256,
                result_reference=candidate_results[0].relative_to(stage).as_posix(),
            )
            partial["terminal_errors"] = terminal_errors
            partial["fallback"] = fallback
            _write_json(stage / "partial-summary.json", partial)
            raise RuntimeError(
                "stock failed at the documented fallback; candidate-only "
                "evidence was retained"
            )

        pair_root = stage / "validated-pair"
        compare_argv = ["--artifact-root", str(pair_root), "compare"]
        if args.cold_only:
            compare_argv.extend(
                [
                    "--cold-only",
                    "--expected-output-rows",
                    str(args.expected_output_rows),
                ]
            )
            if args.expected_output_sha256 is not None:
                compare_argv.extend(
                    ["--expected-output-sha256", args.expected_output_sha256]
                )
        for path in stock_results:
            compare_argv.extend(["--stock-result", str(path)])
        for path in candidate_results:
            compare_argv.extend(["--candidate-result", str(path)])
        run_pair.main(compare_argv)

        destination = args.artifact_root.resolve()
        cloud_manifest = {
            "schema_version": 1,
            "run_id": args.run_id,
            "input": args.input,
            "commits": commits,
            "wheel_sha256": hashes,
            "requested_batch_sizes": batch_sizes,
            "selected_batch_sizes": selected_batch_sizes,
            "fallback": fallback,
            "cold_only": args.cold_only,
            "num_partitions": args.num_partitions,
            "expected_output_rows": args.expected_output_rows,
            "expected_output_sha256": args.expected_output_sha256,
            "cluster_config_sha256": config_hashes,
            "cohort_order": {cohort: list(order) for cohort, order in COHORTS},
        }
        _publish_validated_cloud_evidence(
            pair_root,
            destination,
            run_output=run_output,
            cloud_manifest=cloud_manifest,
            plan_path=stage / "plan.json",
            attempts_path=stage / "attempts",
            preflights=preflights,
        )
        output_cleanup_verified = True
        print(f"validated cloud evidence: {destination}")
        succeeded = True
    except BaseException as error:
        if stage.exists():
            (stage / "run-error.txt").write_text(
                f"{type(error).__name__}: {error}\n"
            )
            preserved_failure_root = _preserve_failed_run(
                stage, args.artifact_root.resolve(), args.run_id
            )
            print(
                f"preserved failed cloud evidence: {preserved_failure_root}",
                file=sys.stderr,
            )
        raise
    finally:
        try:
            if not output_cleanup_verified:
                try:
                    _delete_s3_prefix(run_output)
                except BaseException as cleanup_error:
                    evidence_root = preserved_failure_root or stage
                    if evidence_root.exists():
                        (evidence_root / "cleanup-error.txt").write_text(
                            f"{type(cleanup_error).__name__}: {cleanup_error}\n"
                        )
                    raise
        finally:
            shutil.rmtree(stage, ignore_errors=True)
    if not succeeded:
        raise RuntimeError("cloud run did not produce validated evidence")
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "_preflight":
        raise SystemExit(_preflight(sys.argv[2:]))
    raise SystemExit(main())
