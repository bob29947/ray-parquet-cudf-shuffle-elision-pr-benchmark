#!/usr/bin/env python3
"""Run two reversed, fresh-cluster S3 cohorts and retain one validated result."""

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
import tempfile
import time
import urllib.parse
from pathlib import Path
from typing import Sequence

import run_pair


ROOT = Path(__file__).resolve().parent
REMOTE_ROOT = "/home/ray/benchmark"
REMOTE_RESULTS = "/home/ray/benchmark-results"
COHORTS = (
    ("stock-first", ("stock", "candidate")),
    ("candidate-first", ("candidate", "stock")),
)
BENCHMARK_FILES = (
    "pipeline.py",
    "workload.py",
    "run_pair.py",
    "run_cloud.py",
    "environment/cloud-py311.requirements.txt",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run(
    command: Sequence[object], *, check: bool = True
) -> subprocess.CompletedProcess:
    print("+", shlex.join(str(item) for item in command), flush=True)
    completed = subprocess.run([str(item) for item in command], check=False)
    if check and completed.returncode:
        raise RuntimeError(f"command failed with exit code {completed.returncode}")
    return completed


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
    ]
    return f"cd {REMOTE_ROOT} && PYTHONHASHSEED=0 PYTHONNOUSERSITE=1 {shlex.join(argv)}"


def _launch_arm(
    *,
    ray_cli: Path,
    config: Path,
    cohort: str,
    arm: str,
    arm_ordinal: int,
    input_uri: str,
    output_root: str,
    commit: str,
    wheel_sha256: str,
    batch_size: int,
    local_results: Path,
) -> tuple[list[Path], Path]:
    remote = f"{REMOTE_RESULTS}/{cohort}-{arm}"
    local = local_results / cohort / arm
    local.mkdir(parents=True)
    failure: BaseException | None = None
    try:
        _run([ray_cli, "up", "-y", "--no-config-cache", config])
        _run(
            [
                ray_cli,
                "exec",
                "--no-config-cache",
                "--run-env",
                "docker",
                config,
                f"mkdir -p {remote} && cd {REMOTE_ROOT} && python -u run_cloud.py "
                f"_preflight --input {shlex.quote(input_uri)} --output {remote}/preflight.json",
            ]
        )
        preflight = local / "preflight.json"
        _run([ray_cli, "rsync-down", config, f"{remote}/preflight.json", preflight])
        document = json.loads(preflight.read_text())
        if document.get("status") != "success" or len(document.get("nodes", ())) != 4:
            raise RuntimeError("cluster preflight did not prove four KvikIO nodes")

        results = []
        for trial in range(4):
            phase = "cold" if trial == 0 else "warm"
            label = f"{cohort}-{arm}-{trial}"
            remote_result = f"{remote}/{trial}.json"
            command = _pipeline_command(
                input_uri=input_uri,
                output_uri=_join_s3(output_root, cohort, arm, trial),
                result_path=remote_result,
                label=label,
                phase=phase,
                cohort=cohort,
                trial=trial,
                commit=commit,
                wheel_sha256=wheel_sha256,
                batch_size=batch_size,
            )
            orchestrator_started_at_unix_ns = time.time_ns()
            _run(
                [
                    ray_cli,
                    "exec",
                    "--no-config-cache",
                    "--run-env",
                    "docker",
                    config,
                    command,
                ]
            )
            orchestrator_completed_at_unix_ns = time.time_ns()
            local_result = local / f"{trial}.json"
            _run([ray_cli, "rsync-down", config, remote_result, local_result])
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
        return results, preflight
    except BaseException as error:
        failure = error
        raise
    finally:
        down = _run([ray_cli, "down", "-y", config], check=False)
        if down.returncode and failure is None:
            raise RuntimeError("ray down failed; inspect the cluster before continuing")


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock-wheel", type=Path, required=True)
    parser.add_argument("--candidate-wheel", type=Path, required=True)
    parser.add_argument("--stock-commit", required=True)
    parser.add_argument("--candidate-commit", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--stock-batch-size", type=int, default=1_048_576)
    parser.add_argument("--candidate-batch-size", type=int, default=1_048_576)
    parser.add_argument(
        "--run-id", default=time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    )
    parser.add_argument(
        "--ray-cli", type=Path, default=Path(shutil.which("ray") or "ray")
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
    return args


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
    run_output = _join_s3(args.output_root, args.run_id)
    _delete_s3_prefix(run_output)
    stage = Path(tempfile.mkdtemp(prefix=".cloud-run-", dir=ROOT))
    benchmark_directory = _stage_benchmark_source(stage / "benchmark")
    stock_results: list[Path] = []
    candidate_results: list[Path] = []
    preflights: list[tuple[str, str, Path]] = []
    config_hashes = {}
    try:
        template = args.cluster_template.read_text()
        for cohort, order in COHORTS:
            for arm_ordinal, arm in enumerate(order):
                wheel_directory = stage / "wheels" / arm
                wheel_directory.mkdir(parents=True, exist_ok=True)
                mounted_wheel = wheel_directory / wheels[arm].name
                if not mounted_wheel.exists():
                    shutil.copy2(wheels[arm], mounted_wheel)
                cluster_name = f"ray-elision-{args.run_id}-{cohort[:2]}-{arm[0]}"
                rendered = _render_config(
                    template,
                    cluster_name=cluster_name,
                    benchmark_directory=benchmark_directory,
                    wheel_directory=wheel_directory,
                    wheel_name=mounted_wheel.name,
                )
                config = stage / "clusters" / f"{cohort}-{arm}.yaml"
                config.parent.mkdir(parents=True, exist_ok=True)
                config.write_text(rendered)
                config_hashes[f"{cohort}/{arm}"] = hashlib.sha256(
                    rendered.encode()
                ).hexdigest()
                results, preflight = _launch_arm(
                    ray_cli=args.ray_cli,
                    config=config,
                    cohort=cohort,
                    arm=arm,
                    arm_ordinal=arm_ordinal,
                    input_uri=args.input,
                    output_root=run_output,
                    commit=commits[arm],
                    wheel_sha256=hashes[arm],
                    batch_size=batch_sizes[arm],
                    local_results=stage / "results",
                )
                (stock_results if arm == "stock" else candidate_results).extend(results)
                preflights.append((cohort, arm, preflight))

        compare_argv = ["--artifact-root", str(args.artifact_root), "compare"]
        for path in stock_results:
            compare_argv.extend(["--stock-result", str(path)])
        for path in candidate_results:
            compare_argv.extend(["--candidate-result", str(path)])
        run_pair.main(compare_argv)

        destination = args.artifact_root.resolve()
        preflight_root = destination / "preflight"
        preflight_root.mkdir()
        for cohort, arm, path in preflights:
            shutil.copy2(path, preflight_root / f"{cohort}-{arm}.json")
        cloud_manifest = {
            "schema_version": 1,
            "run_id": args.run_id,
            "input": args.input,
            "output_cleaned": run_output,
            "commits": commits,
            "wheel_sha256": hashes,
            "batch_sizes": batch_sizes,
            "cluster_config_sha256": config_hashes,
            "cohort_order": {cohort: list(order) for cohort, order in COHORTS},
        }
        (destination / "cloud-manifest.json").write_text(
            json.dumps(cloud_manifest, indent=2, sort_keys=True) + "\n"
        )
        print(f"validated cloud evidence: {destination}")
    finally:
        try:
            _delete_s3_prefix(run_output)
        finally:
            shutil.rmtree(stage, ignore_errors=True)
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "_preflight":
        raise SystemExit(_preflight(sys.argv[2:]))
    raise SystemExit(main())
