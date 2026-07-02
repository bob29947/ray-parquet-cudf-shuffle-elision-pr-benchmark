#!/usr/bin/env python3
"""Verify IAM-backed cuDF/KvikIO reads once on every benchmark node."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _probe(input_uri: str) -> dict[str, object]:
    import os
    import platform

    import botocore.session

    session = botocore.session.get_session()
    credentials = session.get_credentials()
    if credentials is None:
        raise RuntimeError("instance-role credentials are unavailable")
    frozen = credentials.get_frozen_credentials()
    os.environ["AWS_ACCESS_KEY_ID"] = frozen.access_key
    os.environ["AWS_SECRET_ACCESS_KEY"] = frozen.secret_key
    if frozen.token:
        os.environ["AWS_SESSION_TOKEN"] = frozen.token
    os.environ.setdefault("AWS_DEFAULT_REGION", "us-west-2")
    os.environ.setdefault("AWS_REGION", os.environ["AWS_DEFAULT_REGION"])
    os.environ["KVIKIO_NTHREADS"] = "8"
    os.environ["KVIKIO_TASK_SIZE"] = str(4 * 1024**2)

    import cudf
    import kvikio
    import kvikio.defaults as kvikio_defaults
    from kvikio.remote_file import is_remote_file_available

    if not is_remote_file_available():
        raise RuntimeError("KvikIO RemoteFile support is unavailable")
    kvikio_defaults.set({"num_threads": 8, "task_size": 4 * 1024**2})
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
    if len(frame) <= 0:
        raise RuntimeError("KvikIO smoke read returned no rows")
    return {
        "hostname": platform.node(),
        "rows": len(frame),
        "columns": list(frame.columns),
        "kvikio_version": getattr(kvikio, "__version__", "unknown"),
        "num_threads": int(kvikio_defaults.get("num_threads")),
        "task_size": int(kvikio_defaults.get("task_size")),
        "kvikio_remote_io": bool(cudf.get_option("kvikio_remote_io")),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-uri", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import ray
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    ray.init(address="auto")
    alive = sorted(
        (node for node in ray.nodes() if node.get("Alive")),
        key=lambda node: str(node["NodeID"]),
    )
    if len(alive) != 4:
        raise RuntimeError(f"expected four live nodes, got {len(alive)}")
    @ray.remote(num_cpus=0, num_gpus=1)
    class ProbeActor:
        def run(self, input_uri: str) -> dict[str, object]:
            return _probe(input_uri)

    actors = [
        ProbeActor.options(
            scheduling_strategy=NodeAffinitySchedulingStrategy(
                node_id=str(node["NodeID"]), soft=False
            )
        ).remote()
        for node in alive
    ]
    try:
        results = ray.get([actor.run.remote(args.input_uri) for actor in actors])
    finally:
        for actor in actors:
            ray.kill(actor, no_restart=True)
    if len({int(result["rows"]) for result in results}) != 1:
        raise RuntimeError(f"nodes returned different row counts: {results}")
    document = {"status": "success", "nodes": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    ray.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
