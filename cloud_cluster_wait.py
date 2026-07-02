#!/usr/bin/env python3
"""Wait for the exact four-node Ray cluster without touching benchmark input."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout-seconds", type=float, default=1_800)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import ray

    ray.init(address="auto")
    deadline = time.monotonic() + args.timeout_seconds
    last = None
    while time.monotonic() < deadline:
        alive = [node for node in ray.nodes() if node.get("Alive")]
        resources = ray.cluster_resources()
        last = {
            "alive_nodes": len(alive),
            "cpu": float(resources.get("CPU", 0)),
            "gpu": float(resources.get("GPU", 0)),
        }
        if last == {"alive_nodes": 4, "cpu": 64.0, "gpu": 4.0}:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(last, indent=2, sort_keys=True) + "\n")
            ray.shutdown()
            return 0
        time.sleep(5)
    ray.shutdown()
    raise TimeoutError(f"cluster did not reach 4 nodes/64 CPUs/4 GPUs: {last}")


if __name__ == "__main__":
    raise SystemExit(main())
