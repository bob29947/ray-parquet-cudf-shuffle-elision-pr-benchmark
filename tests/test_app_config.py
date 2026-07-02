import argparse
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmark_app import (
    MIN_RAY_TEMP_FREE_BYTES,
    _validate_resources,
    parse_args,
    parse_cpu_set,
    prepare_ray_storage,
)


class AppConfigTest(unittest.TestCase):
    def test_ray_temp_and_spill_are_on_large_requested_filesystem(self):
        with tempfile.TemporaryDirectory() as directory:
            usage = shutil._ntuple_diskusage(
                MIN_RAY_TEMP_FREE_BYTES * 4,
                MIN_RAY_TEMP_FREE_BYTES,
                MIN_RAY_TEMP_FREE_BYTES * 3,
            )
            with patch("benchmark_app.shutil.disk_usage", return_value=usage):
                storage = prepare_ray_storage(Path(directory) / "ray")
            self.assertTrue(Path(storage["session"]).is_dir())
            self.assertTrue(Path(storage["spill"]).is_dir())

    def test_ray_temp_preserves_short_symlink_for_socket_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "a-very-long-artifact-storage-target"
            target.mkdir()
            alias = root / "short"
            alias.symlink_to(target, target_is_directory=True)
            with patch(
                "benchmark_app.shutil.disk_usage",
                return_value=shutil._ntuple_diskusage(10**15, 1, 10**15),
            ):
                storage = prepare_ray_storage(alias)
            self.assertEqual(storage["socket_alias"], str(alias.absolute()))
            self.assertTrue(storage["session"].startswith(str(alias.absolute())))
            self.assertEqual(storage["root"], str(target.resolve()))

    def test_ray_temp_rejects_nearly_full_filesystem(self):
        with tempfile.TemporaryDirectory() as directory:
            usage = shutil._ntuple_diskusage(
                MIN_RAY_TEMP_FREE_BYTES,
                MIN_RAY_TEMP_FREE_BYTES - 1,
                1,
            )
            with patch("benchmark_app.shutil.disk_usage", return_value=usage):
                with self.assertRaisesRegex(RuntimeError, "insufficient free space"):
                    prepare_ray_storage(Path(directory) / "ray")

    def test_cpu_set_parser_is_exact(self):
        self.assertEqual(parse_cpu_set("0-2,4,6-7"), (0, 1, 2, 4, 6, 7))
        with self.assertRaisesRegex(ValueError, "invalid CPU range"):
            parse_cpu_set("4-2")

    def test_partition_parser_allows_worker_multiples(self):
        required = ["--input", "input", "--shuffle", "hash"]
        self.assertEqual(parse_args(required).num_partitions, 4)
        self.assertEqual(
            parse_args([*required, "--num-partitions", "8"]).num_partitions,
            8,
        )
        for invalid in (2, 6):
            with self.assertRaises(SystemExit):
                parse_args([*required, "--num-partitions", str(invalid)])

    def test_resource_gate_requires_64_cpu_affinity_and_four_v100s(self):
        args = argparse.Namespace(cpu_set="0-63", cluster_cpus=64, cluster_gpus=4)
        resources = {
            "cpu_affinity": list(range(64)),
            "cluster_cpu": 64.0,
            "cluster_gpu": 4.0,
            "cuda_visible_devices": "0,1,2,3",
            "gpu_inventory": [
                {"name": "Tesla V100-SXM3-32GB-H", "memory_mib": 32768}
                for _ in range(4)
            ],
        }
        _validate_resources(args, {"resources": resources})
        resources["cluster_gpu"] = 16.0
        with self.assertRaisesRegex(RuntimeError, "exactly 4 GPUs"):
            _validate_resources(args, {"resources": resources})
