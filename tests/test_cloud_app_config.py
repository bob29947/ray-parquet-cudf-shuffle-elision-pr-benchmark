import unittest

from cloud_benchmark_app import WARM_RUNS, parse_args, semantic_configuration


class CloudAppConfigTest(unittest.TestCase):
    def test_canonical_cloud_configuration_is_fixed_and_version_neutral(self):
        args = parse_args(["--input-uri", "s3://bucket/train.parquet"])
        config = semantic_configuration(args)
        self.assertEqual(config["cluster"]["instance_type"], "g6.4xlarge")
        self.assertEqual(config["cluster"]["gpu_model"], "NVIDIA L4")
        self.assertEqual(config["measurements"], {"cold": 1, "warm": 3})
        self.assertEqual(
            config["expected_logical_counts"],
            {"input_rows": 191_957_576, "output_rows": 614_874},
        )
        self.assertEqual(
            config["actor_pool"],
            {"size": 4, "max_tasks_in_flight_per_actor": 1},
        )
        self.assertEqual(
            config["zero_copy_batch"],
            {"map_batches": True, "map_groups": True},
        )
        self.assertNotIn("ray_version", config)
        self.assertEqual(WARM_RUNS, 3)

    def test_scaled_expected_counts_are_explicit_and_version_neutral(self):
        args = parse_args(
            [
                "--input-uri",
                "s3://bucket/steady-v3-x2",
                "--num-partitions",
                "8",
                "--expected-input-rows",
                "383915152",
                "--expected-output-rows",
                "1229748",
            ]
        )
        self.assertEqual(
            semantic_configuration(args)["expected_logical_counts"],
            {"input_rows": 383_915_152, "output_rows": 1_229_748},
        )

    def test_invalid_cluster_shape_and_non_s3_inputs_fail_closed(self):
        with self.assertRaises(SystemExit):
            parse_args(["--input-uri", "/tmp/train.parquet"])
        with self.assertRaises(SystemExit):
            parse_args(
                [
                    "--input-uri",
                    "s3://bucket/train.parquet",
                    "--cluster-nodes",
                    "3",
                ]
            )
        with self.assertRaises(SystemExit):
            parse_args(
                [
                    "--input-uri",
                    "s3://bucket/train.parquet",
                    "--expected-output-rows",
                    "0",
                ]
            )

    def test_tokenizer_zero_copy_mode_is_explicitly_configurable(self):
        args = parse_args(
            [
                "--input-uri",
                "s3://bucket/train.parquet",
                "--no-zero-copy-batch",
            ]
        )
        self.assertFalse(args.zero_copy_batch)
        self.assertEqual(
            semantic_configuration(args)["zero_copy_batch"],
            {"map_batches": False, "map_groups": True},
        )


if __name__ == "__main__":
    unittest.main()
