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
            config["actor_pool"],
            {"size": 4, "max_tasks_in_flight_per_actor": 1},
        )
        self.assertNotIn("ray_version", config)
        self.assertEqual(WARM_RUNS, 3)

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


if __name__ == "__main__":
    unittest.main()
