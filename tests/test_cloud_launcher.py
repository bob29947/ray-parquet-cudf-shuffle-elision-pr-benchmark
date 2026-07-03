import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from run_cloud_pair import parse_args, render_cluster_config


class CloudLauncherTest(unittest.TestCase):
    def test_parser_carries_scaled_expected_counts(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            base_wheel = root / "ray-base-cp310-cp310-manylinux2014_x86_64.whl"
            optimized_wheel = (
                root / "ray-optimized-cp310-cp310-manylinux2014_x86_64.whl"
            )
            template = root / "cluster.yaml"
            base_wheel.touch()
            optimized_wheel.touch()
            template.write_text("cluster_name: test\n")
            required = [
                "--base-wheel",
                str(base_wheel),
                "--optimized-wheel",
                str(optimized_wheel),
                "--optimized-commit",
                "b" * 40,
                "--cluster-template",
                str(template),
            ]
            args = parse_args(
                [
                    *required,
                    "--num-partitions",
                    "8",
                    "--expected-input-rows",
                    "383915152",
                    "--expected-output-rows",
                    "1229748",
                ]
            )
            self.assertEqual(args.expected_input_rows, 383_915_152)
            self.assertEqual(args.expected_output_rows, 1_229_748)
            with self.assertRaises(SystemExit):
                parse_args([*required, "--expected-input-rows", "0"])

    def test_cluster_template_render_replaces_every_operational_token(self):
        template = (
            "name: __CLUSTER_NAME__\n"
            "code: __CODE_BUNDLE__\n"
            "wheel: __WHEEL_BUNDLE__/__RAY_WHEEL_FILE__\n"
        )
        rendered = render_cluster_config(
            template,
            cluster_name="cluster-base",
            code_bundle=Path("/tmp/code"),
            wheel_bundle=Path("/tmp/wheel"),
            wheel_name="ray-3.0.0-cp310-cp310-linux_x86_64.whl",
        )
        self.assertNotIn("__", rendered)
        self.assertIn("cluster-base", rendered)
        self.assertIn("/tmp/wheel/ray-3.0.0-cp310-cp310-linux_x86_64.whl", rendered)

    def test_cluster_template_render_fails_on_missing_tokens(self):
        with self.assertRaisesRegex(ValueError, "missing token"):
            render_cluster_config(
                "name: __CLUSTER_NAME__",
                cluster_name="cluster-base",
                code_bundle=Path("/tmp/code"),
                wheel_bundle=Path("/tmp/wheel"),
                wheel_name="ray.whl",
            )


if __name__ == "__main__":
    unittest.main()
