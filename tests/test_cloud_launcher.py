import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from run_cloud_pair import main, parse_args, render_cluster_config


class CloudLauncherTest(unittest.TestCase):
    @staticmethod
    def _required_files(root):
        base_wheel = root / "ray-base-cp310-cp310-manylinux2014_x86_64.whl"
        optimized_wheel = root / "ray-optimized-cp310-cp310-manylinux2014_x86_64.whl"
        template = root / "cluster.yaml"
        base_wheel.touch()
        optimized_wheel.touch()
        template.write_text(
            "name: __CLUSTER_NAME__\n"
            "code: __CODE_BUNDLE__\n"
            "wheel: __WHEEL_BUNDLE__/__RAY_WHEEL_FILE__\n"
        )
        return base_wheel, optimized_wheel, template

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

    def test_stability_tuned_mode_requires_explicit_values_and_rationale(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            base_wheel, optimized_wheel, template = self._required_files(root)
            required = [
                "--base-wheel",
                str(base_wheel),
                "--optimized-wheel",
                str(optimized_wheel),
                "--optimized-commit",
                "b" * 40,
                "--cluster-template",
                str(template),
                "--pair-mode",
                "stability-tuned",
                "--base-batch-size",
                "262144",
                "--optimized-batch-size",
                "2097152",
                "--no-base-zero-copy-batch",
                "--optimized-zero-copy-batch",
            ]
            with self.assertRaises(SystemExit):
                parse_args(required)
            args = parse_args(
                [
                    *required,
                    "--stability-tuning-rationale",
                    "Stock Ray needs a smaller stable tokenizer batch.",
                ]
            )
            self.assertEqual(args.comparison_contract["mode"], "stability-tuned")
            self.assertEqual(
                args.comparison_contract["arms"]["base"],
                {
                    "batch_size": 262_144,
                    "tokenizer_zero_copy_batch": False,
                },
            )

    def test_exact_mode_rejects_per_arm_exceptions(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            base_wheel, optimized_wheel, template = self._required_files(root)
            with self.assertRaises(SystemExit):
                parse_args(
                    [
                        "--base-wheel",
                        str(base_wheel),
                        "--optimized-wheel",
                        str(optimized_wheel),
                        "--optimized-commit",
                        "b" * 40,
                        "--cluster-template",
                        str(template),
                        "--base-batch-size",
                        "262144",
                    ]
                )

    def test_tuned_dry_run_records_both_reviewed_argv_and_hashes(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            base_wheel, optimized_wheel, template = self._required_files(root)
            artifact_root = root / "artifacts"
            return_code = main(
                [
                    "--base-wheel",
                    str(base_wheel),
                    "--optimized-wheel",
                    str(optimized_wheel),
                    "--optimized-commit",
                    "b" * 40,
                    "--cluster-template",
                    str(template),
                    "--artifact-root",
                    str(artifact_root),
                    "--run-id",
                    "tuned-test",
                    "--pair-mode",
                    "stability-tuned",
                    "--base-batch-size",
                    "262144",
                    "--optimized-batch-size",
                    "2097152",
                    "--no-base-zero-copy-batch",
                    "--optimized-zero-copy-batch",
                    "--stability-tuning-rationale",
                    "Stock Ray needs a smaller stable tokenizer batch.",
                ]
            )
            self.assertEqual(return_code, 0)
            plan = json.loads((artifact_root / "plan.json").read_text())
            self.assertEqual(plan["comparison_contract"]["mode"], "stability-tuned")
            self.assertNotEqual(
                plan["application_argv_sha256_by_arm"]["base"],
                plan["application_argv_sha256_by_arm"]["optimized"],
            )
            self.assertIn(
                "--no-zero-copy-batch",
                plan["application_argv_by_arm"]["base"],
            )
            self.assertIn(
                "--zero-copy-batch",
                plan["application_argv_by_arm"]["optimized"],
            )
            self.assertEqual(
                plan["arms"]["base"]["application_argv_sha256"],
                plan["application_argv_sha256_by_arm"]["base"],
            )
            self.assertEqual(
                plan["semantic_configuration_by_arm"]["base"]["batch_size"],
                262_144,
            )
            self.assertEqual(
                plan["semantic_configuration_by_arm"]["optimized"]["zero_copy_batch"][
                    "map_batches"
                ],
                True,
            )
            self.assertEqual(
                plan["arms"]["optimized"]["semantic_configuration_sha256"],
                plan["semantic_configuration_sha256_by_arm"]["optimized"],
            )


if __name__ == "__main__":
    unittest.main()
