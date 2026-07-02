import unittest
from pathlib import Path

from run_cloud_pair import render_cluster_config


class CloudLauncherTest(unittest.TestCase):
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
