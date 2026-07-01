import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmark.provenance import (
    _archive_sha256_from_direct_url,
    _distribution_content_sha256,
    conda_package_fingerprint,
    discover_parquet_files,
    parse_hashed_runtime_lock,
    parquet_input_manifest,
    validate_conda_environment_against_lock,
    validate_pip_environment_against_lock,
    validate_ray_identity,
)


class _FakeDistribution:
    def __init__(self, site: Path, name: str, version: str, installer: str = "pip"):
        self.metadata = {"Name": name}
        self.version = version
        normalized = name.replace("-", "_")
        self._path = site / f"{normalized}-{version}.dist-info"
        package = site / normalized
        package.mkdir(parents=True)
        self._path.mkdir()
        (package / "__init__.py").write_text(f"VERSION = {version!r}\n")
        (self._path / "METADATA").write_text(f"Name: {name}\nVersion: {version}\n")
        (self._path / "INSTALLER").write_text(installer + "\n")
        self.files = [
            Path(normalized) / "__init__.py",
            Path(self._path.name) / "METADATA",
            Path(self._path.name) / "INSTALLER",
        ]
        self._site = site

    def locate_file(self, path):
        return self._site / path

    def read_text(self, name):
        path = self._path / name
        return path.read_text() if path.exists() else None


class ProvenanceTest(unittest.TestCase):
    def test_distribution_payload_hash_ignores_prefix_specific_bytecode(self):
        with tempfile.TemporaryDirectory() as directory:
            site = Path(directory)
            distribution = _FakeDistribution(site, "attrs", "1.0")
            bytecode = site / "attrs" / "__pycache__" / "__init__.cpython-311.pyc"
            bytecode.parent.mkdir()
            bytecode.write_bytes(b"prefix-one")
            distribution.files.append(bytecode.relative_to(site))

            first = _distribution_content_sha256(distribution)
            bytecode.write_bytes(b"different-prefix")

            self.assertEqual(first, _distribution_content_sha256(distribution))

    def test_explicit_conda_lock_must_match_every_installed_record(self):
        with tempfile.TemporaryDirectory() as directory:
            prefix = Path(directory)
            metadata = prefix / "conda-meta"
            metadata.mkdir()
            url = "https://conda.example/linux-64/python-3.11.conda"
            md5 = "a" * 32
            lock = prefix / "explicit.lock"
            lock.write_text(f"@EXPLICIT\n{url}#{md5}\n")
            record = {
                "name": "python",
                "version": "3.11",
                "build": "0",
                "url": url,
                "md5": md5,
                "files": [],
            }
            path = metadata / "python.json"
            path.write_text(json.dumps(record))
            result = validate_conda_environment_against_lock(lock, prefix)
            self.assertTrue(result["matched"])
            record["md5"] = "b" * 32
            path.write_text(json.dumps(record))
            with self.assertRaisesRegex(RuntimeError, "does not match"):
                validate_conda_environment_against_lock(lock, prefix)

    def test_non_conda_distributions_are_exactly_locked_and_content_hashed(self):
        with tempfile.TemporaryDirectory() as directory:
            prefix = Path(directory)
            (prefix / "conda-meta").mkdir()
            site = prefix / "lib" / "python3.11" / "site-packages"
            site.mkdir(parents=True)
            attrs = _FakeDistribution(site, "attrs", "1.0")
            ray = _FakeDistribution(site, "ray", "3.0.0")
            vendored = _FakeDistribution(
                site / "ray" / "thirdparty_files", "colorama", "0.4.6"
            )
            lock = prefix / "runtime.lock"
            lock.write_text(
                f"attrs==1.0 --hash=sha256:{'a' * 64}\n"
            )
            parsed = parse_hashed_runtime_lock(lock)
            self.assertEqual(parsed["attrs"]["version"], "1.0")
            with patch(
                "benchmark.provenance.importlib.metadata.distributions",
                return_value=[attrs, ray, vendored],
            ):
                result = validate_pip_environment_against_lock(lock, prefix)
            self.assertEqual(result["count"], 1)
            self.assertEqual(len(result["distributions"][0]["content_sha256"]), 64)

    def test_discovers_single_file_and_recursive_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "a.parquet"
            nested = root / "nested" / "b.parquet"
            first.touch()
            nested.parent.mkdir()
            nested.touch()
            self.assertEqual(discover_parquet_files(first), [first.resolve()])
            self.assertEqual(
                discover_parquet_files(root), [first.resolve(), nested.resolve()]
            )

    def test_manifest_sums_footer_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "a.parquet").touch()
            (root / "b.parquet").touch()

            def reader(path):
                return {
                    "num_rows": 10 if path.name == "a.parquet" else 20,
                    "num_row_groups": 2,
                    "schema": "User: int64",
                }

            manifest = parquet_input_manifest(root, metadata_reader=reader)
            self.assertEqual(manifest["num_rows"], 30)
            self.assertEqual(manifest["num_row_groups"], 4)
            self.assertEqual(manifest["num_files"], 2)
            self.assertEqual(len(manifest["sha256"]), 64)

    def test_pep610_archive_hash_variants(self):
        self.assertEqual(
            _archive_sha256_from_direct_url(
                {"archive_info": {"hashes": {"sha256": "ABCD"}}}
            ),
            "abcd",
        )
        self.assertEqual(
            _archive_sha256_from_direct_url(
                {"archive_info": {"hash": "sha256=DCBA"}}
            ),
            "dcba",
        )

    def test_runtime_commit_and_installed_archive_are_both_required(self):
        class Ray:
            __commit__ = "85bdbaa879abcdef"
            __file__ = "/env/site-packages/ray/__init__.py"

        identity = {
            "distribution_version": "3.0.0.dev0",
            "distribution_path": "/env/site-packages",
            "direct_url": {},
            "archive_sha256": "abc123",
        }
        with patch("benchmark.provenance.installed_ray_identity", return_value=identity):
            result = validate_ray_identity(
                Ray,
                expected_commit="85bdbaa879",
                expected_wheel_sha256="abc123",
            )
            self.assertEqual(result["archive_sha256"], "abc123")
            with self.assertRaisesRegex(RuntimeError, "does not match"):
                validate_ray_identity(
                    Ray,
                    expected_commit="85bdbaa879",
                    expected_wheel_sha256="different",
                )
            Ray.__file__ = "/workspace/ray/python/ray/__init__.py"
            with self.assertRaisesRegex(RuntimeError, "outside its wheel"):
                validate_ray_identity(
                    Ray,
                    expected_commit="85bdbaa879",
                    expected_wheel_sha256="abc123",
                )

    def test_conda_fingerprint_changes_with_build_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            prefix = Path(directory)
            metadata = prefix / "conda-meta"
            metadata.mkdir()
            record = {
                "name": "cudf",
                "version": "25.12.0",
                "build": "cuda12_a",
                "build_number": 0,
                "channel": "rapidsai",
                "subdir": "linux-64",
                "md5": "abc",
            }
            path = metadata / "cudf.json"
            path.write_text(json.dumps(record))
            first = conda_package_fingerprint(prefix)
            record["build"] = "cuda12_b"
            path.write_text(json.dumps(record))
            second = conda_package_fingerprint(prefix)
            self.assertEqual(first["count"], 1)
            self.assertNotEqual(first["sha256"], second["sha256"])
