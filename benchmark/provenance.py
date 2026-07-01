"""Provenance, immutable input manifests, and runtime identity checks."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping
from urllib.parse import urldefrag


DEPENDENCY_DISTRIBUTIONS = {
    "numpy": ("numpy",),
    "pyarrow": ("pyarrow",),
    "cudf": ("cudf-cu12", "cudf"),
    "cupy": ("cupy-cuda12x", "cupy"),
    "rapidsmpf": ("rapidsmpf-cu12", "rapidsmpf"),
    "ucxx": ("ucxx-cu12", "ucxx"),
    "rmm": ("rmm-cu12", "rmm"),
}

_NORMALIZE_DISTRIBUTION = re.compile(r"[-_.]+")
_HASHED_REQUIREMENT = re.compile(
    r"^([A-Za-z0-9_.-]+)==([^\s]+)\s+--hash=sha256:([0-9a-fA-F]{64})$"
)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_digest(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def normalize_distribution_name(name: str) -> str:
    return _NORMALIZE_DISTRIBUTION.sub("-", name).lower()


def source_bundle_digest(paths: Iterable[str | Path]) -> str:
    root_paths = sorted(Path(path).resolve() for path in paths)
    files: list[tuple[str, Path]] = []
    for root in root_paths:
        if root.is_file():
            files.append((root.name, root))
        else:
            for child in sorted(root.rglob("*.py")):
                if "__pycache__" not in child.parts:
                    files.append((f"{root.name}/{child.relative_to(root)}", child))
    digest = hashlib.sha256()
    for name, path in files:
        digest.update(name.encode())
        digest.update(b"\0")
        digest.update(bytes.fromhex(sha256_file(path)))
    return digest.hexdigest()


def discover_parquet_files(path: str | Path) -> list[Path]:
    """Resolve a single Parquet file or a recursive Parquet directory."""
    root = Path(path).expanduser().resolve()
    if root.is_file():
        if root.suffix.lower() != ".parquet":
            raise ValueError(f"input file is not Parquet: {root}")
        return [root]
    if not root.is_dir():
        raise ValueError(f"Parquet input does not exist: {root}")
    files = sorted(item for item in root.rglob("*.parquet") if item.is_file())
    if not files:
        raise ValueError(f"no Parquet files found under {root}")
    return files


def file_inventory(path: str | Path, suffix: str = ".parquet") -> list[dict[str, object]]:
    root = Path(path).expanduser().resolve()
    if root.is_file():
        candidates = [root]
    elif root.is_dir():
        candidates = sorted(item for item in root.rglob(f"*{suffix}") if item.is_file())
    else:
        raise ValueError(f"inventory path does not exist: {root}")
    inventory = []
    for item in candidates:
        stat = item.stat()
        inventory.append(
            {
                "path": str(item),
                "relative_path": item.name if root.is_file() else str(item.relative_to(root)),
                "bytes": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            }
        )
    return inventory


def _pyarrow_metadata_reader(path: Path) -> Mapping[str, object]:
    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(path)
    metadata = parquet.metadata
    return {
        "num_rows": int(metadata.num_rows),
        "num_row_groups": int(metadata.num_row_groups),
        "schema": str(parquet.schema_arrow),
    }


def parquet_input_manifest(
    path: str | Path,
    *,
    metadata_reader: Callable[[Path], Mapping[str, object]] | None = None,
) -> dict[str, object]:
    """Build a footer-backed immutable identity manifest for an input split."""
    root = Path(path).expanduser().resolve()
    reader = metadata_reader or _pyarrow_metadata_reader
    files = []
    for item in discover_parquet_files(root):
        stat = item.stat()
        metadata = dict(reader(item))
        files.append(
            {
                "path": str(item),
                "relative_path": item.name if root.is_file() else str(item.relative_to(root)),
                "bytes": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
                "num_rows": int(metadata["num_rows"]),
                "num_row_groups": int(metadata["num_row_groups"]),
                "schema_sha256": hashlib.sha256(str(metadata["schema"]).encode()).hexdigest(),
            }
        )
    manifest = {
        "root": str(root),
        "files": files,
        "num_files": len(files),
        "num_rows": sum(int(item["num_rows"]) for item in files),
        "num_row_groups": sum(int(item["num_row_groups"]) for item in files),
    }
    manifest["sha256"] = stable_digest(manifest)
    return manifest


def inventory_digest(inventory: list[dict[str, object]]) -> str:
    return stable_digest(inventory)


def _distribution_version(candidates: Iterable[str]) -> str | None:
    for name in candidates:
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return None


def dependency_versions() -> dict[str, str | None]:
    return {
        logical_name: _distribution_version(candidates)
        for logical_name, candidates in DEPENDENCY_DISTRIBUTIONS.items()
    }


def conda_package_fingerprint(prefix: str | Path | None = None) -> dict[str, object]:
    """Fingerprint realized Conda package names, versions, builds, and hashes."""
    conda_meta = Path(prefix or sys.prefix) / "conda-meta"
    if not conda_meta.is_dir():
        raise RuntimeError(
            f"benchmark interpreter is not in a realized Conda environment: {conda_meta}"
        )
    records = []
    for path in sorted(conda_meta.glob("*.json")):
        document = json.loads(path.read_text())
        records.append(
            {
                "name": document.get("name"),
                "version": document.get("version"),
                "build": document.get("build"),
                "build_number": document.get("build_number"),
                "channel": document.get("channel"),
                "subdir": document.get("subdir"),
                "md5": document.get("md5"),
                "sha256": document.get("sha256"),
            }
        )
    if not records:
        raise RuntimeError(f"no Conda package records found under {conda_meta}")
    return {
        "count": len(records),
        "sha256": stable_digest(records),
    }


def parse_explicit_conda_lock(path: str | Path) -> list[dict[str, str]]:
    """Parse the exact URLs and MD5 hashes in a Conda explicit lock."""
    lock_path = Path(path).expanduser().resolve()
    lines = [line.strip() for line in lock_path.read_text().splitlines()]
    meaningful = [line for line in lines if line and not line.startswith("#")]
    if not meaningful or meaningful[0] != "@EXPLICIT":
        raise ValueError(f"not a Conda explicit lock: {lock_path}")
    records = []
    for line in meaningful[1:]:
        if "://" not in line:
            raise ValueError(f"invalid explicit-lock entry: {line!r}")
        url, digest = urldefrag(line)
        if not re.fullmatch(r"[0-9a-fA-F]{32}", digest):
            raise ValueError(f"explicit-lock entry has no MD5 fragment: {line!r}")
        records.append({"url": url, "md5": digest.lower()})
    if not records:
        raise ValueError("Conda explicit lock contains no package records")
    return sorted(records, key=lambda item: (item["url"], item["md5"]))


def validate_conda_environment_against_lock(
    lock_path: str | Path,
    prefix: str | Path | None = None,
) -> dict[str, object]:
    """Prove that every realized Conda package is exactly in the explicit lock."""
    expected = parse_explicit_conda_lock(lock_path)
    conda_meta = Path(prefix or sys.prefix).resolve() / "conda-meta"
    if not conda_meta.is_dir():
        raise RuntimeError(f"missing realized Conda metadata: {conda_meta}")
    actual = []
    for path in sorted(conda_meta.glob("*.json")):
        document = json.loads(path.read_text())
        url = document.get("url")
        md5 = document.get("md5")
        if not isinstance(url, str) or not isinstance(md5, str):
            raise RuntimeError(f"Conda package record lacks URL/MD5 identity: {path}")
        actual.append({"url": url, "md5": md5.lower()})
    actual.sort(key=lambda item: (item["url"], item["md5"]))
    if actual != expected:
        expected_pairs = {(item["url"], item["md5"]) for item in expected}
        actual_pairs = {(item["url"], item["md5"]) for item in actual}
        missing = sorted(expected_pairs - actual_pairs)[:5]
        extra = sorted(actual_pairs - expected_pairs)[:5]
        raise RuntimeError(
            "installed Conda environment does not match its explicit lock: "
            f"missing={missing}, extra={extra}"
        )
    return {"matched": True, "count": len(actual), "sha256": stable_digest(actual)}


def parse_hashed_runtime_lock(path: str | Path) -> dict[str, dict[str, str]]:
    """Parse a pinned, one-wheel-per-package pip requirements lock."""
    lock_path = Path(path).expanduser().resolve()
    requirements: dict[str, dict[str, str]] = {}
    for raw_line in lock_path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line == "--only-binary=:all:":
            continue
        match = _HASHED_REQUIREMENT.fullmatch(line)
        if match is None:
            raise ValueError(f"runtime lock line is not exactly pinned and hashed: {line!r}")
        raw_name, version, archive_sha256 = match.groups()
        name = normalize_distribution_name(raw_name)
        if name == "ray":
            raise ValueError("runtime dependency lock must not contain Ray")
        if name in requirements:
            raise ValueError(f"duplicate runtime dependency: {name}")
        requirements[name] = {
            "name": name,
            "version": version,
            "archive_sha256": archive_sha256.lower(),
        }
    if not requirements:
        raise ValueError("runtime dependency lock is empty")
    return requirements


def _conda_owned_distribution_paths(prefix: Path) -> set[Path]:
    owned: set[Path] = set()
    for record_path in sorted((prefix / "conda-meta").glob("*.json")):
        document = json.loads(record_path.read_text())
        for relative in document.get("files", ()):
            text = str(relative)
            marker = ".dist-info/"
            if marker not in text:
                continue
            dist_info = text.split(marker, 1)[0] + ".dist-info"
            owned.add((prefix / dist_info).resolve())
    return owned


def _conda_package_names(prefix: Path) -> set[str]:
    names = set()
    for record_path in sorted((prefix / "conda-meta").glob("*.json")):
        document = json.loads(record_path.read_text())
        name = document.get("name")
        if isinstance(name, str):
            names.add(normalize_distribution_name(name))
    return names


def _distribution_content_sha256(distribution: Any) -> str:
    """Hash installed package payloads while excluding prefix-specific scripts."""
    site_root = Path(distribution.locate_file("")).resolve()
    digest = hashlib.sha256()
    files_hashed = 0
    for relative in sorted(distribution.files or (), key=str):
        relative_path = Path(str(relative))
        if relative_path.name == "RECORD":
            # pip rewrites RECORD with hashes of prefix-specific console
            # scripts. We hash the installed in-environment payloads directly
            # and intentionally exclude this derived manifest.
            continue
        if relative_path.suffix == ".pyc" or "__pycache__" in relative_path.parts:
            # Bytecode embeds the absolute installation prefix in ``co_filename``.
            # It is derived from the locked source payload and must not make two
            # otherwise identical cloned environments compare different.
            continue
        path = Path(distribution.locate_file(relative)).resolve()
        try:
            normalized = path.relative_to(site_root)
        except ValueError:
            # Console scripts contain an environment-specific shebang and live
            # outside site-packages. The imported package payload is invariant.
            continue
        if not path.is_file():
            continue
        digest.update(str(normalized).encode())
        digest.update(b"\0")
        digest.update(bytes.fromhex(sha256_file(path)))
        files_hashed += 1
    if files_hashed == 0:
        raise RuntimeError(
            f"installed distribution has no hashable payload: {distribution}"
        )
    digest.update(files_hashed.to_bytes(8, "little"))
    return digest.hexdigest()


def validate_pip_environment_against_lock(
    lock_path: str | Path,
    prefix: str | Path | None = None,
) -> dict[str, object]:
    """Validate and content-hash every non-Conda, non-Ray distribution."""
    expected = parse_hashed_runtime_lock(lock_path)
    environment_prefix = Path(prefix or sys.prefix).resolve()
    conda_owned = _conda_owned_distribution_paths(environment_prefix)
    conda_names = _conda_package_names(environment_prefix)
    installed: dict[str, dict[str, str]] = {}
    distributions = list(importlib.metadata.distributions())
    ray_package_roots = {
        Path(distribution.locate_file("ray")).resolve()
        for distribution in distributions
        if normalize_distribution_name(str(distribution.metadata.get("Name") or ""))
        == "ray"
    }
    for distribution in distributions:
        raw_name = distribution.metadata.get("Name")
        if not raw_name:
            raise RuntimeError(f"installed distribution has no Name metadata: {distribution}")
        name = normalize_distribution_name(str(raw_name))
        if name == "ray":
            continue
        distribution_path = Path(getattr(distribution, "_path", "")).resolve()
        if any(
            distribution_path.is_relative_to(ray_root)
            for ray_root in ray_package_roots
        ):
            # Ray intentionally vendors psutil/colorama (with their dist-info)
            # beneath ``ray/thirdparty_files``. The Ray wheel archive hash covers
            # these payloads; they aren't independent environment dependencies.
            continue
        installer = (distribution.read_text("INSTALLER") or "").strip().lower()
        if (
            distribution_path in conda_owned
            or installer == "conda"
            or (installer != "pip" and name in conda_names)
        ):
            continue
        if name in installed:
            raise RuntimeError(f"duplicate non-Conda distribution: {name}")
        installed[name] = {
            "name": name,
            "version": str(distribution.version),
            "content_sha256": _distribution_content_sha256(distribution),
        }
    if set(installed) != set(expected):
        raise RuntimeError(
            "non-Conda Python distributions do not match the runtime lock: "
            f"missing={sorted(set(expected) - set(installed))}, "
            f"extra={sorted(set(installed) - set(expected))}"
        )
    for name, expected_record in expected.items():
        if installed[name]["version"] != expected_record["version"]:
            raise RuntimeError(
                f"runtime dependency {name} has version {installed[name]['version']}, "
                f"expected {expected_record['version']}"
            )
        installed[name]["archive_sha256"] = expected_record["archive_sha256"]
    records = [installed[name] for name in sorted(installed)]
    return {
        "count": len(records),
        "sha256": stable_digest(records),
        "distributions": records,
    }


def _archive_sha256_from_direct_url(document: Mapping[str, Any]) -> str | None:
    archive = document.get("archive_info")
    if not isinstance(archive, Mapping):
        return None
    hashes = archive.get("hashes")
    if isinstance(hashes, Mapping) and hashes.get("sha256"):
        return str(hashes["sha256"]).lower()
    value = archive.get("hash")
    if isinstance(value, str) and value.startswith("sha256="):
        return value.split("=", 1)[1].lower()
    return None


def installed_ray_identity() -> dict[str, object]:
    """Return PEP 610 evidence tying installed Ray to its wheel archive."""
    distribution = importlib.metadata.distribution("ray")
    direct_url_text = distribution.read_text("direct_url.json")
    direct_url = json.loads(direct_url_text) if direct_url_text else None
    archive_sha256 = (
        _archive_sha256_from_direct_url(direct_url)
        if isinstance(direct_url, Mapping)
        else None
    )
    return {
        "distribution_version": distribution.version,
        "distribution_path": str(Path(distribution.locate_file("")).resolve()),
        "direct_url": direct_url,
        "archive_sha256": archive_sha256,
    }


def _command_output(command: list[str]) -> str | None:
    try:
        result = subprocess.run(
            command, check=False, capture_output=True, text=True, timeout=20
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def selected_gpu_inventory() -> list[dict[str, object]]:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    identifiers = [item.strip() for item in visible.split(",") if item.strip()]
    if not identifiers:
        return []
    output = _command_output(
        [
            "nvidia-smi",
            f"--id={','.join(identifiers)}",
            "--query-gpu=index,name,uuid,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ]
    )
    if output is None:
        return []
    inventory = []
    for line in output.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 5:
            raise RuntimeError(f"unexpected nvidia-smi row: {line!r}")
        inventory.append(
            {
                "index": fields[0],
                "name": fields[1],
                "uuid": fields[2],
                "memory_mib": int(fields[3]),
                "driver_version": fields[4],
            }
        )
    return inventory


def validate_ray_identity(
    ray_module: Any,
    *,
    expected_commit: str,
    expected_wheel_sha256: str,
) -> dict[str, object]:
    commit = str(getattr(ray_module, "__commit__", ""))
    if len(expected_commit) < 7 or not re.fullmatch(r"[0-9a-fA-F]+", expected_commit):
        raise ValueError("expected Ray commit must contain at least seven hexadecimal characters")
    if not commit.lower().startswith(expected_commit.lower()):
        raise RuntimeError(
            f"runtime Ray commit {commit!r} does not match expected {expected_commit!r}"
        )
    identity = installed_ray_identity()
    installed_sha = identity.get("archive_sha256")
    if installed_sha is None:
        raise RuntimeError(
            "Ray installation has no PEP 610 wheel archive hash; install the supplied "
            "wheel directly with pip before benchmarking"
        )
    if str(installed_sha).lower() != expected_wheel_sha256.lower():
        raise RuntimeError(
            "installed Ray wheel hash does not match the harness-supplied wheel: "
            f"installed={installed_sha}, expected={expected_wheel_sha256}"
        )
    module_path = Path(ray_module.__file__).resolve()
    distribution_path = Path(str(identity["distribution_path"])).resolve()
    try:
        module_path.relative_to(distribution_path)
    except ValueError as error:
        raise RuntimeError(
            "Ray imports outside its wheel distribution path (for example via "
            f"setup-dev or a .pth override): module={module_path}, "
            f"distribution={distribution_path}"
        ) from error
    return {"commit": commit, "module_path": str(module_path), **identity}


def runtime_provenance(
    ray_module: Any,
    source_paths: Iterable[str | Path],
    *,
    expected_commit: str,
    expected_wheel_sha256: str,
    environment_lock_path: str | Path,
    environment_lock_sha256: str,
    runtime_lock_path: str | Path,
    runtime_lock_sha256: str,
) -> dict[str, object]:
    ray_identity = validate_ray_identity(
        ray_module,
        expected_commit=expected_commit,
        expected_wheel_sha256=expected_wheel_sha256,
    )
    dependencies = dependency_versions()
    missing_dependencies = sorted(
        name for name, version in dependencies.items() if version is None
    )
    if missing_dependencies:
        raise RuntimeError(
            "benchmark environment is missing required GPU dependencies: "
            f"{missing_dependencies}"
        )
    gpu_inventory = selected_gpu_inventory()
    conda_packages = conda_package_fingerprint()
    conda_lock_validation = validate_conda_environment_against_lock(
        environment_lock_path
    )
    pip_runtime = validate_pip_environment_against_lock(runtime_lock_path)
    if sha256_file(environment_lock_path) != environment_lock_sha256:
        raise RuntimeError("Conda environment lock changed after harness validation")
    if sha256_file(runtime_lock_path) != runtime_lock_sha256:
        raise RuntimeError("pip runtime lock changed after harness validation")
    cpu_affinity = sorted(os.sched_getaffinity(0))
    cluster_resources = {
        str(key): float(value)
        for key, value in ray_module.cluster_resources().items()
    }
    environment = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "hostname": platform.node(),
        "dependencies": dependencies,
        "conda_packages": conda_packages,
        "conda_lock_validation": conda_lock_validation,
        "pip_runtime": pip_runtime,
        "environment_lock_sha256": environment_lock_sha256,
        "runtime_lock_sha256": runtime_lock_sha256,
    }
    resources = {
        "cpu_affinity": cpu_affinity,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu_inventory": gpu_inventory,
        "cluster_cpu": cluster_resources.get("CPU", 0.0),
        "cluster_gpu": cluster_resources.get("GPU", 0.0),
    }
    return {
        "python_executable": sys.executable,
        "ray_version": getattr(ray_module, "__version__", None),
        "ray_commit": getattr(ray_module, "__commit__", None),
        "ray_location": str(Path(ray_module.__file__).resolve()),
        "ray_wheel_sha256": expected_wheel_sha256,
        "ray_installation": ray_identity,
        "source_bundle_sha256": source_bundle_digest(source_paths),
        "environment": environment,
        "environment_fingerprint": stable_digest(environment),
        "resources": resources,
        "resource_fingerprint": stable_digest(resources),
        "cluster_resources": cluster_resources,
    }
