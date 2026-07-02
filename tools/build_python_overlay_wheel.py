#!/usr/bin/env python3
"""Build and audit an exact-commit Ray wheel from a compatible seed wheel.

This is intentionally limited to Ray branches whose complete production diff
is Python source. Native payloads and all unchanged files are copied byte for
byte from the seed wheel; changed ``python/ray`` modules come from ``git show``
at the requested commit, and ``RECORD`` is regenerated.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import re
import subprocess
import zipfile
from pathlib import Path


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), *args], text=True
    ).strip()


def _git_bytes(repo: Path, revision: str, path: str) -> bytes:
    return subprocess.check_output(
        ["git", "-C", str(repo), "show", f"{revision}:{path}"]
    )


def _wheel_path(source_path: str) -> str:
    prefix = "python/ray/"
    if not source_path.startswith(prefix):
        raise ValueError(f"not a Ray Python source path: {source_path}")
    return "ray/" + source_path[len(prefix) :]


def _production_diff(
    repo: Path, base: str, head: str
) -> tuple[dict[str, str], set[str]]:
    output = _git(
        repo,
        "diff",
        "--name-status",
        "--find-renames",
        f"{base}..{head}",
        "--",
        "python/ray",
    )
    replacements: dict[str, str] = {}
    removals: set[str] = set()
    for line in output.splitlines():
        fields = line.split("\t")
        status = fields[0]
        paths = fields[1:]
        if status.startswith("R"):
            old_path, new_path = paths
            candidates = (("D", old_path), ("A", new_path))
        else:
            if len(paths) != 1:
                raise RuntimeError(f"unexpected git diff row: {line!r}")
            candidates = ((status, paths[0]),)
        for operation, source_path in candidates:
            if not source_path.endswith(".py") or "/tests/" in source_path:
                continue
            wheel_path = _wheel_path(source_path)
            if operation == "D":
                removals.add(wheel_path)
            elif operation in {"A", "M", "T"}:
                replacements[wheel_path] = source_path
            else:
                raise RuntimeError(f"unsupported git diff status: {operation!r}")
    return replacements, removals


def _record_hash(payload: bytes) -> str:
    digest = base64.urlsafe_b64encode(hashlib.sha256(payload).digest())
    return "sha256=" + digest.rstrip(b"=").decode("ascii")


def _record_payload(payloads: dict[str, bytes], record_path: str) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    for name in sorted(payloads):
        writer.writerow((name, _record_hash(payloads[name]), len(payloads[name])))
    writer.writerow((record_path, "", ""))
    return stream.getvalue().encode("utf-8")


def _new_python_info(name: str) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o100644 << 16
    info.create_system = 3
    return info


def build(args: argparse.Namespace) -> dict[str, object]:
    repo = args.ray_repo.resolve()
    seed = args.seed.resolve()
    output = args.output.resolve()
    if _git(repo, "rev-parse", "HEAD") != args.head_commit:
        raise RuntimeError("Ray worktree HEAD does not match --head-commit")
    if _git(repo, "status", "--porcelain"):
        raise RuntimeError("Ray worktree must be clean")
    _git(repo, "merge-base", "--is-ancestor", args.base_commit, args.head_commit)

    replacements, removals = _production_diff(
        repo, args.base_commit, args.head_commit
    )
    replacements["ray/_version.py"] = "python/ray/_version.py"
    replacement_payloads = {
        wheel_path: _git_bytes(repo, args.head_commit, source_path)
        for wheel_path, source_path in replacements.items()
    }
    version_payload = replacement_payloads["ray/_version.py"]
    version_payload, count = re.subn(
        rb'^commit = "[^"]*"$',
        f'commit = "{args.head_commit}"'.encode(),
        version_payload,
        count=1,
        flags=re.MULTILINE,
    )
    if count != 1:
        raise RuntimeError("could not rewrite ray/_version.py commit")
    replacement_payloads["ray/_version.py"] = version_payload

    with zipfile.ZipFile(seed) as archive:
        infos = archive.infolist()
        names = {info.filename for info in infos}
        record_names = [
            name
            for name in names
            if name.count("/") == 1 and name.endswith(".dist-info/RECORD")
        ]
        if len(record_names) != 1:
            raise RuntimeError("seed wheel must contain exactly one RECORD")
        record_path = record_names[0]
        dist_info = record_path.rsplit("/", 1)[0]
        if any(
            name in {f"{dist_info}/RECORD.jws", f"{dist_info}/RECORD.p7s"}
            for name in names
        ):
            raise RuntimeError("signed seed wheels are not supported")
        info_by_name = {info.filename: info for info in infos}
        payloads = {
            info.filename: archive.read(info)
            for info in infos
            if not info.is_dir()
            and info.filename != record_path
            and info.filename not in removals
        }

    missing_modified = sorted(
        name for name in replacement_payloads if name not in names
    )
    new_modules = sorted(
        name
        for name in missing_modified
        if replacements[name] != "python/ray/_version.py"
    )
    payloads.update(replacement_payloads)
    record = _record_payload(payloads, record_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".partial")
    temporary.unlink(missing_ok=True)
    with zipfile.ZipFile(temporary, "w", allowZip64=True) as archive:
        written = set()
        for info in infos:
            name = info.filename
            if info.is_dir():
                archive.writestr(info, b"")
                continue
            if name == record_path or name in removals or name in written:
                continue
            payload = payloads[name]
            archive.writestr(info, payload)
            written.add(name)
        for name in sorted(set(payloads) - written):
            archive.writestr(_new_python_info(name), payloads[name])
        archive.writestr(info_by_name[record_path], record)
    temporary.replace(output)

    with zipfile.ZipFile(output) as archive:
        bad = archive.testzip()
        if bad:
            raise RuntimeError(f"wheel CRC validation failed at {bad}")
        for name, expected in replacement_payloads.items():
            if archive.read(name) != expected:
                raise RuntimeError(f"overlay mismatch for {name}")
        reader = csv.reader(io.StringIO(archive.read(record_path).decode("utf-8")))
        for name, digest, size in reader:
            if name == record_path:
                if digest or size:
                    raise RuntimeError("RECORD must record itself without a digest")
                continue
            payload = archive.read(name)
            if digest != _record_hash(payload) or int(size) != len(payload):
                raise RuntimeError(f"RECORD validation failed for {name}")

    native_names = sorted(
        name
        for name in payloads
        if name.endswith((".so", ".pyd")) or "/raylet" in name
    )
    return {
        "schema_version": 1,
        "base_commit": args.base_commit,
        "head_commit": args.head_commit,
        "seed_wheel": str(seed),
        "seed_wheel_sha256": hashlib.sha256(seed.read_bytes()).hexdigest(),
        "output_wheel": str(output),
        "output_wheel_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "production_modules_replaced": sorted(replacement_payloads),
        "production_modules_removed": sorted(removals),
        "new_modules": new_modules,
        "native_payloads_copied_byte_for_byte": len(native_names),
        "record_payloads_audited": len(payloads),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=Path, required=True)
    parser.add_argument("--ray-repo", type=Path, required=True)
    parser.add_argument("--base-commit", required=True)
    parser.add_argument("--head-commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    for name in ("base_commit", "head_commit"):
        if not re.fullmatch(r"[0-9a-f]{40}", getattr(args, name)):
            parser.error(f"--{name.replace('_', '-')} must be a full lowercase SHA")
    if not args.seed.is_file():
        parser.error(f"seed wheel does not exist: {args.seed}")
    return args


def main() -> int:
    args = parse_args()
    report = build(args)
    encoded = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(encoded)
    print(encoded, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
