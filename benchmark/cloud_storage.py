"""S3 inventories and footer-backed manifests for the cloud benchmark."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping
from urllib.parse import urlparse

from .provenance import stable_digest


@dataclass(frozen=True)
class S3Location:
    bucket: str
    key: str

    @property
    def arrow_path(self) -> str:
        return f"{self.bucket}/{self.key}" if self.key else self.bucket


def parse_s3_uri(uri: str, *, require_key: bool = False) -> S3Location:
    parsed = urlparse(uri)
    if (
        parsed.scheme != "s3"
        or not parsed.netloc
        or parsed.params
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(f"not a plain S3 URI: {uri!r}")
    key = parsed.path.lstrip("/").rstrip("/")
    if require_key and not key:
        raise ValueError(f"S3 URI must include a key: {uri!r}")
    return S3Location(parsed.netloc, key)


def join_s3_uri(root: str, *components: str) -> str:
    location = parse_s3_uri(root)
    pieces = [location.key, *(str(item).strip("/") for item in components)]
    key = "/".join(piece for piece in pieces if piece)
    return f"s3://{location.bucket}/{key}"


def _default_s3_client() -> Any:
    import boto3

    return boto3.client("s3")


def list_s3_objects(
    prefix_uri: str,
    *,
    s3_client: Any | None = None,
) -> list[dict[str, object]]:
    """List an S3 prefix with immutable object identity fields."""

    location = parse_s3_uri(prefix_uri)
    client = s3_client or _default_s3_client()
    paginator = client.get_paginator("list_objects_v2")
    objects: list[dict[str, object]] = []
    for page in paginator.paginate(Bucket=location.bucket, Prefix=location.key):
        for item in page.get("Contents", ()):
            key = str(item["Key"])
            if key.endswith("/") or (
                location.key
                and key != location.key
                and not key.startswith(location.key + "/")
            ):
                continue
            last_modified = item.get("LastModified")
            objects.append(
                {
                    "uri": f"s3://{location.bucket}/{key}",
                    "relative_path": (
                        key[len(location.key) :].lstrip("/")
                        if location.key
                        else key
                    ),
                    "bytes": int(item["Size"]),
                    "etag": str(item.get("ETag", "")).strip('"'),
                    "last_modified": (
                        last_modified.isoformat()
                        if hasattr(last_modified, "isoformat")
                        else str(last_modified or "")
                    ),
                }
            )
    objects.sort(key=lambda item: str(item["uri"]))
    return objects


def s3_output_inventory(
    prefix_uri: str,
    *,
    s3_client: Any | None = None,
) -> list[dict[str, object]]:
    objects = [
        item
        for item in list_s3_objects(prefix_uri, s3_client=s3_client)
        if str(item["uri"]).lower().endswith(".parquet")
    ]
    if not objects:
        raise RuntimeError(f"no Parquet outputs found under {prefix_uri}")
    return objects


def _default_footer_reader(uri: str) -> Mapping[str, object]:
    import pyarrow.fs as pafs
    import pyarrow.parquet as pq

    location = parse_s3_uri(uri, require_key=True)
    filesystem = pafs.S3FileSystem()
    with filesystem.open_input_file(location.arrow_path) as stream:
        parquet = pq.ParquetFile(stream)
        metadata = parquet.metadata
        return {
            "num_rows": int(metadata.num_rows),
            "num_row_groups": int(metadata.num_row_groups),
            "schema": str(parquet.schema_arrow),
        }


def s3_parquet_manifest(
    prefix_uri: str,
    *,
    s3_client: Any | None = None,
    footer_reader: Callable[[str], Mapping[str, object]] | None = None,
) -> dict[str, object]:
    """Build an order-stable S3 object and Parquet-footer manifest."""

    reader = footer_reader or _default_footer_reader
    objects = [
        item
        for item in list_s3_objects(prefix_uri, s3_client=s3_client)
        if str(item["uri"]).lower().endswith(".parquet")
    ]
    if not objects:
        raise RuntimeError(f"no Parquet inputs found under {prefix_uri}")
    files = []
    for item in objects:
        footer = dict(reader(str(item["uri"])))
        files.append(
            {
                **item,
                "num_rows": int(footer["num_rows"]),
                "num_row_groups": int(footer["num_row_groups"]),
                "schema_sha256": hashlib.sha256(
                    str(footer["schema"]).encode()
                ).hexdigest(),
            }
        )
    manifest: dict[str, object] = {
        "root": prefix_uri.rstrip("/"),
        "files": files,
        "num_files": len(files),
        "num_rows": sum(int(item["num_rows"]) for item in files),
        "num_row_groups": sum(int(item["num_row_groups"]) for item in files),
        "total_bytes": sum(int(item["bytes"]) for item in files),
    }
    manifest["sha256"] = stable_digest(manifest)
    return manifest


def inventory_sha256(items: Iterable[Mapping[str, object]]) -> str:
    return stable_digest(list(items))
