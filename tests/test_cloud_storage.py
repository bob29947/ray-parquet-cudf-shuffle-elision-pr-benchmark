import unittest
from datetime import datetime, timezone

from benchmark.cloud_storage import (
    join_s3_uri,
    list_s3_objects,
    parse_s3_uri,
    s3_parquet_manifest,
)


class _Paginator:
    def __init__(self, pages):
        self.pages = pages
        self.calls = []

    def paginate(self, **kwargs):
        self.calls.append(kwargs)
        return self.pages


class _Client:
    def __init__(self, pages):
        self.paginator = _Paginator(pages)

    def get_paginator(self, name):
        assert name == "list_objects_v2"
        return self.paginator


class CloudStorageTest(unittest.TestCase):
    def test_s3_uri_parser_and_join_are_strict(self):
        location = parse_s3_uri("s3://bucket/a/b/")
        self.assertEqual((location.bucket, location.key), ("bucket", "a/b"))
        self.assertEqual(join_s3_uri("s3://bucket/a", "b", "c"), "s3://bucket/a/b/c")
        for invalid in ("https://bucket/a", "s3:///a", "s3://bucket/a?x=1"):
            with self.assertRaises(ValueError):
                parse_s3_uri(invalid)

    def test_listing_is_sorted_and_does_not_cross_prefix_boundary(self):
        now = datetime(2026, 1, 1, tzinfo=timezone.utc)
        client = _Client(
            [
                {
                    "Contents": [
                        {"Key": "data/train/z.parquet", "Size": 2, "ETag": '"z"', "LastModified": now},
                        {"Key": "data/train-other/bad.parquet", "Size": 3, "ETag": '"bad"', "LastModified": now},
                        {"Key": "data/train/a.parquet", "Size": 1, "ETag": '"a"', "LastModified": now},
                    ]
                }
            ]
        )
        objects = list_s3_objects("s3://bucket/data/train", s3_client=client)
        self.assertEqual(
            [item["relative_path"] for item in objects],
            ["a.parquet", "z.parquet"],
        )
        self.assertEqual(client.paginator.calls, [{"Bucket": "bucket", "Prefix": "data/train"}])

    def test_manifest_combines_object_identity_and_footers(self):
        client = _Client(
            [
                {
                    "Contents": [
                        {"Key": "data/train.parquet", "Size": 17, "ETag": '"abc"'},
                        {"Key": "data/ignored.txt", "Size": 9, "ETag": '"ignored"'},
                    ]
                }
            ]
        )

        def footer_reader(uri):
            self.assertEqual(uri, "s3://bucket/data/train.parquet")
            return {"num_rows": 42, "num_row_groups": 3, "schema": "schema"}

        manifest = s3_parquet_manifest(
            "s3://bucket/data",
            s3_client=client,
            footer_reader=footer_reader,
        )
        self.assertEqual(manifest["num_rows"], 42)
        self.assertEqual(manifest["num_row_groups"], 3)
        self.assertEqual(manifest["total_bytes"], 17)
        self.assertEqual(len(manifest["sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
