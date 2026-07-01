import unittest

import numpy as np

from benchmark.digest import (
    CanonicalDigest,
    canonical_digest,
    strict_tensor_row_bytes,
    validate_tensor_contract,
)


class DigestTest(unittest.TestCase):
    def test_digest_is_order_independent_and_duplicate_sensitive(self):
        first = canonical_digest([b"a", b"b", b"a"])
        second = canonical_digest([b"b", b"a", b"a"])
        missing_duplicate = canonical_digest([b"a", b"b"])
        self.assertEqual(first, second)
        self.assertNotEqual(first["sha256"], missing_duplicate["sha256"])
        self.assertEqual(first["rows"], 3)

    def test_empty_digest_is_deterministic(self):
        self.assertEqual(CanonicalDigest().hexdigest(), CanonicalDigest().hexdigest())

    def test_tensor_contract_requires_exact_shape_dtype_and_width(self):
        validate_tensor_contract(shape=(4096,), dtype="uint16", byte_width=8192)
        with self.assertRaisesRegex(ValueError, "shape"):
            validate_tensor_contract(shape=(2048,), dtype="uint16", byte_width=4096)
        with self.assertRaisesRegex(ValueError, "dtype"):
            validate_tensor_contract(shape=(4096,), dtype="int64", byte_width=32768)
        with self.assertRaisesRegex(ValueError, "byte width"):
            validate_tensor_contract(shape=(4096,), dtype="uint16", byte_width=4096)

    def test_tensor_rows_do_not_silently_coerce_ndarray_dtype(self):
        good = np.zeros(4096, dtype=np.uint16)
        self.assertEqual(len(strict_tensor_row_bytes(good)), 8192)
        with self.assertRaisesRegex(ValueError, "dtype"):
            strict_tensor_row_bytes(np.zeros(4096, dtype=np.int64))
        with self.assertRaisesRegex(ValueError, "shape"):
            strict_tensor_row_bytes(np.zeros(2048, dtype=np.uint16))

    def test_binary_rows_require_validated_schema(self):
        with self.assertRaisesRegex(ValueError, "validated"):
            strict_tensor_row_bytes(bytes(8192))
        self.assertEqual(
            len(strict_tensor_row_bytes(bytes(8192), schema_validated=True)), 8192
        )
