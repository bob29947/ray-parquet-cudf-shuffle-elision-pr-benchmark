import unittest

import numpy as np

from benchmark.contract import (
    BOS_TOKEN_ID,
    EOS_TOKEN_ID,
    GROUP_KEYS,
    PROJECTION,
    SEP_TOKEN_ID,
    TOKEN_COLUMNS,
    OptimalCudfTokenizer,
    build_sequences_gpu,
    build_sequences_partition_gpu,
    build_sequences_reference,
    integer_mod_merchant_bucket,
)


class ContractTest(unittest.TestCase):
    def test_natural_pipeline_contract_is_explicit(self):
        self.assertEqual(len(PROJECTION), 12)
        self.assertEqual(GROUP_KEYS, ("User", "Card"))
        self.assertEqual(len(TOKEN_COLUMNS), 12)
        self.assertEqual(OptimalCudfTokenizer.__ray_data_preserves_partitioning__, ("User",))
        self.assertEqual(OptimalCudfTokenizer.__call__.__ray_data_preserves_partitioning__, ("User",))
        self.assertEqual(
            build_sequences_gpu.__ray_data_map_groups_partition_protocol__,
            {
                "version": 1,
                "batch_format": "cudf",
                "side_effect_free": True,
                "equivalent_to_per_group": True,
            },
        )
        self.assertIs(
            build_sequences_gpu.__ray_data_map_groups_partition__,
            build_sequences_partition_gpu,
        )

    def test_integer_mod_mapping_is_data_independent(self):
        values = np.array([-2001, -1, 0, 1, 2001])
        np.testing.assert_array_equal(integer_mod_merchant_bucket(values), [1, 1, 0, 1, 1])

    def test_reference_sequences_are_stable_uint16_and_chronological(self):
        tokens = np.stack([np.full(12, 20), np.full(12, 10), np.full(12, 30)])
        result = build_sequences_reference(tokens, np.array([2, 1, 3]), sequence_length=64, chunk_size=2)
        self.assertEqual(result.dtype, np.uint16)
        self.assertEqual(result.shape, (2, 64))
        self.assertEqual(result[0, 0], BOS_TOKEN_ID)
        np.testing.assert_array_equal(result[0, 1:13], np.full(12, 10))
        self.assertEqual(result[0, 13], SEP_TOKEN_ID)
        np.testing.assert_array_equal(result[0, 14:26], np.full(12, 20))
        self.assertEqual(result[0, 26], EOS_TOKEN_ID)
        self.assertEqual(result[1, 13], EOS_TOKEN_ID)

    def test_equal_timestamp_order_is_independent_of_exchange_order(self):
        tokens = np.stack(
            [
                np.arange(12, dtype=np.uint16) + 30,
                np.arange(12, dtype=np.uint16) + 10,
                np.arange(12, dtype=np.uint16) + 20,
            ]
        )
        timestamps = np.ones(3, dtype=np.int64)
        expected = build_sequences_reference(
            tokens, timestamps, sequence_length=64, chunk_size=3
        )
        permuted = build_sequences_reference(
            tokens[[2, 0, 1]], timestamps[[2, 0, 1]], sequence_length=64, chunk_size=3
        )
        np.testing.assert_array_equal(expected, permuted)
