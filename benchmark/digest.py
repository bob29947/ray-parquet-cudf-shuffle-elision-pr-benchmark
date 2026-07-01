"""Strict tensor validation and canonical order-independent output digests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np


EXPECTED_TENSOR_SHAPE = (4_096,)
EXPECTED_TENSOR_DTYPE = np.dtype("uint16")
EXPECTED_TENSOR_BYTES = int(np.prod(EXPECTED_TENSOR_SHAPE)) * EXPECTED_TENSOR_DTYPE.itemsize


class CanonicalDigest:
    """A multiset digest that retains duplicate rows and ignores row order."""

    def __init__(self) -> None:
        self._row_digests: list[bytes] = []

    def add(self, payload: bytes) -> None:
        self._row_digests.append(hashlib.sha256(payload).digest())

    @property
    def count(self) -> int:
        return len(self._row_digests)

    def hexdigest(self) -> str:
        final = hashlib.sha256()
        final.update(b"ray-parquet-range-map-groups-canonical-v1\0")
        final.update(len(self._row_digests).to_bytes(8, "little"))
        for row_digest in sorted(self._row_digests):
            final.update(row_digest)
        return final.hexdigest()


def canonical_digest(rows: Iterable[bytes]) -> dict[str, object]:
    digest = CanonicalDigest()
    for row in rows:
        digest.add(bytes(row))
    return {
        "algorithm": "sha256-sorted-row-sha256-v1",
        "rows": digest.count,
        "sha256": digest.hexdigest(),
    }


def validate_tensor_contract(
    *,
    shape: Sequence[int] | None,
    dtype: object | None,
    byte_width: int | None = None,
    expected_shape: tuple[int, ...] = EXPECTED_TENSOR_SHAPE,
    expected_dtype: np.dtype = EXPECTED_TENSOR_DTYPE,
) -> None:
    normalized_shape = tuple(int(value) for value in shape) if shape is not None else None
    normalized_dtype = np.dtype(dtype) if dtype is not None else None
    expected_bytes = int(np.prod(expected_shape)) * expected_dtype.itemsize
    if normalized_shape != expected_shape:
        raise ValueError(
            f"tensor shape must be {expected_shape}, got {normalized_shape}"
        )
    if normalized_dtype != expected_dtype:
        raise ValueError(
            f"tensor dtype must be {expected_dtype}, got {normalized_dtype}"
        )
    if byte_width is not None and int(byte_width) != expected_bytes:
        raise ValueError(
            f"tensor byte width must be {expected_bytes}, got {byte_width}"
        )


def strict_tensor_row_bytes(
    value: object,
    *,
    expected_shape: tuple[int, ...] = EXPECTED_TENSOR_SHAPE,
    expected_dtype: np.dtype = EXPECTED_TENSOR_DTYPE,
    schema_validated: bool = False,
) -> bytes:
    expected_bytes = int(np.prod(expected_shape)) * expected_dtype.itemsize
    if isinstance(value, (bytes, bytearray, memoryview)):
        if not schema_validated:
            raise ValueError("binary tensor rows require validated dtype/shape metadata")
        payload = bytes(value)
        if len(payload) != expected_bytes:
            raise ValueError(
                f"tensor byte width must be {expected_bytes}, got {len(payload)}"
            )
        return payload
    array = np.asarray(value)
    if tuple(array.shape) != expected_shape:
        raise ValueError(
            f"tensor row shape must be {expected_shape}, got {array.shape}"
        )
    # Arrow's to_pylist loses primitive dtype and produces Python integers. In
    # that case the field contract is authoritative; ndarray values retain and
    # must match their actual dtype.
    if isinstance(value, np.ndarray) and array.dtype != expected_dtype:
        raise ValueError(
            f"tensor row dtype must be {expected_dtype}, got {array.dtype}"
        )
    if not schema_validated and array.dtype != expected_dtype:
        raise ValueError(
            f"tensor row dtype must be {expected_dtype}, got {array.dtype}"
        )
    return np.asarray(array, dtype=expected_dtype.newbyteorder("<")).tobytes(order="C")


def _decode_metadata(metadata: Mapping[object, object] | None) -> dict[str, str]:
    decoded: dict[str, str] = {}
    for key, value in (metadata or {}).items():
        key_text = key.decode() if isinstance(key, bytes) else str(key)
        value_text = value.decode() if isinstance(value, bytes) else str(value)
        decoded[key_text] = value_text
    return decoded


def _field_tensor_contract(field: object) -> tuple[tuple[int, ...] | None, object | None, int | None]:
    field_type = getattr(field, "type", None)
    try:
        shape = getattr(field_type, "shape", None)
    except (AttributeError, TypeError, ValueError):
        shape = None
    try:
        value_type = getattr(field_type, "value_type", None)
    except (AttributeError, TypeError, ValueError):
        value_type = None
    try:
        byte_width = getattr(field_type, "byte_width", None)
    except (AttributeError, TypeError, ValueError):
        byte_width = None
    metadata = _decode_metadata(getattr(field, "metadata", None))

    if shape is None:
        raw_shape = metadata.get("ray.data.fixed_size_binary_tensor.shape")
        if raw_shape:
            shape = tuple(int(value) for value in json.loads(raw_shape))
    if value_type is None:
        raw_dtype = metadata.get("ray.data.fixed_size_binary_tensor.dtype")
        if raw_dtype:
            value_type = raw_dtype
    if value_type is not None and not isinstance(value_type, str):
        try:
            value_type = value_type.to_pandas_dtype()
        except (AttributeError, TypeError):
            value_type = str(value_type)
    return tuple(shape) if shape is not None else None, value_type, byte_width


def _array_values(array: object) -> Iterable[object]:
    try:
        values = array.to_numpy(zero_copy_only=False)
    except (AttributeError, TypeError, ValueError):
        values = None
    if isinstance(values, np.ndarray) and values.ndim >= 2:
        yield from values
        return
    yield from array.to_pylist()


def parquet_tensor_digest(
    path: str | Path,
    column: str = "input_ids",
    *,
    expected_shape: tuple[int, ...] = EXPECTED_TENSOR_SHAPE,
    expected_dtype: np.dtype = EXPECTED_TENSOR_DTYPE,
) -> dict[str, object]:
    """Validate and digest a fixed-shape tensor column in a Parquet output."""
    import pyarrow.dataset as pads

    dataset = pads.dataset(str(path), format="parquet")
    field = dataset.schema.field(column)
    shape, dtype, byte_width = _field_tensor_contract(field)
    validate_tensor_contract(
        shape=shape,
        dtype=dtype,
        byte_width=byte_width,
        expected_shape=expected_shape,
        expected_dtype=expected_dtype,
    )

    digest = CanonicalDigest()
    observed_widths: set[int] = set()
    for batch in dataset.scanner(columns=[column], batch_size=4_096).to_batches():
        for value in _array_values(batch.column(0)):
            payload = strict_tensor_row_bytes(
                value,
                expected_shape=expected_shape,
                expected_dtype=expected_dtype,
                schema_validated=True,
            )
            observed_widths.add(len(payload))
            digest.add(payload)
    expected_bytes = int(np.prod(expected_shape)) * expected_dtype.itemsize
    if observed_widths and observed_widths != {expected_bytes}:
        raise ValueError(f"unexpected tensor byte widths: {sorted(observed_widths)}")
    return {
        "algorithm": "sha256-sorted-row-sha256-v1",
        "rows": digest.count,
        "sha256": digest.hexdigest(),
        "shape": list(expected_shape),
        "row_bytes": expected_bytes,
        "dtype": expected_dtype.name,
    }
