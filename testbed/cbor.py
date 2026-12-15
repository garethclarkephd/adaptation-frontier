"""RFC 8949 canonical CBOR encoding and pinned zstd compression helpers."""

from __future__ import annotations

import math
import struct
from compression import zstd
from typing import Any

ZSTD_LEVEL = 3


def _encode_head(major: int, value: int) -> bytes:
    prefix = major << 5
    if value < 24:
        return bytes([prefix | value])
    if value < 256:
        return bytes([prefix | 24, value])
    if value < 65536:
        return struct.pack(">BH", prefix | 25, value)
    if value < 4294967296:
        return struct.pack(">BI", prefix | 26, value)
    if value < 18446744073709551616:
        return struct.pack(">BQ", prefix | 27, value)
    raise ValueError(f"CBOR integer out of 64-bit range: {value}")


def canonical_cbor_dumps(obj: Any) -> bytes:
    """Serialize obj into deterministic RFC 8949 section 4.2.1 canonical CBOR."""
    if obj is None:
        return b"\xf6"
    if isinstance(obj, bool):
        return b"\xf5" if obj else b"\xf4"
    if isinstance(obj, int):
        if obj >= 0:
            return _encode_head(0, obj)
        return _encode_head(1, -1 - obj)
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float forbidden in canonical CBOR: {obj!r}")
        normalized = 0.0 if obj == 0.0 else float(obj)
        return b"\xfb" + struct.pack(">d", normalized)
    if isinstance(obj, (bytes, bytearray, memoryview)):
        raw = bytes(obj)
        return _encode_head(2, len(raw)) + raw
    if isinstance(obj, str):
        raw = obj.encode("utf-8")
        return _encode_head(3, len(raw)) + raw
    if isinstance(obj, (list, tuple)):
        items = [canonical_cbor_dumps(item) for item in obj]
        return _encode_head(4, len(items)) + b"".join(items)
    if isinstance(obj, dict):
        encoded_pairs = [
            (canonical_cbor_dumps(k), canonical_cbor_dumps(v))
            for k, v in obj.items()
        ]
        encoded_pairs.sort(key=lambda pair: (len(pair[0]), pair[0]))
        body = b"".join(k + v for k, v in encoded_pairs)
        return _encode_head(5, len(encoded_pairs)) + body
    raise TypeError(f"Unsupported type for canonical CBOR: {type(obj).__name__}")


def compress_zstd(data: bytes) -> bytes:
    """Compress bytes deterministically using stdlib zstd at pinned level 3."""
    return zstd.compress(data, level=ZSTD_LEVEL)


def compressed_bit_length(data: bytes) -> int:
    """Return deterministic zstd level-3 compressed bit length of data."""
    return 8 * len(compress_zstd(data))
