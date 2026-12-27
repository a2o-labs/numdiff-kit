# Copyright 2026 The numdiff-kit Authors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib raw-bit 0-ULP comparator for IEEE-754 floats and packed integers.

Preserves `-0.0` vs `+0.0`, distinct `NaN` payloads, and `uint8`/`int8` bit flips with zero
`.float()` upcasting and zero `torch`/`numpy` dependencies. Enforces `[BG-NDK-1]`: `NaN`
element pairs are excluded from finite `max_ulp` statistics, and any unmatched `NaN` pair
forces `within_threshold = False` even when `max_ulp > 0`.
"""

from __future__ import annotations

import hashlib
import struct
from typing import Any, Mapping

from .artifacts import CANONICAL_DTYPES, RawTensor

_FLOAT_DTYPES = frozenset({"float32", "bfloat16", "float16"})

_STRUCT_UNSIGNED_FMT: dict[str, str] = {
    "float32": "I",
    "bfloat16": "H",
    "float16": "H",
    "uint16": "H",
    "int16": "H",
    "uint8": "B",
    "int8": "B",
    "uint32": "I",
    "int32": "I",
    "int64": "Q",
    "bool": "B",
}

_STRUCT_VALUE_FMT: dict[str, str] = {
    "uint16": "H",
    "int16": "h",
    "uint8": "B",
    "int8": "b",
    "uint32": "I",
    "int32": "i",
    "int64": "q",
    "bool": "B",
}


def raw_tensor_sha16(raw: RawTensor) -> str:
    """Return the 16-hex SHA-256 digest of a tensor's raw little-endian bytes."""
    return hashlib.sha256(raw.raw_bytes).hexdigest()[:16]


def ord32_u32(u: int) -> int:
    """Map an IEEE-754 binary32 bit pattern to a monotonically ordered signed integer."""
    return -(u & 0x7FFFFFFF) if (u >> 31) else u


def ord16_bf16(u: int) -> int:
    """Map a bfloat16 bit pattern to a monotonically ordered signed integer."""
    return -(u & 0x7FFF) if (u >> 15) else u


def ord16_fp16(u: int) -> int:
    """Map an IEEE-754 binary16 bit pattern to a monotonically ordered signed integer."""
    return -(u & 0x7FFF) if (u >> 15) else u


def _is_nan_bits(dtype: str, u: int) -> bool:
    if dtype == "float32":
        return (u & 0x7F800000) == 0x7F800000 and (u & 0x007FFFFF) != 0
    if dtype == "bfloat16":
        return (u & 0x7F80) == 0x7F80 and (u & 0x007F) != 0
    if dtype == "float16":
        return (u & 0x7C00) == 0x7C00 and (u & 0x03FF) != 0
    return False


def _is_zero_bits(dtype: str, u: int) -> bool:
    if dtype == "float32":
        return (u & 0x7FFFFFFF) == 0
    if dtype in ("bfloat16", "float16"):
        return (u & 0x7FFF) == 0
    return False


def _ulp_metric_and_ord(dtype: str):
    if dtype == "float32":
        return "ord32", ord32_u32
    if dtype == "bfloat16":
        return "ord16_bf16", ord16_bf16
    if dtype == "float16":
        return "ord16_fp16", ord16_fp16
    return "int_abs_diff", None


def _fmt_hex(val: int, itemsize: int) -> str:
    return f"0x{val:0{itemsize * 2}x}"


def diff_raw_tensors(a: RawTensor, b: RawTensor) -> dict[str, Any]:
    """Compare two `RawTensor` values at exact raw-bit granularity (`[BG-NDK-1]`)."""
    if a.dtype != b.dtype:
        raise ValueError(f"Tensor dtypes differ: {a.dtype!r} vs {b.dtype!r}")
    if a.shape != b.shape:
        raise ValueError(f"Tensor shapes differ: {a.shape} vs {b.shape}")
    if a.nbytes != b.nbytes:
        raise ValueError(f"Tensor byte lengths differ: {a.nbytes} vs {b.nbytes}")

    dtype = a.dtype
    itemsize = CANONICAL_DTYPES[dtype][0]
    ulp_metric, ord_fn = _ulp_metric_and_ord(dtype)
    sha_a = raw_tensor_sha16(a)
    sha_b = raw_tensor_sha16(b)

    if a.raw_bytes == b.raw_bytes:
        return {
            "dtype": dtype,
            "shape": list(a.shape),
            "numel": a.numel,
            "nbytes": a.nbytes,
            "raw_bitwise_equal": True,
            "raw_sha256_16_a": sha_a,
            "raw_sha256_16_b": sha_b,
            "differing_elements": 0,
            "differing_bits": 0,
            "signed_zero_mismatches": 0,
            "nan_payload_mismatches": 0,
            "ulp_metric": ulp_metric,
            "max_ulp": 0,
            "first_bit_mismatch": None,
        }

    diff_bits = (
        int.from_bytes(a.raw_bytes, "little") ^ int.from_bytes(b.raw_bytes, "little")
    ).bit_count()

    ufmt = f"<{a.numel}{_STRUCT_UNSIGNED_FMT[dtype]}"
    ua_seq = struct.unpack(ufmt, a.raw_bytes)
    ub_seq = struct.unpack(ufmt, b.raw_bytes)

    is_float = dtype in _FLOAT_DTYPES
    val_a_seq = ua_seq
    val_b_seq = ub_seq
    if not is_float:
        vfmt = f"<{a.numel}{_STRUCT_VALUE_FMT[dtype]}"
        val_a_seq = struct.unpack(vfmt, a.raw_bytes)
        val_b_seq = struct.unpack(vfmt, b.raw_bytes)

    differing_elements = 0
    signed_zero_mismatches = 0
    nan_payload_mismatches = 0
    max_ulp = 0
    first_mismatch: dict[str, Any] | None = None

    for idx in range(a.numel):
        ua = ua_seq[idx]
        ub = ub_seq[idx]
        if ua == ub:
            continue

        xor_val = ua ^ ub
        differing_elements += 1
        if first_mismatch is None:
            first_mismatch = {
                "element_index": idx,
                "bits_a_hex": _fmt_hex(ua, itemsize),
                "bits_b_hex": _fmt_hex(ub, itemsize),
                "xor_hex": _fmt_hex(xor_val, itemsize),
                "differing_bits": xor_val.bit_count(),
            }

        if is_float and ord_fn is not None:
            # [BG-NDK-1]: Isolate NaN pairs from finite max_ulp statistics.
            if _is_nan_bits(dtype, ua) or _is_nan_bits(dtype, ub):
                nan_payload_mismatches += 1
                continue
            if _is_zero_bits(dtype, ua) and _is_zero_bits(dtype, ub):
                signed_zero_mismatches += 1
            step = abs(ord_fn(ua) - ord_fn(ub))
            if step > max_ulp:
                max_ulp = step
        else:
            step = abs(val_a_seq[idx] - val_b_seq[idx])
            if step > max_ulp:
                max_ulp = step

    return {
        "dtype": dtype,
        "shape": list(a.shape),
        "numel": a.numel,
        "nbytes": a.nbytes,
        "raw_bitwise_equal": False,
        "raw_sha256_16_a": sha_a,
        "raw_sha256_16_b": sha_b,
        "differing_elements": differing_elements,
        "differing_bits": diff_bits,
        "signed_zero_mismatches": signed_zero_mismatches,
        "nan_payload_mismatches": nan_payload_mismatches,
        "ulp_metric": ulp_metric,
        "max_ulp": max_ulp,
        "first_bit_mismatch": first_mismatch,
    }


def tensor_within_threshold(
    diff: Mapping[str, Any],
    max_ulp: int = 0,
    max_bit_flips: int = 0,
) -> bool:
    """Return `True` iff a tensor diff passes thresholds and has zero unmatched NaN pairs (`[BG-NDK-1]`)."""
    if int(diff["nan_payload_mismatches"]) > 0:
        return False
    if int(diff["max_ulp"]) > max_ulp:
        return False
    if int(diff["differing_bits"]) > max_bit_flips:
        return False
    return True
