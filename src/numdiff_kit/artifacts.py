# Copyright 2026 The numdiff-kit Authors
# SPDX-License-Identifier: Apache-2.0

"""Zero-PyTorch-first raw-byte artifact loader/writer for `.pt` and `.npz` bundles.

- `.pt` loading strictly enforces `torch.load(..., weights_only=True)` and extracts raw
  little-endian tensor bytes without any `.float()` upcasting.
- `.npz` loading uses pure Python stdlib (`zipfile`, `struct`, `ast.literal_eval`, `json`)
  with zero `pickle` and zero `numpy` dependencies, rejecting object dtypes (`O` / `|O`),
  path-traversal members, duplicate logical tensor names, Fortran order, big-endian byte
  order, and truncated or oversized payloads (`[BG-NDK-2]`).
"""

from __future__ import annotations

import ast
import ctypes
import json
import math
import os
import struct
import zipfile
from dataclasses import dataclass
from typing import Any, Mapping

from .fingerprint import validate_fingerprint_allowlist

ARTIFACT_META_MEMBER = "__numdiff_meta__.json"
ARTIFACT_META_SCHEMA_VERSION = "numdiff-kit.artifact_meta.v1"
_MAX_META_BYTES = 1024 * 1024  # 1 MiB cap
_NPY_MAGIC = b"\x93NUMPY"

# Canonical dtype name -> (itemsize_bytes, npy_descr)
CANONICAL_DTYPES: dict[str, tuple[int, str]] = {
    "bfloat16": (2, "<u2"),
    "float16": (2, "<f2"),
    "float32": (4, "<f4"),
    "uint16": (2, "<u2"),
    "int16": (2, "<i2"),
    "uint8": (1, "|u1"),
    "int8": (1, "|i1"),
    "uint32": (4, "<u4"),
    "int32": (4, "<i4"),
    "int64": (8, "<i8"),
    "bool": (1, "|b1"),
}

_NPY_DESCR_TO_CANONICAL: dict[str, str] = {
    "<f2": "float16",
    "<f4": "float32",
    "<u2": "uint16",
    "<i2": "int16",
    "<u1": "uint8",
    "|u1": "uint8",
    "<i1": "int8",
    "|i1": "int8",
    "<u4": "uint32",
    "<i4": "int32",
    "<i8": "int64",
    "<b1": "bool",
    "|b1": "bool",
}


@dataclass(frozen=True)
class RawTensor:
    """Immutable raw little-endian tensor snapshot."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    raw_bytes: bytes

    def __post_init__(self) -> None:
        if self.dtype not in CANONICAL_DTYPES:
            raise ValueError(f"Unsupported canonical dtype: {self.dtype!r}")
        itemsize = CANONICAL_DTYPES[self.dtype][0]
        expected = math.prod(self.shape) * itemsize
        if len(self.raw_bytes) != expected:
            raise ValueError(
                f"RawTensor {self.name!r} byte length {len(self.raw_bytes)} "
                f"does not match shape {self.shape} * {itemsize} = {expected}"
            )

    @property
    def numel(self) -> int:
        return math.prod(self.shape)

    @property
    def nbytes(self) -> int:
        return len(self.raw_bytes)


@dataclass(frozen=True)
class ArtifactBundle:
    """Container for raw tensors and optional allowlisted environment metadata."""

    tensors: dict[str, RawTensor]
    env: dict[str, Any] | None
    format: str


def _validate_zip_member_name(name: str) -> None:
    if not name or "\x00" in name:
        raise ValueError(f"Invalid empty/null member name in .npz: {name!r}")
    if name.startswith(("/", "\\")):
        raise ValueError(f"Rejected absolute member path in .npz: {name!r}")
    if ":" in name:
        raise ValueError(f"Rejected drive/colon member path in .npz: {name!r}")
    parts = name.replace("\\", "/").split("/")
    if any(p == ".." for p in parts):
        raise ValueError(f"Rejected parent-traversal member path in .npz: {name!r}")
    if name.endswith("/"):
        raise ValueError(f"Rejected directory entry in .npz: {name!r}")


def _parse_npy_header(header_bytes: bytes, major: int, minor: int) -> tuple[str, tuple[int, ...], int]:
    """Parse `.npy` v1.0 / v2.0 / v3.0 header using `ast.literal_eval` only."""
    enc = "utf-8" if major >= 3 else "latin1"
    try:
        header_text = header_bytes.decode(enc)
        parsed = ast.literal_eval(header_text)
    except Exception as exc:
        raise ValueError(f"Malformed .npy v{major}.{minor} header") from exc

    if not isinstance(parsed, dict) or set(parsed.keys()) != {"descr", "fortran_order", "shape"}:
        raise ValueError("Malformed .npy header dictionary keys")

    descr = parsed["descr"]
    fortran_order = parsed["fortran_order"]
    shape = parsed["shape"]

    if not isinstance(descr, str):
        raise ValueError("Rejected structured/non-string .npy dtype descriptor")
    if "O" in descr:
        raise ValueError("Rejected pickled/object dtype in .npz")
    if descr.startswith(">") or descr.startswith("="):
        raise ValueError(f"Rejected non-little-endian .npy dtype descriptor: {descr!r}")
    if descr not in _NPY_DESCR_TO_CANONICAL:
        raise ValueError(f"Unsupported .npy dtype descriptor: {descr!r}")

    if fortran_order is not False:
        raise ValueError("Rejected Fortran-order .npy array in .npz")

    if not isinstance(shape, tuple) or not all(
        isinstance(dim, int) and not isinstance(dim, bool) and dim >= 0 for dim in shape
    ):
        raise ValueError(f"Invalid .npy shape tuple: {shape!r}")

    canonical = _NPY_DESCR_TO_CANONICAL[descr]
    itemsize = CANONICAL_DTYPES[canonical][0]
    return canonical, shape, itemsize


def _read_npy_from_zip(zf: zipfile.ZipFile, info: zipfile.ZipInfo) -> tuple[str, tuple[int, ...], bytes]:
    """Read and validate one `.npy` member from an open `ZipFile` (`[BG-NDK-2]`)."""
    with zf.open(info, "r") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8 or prefix[:6] != _NPY_MAGIC:
            raise ValueError(f"Invalid .npy magic in member {info.filename!r}")
        major, minor = prefix[6], prefix[7]
        if (major, minor) == (1, 0):
            hlen_raw = stream.read(2)
            if len(hlen_raw) != 2:
                raise ValueError(f"Truncated .npy v1.0 header length in {info.filename!r}")
            header_len = struct.unpack("<H", hlen_raw)[0]
            header_total = 10 + header_len
        elif (major, minor) in ((2, 0), (3, 0)):
            hlen_raw = stream.read(4)
            if len(hlen_raw) != 4:
                raise ValueError(f"Truncated .npy v{major}.{minor} header length in {info.filename!r}")
            header_len = struct.unpack("<I", hlen_raw)[0]
            header_total = 12 + header_len
        else:
            raise ValueError(f"Unsupported .npy version {major}.{minor} in {info.filename!r}")

        if header_len > _MAX_META_BYTES:
            raise ValueError(f"Oversized .npy header in {info.filename!r}")
        header_bytes = stream.read(header_len)
        if len(header_bytes) != header_len:
            raise ValueError(f"Truncated .npy header in {info.filename!r}")

        canonical, shape, itemsize = _parse_npy_header(header_bytes, major, minor)
        expected_bytes = math.prod(shape) * itemsize

        # [BG-NDK-2]: Verify uncompressed size BEFORE reading payload (blocks truncation & bombs).
        if info.file_size != header_total + expected_bytes:
            raise ValueError(
                f"Member {info.filename!r} byte length mismatch: "
                f"declared file_size={info.file_size}, expected {header_total + expected_bytes}"
            )

        data = stream.read(expected_bytes + 1)
        if len(data) != expected_bytes:
            raise ValueError(
                f"Member {info.filename!r} payload length {len(data)} != expected {expected_bytes}"
            )

    return canonical, shape, data


def _build_npy_v1_bytes(dtype: str, shape: tuple[int, ...], raw_bytes: bytes) -> bytes:
    if dtype not in CANONICAL_DTYPES:
        raise ValueError(f"Unsupported canonical dtype for .npz save: {dtype!r}")
    itemsize, descr = CANONICAL_DTYPES[dtype]
    expected = math.prod(shape) * itemsize
    if len(raw_bytes) != expected:
        raise ValueError(f"Raw byte length {len(raw_bytes)} != expected {expected}")

    shape_repr = f"({shape[0]},)" if len(shape) == 1 else repr(tuple(shape))
    header_dict = f"{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape_repr}, }}"
    header_raw = header_dict.encode("latin1")
    # Pad header + magic(6) + ver(2) + hlen(2) + newline(1) to multiple of 64 bytes.
    total_before_pad = 10 + len(header_raw) + 1
    pad_len = (-total_before_pad) % 64
    header_padded = header_raw + (b" " * pad_len) + b"\n"
    if len(header_padded) > 0xFFFF:
        # Fall back to v2.0 for huge headers.
        total_before_pad = 12 + len(header_raw) + 1
        pad_len = (-total_before_pad) % 64
        header_padded = header_raw + (b" " * pad_len) + b"\n"
        return _NPY_MAGIC + b"\x02\x00" + struct.pack("<I", len(header_padded)) + header_padded + raw_bytes
    return _NPY_MAGIC + b"\x01\x00" + struct.pack("<H", len(header_padded)) + header_padded + raw_bytes


def _load_npz(path: str) -> ArtifactBundle:
    tensors: dict[str, RawTensor] = {}
    env: dict[str, Any] | None = None
    logical_dtypes: dict[str, str] = {}

    with zipfile.ZipFile(path, "r") as zf:
        infos = zf.infolist()
        seen_members: set[str] = set()
        seen_logical: set[str] = set()
        meta_info: zipfile.ZipInfo | None = None
        npy_infos: list[tuple[str, zipfile.ZipInfo]] = []

        for info in infos:
            member_name = info.filename
            _validate_zip_member_name(member_name)
            if member_name in seen_members:
                raise ValueError(f"Duplicate member entry in .npz: {member_name!r}")
            seen_members.add(member_name)

            if member_name == ARTIFACT_META_MEMBER:
                meta_info = info
                continue
            if not member_name.endswith(".npy"):
                raise ValueError(f"Unexpected non-.npy member in .npz: {member_name!r}")
            logical_name = member_name[:-4]
            if not logical_name or logical_name in seen_logical:
                raise ValueError(f"Invalid or duplicate logical tensor name in .npz: {logical_name!r}")
            seen_logical.add(logical_name)
            npy_infos.append((logical_name, info))

        if meta_info is not None:
            if meta_info.file_size > _MAX_META_BYTES:
                raise ValueError(f"Metadata member {ARTIFACT_META_MEMBER!r} exceeds 1 MiB limit")
            meta_raw = zf.read(meta_info)
            if len(meta_raw) != meta_info.file_size:
                raise ValueError(f"Metadata member {ARTIFACT_META_MEMBER!r} size mismatch")
            try:
                meta_doc = json.loads(meta_raw.decode("utf-8"))
            except Exception as exc:
                raise ValueError(f"Invalid JSON in {ARTIFACT_META_MEMBER!r}") from exc
            if not isinstance(meta_doc, dict):
                raise ValueError(f"{ARTIFACT_META_MEMBER!r} must be a JSON object")
            if meta_doc.get("schema_version") != ARTIFACT_META_SCHEMA_VERSION:
                raise ValueError(f"Unsupported artifact metadata schema_version: {meta_doc.get('schema_version')!r}")
            raw_dtypes = meta_doc.get("dtypes", {})
            if not isinstance(raw_dtypes, dict):
                raise ValueError("artifact metadata 'dtypes' must be an object")
            for k, v in raw_dtypes.items():
                if not isinstance(k, str) or v != "bfloat16":
                    raise ValueError(f"Invalid artifact metadata dtype override: {k!r}: {v!r}")
                logical_dtypes[k] = v
            raw_env = meta_doc.get("env")
            if raw_env is not None:
                validate_fingerprint_allowlist(raw_env, require_all_current_keys=False)
                env = dict(raw_env)

        for logical_name, info in npy_infos:
            stored_dtype, shape, data = _read_npy_from_zip(zf, info)
            dtype = stored_dtype
            if logical_name in logical_dtypes:
                if stored_dtype != "uint16":
                    raise ValueError(
                        f"Metadata bfloat16 override for {logical_name!r} requires stored uint16, "
                        f"got {stored_dtype!r}"
                    )
                dtype = "bfloat16"
            tensors[logical_name] = RawTensor(name=logical_name, dtype=dtype, shape=shape, raw_bytes=data)

    return ArtifactBundle(tensors=tensors, env=env, format="npz")


def save_npz_artifact(
    path: str,
    tensors: Mapping[str, RawTensor],
    env: Mapping[str, Any] | None = None,
) -> None:
    """Write a pure-stdlib `.npz` artifact (`.npy` v1.0, little-endian, C-order)."""
    bf16_overrides: dict[str, str] = {}
    meta_env: dict[str, Any] | None = None
    if env is not None:
        validate_fingerprint_allowlist(env, require_all_current_keys=False)
        meta_env = dict(env)

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as zf:
        for name in sorted(tensors.keys()):
            rt = tensors[name]
            _validate_zip_member_name(f"{name}.npy")
            if rt.dtype == "bfloat16":
                bf16_overrides[name] = "bfloat16"
            npy_bytes = _build_npy_v1_bytes(rt.dtype, rt.shape, rt.raw_bytes)
            zf.writestr(f"{name}.npy", npy_bytes)

        if bf16_overrides or meta_env is not None:
            meta_doc: dict[str, Any] = {
                "schema_version": ARTIFACT_META_SCHEMA_VERSION,
                "dtypes": bf16_overrides,
            }
            if meta_env is not None:
                meta_doc["env"] = meta_env
            zf.writestr(ARTIFACT_META_MEMBER, json.dumps(meta_doc, indent=2).encode("utf-8"))


def torch_tensor_to_raw(name: str, tensor: Any) -> RawTensor:
    """Convert a `torch.Tensor` into a `RawTensor` without any `.float()` upcasting."""
    import torch

    torch_dtype_map = {
        torch.bfloat16: "bfloat16",
        torch.float16: "float16",
        torch.float32: "float32",
        torch.int16: "int16",
        torch.uint8: "uint8",
        torch.int8: "int8",
        torch.int32: "int32",
        torch.int64: "int64",
        torch.bool: "bool",
    }
    for _attr in ("uint16", "uint32"):
        _dt = getattr(torch, _attr, None)
        if _dt is not None:
            torch_dtype_map[_dt] = _attr
    dtype_name = torch_dtype_map.get(tensor.dtype)
    if dtype_name is None:
        raise ValueError(f"Unsupported torch tensor dtype for raw extraction: {tensor.dtype!r}")

    t_c = tensor.detach().cpu().contiguous()
    shape = tuple(int(d) for d in t_c.shape)
    nbytes = int(t_c.numel() * t_c.element_size())
    if nbytes == 0:
        raw = b""
    else:
        ptr = int(t_c.untyped_storage().data_ptr()) + int(t_c.storage_offset()) * int(t_c.element_size())
        raw = ctypes.string_at(ptr, nbytes)
    return RawTensor(name=name, dtype=dtype_name, shape=shape, raw_bytes=raw)


def _load_pt(path: str) -> ArtifactBundle:
    import torch

    from .compare import _normalize_record

    try:
        obj = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(f"Rejected unsafe or invalid .pt artifact: {type(exc).__name__}") from exc

    if not isinstance(obj, Mapping):
        raise ValueError("Expected .pt artifact root to be a mapping")

    tensors: dict[str, RawTensor] = {}
    env: dict[str, Any] | None = None

    if "logits" in obj and isinstance(obj["logits"], torch.Tensor) and "records" in obj:
        tensors["logits"] = torch_tensor_to_raw("logits", obj["logits"])
        records = obj.get("records")
        if not isinstance(records, (list, tuple)):
            raise ValueError("Run artifact 'records' must be a list or tuple")
        for idx, entry in enumerate(records):
            rec_name, rec_tensor, _ = _normalize_record(entry)
            key = f"records.{idx:04d}.{rec_name}"
            tensors[key] = torch_tensor_to_raw(key, rec_tensor)
        raw_env = obj.get("env")
        if isinstance(raw_env, Mapping):
            validate_fingerprint_allowlist(raw_env, require_all_current_keys=False)
            env = dict(raw_env)
    else:
        for k, v in obj.items():
            if not isinstance(k, str):
                raise ValueError(f"Tensor artifact key must be a string, got {type(k).__name__}")
            if isinstance(v, torch.Tensor):
                tensors[k] = torch_tensor_to_raw(k, v)
            elif k == "env" and isinstance(v, Mapping):
                validate_fingerprint_allowlist(v, require_all_current_keys=False)
                env = dict(v)
            else:
                raise ValueError(f"Unsupported value type {type(v).__name__} for key {k!r} in .pt artifact")

    return ArtifactBundle(tensors=tensors, env=env, format="pt")


def load_artifact(path: str) -> ArtifactBundle:
    """Load a `.pt` (requires PyTorch) or `.npz` (pure stdlib) artifact bundle."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npz":
        return _load_npz(path)
    if ext == ".pt":
        return _load_pt(path)
    raise ValueError(f"Unsupported artifact extension: {ext!r} (expected '.pt' or '.npz')")
