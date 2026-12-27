# Copyright 2026 The numdiff-kit Authors
# SPDX-License-Identifier: Apache-2.0

"""Comprehensive CPU tests for Apple Metal/MLX fingerprinting, `.npz` artifacts, `[BG-NDK-1..2]`, and TriSilicon 0-ULP CLI."""

from __future__ import annotations

import copy
import json
import os
import pickle
import struct
import subprocess
import sys
import warnings
import zipfile
from pathlib import Path
from typing import Any

import pytest

try:
    import torch
except ImportError:  # pragma: no cover - optional for torchless Apple Metal/MLX hosts
    torch = None  # type: ignore[assignment]

import numdiff_kit
from numdiff_kit import cli, metal
from numdiff_kit.artifacts import (
    ARTIFACT_META_MEMBER,
    ARTIFACT_META_SCHEMA_VERSION,
    RawTensor,
    load_artifact,
    save_npz_artifact,
    torch_tensor_to_raw,
)
from numdiff_kit.bitexact import (
    diff_raw_tensors,
    ord16_bf16,
    ord16_fp16,
    ord32_u32,
    raw_tensor_sha16,
    tensor_within_threshold,
)
from numdiff_kit.compare import raw_diff_tensors
from numdiff_kit.fingerprint import (
    LEGACY_OPTIONAL_SCHEMA,
    collect_fingerprint,
    validate_fingerprint_allowlist,
)
from numdiff_kit.trisilicon import (
    render_trisilicon_markdown,
    run_trisilicon,
    validate_trisilicon_schema,
)

_requires_torch = pytest.mark.skipif(torch is None, reason="requires PyTorch")
# `.runner` drives torch model forward passes and is torch-only by design.
_TORCH_ONLY_LAZY_MODULES = frozenset({".runner"})


def _make_npy_bytes(
    descr: str,
    shape: tuple[int, ...],
    payload: bytes,
    *,
    fortran_order: bool = False,
    major: int = 1,
    minor: int = 0,
) -> bytes:
    shape_repr = f"({shape[0]},)" if len(shape) == 1 else repr(tuple(shape))
    hdr_dict = f"{{'descr': '{descr}', 'fortran_order': {fortran_order!r}, 'shape': {shape_repr}, }}"
    enc = "utf-8" if major >= 3 else "latin1"
    hdr_raw = hdr_dict.encode(enc)
    if (major, minor) == (1, 0):
        total = 10 + len(hdr_raw) + 1
        pad = (-total) % 64
        padded = hdr_raw + (b" " * pad) + b"\n"
        return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(padded)) + padded + payload
    total = 12 + len(hdr_raw) + 1
    pad = (-total) % 64
    padded = hdr_raw + (b" " * pad) + b"\n"
    return b"\x93NUMPY" + bytes([major, minor]) + struct.pack("<I", len(padded)) + padded + payload


def _make_fp_dict(backend: str, math_mode: str | None = None, fp_funcs: str | None = None) -> dict[str, Any]:
    fp = collect_fingerprint(device="cpu")
    fp["runtime"]["backend"] = backend
    fp["runtime"]["metal_math_mode"] = math_mode
    fp["runtime"]["metal_fp_functions"] = fp_funcs
    return fp


def _make_mixed_bundle(tmp_path: Path) -> tuple[Path, Path, Path]:
    t_f32 = torch.tensor([0.0, 1.5, -2.25, 3.0], dtype=torch.float32)
    t_f16 = torch.tensor([0.0, 0.5, -1.0, 4.0], dtype=torch.float16)
    t_bf16 = torch.tensor([0.0, 1.0, -3.5, 2.0], dtype=torch.bfloat16)
    t_u8 = torch.tensor([0, 15, 127, 255], dtype=torch.uint8)
    t_i8 = torch.tensor([-128, -1, 0, 127], dtype=torch.int8)

    pt_dict = {
        "f32": t_f32,
        "f16": t_f16,
        "bf16": t_bf16,
        "u8": t_u8,
        "i8": t_i8,
    }
    cuda_pt = tmp_path / "cuda.pt"
    rocm_pt = tmp_path / "rocm.pt"
    metal_npz = tmp_path / "metal.npz"
    torch.save(pt_dict, cuda_pt)
    torch.save(pt_dict, rocm_pt)
    raw_map = {k: torch_tensor_to_raw(k, v) for k, v in pt_dict.items()}
    save_npz_artifact(str(metal_npz), raw_map)
    return cuda_pt, rocm_pt, metal_npz


@_requires_torch
def test_t1_mixed_pt_npz_trisilicon_pass_and_cli(tmp_path: Path) -> None:
    cuda_pt, rocm_pt, metal_npz = _make_mixed_bundle(tmp_path)
    out_json = tmp_path / "tri.json"
    out_md = tmp_path / "tri.md"

    rc = cli.main(
        [
            "trisilicon",
            "--cuda",
            str(cuda_pt),
            "--rocm",
            str(rocm_pt),
            "--metal",
            str(metal_npz),
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
        ]
    )
    assert rc == 0
    doc = json.loads(out_json.read_text(encoding="utf-8"))
    validate_trisilicon_schema(doc)
    assert doc["status"] == "pass"
    assert doc["within_threshold"] is True
    assert doc["exit_code"] == 0
    assert doc["first_divergence"] is None
    assert len(doc["consensus_matrix"]) == 5
    for row in doc["consensus_matrix"]:
        assert row["trisilicon_bitexact"] is True
        assert row["cuda_sha16"] == row["rocm_sha16"] == row["metal_sha16"]
    md = out_md.read_text(encoding="utf-8")
    assert "| Tensor | Dtype | Shape | CUDA sha16 | ROCm sha16 | Metal sha16 | 0-bit Consensus |" in md
    assert "bfloat16" in md


def test_t2_signed_zero_fp32_and_bf16(tmp_path: Path) -> None:
    # FP32 +0.0 vs -0.0
    a32 = RawTensor("z", "float32", (2,), struct.pack("<2I", 0x00000000, 0x3F800000))
    b32 = RawTensor("z", "float32", (2,), struct.pack("<2I", 0x80000000, 0x3F800000))
    d32 = diff_raw_tensors(a32, b32)
    assert d32["raw_bitwise_equal"] is False
    assert d32["differing_elements"] == 1
    assert d32["differing_bits"] == 1
    assert d32["signed_zero_mismatches"] == 1
    assert d32["nan_payload_mismatches"] == 0
    assert d32["ulp_metric"] == "ord32"
    assert d32["first_bit_mismatch"]["xor_hex"] == "0x80000000"

    # BF16 +0.0 vs -0.0
    a16 = RawTensor("z", "bfloat16", (2,), struct.pack("<2H", 0x0000, 0x3F80))
    b16 = RawTensor("z", "bfloat16", (2,), struct.pack("<2H", 0x8000, 0x3F80))
    d16 = diff_raw_tensors(a16, b16)
    assert d16["raw_bitwise_equal"] is False
    assert d16["differing_elements"] == 1
    assert d16["differing_bits"] == 1
    assert d16["signed_zero_mismatches"] == 1
    assert d16["ulp_metric"] == "ord16_bf16"
    assert d16["first_bit_mismatch"]["xor_hex"] == "0x8000"

    # CLI exit code 1
    p_pos = tmp_path / "pos.npz"
    p_neg = tmp_path / "neg.npz"
    save_npz_artifact(str(p_pos), {"z": a16})
    save_npz_artifact(str(p_neg), {"z": b16})
    rc = cli.main(["trisilicon", "--cuda", str(p_pos), "--rocm", str(p_pos), "--metal", str(p_neg)])
    assert rc == 1


@_requires_torch
def test_t2b_compare_raw_diff_tensors_torch_helper() -> None:
    ta = torch.tensor([0.0, 1.0], dtype=torch.bfloat16)
    tb = torch.tensor([-0.0, 1.0], dtype=torch.bfloat16)
    dr = raw_diff_tensors(ta, tb, name="z")
    assert dr["signed_zero_mismatches"] == 1


def test_t3_nan_payload_distinction_and_canonical_match() -> None:
    same_a = RawTensor("n", "bfloat16", (1,), struct.pack("<H", 0x7FC0))
    same_b = RawTensor("n", "bfloat16", (1,), struct.pack("<H", 0x7FC0))
    d_same = diff_raw_tensors(same_a, same_b)
    assert d_same["raw_bitwise_equal"] is True
    assert d_same["differing_bits"] == 0
    assert d_same["nan_payload_mismatches"] == 0

    diff_q = RawTensor("n", "bfloat16", (1,), struct.pack("<H", 0x7FC1))
    d_q = diff_raw_tensors(same_a, diff_q)
    assert d_q["raw_bitwise_equal"] is False
    assert d_q["nan_payload_mismatches"] == 1
    assert d_q["differing_bits"] == 1

    diff_s = RawTensor("n", "bfloat16", (1,), struct.pack("<H", 0x7F81))
    d_s = diff_raw_tensors(same_a, diff_s)
    assert d_s["raw_bitwise_equal"] is False
    assert d_s["nan_payload_mismatches"] == 1
    assert d_s["differing_bits"] >= 1

    # Monotonic ord sanity checks
    assert ord32_u32(0x3F800001) - ord32_u32(0x3F800000) == 1
    assert ord16_bf16(0x3F81) - ord16_bf16(0x3F80) == 1
    assert ord16_fp16(0x3C01) - ord16_fp16(0x3C00) == 1


def test_bg_ndk_1_nan_domain_isolation_and_threshold_rejection(tmp_path: Path) -> None:
    # Element 0: NaN mismatch (0x7FC0 vs 0x7FC1); Element 1: finite 1-ULP diff (0x3F80 vs 0x3F81).
    ta = RawTensor("m", "bfloat16", (2,), struct.pack("<2H", 0x7FC0, 0x3F80))
    tb = RawTensor("m", "bfloat16", (2,), struct.pack("<2H", 0x7FC1, 0x3F81))
    d = diff_raw_tensors(ta, tb)
    assert d["raw_bitwise_equal"] is False
    assert d["nan_payload_mismatches"] == 1
    assert d["max_ulp"] == 1
    assert tensor_within_threshold(d, max_ulp=10**6, max_bit_flips=10**6) is False

    # NaN vs finite must also fail regardless of huge thresholds.
    t_nan = RawTensor("f", "float32", (1,), struct.pack("<I", 0x7FC00000))
    t_fin = RawTensor("f", "float32", (1,), struct.pack("<I", 0x3F800000))
    df = diff_raw_tensors(t_nan, t_fin)
    assert df["nan_payload_mismatches"] == 1
    assert df["max_ulp"] == 0
    assert tensor_within_threshold(df, max_ulp=10**6, max_bit_flips=10**6) is False

    pa = tmp_path / "a.npz"
    pb = tmp_path / "b.npz"
    save_npz_artifact(str(pa), {"m": ta})
    save_npz_artifact(str(pb), {"m": tb})
    doc = run_trisilicon(
        str(pa),
        str(pa),
        str(pb),
        max_ulp=10**6,
        max_bit_flips=10**6,
    )
    validate_trisilicon_schema(doc)
    assert doc["status"] == "diverged"
    assert doc["within_threshold"] is False
    assert doc["exit_code"] == 1
    assert doc["pairs"]["cuda_vs_metal"]["nan_payload_mismatches"] == 1
    assert doc["pairs"]["cuda_vs_metal"]["max_ulp"] == 1
    assert doc["pairs"]["cuda_vs_metal"]["within_threshold"] is False

    rc = cli.main(
        [
            "trisilicon",
            "--cuda",
            str(pa),
            "--rocm",
            str(pa),
            "--metal",
            str(pb),
            "--max-ulp",
            str(10**6),
            "--max-bit-flips",
            str(10**6),
        ]
    )
    assert rc == 1


def test_t4_uint8_and_int8_single_bit_flip() -> None:
    u_a = RawTensor("u", "uint8", (4,), bytes([0x00, 0x10, 0x7F, 0xAA]))
    u_b = RawTensor("u", "uint8", (4,), bytes([0x00, 0x18, 0x7F, 0xAA]))
    du = diff_raw_tensors(u_a, u_b)
    assert du["differing_bits"] == 1
    assert du["differing_elements"] == 1
    assert du["ulp_metric"] == "int_abs_diff"
    assert du["max_ulp"] == 8
    assert du["first_bit_mismatch"] == {
        "element_index": 1,
        "bits_a_hex": "0x10",
        "bits_b_hex": "0x18",
        "xor_hex": "0x08",
        "differing_bits": 1,
    }

    i_a = RawTensor("i", "int8", (4,), struct.pack("<4b", -1, 0, 5, 127))
    i_b = RawTensor("i", "int8", (4,), struct.pack("<4b", -1, 0, 4, 127))
    di = diff_raw_tensors(i_a, i_b)
    assert di["differing_bits"] == 1
    assert di["first_bit_mismatch"]["xor_hex"] == "0x01"
    assert di["max_ulp"] == 1


@_requires_torch
@pytest.mark.parametrize("fault_mode", ["flip_1bit", "neg_zero", "swap_tensor"])
def test_t5_plant_fault_3_of_3_caught_and_inputs_unmodified(tmp_path: Path, fault_mode: str) -> None:
    cuda_pt, rocm_pt, metal_npz = _make_mixed_bundle(tmp_path)
    orig_bytes = {p: p.read_bytes() for p in (cuda_pt, rocm_pt, metal_npz)}

    doc = run_trisilicon(str(cuda_pt), str(rocm_pt), str(metal_npz), plant_fault=fault_mode)
    validate_trisilicon_schema(doc)
    assert doc["status"] == "fault_caught"
    assert doc["within_threshold"] is False
    assert doc["plant_fault"]["mode"] == fault_mode
    assert doc["plant_fault"]["planted_fault_caught"] is True
    assert doc["plant_fault"]["inputs_unmodified"] is True
    assert doc["exit_code"] == 1

    for p, content in orig_bytes.items():
        assert p.read_bytes() == content


@_requires_torch
def test_t6_hollow_green_trap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cuda_pt, rocm_pt, metal_npz = _make_mixed_bundle(tmp_path)

    def _always_equal(a: RawTensor, b: RawTensor) -> dict[str, Any]:
        sha = raw_tensor_sha16(a)
        return {
            "dtype": a.dtype,
            "shape": list(a.shape),
            "numel": a.numel,
            "nbytes": a.nbytes,
            "raw_bitwise_equal": True,
            "raw_sha256_16_a": sha,
            "raw_sha256_16_b": sha,
            "differing_elements": 0,
            "differing_bits": 0,
            "signed_zero_mismatches": 0,
            "nan_payload_mismatches": 0,
            "ulp_metric": "ord32",
            "max_ulp": 0,
            "first_bit_mismatch": None,
        }

    monkeypatch.setattr("numdiff_kit.trisilicon.diff_raw_tensors", _always_equal)
    doc = run_trisilicon(str(cuda_pt), str(rocm_pt), str(metal_npz), plant_fault="flip_1bit")
    validate_trisilicon_schema(doc)
    assert doc["status"] == "hollow_green_trap"
    assert doc["plant_fault"]["planted_fault_caught"] is False
    assert doc["exit_code"] == 2


def test_t7_reject_pickled_npz(tmp_path: Path) -> None:
    # Malicious object dtype .npz
    bad_npz = tmp_path / "obj.npz"
    with zipfile.ZipFile(bad_npz, "w") as zf:
        zf.writestr("evil.npy", _make_npy_bytes("|O", (1,), b"\x00"))
    with pytest.raises(ValueError, match="object dtype"):
        load_artifact(str(bad_npz))

    ok_npz = tmp_path / "ok.npz"
    save_npz_artifact(str(ok_npz), {"x": RawTensor("x", "float32", (1,), struct.pack("<f", 1.0))})
    rc_npz = cli.main(["trisilicon", "--cuda", str(ok_npz), "--rocm", str(ok_npz), "--metal", str(bad_npz)])
    assert rc_npz == 2


@_requires_torch
def test_t7_reject_malicious_pt(tmp_path: Path) -> None:
    ok_npz = tmp_path / "ok.npz"
    save_npz_artifact(str(ok_npz), {"x": RawTensor("x", "float32", (1,), struct.pack("<f", 1.0))})

    # Malicious .pt using __reduce__ to create a marker file
    marker = tmp_path / "pwned.marker"

    class _Exploit:
        def __reduce__(self):
            return (Path.write_text, (marker, "pwn"))

    bad_pt = tmp_path / "evil.pt"
    with open(bad_pt, "wb") as f:
        pickle.dump({"x": _Exploit()}, f)

    with pytest.raises(ValueError, match="Rejected unsafe"):
        load_artifact(str(bad_pt))
    assert not marker.exists()

    rc_pt = cli.main(["trisilicon", "--cuda", str(bad_pt), "--rocm", str(ok_npz), "--metal", str(ok_npz)])
    assert rc_pt == 2
    assert not marker.exists()


@pytest.mark.parametrize(
    "case",
    [
        "dotdot",
        "leading_slash",
        "duplicate",
        "truncated",
        "oversized",
        "fortran",
        "big_endian",
    ],
)
def test_bg_ndk_2_npz_member_and_length_guards(tmp_path: Path, case: str) -> None:
    bad = tmp_path / f"bad_{case}.npz"
    ok = tmp_path / "ok.npz"
    save_npz_artifact(str(ok), {"x": RawTensor("x", "float32", (2,), struct.pack("<2f", 1.0, 2.0))})
    valid_npy = _make_npy_bytes("<f4", (2,), struct.pack("<2f", 1.0, 2.0))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with zipfile.ZipFile(bad, "w") as zf:
            if case == "dotdot":
                zf.writestr("../x.npy", valid_npy)
            elif case == "leading_slash":
                zf.writestr("/x.npy", valid_npy)
            elif case == "duplicate":
                zf.writestr("x.npy", valid_npy)
                zf.writestr("x.npy", valid_npy)
            elif case == "truncated":
                zf.writestr("x.npy", _make_npy_bytes("<f4", (2,), b"\x00\x00\x00\x00"))
            elif case == "oversized":
                zf.writestr("x.npy", _make_npy_bytes("<f4", (2,), struct.pack("<3f", 1.0, 2.0, 3.0)))
            elif case == "fortran":
                zf.writestr("x.npy", _make_npy_bytes("<f4", (2,), struct.pack("<2f", 1.0, 2.0), fortran_order=True))
            elif case == "big_endian":
                zf.writestr("x.npy", _make_npy_bytes(">f4", (2,), struct.pack(">2f", 1.0, 2.0)))

    with pytest.raises(ValueError):
        load_artifact(str(bad))

    rc = cli.main(["trisilicon", "--cuda", str(ok), "--rocm", str(ok), "--metal", str(bad)])
    assert rc == 2


@pytest.mark.parametrize("ver", [(2, 0), (3, 0)])
def test_npy_v2_and_v3_headers(tmp_path: Path, ver: tuple[int, int]) -> None:
    npz_path = tmp_path / f"v{ver[0]}.npz"
    payload = struct.pack("<2H", 0x3F80, 0x4000)
    with zipfile.ZipFile(npz_path, "w") as zf:
        zf.writestr("w.npy", _make_npy_bytes("<u2", (2,), payload, major=ver[0], minor=ver[1]))
        meta = {"schema_version": ARTIFACT_META_SCHEMA_VERSION, "dtypes": {"w": "bfloat16"}}
        zf.writestr(ARTIFACT_META_MEMBER, json.dumps(meta).encode("utf-8"))
    bundle = load_artifact(str(npz_path))
    assert bundle.tensors["w"].dtype == "bfloat16"
    assert bundle.tensors["w"].raw_bytes == payload


def test_t8_metal_fingerprint_allowlist_pii_and_capacity_floats(monkeypatch: pytest.MonkeyPatch) -> None:
    # Force Linux platform so this check passes identically on Linux and macOS M4 hosts.
    monkeypatch.setattr(metal, "_system", lambda: "Linux")
    # Linux default mlx fingerprint
    fp_linux = collect_fingerprint(device="mlx")
    validate_fingerprint_allowlist(fp_linux, require_all_current_keys=True)
    assert fp_linux["runtime"]["backend"] == "metal_mlx"
    assert fp_linux["accelerator"]["device_count"] == 0
    assert fp_linux["topology"]["category"] == "cpu_only"

    # Simulated macOS M4 probe with injected PII values
    class _FakeMetal:
        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def device_info() -> dict[str, Any]:
            return {
                "device_name": "Apple M4",
                "memory_size": 16 * (1024**3),
                "max_recommended_working_set_size": int(round(10.67 * (1024**3))),
            }

    class _FakeMX:
        __version__ = "0.33.0"
        metal = _FakeMetal()

        @staticmethod
        def default_device() -> str:
            return "Device(gpu, 0)"

    monkeypatch.setattr(metal, "_system", lambda: "Darwin")
    monkeypatch.setattr(metal, "_import_mlx", lambda: _FakeMX())
    monkeypatch.setattr(metal, "_run_sysctl", lambda _k: None)

    fp_m4 = collect_fingerprint(
        device="mlx",
        env={
            "NUMDIFF_METAL_MATH_MODE": "safe",
            "NUMDIFF_METAL_FP_FUNCTIONS": "precise",
            "NUMDIFF_METAL_LANGUAGE_VERSION": "metal3.1",
            "MLX_METAL_FAST_MATH": "0",
        },
    )
    validate_fingerprint_allowlist(fp_m4, require_all_current_keys=True)
    assert fp_m4["accelerator"]["apple_silicon_family"] == "Apple M4"
    assert fp_m4["accelerator"]["unified_memory_gib"] == 16.0
    assert fp_m4["accelerator"]["max_recommended_working_set_gib"] == 10.67
    assert fp_m4["runtime"]["metal_math_mode"] == "safe"
    assert fp_m4["runtime"]["metal_fp_functions"] == "precise"
    assert fp_m4["runtime"]["metal_language_version"] == "metal3.1"

    # Unverified values must NOT fabricate safe/precise on macOS
    fp_unv = collect_fingerprint(device="mlx", env={})
    assert fp_unv["runtime"]["metal_math_mode"] == "unknown"
    assert fp_unv["runtime"]["metal_fp_functions"] == "unknown"

    # PII rejection in validator
    home_tok = "/" + "ho" + "me/alice"
    for bad_val in (home_tok, "10.0.0.42", "550e8400-e29b-41d4-a716-446655440000", "0xdeadbeef123456"):
        bad_fp = copy.deepcopy(fp_m4)
        bad_fp["accelerator"]["marketing_name"] = bad_val
        with pytest.raises(ValueError):
            validate_fingerprint_allowlist(bad_fp, require_all_current_keys=True)

    # Probe sanitizes non-matching apple_silicon_family strings (e.g. hostname)
    monkeypatch.setattr(metal, "_run_sysctl", lambda _k: "my-macbook.local")

    class _FakeMetalBadName(_FakeMetal):
        @staticmethod
        def device_info() -> dict[str, Any]:
            return {"device_name": "host-192-168-1-1", "memory_size": 16 * (1024**3)}

    class _FakeMXBad(_FakeMX):
        metal = _FakeMetalBadName()

    monkeypatch.setattr(metal, "_import_mlx", lambda: _FakeMXBad())
    fp_sanitized = collect_fingerprint(device="mlx", env={})
    assert fp_sanitized["accelerator"]["apple_silicon_family"] is None

    # Non-capacity float rejected
    bad_float_fp = copy.deepcopy(fp_m4)
    bad_float_fp["runtime"]["metal_language_version"] = 3.1
    with pytest.raises(ValueError):
        validate_fingerprint_allowlist(bad_float_fp)

    # Capacity bounds & precision rules
    for good_cap in (10.67, 16.0, 24.0, 4096.0, 16):
        ok_fp = copy.deepcopy(fp_m4)
        ok_fp["accelerator"]["max_recommended_working_set_gib"] = good_cap
        validate_fingerprint_allowlist(ok_fp)
    for bad_cap in (10.675, 0.0, -1.0, 5000.0, float("inf"), float("nan"), True):
        bad_fp = copy.deepcopy(fp_m4)
        bad_fp["accelerator"]["max_recommended_working_set_gib"] = bad_cap
        with pytest.raises(ValueError):
            validate_fingerprint_allowlist(bad_fp)

    # Legacy v0.2.0rc1 fingerprint compatibility (missing all 13 new optional keys)
    legacy = copy.deepcopy(fp_m4)
    for sec, keys in LEGACY_OPTIONAL_SCHEMA.items():
        for k in keys:
            legacy[sec].pop(k, None)
    validate_fingerprint_allowlist(legacy, require_all_current_keys=False)


@_requires_torch
@pytest.mark.parametrize(
    ("mm", "fp_fn", "expected"),
    [
        ("safe", "precise", "verified"),
        ("safe", "fast", "non_compliant"),
        ("relaxed", "precise", "non_compliant"),
        ("unknown", "precise", "unverified"),
        (None, None, "unverified"),
    ],
)
def test_t9_metal_safe_math_compliance_tri_state(
    tmp_path: Path, mm: str | None, fp_fn: str | None, expected: str
) -> None:
    cuda_pt, rocm_pt, metal_npz = _make_mixed_bundle(tmp_path)
    fp_c = tmp_path / "c.json"
    fp_r = tmp_path / "r.json"
    fp_m = tmp_path / "m.json"
    fp_c.write_text(json.dumps(_make_fp_dict("cuda")), encoding="utf-8")
    fp_r.write_text(json.dumps(_make_fp_dict("rocm")), encoding="utf-8")
    fp_m.write_text(json.dumps(_make_fp_dict("metal_mlx", mm, fp_fn)), encoding="utf-8")

    doc = run_trisilicon(
        str(cuda_pt),
        str(rocm_pt),
        str(metal_npz),
        cuda_fp=str(fp_c),
        rocm_fp=str(fp_r),
        metal_fp=str(fp_m),
    )
    validate_trisilicon_schema(doc)
    assert doc["compliance"]["metal_safe_math"] == expected
    assert doc["compliance"]["vendor_alignment"] == {"cuda": "aligned", "rocm": "aligned", "metal": "aligned"}


def test_t10_zero_torch_import_and_cli(tmp_path: Path) -> None:
    pa = tmp_path / "a.npz"
    pb = tmp_path / "b.npz"
    pc = tmp_path / "c.npz"
    t = RawTensor("w", "bfloat16", (2,), struct.pack("<2H", 0x3F80, 0x0000))
    for p in (pa, pb, pc):
        save_npz_artifact(str(p), {"w": t})

    env = dict(os.environ)
    repo_src = str(Path(__file__).resolve().parents[1] / "src")
    env["PYTHONPATH"] = repo_src
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    code = (
        "import sys; "
        "sys.modules['torch'] = None; "
        "import numdiff_kit.cli as c; "
        "assert c.main(['fingerprint', '--device', 'mlx']) == 0; "
        f"assert c.main(['trisilicon', '--cuda', {str(pa)!r}, '--rocm', {str(pb)!r}, '--metal', {str(pc)!r}]) == 0"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


@_requires_torch
def test_t11_schema_additional_properties_rejected(tmp_path: Path) -> None:
    cuda_pt, rocm_pt, metal_npz = _make_mixed_bundle(tmp_path)
    doc = run_trisilicon(str(cuda_pt), str(rocm_pt), str(metal_npz))
    validate_trisilicon_schema(doc)
    md = render_trisilicon_markdown(doc)
    assert "# TriSilicon 0-ULP Report" in md

    bad_top = copy.deepcopy(doc)
    bad_top["unexpected"] = 1
    with pytest.raises(ValueError, match="Unexpected extra keys"):
        validate_trisilicon_schema(bad_top)

    bad_nested = copy.deepcopy(doc)
    bad_nested["compliance"]["extra_flag"] = True
    with pytest.raises(ValueError, match="Unexpected extra keys"):
        validate_trisilicon_schema(bad_nested)


def test_public_lazy_exports_complete() -> None:
    for sym in numdiff_kit.__all__:
        target = numdiff_kit._LAZY_EXPORTS.get(sym)
        if torch is None and target is not None and target[0] in _TORCH_ONLY_LAZY_MODULES:
            continue
        assert hasattr(numdiff_kit, sym), f"Missing export: {sym}"


def test_t12_mlx_top_level_device_info_preferred_with_fallback() -> None:
    class _MetalFail:
        @staticmethod
        def device_info() -> dict[str, Any]:
            raise AssertionError("deprecated path called")

    class _FakeMXTop:
        metal = _MetalFail()

        @staticmethod
        def device_info() -> dict[str, Any]:
            return {"device_name": "Apple M4"}

    assert metal._read_mlx_device_info(_FakeMXTop()) == {"device_name": "Apple M4"}

    class _MetalFallback:
        @staticmethod
        def device_info() -> dict[str, Any]:
            return {"device_name": "Apple M4"}

    class _FakeMXLegacy:
        metal = _MetalFallback()

    assert metal._read_mlx_device_info(_FakeMXLegacy()) == {"device_name": "Apple M4"}

    class _FakeMXEmpty:
        pass

    assert metal._read_mlx_device_info(None) is None
    assert metal._read_mlx_device_info(_FakeMXEmpty()) is None


def test_t13_compare_zero_torch_import_and_clear_error() -> None:
    env = dict(os.environ)
    repo_src = str(Path(__file__).resolve().parents[1] / "src")
    env["PYTHONPATH"] = repo_src
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    code = (
        "import sys\n"
        "sys.modules['torch'] = None\n"
        "import numdiff_kit as n\n"
        "[getattr(n, s) for s in n.__all__ if n._LAZY_EXPORTS.get(s, ('',))[0] != '.runner']\n"
        "try:\n"
        "    n.aggregate_repeat_runs\n"
        "except ImportError:\n"
        "    pass\n"
        "else:\n"
        "    raise SystemExit('runner unexpectedly importable without torch')\n"
        "from numdiff_kit.compare import raw_diff_tensors, ord32\n"
        "assert callable(raw_diff_tensors)\n"
        "try:\n"
        "    ord32(None)\n"
        "except ImportError as exc:\n"
        "    assert 'requires PyTorch' in str(exc), str(exc)\n"
        "else:\n"
        "    raise SystemExit('ord32 did not raise ImportError without torch')\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
