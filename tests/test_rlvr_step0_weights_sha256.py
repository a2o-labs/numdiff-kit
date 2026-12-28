# Copyright 2026 The numdiff-kit Authors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for RLVR step-0 weights_sha256 parity check (BG-W1-03)."""

from __future__ import annotations

import importlib.util
import json
import struct
import subprocess
import sys
from pathlib import Path

from numdiff_kit.artifacts import RawTensor

_EXAMPLE_PATH = (
    Path(__file__).resolve().parents[1] / "examples" / "rlvr_step0_weights_sha256_check.py"
)


def _load_example():
    spec = importlib.util.spec_from_file_location("rlvr_step0_weights_sha256_check", _EXAMPLE_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _raw(
    dtype: str, shape: tuple[int, ...], fmt: str, vals: list[int], name: str = "layer.weight"
) -> RawTensor:
    return RawTensor(name=name, dtype=dtype, shape=shape, raw_bytes=struct.pack(fmt, *vals))


def test_cli_demo_pass_and_stale_pool() -> None:
    cp_ok = subprocess.run(
        [sys.executable, str(_EXAMPLE_PATH), "--demo-pass"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cp_ok.returncode == 0, cp_ok.stderr
    ok_j = json.loads(cp_ok.stdout)
    assert ok_j["verdict"] == "PASS"
    assert ok_j["exit_code"] == 0
    assert ok_j["weights_sha256_trainer"] == ok_j["weights_sha256_rollout"]
    assert ok_j["mismatched_layers"] == []

    cp_fail = subprocess.run(
        [sys.executable, str(_EXAMPLE_PATH), "--demo-stale-pool"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cp_fail.returncode == 10, cp_fail.stderr
    fail_j = json.loads(cp_fail.stdout)
    assert fail_j["verdict"] == "FAIL"
    assert fail_j["exit_code"] == 10
    assert fail_j["weights_sha256_trainer"] != fail_j["weights_sha256_rollout"]
    mm = fail_j["mismatched_layers"]
    assert len(mm) == 1
    assert mm[0]["name"] == "layers.1.q_proj.weight"
    assert mm[0]["reason"] == "bitwise_mismatch"
    assert mm[0]["max_ulp"] == 1
    assert len(mm[0]["raw_sha256_16_a"]) == 16
    assert len(mm[0]["raw_sha256_16_b"]) == 16


def test_structural_and_key_mismatches_return_exit_10_without_raising() -> None:
    mod = _load_example()
    base = _raw("bfloat16", (2, 2), "<4H", [0x3F80, 0x4000, 0x4040, 0x4080])
    # 1. Missing layer in rollout
    r_miss = mod.verify_step0_reload_parity({"a": base, "b": base}, {"a": base})
    assert r_miss["verdict"] == "FAIL" and r_miss["exit_code"] == 10
    assert r_miss["mismatched_layers"][0]["reason"] == "missing_in_rollout"
    # 2. Extra layer in rollout
    r_extra = mod.verify_step0_reload_parity({"a": base}, {"a": base, "c": base})
    assert r_extra["verdict"] == "FAIL" and r_extra["exit_code"] == 10
    assert r_extra["mismatched_layers"][0]["reason"] == "missing_in_trainer"
    # 3. Dtype mismatch (would raise ValueError in diff_raw_tensors if not pre-checked)
    f32 = _raw("float32", (2, 2), "<4I", [0x3F800000, 0x40000000, 0x40400000, 0x40800000])
    r_dt = mod.verify_step0_reload_parity({"a": base}, {"a": f32})
    assert r_dt["verdict"] == "FAIL" and r_dt["exit_code"] == 10
    assert r_dt["mismatched_layers"][0]["reason"].startswith("dtype_mismatch:")
    # 4. Shape mismatch (same nbytes)
    reshaped = _raw("bfloat16", (1, 4), "<4H", [0x3F80, 0x4000, 0x4040, 0x4080])
    r_sh = mod.verify_step0_reload_parity({"a": base}, {"a": reshaped})
    assert r_sh["verdict"] == "FAIL" and r_sh["exit_code"] == 10
    assert r_sh["mismatched_layers"][0]["reason"].startswith("shape_mismatch:")
    # 5. Order-independent aggregate SHA-256
    fp1 = mod.compute_named_weights_sha256({"b": f32, "a": base})
    fp2 = mod.compute_named_weights_sha256({"a": base, "b": f32})
    assert fp1["weights_sha256"] == fp2["weights_sha256"]
