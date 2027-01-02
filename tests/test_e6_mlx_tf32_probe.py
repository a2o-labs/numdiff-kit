# Copyright 2026 The numdiff-kit Authors
# SPDX-License-Identifier: MIT

"""CPU tests for MLX 0.33.0 fingerprint telemetry and E6_mlx_tf32_off_vs_on dual-subprocess probe."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from numdiff_kit import cli, metal
from numdiff_kit.fingerprint import (
    LEGACY_OPTIONAL_SCHEMA,
    collect_fingerprint,
    validate_fingerprint_allowlist,
)
from numdiff_kit.mlx_tf32_probe import E6_MLX_TF32_SCHEMA, run_e6_mlx_tf32_probe


@pytest.mark.parametrize(
    ("raw_dc", "expect_present", "expect_trap"),
    [
        (None, False, False),
        ("0", True, True),
        ("", True, True),
        ("false", True, True),
        ("1", True, False),
    ],
)
def test_metal_fingerprint_mlx_v033_switches_and_nax(
    monkeypatch: pytest.MonkeyPatch,
    raw_dc: str | None,
    expect_present: bool,
    expect_trap: bool,
) -> None:
    class _FakeMetal:
        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def is_nax_available() -> bool:
            return True

    class _FakeMX:
        __version__ = "0.33.0"
        metal = _FakeMetal()

        @staticmethod
        def default_device() -> str:
            return "Device(gpu, 0)"

        @staticmethod
        def device_info() -> dict[str, Any]:
            return {
                "device_name": "Apple M6",
                "architecture": "applegpu_g18g",
                "memory_size": 24 * (1024**3),
                "max_recommended_working_set_size": 16 * (1024**3),
            }

    monkeypatch.setattr(metal, "_system", lambda: "Darwin")
    monkeypatch.setattr(metal, "_import_mlx", lambda: _FakeMX())
    monkeypatch.setattr(metal, "_run_sysctl", lambda _k: None)

    env: dict[str, str] = {
        "MLX_ENABLE_TF32": "0",
        "MLX_ENABLE_INT8_QMM": "1",
        "MLX_COMPILE_RECOMPUTE": "0",
        "MLX_METAL_FAST_SYNCH": "1",
    }
    if raw_dc is not None:
        env["MLX_DISABLE_COMPILE"] = raw_dc

    fp = collect_fingerprint(device="mlx", env=env)
    validate_fingerprint_allowlist(fp, require_all_current_keys=True)
    assert fp["accelerator"]["apple_silicon_family"] == "Apple M6"
    assert fp["accelerator"]["mlx_architecture"] == "applegpu_g18g"
    assert fp["accelerator"]["mlx_is_nax_available"] is True
    sw = fp["determinism_switches"]
    assert sw["mlx_disable_compile_present"] is expect_present
    assert sw["mlx_disable_compile_zero_trap"] is expect_trap
    assert sw["mlx_enable_tf32"] == "0"
    assert sw["mlx_enable_int8_qmm"] == "1"
    assert sw["mlx_compile_recompute"] == "0"
    assert sw["mlx_metal_fast_synch"] == "1"

    legacy = copy.deepcopy(fp)
    for sec, keys in LEGACY_OPTIONAL_SCHEMA.items():
        for k in keys:
            legacy[sec].pop(k, None)
    validate_fingerprint_allowlist(legacy, require_all_current_keys=False)


def test_e6_mlx_tf32_not_applicable_without_nax(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(metal, "_import_mlx", lambda: None)
    res = run_e6_mlx_tf32_probe(seed=42, force_run_for_dryrun=False)
    assert res["schema"] == E6_MLX_TF32_SCHEMA
    assert res["status"] == "not_applicable"
    assert res["is_nax_available"] is False
    assert "NAX" in res["reason"]


def test_e6_mlx_tf32_force_dryrun_dual_subprocess_and_strips_disable_compile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("numpy")
    # Even if parent env has the MLX_DISABLE_COMPILE=0 trap, E6 strips it from children.
    monkeypatch.setenv("MLX_DISABLE_COMPILE", "0")
    out_json = tmp_path / "e6_dryrun.json"
    rc = cli.main(
        [
            "mlx-tf32-probe",
            "--seed",
            "42",
            "--force-run-for-dryrun",
            "--out-json",
            str(out_json),
        ]
    )
    assert rc == 0
    doc = json.loads(out_json.read_text(encoding="utf-8"))
    assert doc["schema"] == E6_MLX_TF32_SCHEMA
    assert doc["status"] == "ok"
    assert doc["dryrun_forced"] is True
    assert doc["input_sha16_match"] is True
    assert doc["input_sha16_a"] == doc["input_sha16_b"]
    assert doc["disable_compile_stripped"] is True
    assert doc["nonfinite_count"] == 0
    assert doc["tinygpt_bf16_neg_control"]["bitwise_equal"] is True
    assert doc["tinygpt_bf16_neg_control"]["max_abs"] == 0.0
    assert doc["tinygpt_bf16_neg_control"]["max_ulp"] == 0
    assert doc["neg_control_pass"] is True
    assert "fp32_matmul_128x512x512" in doc["op_probes"]
    assert "fp32_sdpa_d64" in doc["op_probes"]
    assert "fp32_sdpa_d128" in doc["op_probes"]
    assert doc["tinygpt_fp32"]["argmax_flips"] == 0
