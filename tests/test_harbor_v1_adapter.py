# Copyright 2026 The numdiff-kit Authors
# SPDX-License-Identifier: Apache-2.0
"""Offline CPU unit tests for the unified Harbor v1.4 adapter."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from numdiff_kit.adapters import harbor_v1


def _sample_report(*, within: bool) -> dict[str, object]:
    return {
        "schema_version": "numdiff-kit.report.v1",
        "status": "pass" if within else "diverged",
        "within_threshold": within,
        "exit_code": 0 if within else 1,
        "caller_thresholds": {"max_abs": 0.0, "max_ulp": 0, "max_argmax_flips": 0},
        "summary": {
            "bitwise_equal": within,
            "sha256_16_a": "0123456789abcdef",
            "sha256_16_b": "0123456789abcdef" if within else "fedcba9876543210",
            "elements_differing_pct": 0.0 if within else 25.0,
            "max_abs": 0.0 if within else 0.015625,
            "max_rel": 0.0 if within else 0.1,
            "max_ulp": 0 if within else 1,
            "argmax_flips": 0 if within else 1,
            "positions": 4,
            "modules_compared": 2,
            "modules_differing": 0 if within else 1,
        },
        "first_divergence": None if within else {"module": "layers.1.q_proj"},
        "a_env": {"run_device": "cpu"},
        "b_env": {"run_device": "cpu"},
    }


def test_weights_sha256_mapping_pass_fail_and_infra(tmp_path: Path) -> None:
    ok_res = {
        "verdict": "PASS",
        "exit_code": 0,
        "weights_sha256_trainer": "a" * 64,
        "weights_sha256_rollout": "a" * 64,
        "mismatched_layers": [],
    }
    ok_dir = tmp_path / "ok"
    ok = harbor_v1.weights_sha256_to_harbor_reward(
        ok_res, task_id="rlvr-step0-pass", logs_verifier_dir=ok_dir
    )
    assert set(harbor_v1.SHARED_REWARD_CORE_KEYS).issubset(ok.keys())
    assert ok["schema_version"] == "1.4"
    assert ok["repo"] == "numdiff-kit"
    assert ok["verdict"] == "PASS"
    assert ok["reward"] == 1.0
    assert ok["loss_mask"] == 1.0
    assert json.loads((ok_dir / "reward.json").read_text(encoding="utf-8")) == ok
    assert (ok_dir / "reward.txt").read_text(encoding="utf-8") == "1.000000\n"

    bad_res = {
        "verdict": "FAIL",
        "exit_code": 10,
        "weights_sha256_trainer": "a" * 64,
        "weights_sha256_rollout": "b" * 64,
        "mismatched_layers": [{"name": "layers.1.q_proj.weight", "reason": "bitwise_mismatch"}],
    }
    bad = harbor_v1.weights_sha256_to_harbor_reward(
        bad_res, task_id="rlvr-step0-stale", logs_verifier_dir=tmp_path / "bad"
    )
    assert bad["verdict"] == "FAIL"
    assert bad["reward"] == 0.0
    assert bad["loss_mask"] == 1.0
    assert bad["details"]["mismatched_layer_count"] == 1

    # Tampered PASS with unequal hashes must still fail closed.
    spoof = {**ok_res, "weights_sha256_rollout": "c" * 64}
    assert harbor_v1.weights_sha256_to_harbor_reward(spoof, task_id="spoof")["verdict"] == "FAIL"

    # Malformed payload yields INFRA_INCONCLUSIVE with zero loss_mask.
    infra = harbor_v1.weights_sha256_to_harbor_reward({}, task_id="missing")
    assert infra["verdict"] == "INFRA_INCONCLUSIVE"
    assert infra["reward"] == 0.0
    assert infra["loss_mask"] == 0.0


def test_drift_report_mapping_and_invalid_schema(tmp_path: Path) -> None:
    p_ok = harbor_v1.drift_report_to_harbor_reward(
        _sample_report(within=True), task_id="drift-ok", logs_verifier_dir=tmp_path / "d_ok"
    )
    assert p_ok["verdict"] == "PASS" and p_ok["reward"] == 1.0 and p_ok["loss_mask"] == 1.0

    p_bad = harbor_v1.drift_report_to_harbor_reward(
        _sample_report(within=False), task_id="drift-bad", logs_verifier_dir=tmp_path / "d_bad"
    )
    assert p_bad["verdict"] == "FAIL" and p_bad["reward"] == 0.0 and p_bad["loss_mask"] == 1.0
    assert p_bad["details"]["max_ulp"] == 1
    assert (tmp_path / "d_bad" / "reward.txt").read_text(encoding="utf-8") == "0.0\n"

    p_inv = harbor_v1.drift_report_to_harbor_reward({"bad": True}, task_id="drift-inv")
    assert p_inv["verdict"] == "INFRA_INCONCLUSIVE" and p_inv["loss_mask"] == 0.0


def test_task_toml_sections_timeout_zero_mask_and_symlink_guard(tmp_path: Path) -> None:
    toml_txt = harbor_v1.render_harbor_task_toml(
        "numdiff-probe-01", probe_kind="weights_sha256", description="Step-0 parity"
    )
    assert 'schema_version = "1.4"' in toml_txt
    for sec in harbor_v1.SHARED_TASK_TOML_SECTIONS:
        assert f"[{sec}]" in toml_txt
    assert 'repo = "numdiff-kit"' in toml_txt

    with pytest.raises(ValueError, match="Unsafe Harbor task_id"):
        harbor_v1.render_harbor_task_toml("../escape")

    timeout_p = harbor_v1.build_harbor_reward_payload("t", "TIMEOUT", reward=0.9, reason="expired")
    assert timeout_p["reward"] == 0.0 and timeout_p["loss_mask"] == 0.0

    with pytest.raises(ValueError, match="Zero-mask"):
        harbor_v1.validate_harbor_reward_payload({**timeout_p, "loss_mask": 1.0})

    real_dir = tmp_path / "real"
    real_dir.mkdir()
    link_dir = tmp_path / "link"
    os.symlink(real_dir, link_dir)
    with pytest.raises(ValueError, match="symlink"):
        harbor_v1.write_harbor_verdict(timeout_p, link_dir)
