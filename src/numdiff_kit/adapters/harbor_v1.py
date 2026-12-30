# Copyright 2026 The numdiff-kit Authors
# SPDX-License-Identifier: Apache-2.0
"""Pure-stdlib Harbor v1.4 adapter mapping weights_sha256 and drift reports to reward.json."""

from __future__ import annotations

import json
import os
import re
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..report import validate_report_schema

__all__ = (
    "HARBOR_REPO_SLUG",
    "HARBOR_SCHEMA_VERSION",
    "NON_ZERO_MASK_VERDICTS",
    "SHARED_REWARD_CORE_KEYS",
    "SHARED_TASK_TOML_SECTIONS",
    "ZERO_MASK_VERDICTS",
    "build_harbor_reward_payload",
    "drift_report_to_harbor_reward",
    "render_harbor_task_toml",
    "validate_harbor_reward_payload",
    "weights_sha256_to_harbor_reward",
    "write_harbor_verdict",
)

HARBOR_SCHEMA_VERSION: str = "1.4"
HARBOR_REPO_SLUG: str = "numdiff-kit"
SHARED_REWARD_CORE_KEYS: tuple[str, ...] = (
    "schema_version",
    "repo",
    "task_id",
    "verdict",
    "reward",
    "loss_mask",
    "reason",
    "details",
)
SHARED_TASK_TOML_SECTIONS: tuple[str, ...] = (
    "task",
    "metadata",
    "verifier",
    "agent",
    "environment",
    "solution",
)
NON_ZERO_MASK_VERDICTS: frozenset[str] = frozenset({"PASS", "FAIL", "CANDIDATE_ABORT"})
ZERO_MASK_VERDICTS: frozenset[str] = frozenset({"INFRA_INCONCLUSIVE", "TIMEOUT"})
_SAFE_TASK_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


def _reject_symlink(path: Path, label: str) -> None:
    if path.is_symlink():
        raise ValueError(f"Refusing symlink for {label}: {path.name!r}")


def _atomic_write_text(path: Path, content: str, mode: int = 0o644) -> None:
    _reject_symlink(path, path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_path, mode)
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _toml_scalar(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_scalar(item) for item in value) + "]"
    raise TypeError(f"Unsupported TOML scalar type: {type(value).__name__}")


def _append_toml_table(lines: list[str], header: str, data: Mapping[str, Any]) -> None:
    lines.append(f"[{header}]")
    for key, val in data.items():
        lines.append(f"{key} = {_toml_scalar(val)}")
    lines.append("")


def render_harbor_task_toml(
    task_id: str,
    *,
    probe_kind: str = "weights_sha256",
    description: str = "",
    extra_metadata: Mapping[str, Any] | None = None,
) -> str:
    """Render a Harbor v1.4 task.toml matching the shared cross-repo sections."""
    if not _SAFE_TASK_ID_RE.fullmatch(task_id) or ".." in task_id:
        raise ValueError(f"Unsafe Harbor task_id: {task_id!r}")
    meta: dict[str, Any] = {"repo": HARBOR_REPO_SLUG, "probe_kind": probe_kind}
    if description:
        meta["description"] = description
    if extra_metadata:
        meta.update(dict(extra_metadata))
    lines = [
        f"schema_version = {_toml_scalar(HARBOR_SCHEMA_VERSION)}",
        'multi_step_reward_strategy = "final"',
        "",
    ]
    _append_toml_table(lines, "task", {"id": task_id, "probe_kind": probe_kind})
    _append_toml_table(lines, "metadata", meta)
    _append_toml_table(
        lines,
        "verifier",
        {"timeout_sec": 60, "reward_path": "/logs/verifier/reward.json"},
    )
    _append_toml_table(lines, "agent", {"timeout_sec": 300})
    _append_toml_table(lines, "environment", {"dockerfile": "environment/Dockerfile"})
    _append_toml_table(lines, "solution", {"script": "solution/solve.sh"})
    return "\n".join(lines).rstrip() + "\n"


def _normalize_verdict(raw: Any) -> tuple[str, float, float]:
    verdict_str = str(getattr(raw, "value", raw)).strip().upper()
    if verdict_str in ZERO_MASK_VERDICTS or verdict_str not in NON_ZERO_MASK_VERDICTS:
        return verdict_str, 0.0, 0.0
    return verdict_str, -1.0, 1.0


def build_harbor_reward_payload(
    task_id: str,
    verdict: Any,
    *,
    reward: float = 0.0,
    reason: str = "",
    details: Mapping[str, Any] | None = None,
    repo: str = HARBOR_REPO_SLUG,
) -> dict[str, Any]:
    """Build a unified Harbor v1.4 reward payload enforcing zero mask on timeout/infra."""
    verdict_str, forced_reward, loss_mask = _normalize_verdict(verdict)
    eff_reward = float(reward) if (verdict_str == "PASS" and forced_reward < 0.0) else 0.0
    return {
        "schema_version": HARBOR_SCHEMA_VERSION,
        "repo": repo,
        "task_id": str(task_id),
        "verdict": verdict_str,
        "reward": eff_reward,
        "loss_mask": loss_mask,
        "reason": str(reason),
        "details": dict(details) if details is not None else {},
    }


def validate_harbor_reward_payload(payload: Mapping[str, Any]) -> None:
    """Validate shared Harbor v1.4 core keys and fail-closed reward/loss_mask invariants."""
    missing = [k for k in SHARED_REWARD_CORE_KEYS if k not in payload]
    if missing:
        raise ValueError(f"Harbor v1.4 reward payload missing core keys: {missing}")
    if payload["schema_version"] != HARBOR_SCHEMA_VERSION:
        raise ValueError(f"Invalid Harbor schema_version: {payload['schema_version']!r}")
    if not isinstance(payload["details"], dict):
        raise ValueError("Harbor v1.4 details must be a dict")
    verdict = str(payload["verdict"])
    reward = float(payload["reward"])
    mask = float(payload["loss_mask"])
    if verdict in ZERO_MASK_VERDICTS or verdict not in NON_ZERO_MASK_VERDICTS:
        if reward != 0.0 or mask != 0.0:
            raise ValueError(f"Zero-mask verdict {verdict!r} requires reward=0.0 and loss_mask=0.0")
    elif verdict in ("FAIL", "CANDIDATE_ABORT") and reward != 0.0:
        raise ValueError(f"Non-pass verdict {verdict!r} requires reward=0.0")


def write_harbor_verdict(
    payload: Mapping[str, Any],
    logs_verifier_dir: str | Path = "/logs/verifier",
) -> dict[str, Any]:
    """Validate and atomically write Harbor v1.4 reward.json and reward.txt."""
    doc = dict(payload)
    validate_harbor_reward_payload(doc)
    reward_txt = f"{float(doc['reward']):.6f}\n" if doc["verdict"] == "PASS" else "0.0\n"
    logs_dir = Path(logs_verifier_dir)
    _reject_symlink(logs_dir, "logs_verifier_dir")
    logs_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(logs_dir / "reward.json", json.dumps(doc, indent=2) + "\n", 0o644)
    _atomic_write_text(logs_dir / "reward.txt", reward_txt, 0o644)
    return doc


def weights_sha256_to_harbor_reward(
    result: Mapping[str, Any],
    *,
    task_id: str,
    logs_verifier_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Map a step-0 weights_sha256 reload-parity probe dict to Harbor v1.4 reward.json."""
    required = ("verdict", "exit_code", "weights_sha256_trainer", "weights_sha256_rollout")
    if not isinstance(result, Mapping) or any(k not in result for k in required):
        payload = build_harbor_reward_payload(
            task_id,
            "INFRA_INCONCLUSIVE",
            reason="invalid_weights_sha256_probe_payload",
        )
    else:
        raw_v = str(result["verdict"]).strip().upper()
        rc = result["exit_code"]
        mismatched = list(result.get("mismatched_layers", ()))
        hash_eq = result["weights_sha256_trainer"] == result["weights_sha256_rollout"]
        if raw_v == "PASS" and rc == 0 and hash_eq and not mismatched:
            verdict, reward, reason = "PASS", 1.0, "weights_sha256_exact_match"
        elif raw_v == "FAIL" or rc == 10 or not hash_eq or mismatched:
            verdict, reward, reason = "FAIL", 0.0, "weights_sha256_or_layer_mismatch"
        else:
            verdict, reward, reason = "INFRA_INCONCLUSIVE", 0.0, f"unexpected_probe_rc_{rc}"
        details = {
            "probe_kind": "weights_sha256",
            "exit_code": rc,
            "weights_sha256_trainer": str(result["weights_sha256_trainer"]),
            "weights_sha256_rollout": str(result["weights_sha256_rollout"]),
            "mismatched_layer_count": len(mismatched),
            "mismatched_layers": mismatched,
        }
        payload = build_harbor_reward_payload(
            task_id,
            verdict,
            reward=reward,
            reason=reason,
            details=details,
        )
    if logs_verifier_dir is not None:
        return write_harbor_verdict(payload, logs_verifier_dir)
    validate_harbor_reward_payload(payload)
    return payload


def drift_report_to_harbor_reward(
    report_doc: Mapping[str, Any],
    *,
    task_id: str,
    logs_verifier_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Map a numdiff-kit.report.v1 drift report dict to Harbor v1.4 reward.json."""
    try:
        validate_report_schema(report_doc)
    except ValueError as exc:
        payload = build_harbor_reward_payload(
            task_id,
            "INFRA_INCONCLUSIVE",
            reason=f"invalid_report_schema: {exc}",
        )
    else:
        within = bool(report_doc["within_threshold"])
        summary = report_doc["summary"]
        details = {
            "probe_kind": "drift_report",
            "report_schema_version": report_doc["schema_version"],
            "status": report_doc["status"],
            "exit_code": report_doc["exit_code"],
            "bitwise_equal": bool(summary["bitwise_equal"]),
            "sha256_16_a": summary["sha256_16_a"],
            "sha256_16_b": summary["sha256_16_b"],
            "max_abs": float(summary["max_abs"]),
            "max_ulp": int(summary["max_ulp"]),
            "argmax_flips": int(summary["argmax_flips"]),
        }
        payload = build_harbor_reward_payload(
            task_id,
            "PASS" if within else "FAIL",
            reward=1.0 if within else 0.0,
            reason="within_threshold" if within else "threshold_diverged",
            details=details,
        )
    if logs_verifier_dir is not None:
        return write_harbor_verdict(payload, logs_verifier_dir)
    validate_harbor_reward_payload(payload)
    return payload
