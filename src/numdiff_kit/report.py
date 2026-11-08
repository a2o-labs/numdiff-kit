# Copyright 2026 The numdiff-kit Authors
# SPDX-License-Identifier: Apache-2.0

"""Versioned JSON report builder, schema validator, and Markdown renderer."""

from __future__ import annotations

import json
import os
import re
from typing import Any, Mapping

from .compare import evaluate_thresholds
from .fingerprint import validate_fingerprint_allowlist

REPORT_SCHEMA_VERSION = "numdiff-kit.report.v1"
SCHEMA_PATH = os.path.join(os.path.dirname(__file__), "schema", "report.v1.schema.json")


def load_report_schema() -> dict[str, Any]:
    with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def validate_report_schema(doc: Mapping[str, Any]) -> None:
    """Validate a report document against `numdiff-kit.report.v1` schema rules."""
    if not isinstance(doc, Mapping):
        raise ValueError("Report document must be a JSON object")

    required_top = {
        "schema_version",
        "status",
        "within_threshold",
        "exit_code",
        "caller_thresholds",
        "summary",
        "first_divergence",
        "a_env",
        "b_env",
    }
    keys = set(doc.keys())
    if keys != required_top:
        missing = sorted(required_top - keys)
        extra = sorted(keys - required_top)
        raise ValueError(f"Report top-level keys mismatch (missing={missing}, extra={extra})")

    if doc["schema_version"] != REPORT_SCHEMA_VERSION:
        raise ValueError(f"Invalid schema_version: {doc['schema_version']!r}")
    if doc["status"] not in ("pass", "diverged"):
        raise ValueError(f"Invalid status: {doc['status']!r}")
    if not isinstance(doc["within_threshold"], bool):
        raise ValueError("within_threshold must be a boolean")
    if doc["exit_code"] not in (0, 1) or isinstance(doc["exit_code"], bool):
        raise ValueError(f"Invalid exit_code: {doc['exit_code']!r}")
    if (doc["within_threshold"] and doc["exit_code"] != 0) or (
        not doc["within_threshold"] and doc["exit_code"] != 1
    ):
        raise ValueError("exit_code must match within_threshold (0 for True, 1 for False)")

    ct = doc["caller_thresholds"]
    if not isinstance(ct, Mapping) or set(ct.keys()) != {"max_abs", "max_ulp", "max_argmax_flips"}:
        raise ValueError("Invalid caller_thresholds object")
    if ct["max_abs"] is not None and (isinstance(ct["max_abs"], bool) or not isinstance(ct["max_abs"], (int, float))):
        raise ValueError("caller_thresholds.max_abs must be a number or null")
    if ct["max_ulp"] is not None and (isinstance(ct["max_ulp"], bool) or not isinstance(ct["max_ulp"], int)):
        raise ValueError("caller_thresholds.max_ulp must be an integer or null")
    if ct["max_argmax_flips"] is not None and (
        isinstance(ct["max_argmax_flips"], bool) or not isinstance(ct["max_argmax_flips"], int)
    ):
        raise ValueError("caller_thresholds.max_argmax_flips must be an integer or null")

    summary = doc["summary"]
    req_summary = {
        "bitwise_equal",
        "sha256_16_a",
        "sha256_16_b",
        "elements_differing_pct",
        "max_abs",
        "max_rel",
        "max_ulp",
        "argmax_flips",
        "positions",
        "modules_compared",
        "modules_differing",
    }
    if not isinstance(summary, Mapping) or set(summary.keys()) != req_summary:
        raise ValueError("Invalid summary object in report")
    if not isinstance(summary["bitwise_equal"], bool):
        raise ValueError("summary.bitwise_equal must be bool")
    for h_key in ("sha256_16_a", "sha256_16_b"):
        val = summary[h_key]
        if not isinstance(val, str) or not re.match(r"^[0-9a-f]{16}$", val):
            raise ValueError(f"summary.{h_key} must be a 16-hex string")
    for f_key in ("elements_differing_pct", "max_abs", "max_rel"):
        val = summary[f_key]
        if isinstance(val, bool) or not isinstance(val, (int, float)) or float(val) < 0.0:
            raise ValueError(f"summary.{f_key} must be a non-negative number")
    for i_key in ("max_ulp", "argmax_flips", "positions", "modules_compared", "modules_differing"):
        val = summary[i_key]
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            raise ValueError(f"summary.{i_key} must be a non-negative integer")

    if doc["first_divergence"] is not None and not isinstance(doc["first_divergence"], Mapping):
        raise ValueError("first_divergence must be an object or null")

    for env_key in ("a_env", "b_env"):
        env_obj = doc[env_key]
        if not isinstance(env_obj, Mapping):
            raise ValueError(f"{env_key} must be an object")
        run_dev = env_obj.get("run_device")
        if not isinstance(run_dev, str) or not run_dev.strip():
            raise ValueError(f"{env_key}.run_device is required and must be a non-empty string")
        if len(env_obj) > 1 or "schema_version" in env_obj:
            validate_fingerprint_allowlist(env_obj)


def build_report_from_compare(
    compare_doc: Mapping[str, Any],
    max_abs_threshold: float | None = None,
    max_ulp_threshold: int | None = None,
    max_argmax_flips: int | None = None,
) -> dict[str, Any]:
    """Build a validated `numdiff-kit.report.v1` JSON object from a `compare` output dictionary."""
    existing_ct = compare_doc.get("caller_thresholds") or {}
    eff_abs = max_abs_threshold if max_abs_threshold is not None else existing_ct.get("max_abs")
    eff_ulp = max_ulp_threshold if max_ulp_threshold is not None else existing_ct.get("max_ulp")
    eff_flips = (
        max_argmax_flips if max_argmax_flips is not None else existing_ct.get("max_argmax_flips")
    )

    thresh_eval = evaluate_thresholds(
        dict(compare_doc),
        max_abs_threshold=eff_abs,
        max_ulp_threshold=eff_ulp,
        max_argmax_flips=eff_flips,
    )
    within = bool(thresh_eval["within_threshold"])

    report_doc: dict[str, Any] = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "status": "pass" if within else "diverged",
        "within_threshold": within,
        "exit_code": 0 if within else 1,
        "caller_thresholds": thresh_eval["caller_thresholds"],
        "summary": {
            "bitwise_equal": bool(compare_doc["bitwise_equal"]),
            "sha256_16_a": str(compare_doc["sha256_16_a"]),
            "sha256_16_b": str(compare_doc["sha256_16_b"]),
            "elements_differing_pct": float(compare_doc["elements_differing_pct"]),
            "max_abs": float(compare_doc["max_abs"]),
            "max_rel": float(compare_doc["max_rel"]),
            "max_ulp": int(compare_doc["max_ulp"]),
            "argmax_flips": int(compare_doc["argmax_flips"]),
            "positions": int(compare_doc["positions"]),
            "modules_compared": int(compare_doc.get("modules_compared", 0)),
            "modules_differing": int(compare_doc.get("modules_differing", 0)),
        },
        "first_divergence": compare_doc.get("first_divergence"),
        "a_env": dict(compare_doc.get("a_env", {})),
        "b_env": dict(compare_doc.get("b_env", {})),
    }
    validate_report_schema(report_doc)
    return report_doc


def render_markdown_report(report_doc: Mapping[str, Any]) -> str:
    """Render a `numdiff-kit.report.v1` JSON object into a human-readable Markdown report."""
    validate_report_schema(report_doc)
    s = report_doc["summary"]
    ct = report_doc["caller_thresholds"]
    fd = report_doc["first_divergence"]
    a_env = report_doc.get("a_env") or {}
    b_env = report_doc.get("b_env") or {}

    lines = [
        "# numdiff-kit Comparison Report",
        "",
        f"- **Schema Version**: `{report_doc['schema_version']}`",
        f"- **Status**: `{report_doc['status'].upper()}` (`within_threshold={report_doc['within_threshold']}`, `exit_code={report_doc['exit_code']}`)",
        "",
        "## 1. Summary Metrics",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Bitwise identical | `{s['bitwise_equal']}` |",
        f"| Baseline logits digest (`sha256_16_a`) | `{s['sha256_16_a']}` |",
        f"| Candidate logits digest (`sha256_16_b`) | `{s['sha256_16_b']}` |",
        f"| Elements differing (%) | `{s['elements_differing_pct']}%` |",
        f"| Max absolute difference | `{s['max_abs']:.6e}` |",
        f"| Max relative difference | `{s['max_rel']:.6e}` |",
        f"| Max ULP distance (float32) | `{s['max_ulp']}` |",
        f"| Top-1 (`argmax`) flips | `{s['argmax_flips']} / {s['positions']}` |",
        f"| Leaf modules differing | `{s['modules_differing']} / {s['modules_compared']}` |",
        "",
        "## 2. Caller-Supplied Thresholds",
        "",
        "| Threshold | Caller Value |",
        "|---|---|",
        f"| `max_abs` | `{ct['max_abs']}` |",
        f"| `max_ulp` | `{ct['max_ulp']}` |",
        f"| `max_argmax_flips` | `{ct['max_argmax_flips']}` |",
        "",
        "## 3. First Diverging Module",
        "",
    ]

    if fd is None:
        lines.append("No module divergence detected (all recorded leaf modules are bitwise identical).")
    else:
        lines.extend(
            [
                f"- **Module**: `{fd.get('module')}`",
                f"- **Max abs diff**: `{fd.get('max_abs')}`",
                f"- **Max ULP diff**: `{fd.get('max_ulp')}`",
                f"- **Elements differing (%)**: `{fd.get('elements_differing_pct')}%`",
            ]
        )
        rs = fd.get("row_sweep")
        if isinstance(rs, Mapping):
            lines.extend(
                [
                    "",
                    "### GEMM Row-Count Sweep at First Diverging Shape",
                    "",
                    f"- **Shape**: `{rs.get('shape')}`",
                    f"- **Bitwise-identical row groups (`M`)**: `{rs.get('identical_groups')}`",
                ]
            )

    lines.extend(
        [
            "",
            "## 4. Environment Summary",
            "",
            "| Field | Artifact A | Artifact B |",
            "|---|---|---|",
            f"| Run Device (`run_device`) | `{a_env.get('run_device')}` | `{b_env.get('run_device')}` |",
            f"| Python | `{a_env.get('framework', {}).get('python_version')}` | `{b_env.get('framework', {}).get('python_version')}` |",
            f"| PyTorch | `{a_env.get('framework', {}).get('torch_version')}` | `{b_env.get('framework', {}).get('torch_version')}` |",
            f"| Torch Build Backend | `{a_env.get('runtime', {}).get('backend')}` | `{b_env.get('runtime', {}).get('backend')}` |",
            f"| Host Accelerator Arch | `{a_env.get('accelerator', {}).get('arch_name')}` | `{b_env.get('accelerator', {}).get('arch_name')}` |",
            f"| Host Topology Category | `{a_env.get('topology', {}).get('category')}` | `{b_env.get('topology', {}).get('category')}` |",
            "",
        ]
    )
    return "\n".join(lines)
