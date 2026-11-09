#!/usr/bin/env python3
# Copyright 2026 The numdiff-kit Authors
# SPDX-License-Identifier: Apache-2.0

"""Verify that every cell in the README 'Sample results' tables matches the run artifact JSONs."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Mapping, Sequence

SUMMARY_START = "<!-- BEGIN_SAMPLE_RESULTS_SUMMARY_TABLE -->"
SUMMARY_END = "<!-- END_SAMPLE_RESULTS_SUMMARY_TABLE -->"
DETAIL_START = "<!-- BEGIN_SAMPLE_RESULTS_DETAIL_TABLE -->"
DETAIL_END = "<!-- END_SAMPLE_RESULTS_DETAIL_TABLE -->"

SUMMARY_AXES: tuple[tuple[str, str, str], ...] = (
    ("E0_repeat_N (N=20, fp32)", "tinygpt_fp32", "E0_repeat_N"),
    ("E1_batch (fp32)", "tinygpt_fp32", "E1_batch1_vs_batch*"),
    ("E1b_decode_shape (fp32)", "tinygpt_fp32", "E1b_decode_shape_batch1_vs_batch*"),
    ("E5_sdpa (bf16)", "tinygpt_bf16", "E5_sdpa_*"),
    ("E6_tf32_off_vs_on (fp32)", "tinygpt_fp32", "E6_tf32_off_vs_on"),
    ("E7_deterministic_on_vs_off (fp32)", "tinygpt_fp32", "E7_deterministic_on_vs_off"),
    ("E9_blas_backend (fp32)", "tinygpt_fp32", "E9_blas_backend*"),
    ("E10_reduced_precision_reduction (bf16)", "tinygpt_bf16", "E10_reduced_precision_reduction_off_vs_on"),
    ("E11_seqlen_invariance (fp32)", "tinygpt_fp32", "E11_seqlen_invariance_*"),
    ("Qwen2.5-0.5B E1_batch (bf16)", "qwen25_05b_bf16", "E1_batch1_vs_batch*"),
    ("Gemma-4-E4B E1_batch (bf16)", "gemma4_e4b_bf16", "E1_batch1_vs_batch*"),
    ("Gemma-4-E4B E5_sdpa (bf16)", "gemma4_e4b_bf16", "E5_sdpa_*"),
)

DETAIL_RUNS: tuple[tuple[str, str], ...] = (
    ("TinyGPT (float32)", "tinygpt_fp32"),
    ("TinyGPT (bfloat16)", "tinygpt_bf16"),
    ("Qwen/Qwen2.5-0.5B (bfloat16)", "qwen25_05b_bf16"),
    ("google/gemma-4-E4B (bfloat16)", "gemma4_e4b_bf16"),
)

DETAIL_AXIS_PATTERNS: tuple[str, ...] = (
    "E0_repeat_N",
    "E1_batch1_vs_batch*",
    "E1b_decode_shape_batch1_vs_batch*",
    "E5_sdpa_*",
    "E6_tf32_off_vs_on",
    "E7_deterministic_on_vs_off",
    "E9_blas_backend*",
    "E10_reduced_precision_reduction_off_vs_on",
    "E11_seqlen_invariance_*",
)


def _fmt_float(val: float) -> str:
    if val == 0.0:
        return "0.0"
    return f"{val:.4e}"


def _match_axis_entries(exps: Mapping[str, Any], pattern: str) -> list[tuple[str, Mapping[str, Any]]]:
    if pattern.endswith("*"):
        prefix = pattern[:-1]
        matched = [(k, v) for k, v in exps.items() if k.startswith(prefix) and isinstance(v, Mapping)]
        return matched
    val = exps.get(pattern)
    if isinstance(val, Mapping):
        return [(pattern, val)]
    return []


def _pick_summary_entry(entries: Sequence[tuple[str, Mapping[str, Any]]]) -> tuple[str, Mapping[str, Any]]:
    if not entries:
        return ("missing", {"status": "not_applicable", "reason": "missing"})
    applicable = [(k, v) for (k, v) in entries if v.get("status") != "not_applicable"]
    if not applicable:
        return entries[0]
    # Prefer the entry with the largest (max_abs, max_ulp) so non-zero diffs are highlighted
    return max(
        applicable,
        key=lambda kv: (
            0 if bool(kv[1].get("bitwise_equal", True)) else 1,
            float(kv[1].get("max_abs", 0.0)),
            int(kv[1].get("max_ulp", 0)),
        ),
    )


def _format_summary_cell(axis_key: str, entry: Mapping[str, Any]) -> str:
    if entry.get("status") == "not_run":
        return "not_run (12G host memcap)"
    if entry.get("status") == "not_applicable":
        return "not_applicable"
    bw = bool(entry.get("bitwise_equal", False))
    fd = entry.get("first_divergence")
    fd_mod = fd.get("module", "none") if isinstance(fd, Mapping) else "none"
    max_abs = _fmt_float(float(entry.get("max_abs", 0.0)))
    max_ulp = str(int(entry.get("max_ulp", 0)))
    flips = str(int(entry.get("argmax_flips", 0)))
    return f"eq={bw}; mod={fd_mod}; abs={max_abs}; ulp={max_ulp}; flips={flips}"


def _format_detail_cells(entry: Mapping[str, Any]) -> tuple[str, str, str, str, str]:
    if entry.get("status") == "not_run":
        return (
            "not_run (12G host memcap)",
            "not_applicable",
            "not_applicable",
            "not_applicable",
            "not_applicable",
        )
    if entry.get("status") == "not_applicable":
        return ("not_applicable", "not_applicable", "not_applicable", "not_applicable", "not_applicable")
    bw = str(bool(entry.get("bitwise_equal", False)))
    fd = entry.get("first_divergence")
    fd_mod = str(fd.get("module", "none")) if isinstance(fd, Mapping) else "none"
    max_abs = _fmt_float(float(entry.get("max_abs", 0.0)))
    max_ulp = str(int(entry.get("max_ulp", 0)))
    flips = str(int(entry.get("argmax_flips", 0)))
    return (bw, fd_mod, max_abs, max_ulp, flips)


def _vendor_label(vendor_prefix: str, fp_doc: Mapping[str, Any]) -> str:
    acc = fp_doc.get("accelerator") or {}
    rt = fp_doc.get("runtime") or {}
    arch = acc.get("arch_name") or "unknown"
    cc = acc.get("compute_capability")
    if cc and not str(arch).startswith(("sm_", "gfx")):
        arch = f"sm_{str(cc).replace('.', '')}"
    backend = rt.get("backend") or "gpu"
    return f"{vendor_prefix} (`{arch}`, `{backend}`)"


def load_vendor_artifacts(vendor_dir: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    fp_path = os.path.join(vendor_dir, "fingerprint.json")
    if os.path.isfile(fp_path):
        with open(fp_path, "r", encoding="utf-8") as f:
            out["fingerprint"] = json.load(f)
    else:
        out["fingerprint"] = {}

    for _, run_tag in DETAIL_RUNS:
        p = os.path.join(vendor_dir, f"{run_tag}.json")
        if not os.path.isfile(p):
            if run_tag == "gemma4_e4b_bf16":
                out[run_tag] = None
                continue
            raise FileNotFoundError(f"Missing required artifact JSON: {p}")
        with open(p, "r", encoding="utf-8") as f:
            out[run_tag] = json.load(f)
    return out


def build_expected_tables(
    amd_artifacts: Mapping[str, Any],
    nvidia_artifacts: Mapping[str, Any],
) -> tuple[list[list[str]], list[list[str]]]:
    """Return `(summary_rows, detail_rows)` including header rows."""
    summary_header = ["Vendor / Stack", *[col_label for col_label, _, _ in SUMMARY_AXES]]
    summary_rows: list[list[str]] = [summary_header]

    for vendor_prefix, arts in (("AMD", amd_artifacts), ("NVIDIA", nvidia_artifacts)):
        fp_doc = arts.get("fingerprint") or arts["tinygpt_fp32"].get("env", {})
        row = [_vendor_label(vendor_prefix, fp_doc)]
        for _, run_tag, pat in SUMMARY_AXES:
            run_doc = arts.get(run_tag)
            if run_doc is None:
                row.append(_format_summary_cell(pat, {"status": "not_run"}))
                continue
            exps = run_doc["experiments"]
            entries = _match_axis_entries(exps, pat)
            chosen_key, chosen_val = _pick_summary_entry(entries)
            row.append(_format_summary_cell(chosen_key, chosen_val))
        summary_rows.append(row)

    detail_header = [
        "Vendor",
        "Model / Dtype",
        "Probe Axis",
        "Bitwise Identical",
        "First Diverging Module",
        "max_abs",
        "max_ulp",
        "argmax_flips",
    ]
    detail_rows: list[list[str]] = [detail_header]

    for vendor_prefix, arts in (("AMD", amd_artifacts), ("NVIDIA", nvidia_artifacts)):
        fp_doc = arts.get("fingerprint") or arts["tinygpt_fp32"].get("env", {})
        v_short = _vendor_label(vendor_prefix, fp_doc)
        for model_label, run_tag in DETAIL_RUNS:
            run_doc = arts.get(run_tag)
            if run_doc is None:
                bw, fd_mod, m_abs, m_ulp, flips = _format_detail_cells({"status": "not_run"})
                detail_rows.append(
                    [
                        v_short,
                        model_label,
                        "`all_axes`",
                        f"`{bw}`",
                        f"`{fd_mod}`",
                        f"`{m_abs}`",
                        f"`{m_ulp}`",
                        f"`{flips}`",
                    ]
                )
                continue
            exps = run_doc["experiments"]
            for pat in DETAIL_AXIS_PATTERNS:
                entries = _match_axis_entries(exps, pat)
                for axis_key, axis_val in entries:
                    bw, fd_mod, m_abs, m_ulp, flips = _format_detail_cells(axis_val)
                    detail_rows.append(
                        [
                            v_short,
                            model_label,
                            f"`{axis_key}`",
                            f"`{bw}`",
                            f"`{fd_mod}`",
                            f"`{m_abs}`",
                            f"`{m_ulp}`",
                            f"`{flips}`",
                        ]
                    )

    return summary_rows, detail_rows


def render_markdown_table(rows: Sequence[Sequence[str]]) -> str:
    if not rows:
        return ""
    header = "| " + " | ".join(rows[0]) + " |"
    sep = "|" + "|".join(["---"] * len(rows[0])) + "|"
    body = ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join([header, sep, *body])


def parse_markdown_table_block(readme_text: str, start_marker: str, end_marker: str) -> list[list[str]]:
    if start_marker not in readme_text or end_marker not in readme_text:
        raise ValueError(f"Missing table markers {start_marker!r} .. {end_marker!r} in README")
    segment = readme_text.split(start_marker, 1)[1].split(end_marker, 1)[0]
    table_lines = [
        ln.strip()
        for ln in segment.splitlines()
        if ln.strip().startswith("|") and ln.strip().endswith("|")
    ]
    if len(table_lines) < 2:
        raise ValueError(f"No markdown table rows found between {start_marker!r} and {end_marker!r}")

    parsed: list[list[str]] = []
    for idx, ln in enumerate(table_lines):
        if idx == 1 and set(ln.replace("|", "").replace("-", "").replace(":", "").strip()) == set():
            continue
        cells = [c.strip() for c in ln.strip()[1:-1].split("|")]
        parsed.append(cells)
    return parsed


def compare_tables(
    expected_rows: Sequence[Sequence[str]],
    actual_rows: Sequence[Sequence[str]],
    table_name: str,
) -> tuple[int, list[str]]:
    checked = 0
    mismatches: list[str] = []
    if len(expected_rows) != len(actual_rows):
        mismatches.append(
            f"{table_name}: row count mismatch (expected={len(expected_rows)}, actual={len(actual_rows)})"
        )
    for r_idx, (exp_r, act_r) in enumerate(zip(expected_rows, actual_rows)):
        if len(exp_r) != len(act_r):
            mismatches.append(
                f"{table_name} row {r_idx}: column count mismatch (expected={len(exp_r)}, actual={len(act_r)})"
            )
        for c_idx, (exp_c, act_c) in enumerate(zip(exp_r, act_r)):
            checked += 1
            if exp_c != act_c:
                mismatches.append(
                    f"{table_name} cell ({r_idx}, {c_idx}): expected={exp_c!r}, actual={act_c!r}"
                )
    return checked, mismatches


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check or render README GPU sample tables against AMD and NVIDIA run artifacts."
    )
    parser.add_argument("--readme", default="README.md", help="Path to README.md.")
    parser.add_argument("--amd-dir", required=True, help="Directory containing AMD run artifact JSONs.")
    parser.add_argument("--nvidia-dir", required=True, help="Directory containing NVIDIA run artifact JSONs.")
    parser.add_argument(
        "--render",
        action="store_true",
        help="Print rendered Markdown tables for README.md instead of checking.",
    )
    parser.add_argument("--out-json", default=None, help="Optional path to write verification summary JSON.")
    args = parser.parse_args(argv)

    amd_arts = load_vendor_artifacts(args.amd_dir)
    nv_arts = load_vendor_artifacts(args.nvidia_dir)
    exp_summary, exp_detail = build_expected_tables(amd_arts, nv_arts)

    if args.render:
        print(SUMMARY_START)
        print(render_markdown_table(exp_summary))
        print(SUMMARY_END)
        print()
        print(DETAIL_START)
        print(render_markdown_table(exp_detail))
        print(DETAIL_END)
        return 0

    with open(args.readme, "r", encoding="utf-8") as f:
        readme_text = f.read()

    act_summary = parse_markdown_table_block(readme_text, SUMMARY_START, SUMMARY_END)
    act_detail = parse_markdown_table_block(readme_text, DETAIL_START, DETAIL_END)

    chk_s, mis_s = compare_tables(exp_summary, act_summary, "summary_table")
    chk_d, mis_d = compare_tables(exp_detail, act_detail, "detail_table")

    total_checked = chk_s + chk_d
    all_mismatches = [*mis_s, *mis_d]
    report = {
        "summary_table_cells_checked": chk_s,
        "detail_table_cells_checked": chk_d,
        "total_cells_checked": total_checked,
        "mismatched_cells": len(all_mismatches),
        "mismatches": all_mismatches,
        "status": "pass" if not all_mismatches else "fail",
    }
    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    return 0 if not all_mismatches else 1


if __name__ == "__main__":
    raise SystemExit(main())
