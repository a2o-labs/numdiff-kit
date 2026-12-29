# Copyright 2026 The numdiff-kit Authors
# SPDX-License-Identifier: Apache-2.0

"""numdiff-kit: numerical reproducibility runner, layer-wise comparator, and allowlisted fingerprinter."""

from __future__ import annotations

import importlib
from typing import Any

__version__ = "0.2.0rc1"

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "ALLOWED_SCHEMA": (".fingerprint", "ALLOWED_SCHEMA"),
    "collect_fingerprint": (".fingerprint", "collect_fingerprint"),
    "probe_sdpa_backends": (".fingerprint", "probe_sdpa_backends"),
    "validate_fingerprint_allowlist": (".fingerprint", "validate_fingerprint_allowlist"),
    "probe_metal_info": (".metal", "probe_metal_info"),
    "run_e6_mlx_tf32_probe": (".mlx_tf32_probe", "run_e6_mlx_tf32_probe"),
    "ord32": (".compare", "ord32"),
    "diff_stats": (".compare", "diff_stats"),
    "first_divergence": (".compare", "first_divergence"),
    "row_sweep": (".compare", "row_sweep"),
    "evaluate_thresholds": (".compare", "evaluate_thresholds"),
    "compare_saved": (".compare", "compare_saved"),
    "build_report_from_compare": (".report", "build_report_from_compare"),
    "render_markdown_report": (".report", "render_markdown_report"),
    "validate_report_schema": (".report", "validate_report_schema"),
    "aggregate_repeat_runs": (".runner", "aggregate_repeat_runs"),
    "extract_nondeterministic_ops": (".runner", "extract_nondeterministic_ops"),
    "slice_records_to_seq": (".runner", "slice_records_to_seq"),
    "RawTensor": (".artifacts", "RawTensor"),
    "ArtifactBundle": (".artifacts", "ArtifactBundle"),
    "load_artifact": (".artifacts", "load_artifact"),
    "save_npz_artifact": (".artifacts", "save_npz_artifact"),
    "raw_tensor_sha16": (".bitexact", "raw_tensor_sha16"),
    "diff_raw_tensors": (".bitexact", "diff_raw_tensors"),
    "run_trisilicon": (".trisilicon", "run_trisilicon"),
    "validate_trisilicon_schema": (".trisilicon", "validate_trisilicon_schema"),
    "render_trisilicon_markdown": (".trisilicon", "render_trisilicon_markdown"),
}

__all__ = [
    "__version__",
    "ALLOWED_SCHEMA",
    "collect_fingerprint",
    "probe_sdpa_backends",
    "validate_fingerprint_allowlist",
    "probe_metal_info",
    "run_e6_mlx_tf32_probe",
    "ord32",
    "diff_stats",
    "first_divergence",
    "row_sweep",
    "evaluate_thresholds",
    "compare_saved",
    "build_report_from_compare",
    "render_markdown_report",
    "validate_report_schema",
    "aggregate_repeat_runs",
    "extract_nondeterministic_ops",
    "slice_records_to_seq",
    "RawTensor",
    "ArtifactBundle",
    "load_artifact",
    "save_npz_artifact",
    "raw_tensor_sha16",
    "diff_raw_tensors",
    "run_trisilicon",
    "validate_trisilicon_schema",
    "render_trisilicon_markdown",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name, __name__)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val
