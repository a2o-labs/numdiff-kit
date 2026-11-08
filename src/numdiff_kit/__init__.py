# Copyright 2026 The numdiff-kit Authors
# SPDX-License-Identifier: Apache-2.0

"""numdiff-kit: numerical reproducibility runner, layer-wise comparator, and allowlisted fingerprinter."""

from __future__ import annotations

__version__ = "0.1.0rc2"

from .compare import compare_saved, diff_stats, evaluate_thresholds, first_divergence, ord32, row_sweep
from .fingerprint import ALLOWED_SCHEMA, collect_fingerprint, validate_fingerprint_allowlist
from .report import build_report_from_compare, render_markdown_report, validate_report_schema

__all__ = [
    "__version__",
    "ALLOWED_SCHEMA",
    "collect_fingerprint",
    "validate_fingerprint_allowlist",
    "ord32",
    "diff_stats",
    "first_divergence",
    "row_sweep",
    "evaluate_thresholds",
    "compare_saved",
    "build_report_from_compare",
    "render_markdown_report",
    "validate_report_schema",
]
