#!/usr/bin/env bash
# Copyright 2026 The numdiff-kit Authors
# SPDX-License-Identifier: Apache-2.0
#
# Single-process Cloud TPU / Colab TPU (v5e-1, PyTorch/XLA) smoke test.
# Preserves the runtime's preinstalled PyTorch/XLA and libtpu stack, runs allowlisted
# fingerprint, small seeded TinyGPT float32 & bfloat16 perturbation suites (including
# TPU MXU matmul precision tiers), compare, report, and strict zero-leak allowlist validation.
#
# Usage:
#   bash scripts/colab_tpu_smoke.sh [out_dir]
#
# Optional environment variables:
#   PYTHON_BIN   Python executable with torch + torch_xla (default: python3)
#   REPEAT       Number of E0_repeat_N runs (default: 3)
#   BATCH        Batch size for E1/E1b/micro probes (default: 4)
#   SEQ          Prompt sequence length (default: 16)
#   GEN_STEPS    Greedy decode steps for E4 (default: 4)

set -euo pipefail

OUT_DIR="${1:-out_colab_tpu}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
REPEAT="${REPEAT:-3}"
BATCH="${BATCH:-4}"
SEQ="${SEQ:-16}"
GEN_STEPS="${GEN_STEPS:-4}"

# 1. Pre-flight guard: require an active PyTorch/XLA TPU runtime (never silently fall back to CPU).
"${PYTHON_BIN}" - <<'PY'
import sys
import torch
from numdiff_kit.tpu import get_xla_device, is_tpu_available, probe_tpu_info

if not is_tpu_available():
    sys.stderr.write(
        "ERROR: scripts/colab_tpu_smoke.sh requires a PyTorch/XLA runtime with an active TPU.\n"
        "  Hint: on Colab TPU runtimes, install numdiff-kit with `pip install --no-deps -e .` so\n"
        "  the preinstalled torch, torch_xla, and libtpu stack is preserved.\n"
    )
    sys.exit(2)

dev = get_xla_device()
info = probe_tpu_info(active_xla=True)
print(
    f"TPU preflight OK: torch={torch.__version__} torch_tpu={info['torch_tpu_version']} "
    f"torch_xla={info['torch_xla_version']} libtpu={info['libtpu_version']} "
    f"xla_runtime={info['xla_runtime']} kind={info['tpu_device_kind']} "
    f"arch={info['arch_name']} device={dev}"
)
PY

mkdir -p "${OUT_DIR}"

# 2. Allowlisted TPU environment fingerprint
"${PYTHON_BIN}" -m numdiff_kit fingerprint --device tpu --out "${OUT_DIR}/fingerprint.json"

# 3. Small seeded TinyGPT runs on TPU (float32 incl. E6_tpu_matmul_precision_* and bfloat16)
"${PYTHON_BIN}" -m numdiff_kit run \
  --tag tpu_smoke_fp32 \
  --out "${OUT_DIR}" \
  --device tpu \
  --dtype float32 \
  --repeat "${REPEAT}" \
  --batch "${BATCH}" \
  --seq "${SEQ}" \
  --gen-steps "${GEN_STEPS}" \
  --seqlens "$((SEQ + 1)),$((SEQ * 2))" \
  --n-layer 2 \
  --d-model 64 \
  --n-head 4 \
  --vocab-size 512

"${PYTHON_BIN}" -m numdiff_kit run \
  --tag tpu_smoke_bf16 \
  --out "${OUT_DIR}" \
  --device tpu \
  --dtype bfloat16 \
  --repeat "${REPEAT}" \
  --batch "${BATCH}" \
  --seq "${SEQ}" \
  --gen-steps "${GEN_STEPS}" \
  --seqlens "$((SEQ + 1)),$((SEQ * 2))" \
  --n-layer 2 \
  --d-model 64 \
  --n-head 4 \
  --vocab-size 512

# 4. Compare (float32 self-check + float32 vs bfloat16) and render validated reports
"${PYTHON_BIN}" -m numdiff_kit compare \
  "${OUT_DIR}/tpu_smoke_fp32.pt" \
  "${OUT_DIR}/tpu_smoke_fp32.pt" \
  --json "${OUT_DIR}/compare_self.json" \
  --no-row-sweep

"${PYTHON_BIN}" -m numdiff_kit report \
  "${OUT_DIR}/compare_self.json" \
  --out-json "${OUT_DIR}/report_self.json" \
  --out-md "${OUT_DIR}/report_self.md"

"${PYTHON_BIN}" -m numdiff_kit compare \
  "${OUT_DIR}/tpu_smoke_fp32.pt" \
  "${OUT_DIR}/tpu_smoke_bf16.pt" \
  --json "${OUT_DIR}/compare_fp32_vs_bf16.json" \
  --no-row-sweep

set +e
"${PYTHON_BIN}" -m numdiff_kit report \
  "${OUT_DIR}/compare_fp32_vs_bf16.json" \
  --out-json "${OUT_DIR}/report_fp32_vs_bf16.json" \
  --out-md "${OUT_DIR}/report_fp32_vs_bf16.md"
CMP_RC=$?
set -e
if [ "${CMP_RC}" -ne 0 ] && [ "${CMP_RC}" -ne 1 ]; then
  echo "ERROR: report exited with unexpected code ${CMP_RC}" >&2
  exit "${CMP_RC}"
fi

# 5. Verify every generated fingerprint JSON conforms strictly to the zero-leak allowlist
"${PYTHON_BIN}" - "${OUT_DIR}" <<'PY'
import json
import os
import sys
from numdiff_kit.fingerprint import validate_fingerprint_allowlist

out_dir = sys.argv[1]
checked = []

fp_path = os.path.join(out_dir, "fingerprint.json")
with open(fp_path, "r", encoding="utf-8") as f:
    validate_fingerprint_allowlist(json.load(f), require_all_current_keys=True)
checked.append("fingerprint.json")

for name in ("tpu_smoke_fp32.json", "tpu_smoke_bf16.json"):
    p = os.path.join(out_dir, name)
    if os.path.isfile(p):
        with open(p, "r", encoding="utf-8") as f:
            doc = json.load(f)
        validate_fingerprint_allowlist(doc["env"], require_all_current_keys=True)
        checked.append(name)

print(f"TPU fingerprint allowlist validation OK: {', '.join(checked)}")
PY
