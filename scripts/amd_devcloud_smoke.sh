#!/usr/bin/env bash
# Copyright 2026 The numdiff-kit Authors
# SPDX-License-Identifier: Apache-2.0
#
# Headless datacenter GPU smoke test for AMD Developer Cloud (ROCm / MI300X / gfx942).
# Preserves the container's preinstalled ROCm PyTorch stack, disables desktop
# compositor pacing by default, and validates allowlist-only fingerprint hygiene.
#
# Usage:
#   bash scripts/amd_devcloud_smoke.sh [out_dir]
#
# Optional environment variables:
#   PYTHON_BIN            Python executable with ROCm PyTorch (default: python3)
#   INTER_STEP_SLEEP_MS   Inter-step sleep in ms (default: 0 for headless datacenter GPUs)
#   MAX_GPU_MEM_FRACTION  Optional per-process VRAM fraction cap in [0.05, 1.0] (default: unset)
#   REPEAT                Number of E0_repeat_N runs (default: 5)
#   HF_MODEL              Optional public Hugging Face causal LM ID to also probe in bfloat16
#   HF_BATCH              Batch size for optional HF_MODEL run (default: 2)
#   HF_SEQ                Prompt length for optional HF_MODEL run (default: 32)
#   HF_GEN_STEPS          Greedy decode steps for optional HF_MODEL run (default: 8)

set -euo pipefail

OUT_DIR="${1:-out_amd_devcloud}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
INTER_STEP_SLEEP_MS="${INTER_STEP_SLEEP_MS:-0}"
MAX_GPU_MEM_FRACTION="${MAX_GPU_MEM_FRACTION:-}"
REPEAT="${REPEAT:-5}"
HF_MODEL="${HF_MODEL:-}"
HF_BATCH="${HF_BATCH:-2}"
HF_SEQ="${HF_SEQ:-32}"
HF_GEN_STEPS="${HF_GEN_STEPS:-8}"

# 1. Pre-flight guard: require an active ROCm PyTorch runtime (never silently fall back to CPU or CUDA).
"${PYTHON_BIN}" - <<'PY'
import sys
import torch

hip_ver = getattr(torch.version, "hip", None)
cuda_ok = bool(torch.cuda.is_available())
if not hip_ver or not cuda_ok:
    sys.stderr.write(
        "ERROR: scripts/amd_devcloud_smoke.sh requires a ROCm-enabled PyTorch build with an "
        "available AMD GPU.\n"
        f"  Detected: torch={torch.__version__}, torch.version.hip={hip_ver!r}, "
        f"torch.cuda.is_available()={cuda_ok}\n"
        "  Hint: inside AMD Developer Cloud ROCm containers, install numdiff-kit with "
        "`pip install --no-deps -e .` so PyPI CUDA wheels do not overwrite the preinstalled "
        "ROCm PyTorch build.\n"
    )
    sys.exit(2)

props = torch.cuda.get_device_properties(0)
gcn = getattr(props, "gcnArchName", None)
print(
    f"ROCm preflight OK: torch={torch.__version__} hip={hip_ver} "
    f"device={torch.cuda.get_device_name(0)} gcn={gcn}"
)
PY

mkdir -p "${OUT_DIR}"

MEM_CAP_ARGS=()
if [ -n "${MAX_GPU_MEM_FRACTION}" ]; then
  MEM_CAP_ARGS=(--max-gpu-mem-fraction "${MAX_GPU_MEM_FRACTION}")
fi

# 2. Allowlisted runtime fingerprint
"${PYTHON_BIN}" -m numdiff_kit fingerprint --device cuda --out "${OUT_DIR}/fingerprint.json"

# 3. Seeded TinyGPT smoke runs (float32 and bfloat16)
"${PYTHON_BIN}" -m numdiff_kit run \
  --tag amd_smoke_fp32 \
  --out "${OUT_DIR}" \
  --device cuda \
  --dtype float32 \
  --repeat "${REPEAT}" \
  --inter-step-sleep-ms "${INTER_STEP_SLEEP_MS}" \
  "${MEM_CAP_ARGS[@]}" \
  --n-layer 2 \
  --d-model 64 \
  --n-head 4 \
  --vocab-size 512

"${PYTHON_BIN}" -m numdiff_kit run \
  --tag amd_smoke_bf16 \
  --out "${OUT_DIR}" \
  --device cuda \
  --dtype bfloat16 \
  --repeat "${REPEAT}" \
  --inter-step-sleep-ms "${INTER_STEP_SLEEP_MS}" \
  "${MEM_CAP_ARGS[@]}" \
  --n-layer 2 \
  --d-model 64 \
  --n-head 4 \
  --vocab-size 512

# 4. Optional public Hugging Face causal LM run
if [ -n "${HF_MODEL}" ]; then
  "${PYTHON_BIN}" -m numdiff_kit run \
    --tag amd_smoke_hf_bf16 \
    --out "${OUT_DIR}" \
    --device cuda \
    --dtype bfloat16 \
    --hf-model "${HF_MODEL}" \
    --batch "${HF_BATCH}" \
    --seq "${HF_SEQ}" \
    --gen-steps "${HF_GEN_STEPS}" \
    --repeat "${REPEAT}" \
    --inter-step-sleep-ms "${INTER_STEP_SLEEP_MS}" \
    "${MEM_CAP_ARGS[@]}"
fi

# 5. Compare and render validated report
"${PYTHON_BIN}" -m numdiff_kit compare \
  "${OUT_DIR}/amd_smoke_fp32.pt" \
  "${OUT_DIR}/amd_smoke_fp32.pt" \
  --json "${OUT_DIR}/compare.json"

"${PYTHON_BIN}" -m numdiff_kit report \
  "${OUT_DIR}/compare.json" \
  --out-json "${OUT_DIR}/report.json" \
  --out-md "${OUT_DIR}/report.md"

# 6. Verify every generated fingerprint JSON conforms strictly to the zero-leak allowlist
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

for name in ("amd_smoke_fp32.json", "amd_smoke_bf16.json", "amd_smoke_hf_bf16.json"):
    p = os.path.join(out_dir, name)
    if os.path.isfile(p):
        with open(p, "r", encoding="utf-8") as f:
            doc = json.load(f)
        validate_fingerprint_allowlist(doc["env"], require_all_current_keys=True)
        checked.append(name)

print(f"Fingerprint allowlist validation OK: {', '.join(checked)}")
PY
