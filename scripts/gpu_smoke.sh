#!/usr/bin/env bash
# Copyright 2026 The numdiff-kit Authors
# SPDX-License-Identifier: Apache-2.0
#
# Manual GPU smoke test for local or cloud CUDA/ROCm accelerators.
# Writes artifacts into `out/` (or the directory passed as $1).

set -euo pipefail

OUT_DIR="${1:-out}"
mkdir -p "$OUT_DIR"

MAX_GPU_MEM_FRACTION="$(python3 - << 'PY'
import glob, math
frac = 0.75
for p_tot in sorted(glob.glob("/sys/class/drm/card*/device/mem_info_vram_total")):
    p_used = p_tot.replace("mem_info_vram_total", "mem_info_vram_used")
    try:
        tot = int(open(p_tot).read().strip())
        used = int(open(p_used).read().strip())
        if tot > 0:
            raw = (tot - used - int(1.5 * (1024 ** 3))) / tot
            frac = max(0.10, min(0.85, math.floor(raw * 100.0) / 100.0))
            break
    except Exception:
        continue
print(f"{frac:.2f}")
PY
)"

python3 -m numdiff_kit fingerprint --device cuda --out "$OUT_DIR/fingerprint.json"

python3 -m numdiff_kit run \
  --tag gpu_smoke_fp32 \
  --out "$OUT_DIR" \
  --device cuda \
  --dtype float32 \
  --repeat 5 \
  --max-gpu-mem-fraction "$MAX_GPU_MEM_FRACTION" \
  --inter-step-sleep-ms 80 \
  --n-layer 2 \
  --d-model 64 \
  --n-head 4 \
  --vocab-size 512

python3 -m numdiff_kit run \
  --tag gpu_smoke_bf16 \
  --out "$OUT_DIR" \
  --device cuda \
  --dtype bfloat16 \
  --repeat 5 \
  --max-gpu-mem-fraction "$MAX_GPU_MEM_FRACTION" \
  --inter-step-sleep-ms 80 \
  --n-layer 2 \
  --d-model 64 \
  --n-head 4 \
  --vocab-size 512

python3 -m numdiff_kit compare \
  "$OUT_DIR/gpu_smoke_fp32.pt" \
  "$OUT_DIR/gpu_smoke_fp32.pt" \
  --json "$OUT_DIR/compare.json"

python3 -m numdiff_kit report \
  "$OUT_DIR/compare.json" \
  --out-json "$OUT_DIR/report.json" \
  --out-md "$OUT_DIR/report.md"
