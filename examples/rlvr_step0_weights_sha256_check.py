# Copyright 2026 The numdiff-kit Authors
# SPDX-License-Identifier: Apache-2.0

"""Step-0 RLVR reload `weights_sha256` parity verifier (pure stdlib, zero torch/vllm).

Detects stale prefetch slots (e.g., vLLM StaticBufferPool offload), missing/extra layers,
and dtype/shape/byte-length drift after rollout weight reloads before step 1 begins.

Thin vLLM rollout adapter pattern (6 lines):
    from numdiff_kit.artifacts import RawTensor
    raw = {k: RawTensor(dtype="bfloat16", shape=tuple(v.shape),
                        raw_bytes=v.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
           for k, v in model.named_parameters()}
    res = verify_step0_reload_parity(trainer_raw, raw)
    assert res["exit_code"] == 0, res
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from typing import Any, Mapping

from numdiff_kit.artifacts import RawTensor
from numdiff_kit.bitexact import diff_raw_tensors, raw_tensor_sha16

EXIT_PASS = 0
EXIT_FAIL = 10


def compute_named_weights_sha256(tensors: Mapping[str, RawTensor]) -> dict[str, Any]:
    """Compute order-independent per-layer and aggregate SHA-256 over canonical RawTensors."""
    layers: list[dict[str, Any]] = []
    per_layer: dict[str, str] = {}
    for name in sorted(tensors.keys()):
        t = tensors[name]
        digest = hashlib.sha256(t.raw_bytes).hexdigest()
        per_layer[name] = digest
        layers.append(
            {
                "name": name,
                "dtype": t.dtype,
                "shape": list(t.shape),
                "nbytes": int(t.nbytes),
                "sha256": digest,
            }
        )
    canonical = json.dumps(layers, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return {
        "weights_sha256": hashlib.sha256(canonical).hexdigest(),
        "layer_count": len(layers),
        "per_layer_sha256": per_layer,
    }


def _check_structural_mismatch(a: RawTensor, b: RawTensor) -> str | None:
    if a.dtype != b.dtype:
        return f"dtype_mismatch:{a.dtype}!={b.dtype}"
    if a.shape != b.shape:
        return f"shape_mismatch:{list(a.shape)}!={list(b.shape)}"
    if a.nbytes != b.nbytes:
        return f"nbytes_mismatch:{a.nbytes}!={b.nbytes}"
    return None


def verify_step0_reload_parity(
    trainer_tensors: Mapping[str, RawTensor],
    rollout_tensors: Mapping[str, RawTensor],
) -> dict[str, Any]:
    """Verify exact 0-bit / 0-ULP parity between trainer and reloaded rollout weights.

    Explicitly pre-checks missing/extra layers and dtype/shape/nbytes mismatches BEFORE
    calling `diff_raw_tensors` (which raises `ValueError` on structural drift), always
    returning `verdict="FAIL"` and `exit_code=10` on any discrepancy.
    """
    fp_tr = compute_named_weights_sha256(trainer_tensors)
    fp_ro = compute_named_weights_sha256(rollout_tensors)
    all_names = sorted(set(trainer_tensors.keys()) | set(rollout_tensors.keys()))
    mismatched: list[dict[str, Any]] = []
    for name in all_names:
        in_tr = name in trainer_tensors
        in_ro = name in rollout_tensors
        if not in_tr or not in_ro:
            mismatched.append(
                {
                    "name": name,
                    "reason": "missing_in_trainer" if not in_tr else "missing_in_rollout",
                    "raw_sha256_16_a": raw_tensor_sha16(trainer_tensors[name]) if in_tr else None,
                    "raw_sha256_16_b": raw_tensor_sha16(rollout_tensors[name]) if in_ro else None,
                    "max_ulp": None,
                }
            )
            continue
        ta, tb = trainer_tensors[name], rollout_tensors[name]
        struct_err = _check_structural_mismatch(ta, tb)
        if struct_err is not None:
            mismatched.append(
                {
                    "name": name,
                    "reason": struct_err,
                    "raw_sha256_16_a": raw_tensor_sha16(ta),
                    "raw_sha256_16_b": raw_tensor_sha16(tb),
                    "max_ulp": None,
                }
            )
            continue
        rep = diff_raw_tensors(ta, tb)
        if not rep["raw_bitwise_equal"]:
            mismatched.append(
                {
                    "name": name,
                    "reason": "bitwise_mismatch",
                    "raw_sha256_16_a": rep["raw_sha256_16_a"],
                    "raw_sha256_16_b": rep["raw_sha256_16_b"],
                    "max_ulp": rep["max_ulp"],
                    "differing_elements": rep["differing_elements"],
                }
            )
    ok = len(mismatched) == 0 and fp_tr["weights_sha256"] == fp_ro["weights_sha256"]
    return {
        "verdict": "PASS" if ok else "FAIL",
        "exit_code": EXIT_PASS if ok else EXIT_FAIL,
        "weights_sha256_trainer": fp_tr["weights_sha256"],
        "weights_sha256_rollout": fp_ro["weights_sha256"],
        "layer_count_trainer": fp_tr["layer_count"],
        "layer_count_rollout": fp_ro["layer_count"],
        "mismatched_layers": mismatched,
    }


def _bf16_tensor(name: str, values_u16: list[int], shape: tuple[int, ...]) -> RawTensor:
    return RawTensor(
        name=name,
        dtype="bfloat16",
        shape=shape,
        raw_bytes=struct.pack(f"<{len(values_u16)}H", *values_u16),
    )


def _demo_tensors(*, stale_pool: bool) -> tuple[dict[str, RawTensor], dict[str, RawTensor]]:
    trainer = {
        "layers.0.q_proj.weight": _bf16_tensor(
            "layers.0.q_proj.weight", [0x3F80, 0x4000, 0x4040, 0x4080], (2, 2)
        ),
        "layers.1.q_proj.weight": _bf16_tensor(
            "layers.1.q_proj.weight", [0x3F00, 0x3F81, 0x4001, 0x4041], (2, 2)
        ),
    }
    rollout = dict(trainer)
    if stale_pool:
        # Simulate StaticBufferPool serving a stale prefetch slot on layer 1 (1-ULP drift).
        rollout["layers.1.q_proj.weight"] = _bf16_tensor(
            "layers.1.q_proj.weight", [0x3F00, 0x3F80, 0x4001, 0x4041], (2, 2)
        )
    return trainer, rollout


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RLVR step-0 weights_sha256 parity check")
    grp = parser.add_mutually_exclusive_group(required=True)
    grp.add_argument("--demo-pass", action="store_true", help="Verify matching reloaded weights.")
    grp.add_argument("--demo-stale-pool", action="store_true", help="Simulate stale prefetch slot.")
    args = parser.parse_args(argv)
    tr, ro = _demo_tensors(stale_pool=bool(args.demo_stale_pool))
    res = verify_step0_reload_parity(tr, ro)
    print(json.dumps(res, indent=2, sort_keys=True))
    return int(res["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
