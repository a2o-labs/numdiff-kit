# Copyright 2026 The numdiff-kit Authors
# SPDX-License-Identifier: MIT

"""Dual-subprocess isolated `E6_mlx_tf32_off_vs_on` probe for Apple M5+/M6 NAX & MLX >= 0.33.0.

MLX caches `MLX_ENABLE_TF32` per process (`config::get_cached`), so toggling `os.environ` inside a
single Python process is ineffective. This module persists one shared deterministic `.npz` input
bundle in the parent, verifies its `sha256` inside two isolated child processes launched with
`MLX_ENABLE_TF32=0` and `MLX_ENABLE_TF32=1` (explicitly stripping `MLX_DISABLE_COMPILE` so the
MLX presence trap can never fire), and compares Op-level + TinyGPT FP32 + TinyGPT BF16 negative
control tensors at raw-bit / ULP granularity.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from .bitexact import RawTensor, diff_raw_tensors
from .metal import is_mlx_nax_available, probe_metal_info


def _require_numpy() -> Any:
    try:
        import numpy as np
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "numdiff_kit.mlx_tf32_probe requires 'numpy' to run the E6 MLX TF32 probe "
            "(install with: pip install numpy)."
        ) from exc
    return np

E6_MLX_TF32_SCHEMA = "numdiff_kit.e6_mlx_tf32.v1"
_NOT_APPLICABLE_REASON = (
    "MLX NAX unavailable (requires Apple M5+/M6/A19 Pro and macOS >= 26.2)"
)

_TINY_LAYERS = 4
_TINY_HEADS = 4
_TINY_DIM = 256
_TINY_VOCAB = 1024
_TINY_SEQ = 64


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fp32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    np = _require_numpy()
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    is_nan = ((u32 & np.uint32(0x7F800000)) == np.uint32(0x7F800000)) & (
        (u32 & np.uint32(0x007FFFFF)) != np.uint32(0)
    )
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = ((u32 + np.uint32(0x7FFF) + lsb) >> np.uint32(16)) << np.uint32(16)
    return (
        np.where(is_nan, np.uint32(0x7FC00000), rounded).astype(np.uint32) >> np.uint32(16)
    ).astype(np.uint16)


def _bf16_u16_to_fp32(arr_u16: np.ndarray) -> np.ndarray:
    np = _require_numpy()
    return (arr_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def _build_shared_inputs(seed: int) -> dict[str, np.ndarray]:
    np = _require_numpy()
    rng = np.random.default_rng(int(seed))
    arrays: dict[str, np.ndarray] = {
        "matmul_a": rng.standard_normal((128, 512)).astype(np.float32) * np.float32(0.25),
        "matmul_b": rng.standard_normal((512, 512)).astype(np.float32) * np.float32(0.25),
        "sdpa64_q": rng.standard_normal((1, 4, 64, 64)).astype(np.float32) * np.float32(0.25),
        "sdpa64_k": rng.standard_normal((1, 4, 64, 64)).astype(np.float32) * np.float32(0.25),
        "sdpa64_v": rng.standard_normal((1, 4, 64, 64)).astype(np.float32) * np.float32(0.25),
        "sdpa128_q": rng.standard_normal((1, 4, 64, 128)).astype(np.float32) * np.float32(0.25),
        "sdpa128_k": rng.standard_normal((1, 4, 64, 128)).astype(np.float32) * np.float32(0.25),
        "sdpa128_v": rng.standard_normal((1, 4, 64, 128)).astype(np.float32) * np.float32(0.25),
        "pe_u": rng.standard_normal((256, 256)).astype(np.float32) * np.float32(0.1),
        "tiny_tokens": rng.integers(0, _TINY_VOCAB, size=(1, _TINY_SEQ), dtype=np.int32),
        "tiny_wte": rng.standard_normal((_TINY_VOCAB, _TINY_DIM)).astype(np.float32)
        * np.float32(0.05),
        "tiny_wpe": rng.standard_normal((_TINY_SEQ, _TINY_DIM)).astype(np.float32)
        * np.float32(0.02),
        "tiny_ln_f": np.ones((_TINY_DIM,), dtype=np.float32),
        "tiny_lm_head": rng.standard_normal((_TINY_DIM, _TINY_VOCAB)).astype(np.float32)
        * np.float32(0.05),
    }
    scale = np.float32(1.0 / math.sqrt(_TINY_DIM))
    for layer in range(_TINY_LAYERS):
        arrays[f"b{layer}_ln1"] = np.ones((_TINY_DIM,), dtype=np.float32)
        arrays[f"b{layer}_wq"] = (
            rng.standard_normal((_TINY_DIM, _TINY_DIM)).astype(np.float32) * scale
        )
        arrays[f"b{layer}_wk"] = (
            rng.standard_normal((_TINY_DIM, _TINY_DIM)).astype(np.float32) * scale
        )
        arrays[f"b{layer}_wv"] = (
            rng.standard_normal((_TINY_DIM, _TINY_DIM)).astype(np.float32) * scale
        )
        arrays[f"b{layer}_wo"] = (
            rng.standard_normal((_TINY_DIM, _TINY_DIM)).astype(np.float32) * scale
        )
        arrays[f"b{layer}_ln2"] = np.ones((_TINY_DIM,), dtype=np.float32)
        arrays[f"b{layer}_w1"] = (
            rng.standard_normal((_TINY_DIM, _TINY_DIM * 2)).astype(np.float32) * scale
        )
        arrays[f"b{layer}_w2"] = (
            rng.standard_normal((_TINY_DIM * 2, _TINY_DIM)).astype(np.float32) * scale
        )
    return arrays


def _np_rmsnorm(x: np.ndarray, w: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    np = _require_numpy()
    xf = x.astype(np.float32)
    var = np.mean(xf * xf, axis=-1, keepdims=True)
    return (xf / np.sqrt(var + np.float32(eps))) * w.astype(np.float32)


def _np_sdpa(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
    np = _require_numpy()
    scale = np.float32(1.0 / math.sqrt(q.shape[-1]))
    scores = np.matmul(q, np.swapaxes(k, -1, -2)) * scale
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs = probs / np.sum(probs, axis=-1, keepdims=True)
    return np.matmul(probs, v).astype(np.float32)


def _np_tinygpt_forward(
    data: Any, *, use_bf16: bool
) -> tuple[dict[str, np.ndarray], list[str]]:
    np = _require_numpy()
    def _cast(arr: np.ndarray) -> np.ndarray:
        if use_bf16:
            return _bf16_u16_to_fp32(_fp32_to_bf16_u16(arr))
        return arr.astype(np.float32)

    toks = data["tiny_tokens"]
    h = _cast(data["tiny_wte"][toks] + data["tiny_wpe"][None, :, :])
    records: dict[str, np.ndarray] = {}
    order: list[str] = []

    def _rec(name: str, val: np.ndarray) -> None:
        order.append(name)
        records[name] = _fp32_to_bf16_u16(val) if use_bf16 else val.astype(np.float32)

    _rec("embed", h)
    head_dim = _TINY_DIM // _TINY_HEADS
    for i in range(_TINY_LAYERS):
        xn = _cast(_np_rmsnorm(h, data[f"b{i}_ln1"]))
        q = _cast(xn @ _cast(data[f"b{i}_wq"])).reshape(1, _TINY_SEQ, _TINY_HEADS, head_dim)
        k = _cast(xn @ _cast(data[f"b{i}_wk"])).reshape(1, _TINY_SEQ, _TINY_HEADS, head_dim)
        v = _cast(xn @ _cast(data[f"b{i}_wv"])).reshape(1, _TINY_SEQ, _TINY_HEADS, head_dim)
        q, k, v = (np.transpose(t, (0, 2, 1, 3)) for t in (q, k, v))
        attn = _cast(_np_sdpa(q, k, v))
        attn = np.transpose(attn, (0, 2, 1, 3)).reshape(1, _TINY_SEQ, _TINY_DIM)
        h = _cast(h + _cast(attn @ _cast(data[f"b{i}_wo"])))
        _rec(f"block_{i}.attn", h)

        xn2 = _cast(_np_rmsnorm(h, data[f"b{i}_ln2"]))
        hid = _cast(np.maximum(_cast(xn2 @ _cast(data[f"b{i}_w1"])), np.float32(0.0)))
        h = _cast(h + _cast(hid @ _cast(data[f"b{i}_w2"])))
        _rec(f"block_{i}.mlp", h)

    h = _cast(_np_rmsnorm(h, data["tiny_ln_f"]))
    _rec("final_ln", h)
    logits = _cast(h @ _cast(data["tiny_lm_head"]))
    _rec("logits", logits)
    return records, order


def _mlx_tinygpt_forward(
    mx: Any, data: Any, *, use_bf16: bool
) -> tuple[dict[str, np.ndarray], list[str]]:
    np = _require_numpy()
    dt = mx.bfloat16 if use_bf16 else mx.float32

    def _arr(key: str) -> Any:
        return mx.array(data[key]).astype(dt)

    def _to_np(t: Any) -> np.ndarray:
        mx.eval(t)
        if use_bf16:
            return np.array(t.view(mx.uint16), dtype=np.uint16).copy()
        return np.array(t, dtype=np.float32).copy()

    def _rmsnorm(x: Any, w: Any) -> Any:
        xf = x.astype(mx.float32)
        var = mx.mean(xf * xf, axis=-1, keepdims=True)
        return ((xf / mx.sqrt(var + 1e-5)) * w.astype(mx.float32)).astype(dt)

    toks = mx.array(data["tiny_tokens"], dtype=mx.int32)
    h = (_arr("tiny_wte")[toks] + _arr("tiny_wpe")[None, :, :]).astype(dt)
    records: dict[str, np.ndarray] = {}
    order: list[str] = []

    def _rec(name: str, val: Any) -> None:
        order.append(name)
        records[name] = _to_np(val)

    _rec("embed", h)
    head_dim = _TINY_DIM // _TINY_HEADS
    scale = 1.0 / math.sqrt(head_dim)
    for i in range(_TINY_LAYERS):
        xn = _rmsnorm(h, _arr(f"b{i}_ln1"))
        q = mx.matmul(xn, _arr(f"b{i}_wq")).reshape(1, _TINY_SEQ, _TINY_HEADS, head_dim)
        k = mx.matmul(xn, _arr(f"b{i}_wk")).reshape(1, _TINY_SEQ, _TINY_HEADS, head_dim)
        v = mx.matmul(xn, _arr(f"b{i}_wv")).reshape(1, _TINY_SEQ, _TINY_HEADS, head_dim)
        q, k, v = (mx.transpose(t, (0, 2, 1, 3)) for t in (q, k, v))
        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale).astype(dt)
        attn = mx.transpose(attn, (0, 2, 1, 3)).reshape(1, _TINY_SEQ, _TINY_DIM)
        h = (h + mx.matmul(attn, _arr(f"b{i}_wo"))).astype(dt)
        _rec(f"block_{i}.attn", h)

        xn2 = _rmsnorm(h, _arr(f"b{i}_ln2"))
        hid = mx.maximum(mx.matmul(xn2, _arr(f"b{i}_w1")), mx.array(0.0, dtype=dt)).astype(dt)
        h = (h + mx.matmul(hid, _arr(f"b{i}_w2"))).astype(dt)
        _rec(f"block_{i}.mlp", h)

    h = _rmsnorm(h, _arr("tiny_ln_f"))
    _rec("final_ln", h)
    logits = mx.matmul(h, _arr("tiny_lm_head")).astype(dt)
    _rec("logits", logits)
    return records, order


def _run_worker(
    inputs_npz: Path,
    expected_sha16: str,
    out_npz: Path,
    out_meta: Path,
    *,
    include_polar_express: bool,
) -> int:
    actual_sha16 = _sha256_file(inputs_npz)[:16]
    if actual_sha16 != expected_sha16:
        raise RuntimeError(
            f"Shared input sha16 mismatch: expected={expected_sha16} actual={actual_sha16}"
        )
    if "MLX_DISABLE_COMPILE" in os.environ:
        raise RuntimeError("MLX_DISABLE_COMPILE must never be set in E6 worker subprocesses")

    np = _require_numpy()
    data = np.load(inputs_npz)
    mx: Any | None = None
    try:
        import mlx.core as _mx  # type: ignore[import-not-found]

        mx = _mx
    except Exception:
        mx = None

    outputs: dict[str, np.ndarray] = {}
    pe_ran = False
    if mx is not None:
        backend = "mlx"
        mm = mx.matmul(mx.array(data["matmul_a"]), mx.array(data["matmul_b"]))
        s64 = mx.fast.scaled_dot_product_attention(
            mx.array(data["sdpa64_q"]),
            mx.array(data["sdpa64_k"]),
            mx.array(data["sdpa64_v"]),
            scale=1.0 / math.sqrt(64.0),
        )
        s128 = mx.fast.scaled_dot_product_attention(
            mx.array(data["sdpa128_q"]),
            mx.array(data["sdpa128_k"]),
            mx.array(data["sdpa128_v"]),
            scale=1.0 / math.sqrt(128.0),
        )
        mx.eval(mm, s64, s128)
        outputs["op__fp32_matmul_128x512x512"] = np.array(mm, dtype=np.float32).copy()
        outputs["op__fp32_sdpa_d64"] = np.array(s64, dtype=np.float32).copy()
        outputs["op__fp32_sdpa_d128"] = np.array(s128, dtype=np.float32).copy()
        if include_polar_express:
            try:
                from zipsr_mlx.optim.muon import polar_express_ortho  # type: ignore[import-not-found]

                pe_out = polar_express_ortho(mx.array(data["pe_u"]), work_dtype="float32")
                mx.eval(pe_out)
                outputs["op__fp32_polar_express_256"] = np.array(pe_out, dtype=np.float32).copy()
                pe_ran = True
            except Exception:
                pe_ran = False
        fp32_rec, layer_order = _mlx_tinygpt_forward(mx, data, use_bf16=False)
        bf16_rec, _ = _mlx_tinygpt_forward(mx, data, use_bf16=True)
    else:
        backend = "numpy_dryrun"
        outputs["op__fp32_matmul_128x512x512"] = (
            data["matmul_a"] @ data["matmul_b"]
        ).astype(np.float32)
        outputs["op__fp32_sdpa_d64"] = _np_sdpa(
            data["sdpa64_q"], data["sdpa64_k"], data["sdpa64_v"]
        )
        outputs["op__fp32_sdpa_d128"] = _np_sdpa(
            data["sdpa128_q"], data["sdpa128_k"], data["sdpa128_v"]
        )
        fp32_rec, layer_order = _np_tinygpt_forward(data, use_bf16=False)
        bf16_rec, _ = _np_tinygpt_forward(data, use_bf16=True)

    for name, arr in fp32_rec.items():
        outputs[f"tiny_fp32__{name}"] = arr
    for name, arr in bf16_rec.items():
        outputs[f"tiny_bf16__{name}"] = arr

    nonfinite = 0
    for key, arr in outputs.items():
        if key.startswith("tiny_bf16__"):
            vals = _bf16_u16_to_fp32(arr)
        else:
            vals = arr
        nonfinite += int(np.size(vals) - np.sum(np.isfinite(vals)))

    np.savez(out_npz, **outputs)
    meta = {
        "backend": backend,
        "input_sha16": actual_sha16,
        "mlx_enable_tf32_env": os.environ.get("MLX_ENABLE_TF32"),
        "mlx_disable_compile_present": "MLX_DISABLE_COMPILE" in os.environ,
        "polar_express_ran": pe_ran,
        "layer_order": layer_order,
        "nonfinite_count": nonfinite,
    }
    out_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return 0


def _compare_pair(
    name: str, a: np.ndarray, b: np.ndarray, *, dtype_name: str
) -> dict[str, Any]:
    np = _require_numpy()
    ra = RawTensor(name, dtype_name, tuple(int(s) for s in a.shape), np.ascontiguousarray(a).tobytes())
    rb = RawTensor(name, dtype_name, tuple(int(s) for s in b.shape), np.ascontiguousarray(b).tobytes())
    diff = diff_raw_tensors(ra, rb)
    fa = _bf16_u16_to_fp32(a) if dtype_name == "bfloat16" else a.astype(np.float32)
    fb = _bf16_u16_to_fp32(b) if dtype_name == "bfloat16" else b.astype(np.float32)
    delta = fa.astype(np.float64) - fb.astype(np.float64)
    max_abs = float(np.max(np.abs(delta))) if delta.size else 0.0
    denom = float(np.linalg.norm(fa.astype(np.float64)))
    rel_l2 = float(np.linalg.norm(delta) / denom) if denom > 0.0 else 0.0
    return {
        "bitwise_equal": bool(diff["raw_bitwise_equal"]),
        "max_abs": max_abs,
        "max_ulp": int(diff["max_ulp"]),
        "rel_l2": rel_l2,
        "differing_bits": int(diff["differing_bits"]),
    }


def run_e6_mlx_tf32_probe(
    *,
    seed: int = 42,
    force_run_for_dryrun: bool = False,
    include_polar_express: bool = True,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    """Run the dual-subprocess isolated `E6_mlx_tf32_off_vs_on` probe."""
    metal_info = probe_metal_info(active=True)
    nax_raw = is_mlx_nax_available()
    nax_avail = bool(nax_raw is True)
    if not nax_avail and not force_run_for_dryrun:
        return {
            "schema": E6_MLX_TF32_SCHEMA,
            "status": "not_applicable",
            "reason": _NOT_APPLICABLE_REASON,
            "chip": metal_info["apple_silicon_family"],
            "metal_arch": metal_info["mlx_architecture"],
            "macos_version": metal_info["macos_version"],
            "mlx_version": metal_info["mlx_version"],
            "is_nax_available": False,
            "dryrun_forced": False,
        }

    np = _require_numpy()
    with tempfile.TemporaryDirectory(prefix="numdiff_e6_mlx_tf32_") as td_str:
        td = Path(td_str)
        inputs_npz = td / "inputs.npz"
        np.savez(inputs_npz, **_build_shared_inputs(seed))
        input_sha16 = _sha256_file(inputs_npz)[:16]

        pkg_root = str(Path(__file__).resolve().parents[1])
        base_env = os.environ.copy()
        base_env.pop("MLX_DISABLE_COMPILE", None)
        existing_pp = base_env.get("PYTHONPATH", "")
        base_env["PYTHONPATH"] = (
            f"{pkg_root}{os.pathsep}{existing_pp}" if existing_pp else pkg_root
        )
        base_env["PYTHONDONTWRITEBYTECODE"] = "1"

        run_outputs: dict[str, tuple[Any, dict[str, Any]]] = {}
        for label, tf32_val in (("off", "0"), ("on", "1")):
            out_npz = td / f"out_{label}.npz"
            out_meta = td / f"meta_{label}.json"
            child_env = dict(base_env)
            child_env["MLX_ENABLE_TF32"] = tf32_val
            child_env.pop("MLX_DISABLE_COMPILE", None)
            cmd = [
                sys.executable,
                "-B",
                "-m",
                "numdiff_kit.mlx_tf32_probe",
                "--worker",
                "--inputs",
                str(inputs_npz),
                "--expected-sha16",
                input_sha16,
                "--out-npz",
                str(out_npz),
                "--out-meta",
                str(out_meta),
            ]
            if not include_polar_express:
                cmd.append("--no-polar-express")
            proc = subprocess.run(
                cmd,
                env=child_env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"E6 worker tf32={tf32_val} failed (rc={proc.returncode}): "
                    f"stdout={proc.stdout[-400:]} stderr={proc.stderr[-400:]}"
                )
            run_outputs[label] = (
                np.load(out_npz),
                json.loads(out_meta.read_text(encoding="utf-8")),
            )

        arr_off, meta_off = run_outputs["off"]
        arr_on, meta_on = run_outputs["on"]

        op_probes: dict[str, dict[str, Any]] = {}
        for op_name in (
            "fp32_matmul_128x512x512",
            "fp32_sdpa_d64",
            "fp32_sdpa_d128",
            "fp32_polar_express_256",
        ):
            key = f"op__{op_name}"
            if key in arr_off.files and key in arr_on.files:
                op_probes[op_name] = _compare_pair(
                    op_name, arr_off[key], arr_on[key], dtype_name="float32"
                )

        layer_order: list[str] = list(meta_off["layer_order"])
        first_div_layer: str | None = None
        for lname in layer_order:
            k = f"tiny_fp32__{lname}"
            cmp_l = _compare_pair(lname, arr_off[k], arr_on[k], dtype_name="float32")
            if not cmp_l["bitwise_equal"] and first_div_layer is None:
                first_div_layer = lname

        logits_off = arr_off["tiny_fp32__logits"]
        logits_on = arr_on["tiny_fp32__logits"]
        tiny_fp32 = _compare_pair("tinygpt_fp32.logits", logits_off, logits_on, dtype_name="float32")
        argmax_flips = int(np.sum(np.argmax(logits_off, axis=-1) != np.argmax(logits_on, axis=-1)))
        tiny_fp32["argmax_flips"] = argmax_flips
        tiny_fp32["first_divergence_layer"] = first_div_layer

        bf16_neg = _compare_pair(
            "tinygpt_bf16.logits",
            arr_off["tiny_bf16__logits"],
            arr_on["tiny_bf16__logits"],
            dtype_name="bfloat16",
        )
        nonfinite_total = int(meta_off["nonfinite_count"]) + int(meta_on["nonfinite_count"])
        sha_match = (
            meta_off["input_sha16"] == input_sha16 and meta_on["input_sha16"] == input_sha16
        )
        neg_ok = bool(bf16_neg["bitwise_equal"]) and nonfinite_total == 0 and sha_match

        return {
            "schema": E6_MLX_TF32_SCHEMA,
            "status": "ok" if neg_ok else "failed_neg_control",
            "chip": metal_info["apple_silicon_family"],
            "metal_arch": metal_info["mlx_architecture"],
            "macos_version": metal_info["macos_version"],
            "mlx_version": metal_info["mlx_version"],
            "is_nax_available": nax_avail,
            "dryrun_forced": bool(force_run_for_dryrun and not nax_avail),
            "backend": meta_off["backend"],
            "seed": int(seed),
            "input_sha16_a": meta_off["input_sha16"],
            "input_sha16_b": meta_on["input_sha16"],
            "input_sha16_match": sha_match,
            "disable_compile_stripped": (
                not meta_off["mlx_disable_compile_present"]
                and not meta_on["mlx_disable_compile_present"]
            ),
            "nonfinite_count": nonfinite_total,
            "op_probes": op_probes,
            "tinygpt_fp32": tiny_fp32,
            "tinygpt_bf16_neg_control": bf16_neg,
            "neg_control_pass": neg_ok,
        }


def _cli_main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="numdiff-kit E6 MLX TF32 dual-subprocess probe.")
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--inputs", type=Path, default=None)
    ap.add_argument("--expected-sha16", default="")
    ap.add_argument("--out-npz", type=Path, default=None)
    ap.add_argument("--out-meta", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force-run-for-dryrun", action="store_true")
    ap.add_argument("--no-polar-express", action="store_true")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args(argv)

    if args.worker:
        if args.inputs is None or args.out_npz is None or args.out_meta is None:
            raise SystemExit("--worker requires --inputs, --out-npz, and --out-meta")
        return _run_worker(
            args.inputs,
            args.expected_sha16,
            args.out_npz,
            args.out_meta,
            include_polar_express=not args.no_polar_express,
        )

    res = run_e6_mlx_tf32_probe(
        seed=args.seed,
        force_run_for_dryrun=bool(args.force_run_for_dryrun),
        include_polar_express=not args.no_polar_express,
    )
    txt = json.dumps(res, indent=2) + "\n"
    if args.out_json is not None:
        args.out_json.write_text(txt, encoding="utf-8")
    print(txt, end="")
    return 0 if res.get("status") in ("ok", "not_applicable") else 1


if __name__ == "__main__":
    raise SystemExit(_cli_main())
