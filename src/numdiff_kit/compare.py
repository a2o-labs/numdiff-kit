# Copyright 2026 The numdiff-kit Authors
# SPDX-License-Identifier: Apache-2.0

"""Layer-by-layer numerical comparator, ULP distance calculator, and GEMM row-count sweep."""

from __future__ import annotations

import ctypes
import hashlib
import json
from typing import Any, Sequence

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover - optional for torchless Apple Metal/MLX hosts
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

from .tpu import is_xla_device, resolve_device, sync_xla

_DEFAULT_DTYPE: Any = torch.float32 if torch is not None else None


def _require_torch(api: str) -> Any:
    if torch is None:
        raise ImportError(
            f"numdiff_kit.compare.{api} requires PyTorch; install 'torch' or use the zero-PyTorch "
            "'.npz' path (numdiff_kit.bitexact / numdiff_kit.trisilicon)."
        )
    return torch


def ord32(t: torch.Tensor) -> torch.Tensor:
    """Map IEEE-754 float32 bit patterns to monotonically ordered signed integers for ULP distance."""
    _require_torch("ord32")
    bits = t.float().contiguous().view(torch.int32).to(torch.int64)
    return torch.where(bits < 0, -(bits & 0x7FFFFFFF), bits)


def tensor_sha16(t: torch.Tensor) -> str:
    """Compute a 16-hex SHA-256 digest of a tensor's contiguous float32 representation."""
    _require_torch("tensor_sha16")
    arr = t.detach().float().cpu().contiguous()
    st = arr.untyped_storage()
    nbytes = int(st.nbytes())
    raw = ctypes.string_at(st.data_ptr(), nbytes) if nbytes > 0 else b""
    return hashlib.sha256(raw).hexdigest()[:16]


def diff_stats(a: torch.Tensor, b: torch.Tensor) -> dict[str, Any]:
    """Compare two tensors and report bitwise equality, hash digests, max abs/rel/ULP, and argmax flips."""
    _require_torch("diff_stats")
    a_f = a.detach().float().cpu().contiguous()
    b_f = b.detach().float().cpu().contiguous()
    if a_f.shape != b_f.shape:
        raise ValueError(f"Tensor shapes differ: {tuple(a_f.shape)} vs {tuple(b_f.shape)}")

    diff = (a_f - b_f).abs()
    neq = a_f != b_f
    ulp = (ord32(a_f) - ord32(b_f)).abs()

    if a_f.dim() >= 2 and a_f.shape[-1] > 1:
        argmax_flips = int((a_f.argmax(dim=-1) != b_f.argmax(dim=-1)).sum().item())
        positions = int(a_f.numel() // a_f.shape[-1])
    else:
        argmax_flips = 0
        positions = int(a_f.shape[0]) if a_f.dim() >= 1 else 1

    return {
        "bitwise_equal": bool(not neq.any().item()),
        "sha256_16_a": tensor_sha16(a_f),
        "sha256_16_b": tensor_sha16(b_f),
        "elements_differing_pct": round(100.0 * neq.float().mean().item(), 4),
        "max_abs": float(diff.max().item()) if diff.numel() else 0.0,
        "max_rel": float((diff / b_f.abs().clamp_min(1e-12)).max().item()) if diff.numel() else 0.0,
        "max_ulp": int(ulp.max().item()) if ulp.numel() else 0,
        "argmax_flips": argmax_flips,
        "positions": positions,
    }


def raw_diff_tensors(a: torch.Tensor, b: torch.Tensor, name: str = "tensor") -> dict[str, Any]:
    """Compare two PyTorch tensors at exact raw-bit granularity without `.float()` upcasting."""
    _require_torch("raw_diff_tensors")
    from .artifacts import torch_tensor_to_raw
    from .bitexact import diff_raw_tensors

    return diff_raw_tensors(torch_tensor_to_raw(name, a), torch_tensor_to_raw(name, b))


def capture(model: nn.Module, idx: torch.Tensor) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    """Run forward pass once and record every leaf module's row-0 output in execution order."""
    _require_torch("capture")
    records: list[dict[str, Any]] = []
    hooks = []
    on_xla = is_xla_device(idx.device)

    for name, mod in model.named_modules():
        if name and len(list(mod.children())) == 0:
            weight = getattr(mod, "weight", None)
            gemm_shape: list[int] | None = None
            if isinstance(mod, nn.Linear) and isinstance(weight, torch.Tensor) and weight.dim() == 2:
                # nn.Linear weight is [out_features, in_features] -> GEMM is [M, in_features] x [in_features, out_features]
                gemm_shape = [int(weight.shape[1]), int(weight.shape[0])]

            def _make_hook(mod_name: str, shape_kn: list[int] | None):
                def _hook(_m: nn.Module, _inp: Any, out: Any) -> None:
                    tensor = out[0] if isinstance(out, tuple) else out
                    if isinstance(tensor, torch.Tensor) and tensor.dim() >= 1:
                        t0 = tensor[0].detach()
                        if on_xla:
                            # Keep captured slices on XLA until the full forward graph executes once.
                            row0 = t0.clone()
                        else:
                            row0 = (
                                t0.clone().float().contiguous()
                                if t0.device.type == "cpu"
                                else t0.cpu().float().contiguous()
                            )
                        records.append(
                            {
                                "module": mod_name,
                                "tensor": row0,
                                "gemm_kn": shape_kn,
                            }
                        )

                return _hook

            hooks.append(mod.register_forward_hook(_make_hook(name, gemm_shape)))

    forward_fn = getattr(model, "forward_logits", model)
    with torch.no_grad():
        logits = forward_fn(idx)
    for h in hooks:
        h.remove()
    if on_xla:
        sync_xla(idx.device)
        for rec in records:
            rec["tensor"] = rec["tensor"].cpu().float().contiguous()
    l0 = logits[0].detach()
    out_logits = l0.clone().float().contiguous() if l0.device.type == "cpu" else l0.cpu().float().contiguous()
    return out_logits, records


def micro_gemm(
    device: torch.device | str,
    dtype: torch.dtype,
    k: int,
    n: int,
    m_big: int = 8,
) -> dict[str, Any]:
    """Compare row 0 of [1, K] x [K, N] against row 0 of [M_big, K] x [K, N]."""
    _require_torch("micro_gemm")
    dev = resolve_device(device)
    gen = torch.Generator(device="cpu").manual_seed(1)
    x = torch.randn(m_big, k, generator=gen).to(device=dev, dtype=dtype)
    w = torch.randn(k, n, generator=gen).to(device=dev, dtype=dtype)
    one = x[:1] @ w
    big = (x @ w)[:1]
    if is_xla_device(dev):
        sync_xla(dev)
    stats = diff_stats(one, big)
    del x, w, one, big
    return {
        "shape": f"[1,{k}]x[{k},{n}] vs row 0 of [{m_big},{k}]x[{k},{n}]",
        **stats,
    }


def row_sweep(
    device: torch.device | str,
    dtype: torch.dtype,
    k: int,
    n: int,
    ms: Sequence[int] = (1, 2, 3, 4, 5, 8, 16, 32, 64, 128, 512),
) -> dict[str, Any]:
    """Multiply X[:M] @ W for each M and group M values whose row 0 is bitwise identical."""
    _require_torch("row_sweep")
    dev = resolve_device(device)
    gen = torch.Generator(device="cpu").manual_seed(2)
    max_m = max(ms)
    x = torch.randn(max_m, k, generator=gen).to(device=dev, dtype=dtype)
    w = torch.randn(k, n, generator=gen).to(device=dev, dtype=dtype)
    if is_xla_device(dev):
        outs_dev = {int(m): (x[:m] @ w)[0].detach() for m in ms}
        sync_xla(dev)
        outs = {m: t.cpu().float() for m, t in outs_dev.items()}
        del outs_dev
    else:
        outs = {int(m): (x[:m] @ w)[0].detach().float().cpu() for m in ms}
    del x, w

    classes: list[list[int]] = []
    for m in ms:
        m_int = int(m)
        for group in classes:
            if torch.equal(outs[group[0]], outs[m_int]):
                group.append(m_int)
                break
        else:
            classes.append([m_int])

    ref_m = int(ms[-1])
    ref = outs[ref_m]
    vs_ref = {
        str(int(m)): diff_stats(outs[int(m)].unsqueeze(0), ref.unsqueeze(0))["max_ulp"]
        for m in ms
    }
    return {
        "shape": f"[M,{k}]x[{k},{n}], row 0",
        "identical_groups": classes,
        f"vs_M{ref_m}_max_ulp": vs_ref,
    }


def _normalize_record(entry: Any) -> tuple[str, torch.Tensor, list[int] | None]:
    if isinstance(entry, dict):
        return str(entry["module"]), entry["tensor"], entry.get("gemm_kn")
    if isinstance(entry, (tuple, list)) and len(entry) >= 2:
        kn = entry[2] if len(entry) >= 3 else None
        return str(entry[0]), entry[1], kn
    raise TypeError(f"Unsupported module record entry: {type(entry).__name__}")


def first_divergence(
    rec_a: Sequence[Any],
    rec_b: Sequence[Any],
    device: torch.device | str = "cpu",
    dtype: torch.dtype = _DEFAULT_DTYPE,
    attach_row_sweep: bool = True,
    sweep_ms: Sequence[int] = (1, 2, 3, 4, 5, 8, 16, 32, 64, 128, 512),
) -> dict[str, Any] | None:
    """Find the first leaf module in execution order whose output differs, with optional GEMM row sweep."""
    _require_torch("first_divergence")
    for raw_a, raw_b in zip(rec_a, rec_b):
        na, ta, kn_a = _normalize_record(raw_a)
        nb, tb, _ = _normalize_record(raw_b)
        if na != nb or ta.shape != tb.shape:
            return {
                "module": f"{na} vs {nb}",
                "note": "module execution order or tensor shape differs",
            }
        if not torch.equal(ta, tb):
            stats = diff_stats(ta, tb)
            out: dict[str, Any] = {
                "module": na,
                "sha256_16_a": stats["sha256_16_a"],
                "sha256_16_b": stats["sha256_16_b"],
                "max_abs": stats["max_abs"],
                "max_rel": stats["max_rel"],
                "max_ulp": stats["max_ulp"],
                "elements_differing_pct": stats["elements_differing_pct"],
            }
            if (
                attach_row_sweep
                and kn_a
                and len(kn_a) == 2
                and int(kn_a[0]) * int(kn_a[1]) <= 64 * 1024 * 1024
            ):
                try:
                    out["row_sweep"] = row_sweep(device, dtype, int(kn_a[0]), int(kn_a[1]), ms=sweep_ms)
                except RuntimeError:
                    pass
            return out
    return None


def evaluate_thresholds(
    stats: dict[str, Any],
    max_abs_threshold: float | None = None,
    max_ulp_threshold: int | None = None,
    max_argmax_flips: int | None = None,
) -> dict[str, Any]:
    """Evaluate caller-supplied thresholds. No thresholds are hardcoded inside the tool."""
    caller_thresholds = {
        "max_abs": max_abs_threshold,
        "max_ulp": max_ulp_threshold,
        "max_argmax_flips": max_argmax_flips,
    }
    any_supplied = any(v is not None for v in caller_thresholds.values())
    if not any_supplied:
        within = bool(stats["bitwise_equal"])
    else:
        within = True
        if max_abs_threshold is not None and float(stats["max_abs"]) > float(max_abs_threshold):
            within = False
        if max_ulp_threshold is not None and int(stats["max_ulp"]) > int(max_ulp_threshold):
            within = False
        if max_argmax_flips is not None and int(stats["argmax_flips"]) > int(max_argmax_flips):
            within = False

    return {
        "caller_thresholds": caller_thresholds,
        "within_threshold": within,
    }


def _safe_load_artifact(path: str) -> dict[str, Any]:
    """Load a `.pt` artifact strictly with `weights_only=True` to reject untrusted pickle payloads."""
    _require_torch("_safe_load_artifact")
    try:
        obj = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(
            f"Rejected untrusted or invalid artifact {path!r} under weights_only=True: {exc}"
        ) from exc
    if not isinstance(obj, dict):
        raise ValueError(f"Rejected artifact {path!r}: root object must be a dict")
    return obj


def compare_saved(
    path_a: str,
    path_b: str,
    out_json: str | None = None,
    max_abs_threshold: float | None = None,
    max_ulp_threshold: int | None = None,
    max_argmax_flips: int | None = None,
    attach_row_sweep: bool = True,
    sweep_ms: Sequence[int] = (1, 2, 3, 4, 5, 8, 16, 32, 64, 128, 512),
) -> dict[str, Any]:
    """Compare two saved `.pt` run artifacts and optionally write the comparison JSON."""
    _require_torch("compare_saved")
    a = _safe_load_artifact(path_a)
    b = _safe_load_artifact(path_b)
    rec_a = a.get("records", a.get("rec", []))
    rec_b = b.get("records", b.get("rec", []))

    a_env = dict(a.get("env", {}))
    b_env = dict(b.get("env", {}))
    a_cfg = a.get("config") if isinstance(a.get("config"), dict) else {}
    b_cfg = b.get("config") if isinstance(b.get("config"), dict) else {}
    if a_cfg.get("device"):
        a_env["run_device"] = str(a_cfg["device"])
    elif not a_env.get("run_device"):
        a_env["run_device"] = str((a_env.get("accelerator") or {}).get("device_type") or "cpu")
    if b_cfg.get("device"):
        b_env["run_device"] = str(b_cfg["device"])
    elif not b_env.get("run_device"):
        b_env["run_device"] = str((b_env.get("accelerator") or {}).get("device_type") or "cpu")

    logits_stats = diff_stats(a["logits"], b["logits"])
    first_div = first_divergence(
        rec_a,
        rec_b,
        device="cpu",
        dtype=torch.float32,
        attach_row_sweep=attach_row_sweep,
        sweep_ms=sweep_ms,
    )
    thresh = evaluate_thresholds(
        logits_stats,
        max_abs_threshold=max_abs_threshold,
        max_ulp_threshold=max_ulp_threshold,
        max_argmax_flips=max_argmax_flips,
    )

    module_diffs: list[dict[str, Any]] = []
    for raw_a, raw_b in zip(rec_a, rec_b):
        na, ta, _ = _normalize_record(raw_a)
        nb, tb, _ = _normalize_record(raw_b)
        if na == nb and ta.shape == tb.shape:
            st = diff_stats(ta, tb)
            module_diffs.append(
                {
                    "module": na,
                    "bitwise_equal": st["bitwise_equal"],
                    "max_abs": st["max_abs"],
                    "max_ulp": st["max_ulp"],
                    "elements_differing_pct": st["elements_differing_pct"],
                }
            )

    res: dict[str, Any] = {
        "schema_version": "numdiff-kit.compare.v1",
        "a_env": a_env,
        "b_env": b_env,
        **logits_stats,
        "first_divergence": first_div,
        "modules_compared": len(module_diffs),
        "modules_differing": sum(1 for m in module_diffs if not m["bitwise_equal"]),
        "module_summary": module_diffs,
        **thresh,
    }
    if out_json:
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
    return res
