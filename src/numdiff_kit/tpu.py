# Copyright 2026 The numdiff-kit Authors
# SPDX-License-Identifier: Apache-2.0

"""PyTorch/XLA TPU device resolution, synchronization, precision switching, and allowlisted probing.

All public helpers degrade gracefully on CPU-only or GPU-only hosts where `torch_xla` is not
installed. Runtime metadata collection is strictly allowlisted and never reads or emits Colab
proxy URLs, proxy tokens, runtime IDs, hostnames, IP addresses, or filesystem paths.
"""

from __future__ import annotations

import importlib.metadata
import os
import re
import warnings
from typing import Any, Mapping

try:
    import torch
except ImportError:  # pragma: no cover - optional for torchless Apple Metal/MLX hosts
    torch = None  # type: ignore[assignment]

TPU_MATMUL_PRECISIONS: tuple[str, ...] = ("default", "high", "highest")
_NATIVE_TPU_TO_CANONICAL_PREC = {"medium": "default", "high": "high", "highest": "highest"}
_CANONICAL_TO_NATIVE_TPU_PREC = {"default": "medium", "high": "high", "highest": "highest"}

_VERSION_TOKEN_RE = re.compile(r"^[0-9]+(?:\.[0-9]+){1,3}(?:[-+][0-9A-Za-z._-]+)?$")
_TPU_KIND_RE = re.compile(
    r"^(?:google\s+)?(?:cloud\s+)?(?:tpu[\s_-]*)?(v[0-9]+[a-z]*)(?:[\s_-]*(lite|litepod|pod))?(?:[\s_-]*([0-9]+))?$",
    flags=re.IGNORECASE,
)
_PJRT_DEVICES_ALLOWED = {"tpu", "gpu", "cpu", "cuda", "rocm"}


def _sanitize_version(raw: Any) -> str | None:
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    if not cleaned or not _VERSION_TOKEN_RE.match(cleaned):
        return None
    return cleaned


def _pkg_version(*dist_names: str) -> str | None:
    for dist in dist_names:
        try:
            ver = importlib.metadata.version(dist)
            safe = _sanitize_version(ver)
            if safe:
                return safe
        except Exception:
            continue
    return None


def _import_torch_xla() -> Any | None:
    try:
        import torch_xla  # type: ignore[import-not-found]

        return torch_xla
    except Exception:
        return None


def _import_xla_model() -> Any | None:
    try:
        import torch_xla.core.xla_model as xm  # type: ignore[import-not-found]

        return xm
    except Exception:
        return None


def _has_native_torch_tpu() -> bool:
    """Return True when PyTorch's native PrivateUse1 `torch_tpu` backend is active."""
    if not hasattr(torch, "tpu"):
        return False
    accel = getattr(torch, "accelerator", None)
    if accel is None:
        return False
    try:
        if not accel.is_available():
            return False
        cur = accel.current_accelerator()
        return cur is not None and str(getattr(cur, "type", cur)).strip().lower() == "tpu"
    except Exception:
        return False


def is_xla_device(device: torch.device | str | None) -> bool:
    """Return True if `device` refers to a PyTorch TPU (`tpu` via `torch_tpu`) or `xla` target."""
    if device is None:
        return False
    if isinstance(device, torch.device):
        return device.type in ("xla", "tpu")
    s = str(device).strip().lower()
    return s in ("tpu", "xla") or s.startswith(("tpu:", "xla:"))


def get_xla_device(index: int | None = None) -> torch.device:
    """Resolve an active TPU `torch.device` (native `torch_tpu` first, then `torch_xla`)."""
    if _has_native_torch_tpu():
        return torch.device(f"tpu:{index}") if index is not None else torch.device("tpu")
    tx = _import_torch_xla()
    if tx is None:
        raise RuntimeError(
            "TPU/XLA device requested, but neither native `torch_tpu` nor `torch_xla` is available in this Python environment."
        )
    if hasattr(tx, "device"):
        try:
            return tx.device(index) if index is not None else tx.device()
        except TypeError:
            return tx.device()
    xm = _import_xla_model()
    if xm is not None and hasattr(xm, "xla_device"):
        return xm.xla_device(n=index) if index is not None else xm.xla_device()
    raise RuntimeError("Installed `torch_xla` does not expose `torch_xla.device()` or `xm.xla_device()`.")


def is_tpu_available(env: Mapping[str, str] | None = None) -> bool:
    """Return True when either native `torch_tpu` or `torch_xla` reports an active TPU backend."""
    if _has_native_torch_tpu():
        return True
    tx = _import_torch_xla()
    if tx is None:
        return False
    env_map = os.environ if env is None else env
    pjrt_env = str(env_map.get("PJRT_DEVICE", "")).strip().lower()
    if pjrt_env == "tpu":
        return True
    rt = getattr(tx, "runtime", None)
    if rt is not None and hasattr(rt, "device_type"):
        try:
            dtype = str(rt.device_type() or "").strip().upper()
            if dtype == "TPU":
                return True
        except Exception:
            pass
    xm = _import_xla_model()
    if xm is not None and hasattr(xm, "xla_device_hw"):
        try:
            dev = get_xla_device()
            if str(xm.xla_device_hw(dev)).strip().upper() == "TPU":
                return True
        except Exception:
            pass
    return False


def resolve_device(device_spec: str | torch.device) -> torch.device:
    """Resolve `auto`, `cpu`, `cuda[:i]`, `tpu[:i]`, or `xla[:i]` to a concrete `torch.device`."""
    if isinstance(device_spec, torch.device):
        return device_spec
    s = str(device_spec).strip()
    low = s.lower()
    if low == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if is_tpu_available():
            try:
                return get_xla_device()
            except Exception:
                pass
        return torch.device("cpu")
    if low in ("tpu", "xla"):
        return get_xla_device()
    if low.startswith(("tpu:", "xla:")):
        idx_part = low.split(":", 1)[1].strip()
        idx = int(idx_part) if idx_part else None
        return get_xla_device(index=idx)
    return torch.device(s)


def sync_xla(device: torch.device | str | None = None) -> None:
    """Materialize pending TPU/XLA operations on native `torch_tpu` or `torch_xla`."""
    if device is not None and not is_xla_device(device):
        return
    if _has_native_torch_tpu() or (isinstance(device, torch.device) and device.type == "tpu"):
        accel = getattr(torch, "accelerator", None)
        if accel is not None and hasattr(accel, "synchronize"):
            try:
                accel.synchronize()
                return
            except Exception:
                pass
        tpu_mod = getattr(torch, "tpu", None)
        if tpu_mod is not None and hasattr(tpu_mod, "synchronize"):
            try:
                tpu_mod.synchronize()
                return
            except Exception:
                pass
    tx = _import_torch_xla()
    if tx is not None and hasattr(tx, "sync"):
        try:
            tx.sync()
            return
        except Exception:
            pass
    xm = _import_xla_model()
    if xm is not None and hasattr(xm, "mark_step"):
        xm.mark_step()


def normalize_tpu_device_kind(raw: Any) -> tuple[str | None, str | None, str | None]:
    """Normalize a raw TPU model string into `(tpu_device_kind, arch_name, marketing_name)`.

    Strictly rejects URLs, IPs, runtime IDs, paths, and arbitrary unrecognized text.
    """
    if not isinstance(raw, str):
        return (None, None, None)
    cleaned = " ".join(raw.strip().split())
    if not cleaned or len(cleaned) > 64:
        return (None, None, None)
    if any(ch in cleaned for ch in ("/", "\\", ":", "@", "=")):
        return (None, None, None)
    m = _TPU_KIND_RE.match(cleaned)
    if not m:
        return (None, None, None)
    gen = m.group(1).lower()
    variant = (m.group(2) or "").lower()
    cores = m.group(3) or ""

    # Map known Cloud TPU generations cleanly (e.g. v5litepod / TPU v5 lite -> tpu_v5e).
    if gen in ("v5e", "v5lite", "v5litepod") or (gen == "v5" and variant in ("lite", "litepod")):
        gen_canonical = "v5e"
    elif gen in ("v6e", "v6lite", "v6litepod") or (gen == "v6" and variant in ("lite", "litepod")):
        gen_canonical = "v6e"
    elif gen == "v5p":
        gen_canonical = "v5p"
    else:
        gen_canonical = gen

    arch_name = f"tpu_{gen_canonical}"
    kind = f"TPU {gen_canonical}-{cores}" if cores else f"TPU {gen_canonical}"
    marketing = f"Google Cloud TPU {gen_canonical}"
    return (kind, arch_name, marketing)


def get_xla_matmul_precision() -> str | None:
    """Query active TPU/XLA float32 matmul precision (`'default'`, `'high'`, or `'highest'`)."""
    if _has_native_torch_tpu() and hasattr(torch, "get_float32_matmul_precision"):
        try:
            raw = str(torch.get_float32_matmul_precision() or "").strip().lower()
            if raw in _NATIVE_TPU_TO_CANONICAL_PREC:
                return _NATIVE_TPU_TO_CANONICAL_PREC[raw]
        except Exception:
            pass
    tx = _import_torch_xla()
    if tx is not None:
        xlac = getattr(tx, "_XLAC", None)
        if xlac is not None and hasattr(xlac, "_xla_get_mat_mul_precision"):
            try:
                raw = str(xlac._xla_get_mat_mul_precision() or "").strip().lower()
                if raw in TPU_MATMUL_PRECISIONS:
                    return raw
            except Exception:
                pass
    return None


def set_xla_matmul_precision(precision: str) -> bool:
    """Set TPU/XLA float32 matmul precision (`'default'`, `'high'`, or `'highest'`). Returns True if applied."""
    norm = str(precision).strip().lower()
    if norm not in TPU_MATMUL_PRECISIONS:
        raise ValueError(f"Unsupported TPU matmul precision: {precision!r} (expected {TPU_MATMUL_PRECISIONS})")
    if _has_native_torch_tpu() and hasattr(torch, "set_float32_matmul_precision"):
        native_mode = _CANONICAL_TO_NATIVE_TPU_PREC[norm]
        torch.set_float32_matmul_precision(native_mode)
        return True
    tx = _import_torch_xla()
    if tx is None:
        return False
    xlac = getattr(tx, "_XLAC", None)
    if xlac is not None and hasattr(xlac, "_xla_set_mat_mul_precision"):
        xlac._xla_set_mat_mul_precision(norm)
        return True
    return False


def probe_tpu_info(env: Mapping[str, str] | None = None, active_xla: bool = False) -> dict[str, Any]:
    """Collect strictly allowlisted TPU/XLA framework, runtime, and chip metadata."""
    env_map = os.environ if env is None else env
    native_tpu = _has_native_torch_tpu()
    tx = _import_torch_xla()

    torch_tpu_ver = _pkg_version("torch_tpu", "torch-tpu")
    torch_xla_ver: str | None = None
    if tx is not None:
        torch_xla_ver = _sanitize_version(getattr(tx, "__version__", None))
    if torch_xla_ver is None:
        torch_xla_ver = _pkg_version("torch_xla", "torch-xla")

    jax_ver = _pkg_version("jax", "jaxlib")
    libtpu_ver = _pkg_version("libtpu", "libtpu-nightly", "libtpu_nightly")

    pjrt_dev: str | None = None
    raw_pjrt = str(env_map.get("PJRT_DEVICE", "")).strip().lower()
    if raw_pjrt in _PJRT_DEVICES_ALLOWED:
        pjrt_dev = raw_pjrt

    if pjrt_dev is None and native_tpu:
        pjrt_dev = "tpu"

    rt = getattr(tx, "runtime", None) if tx is not None else None
    if pjrt_dev is None and rt is not None and hasattr(rt, "device_type"):
        try:
            rt_dt = str(rt.device_type() or "").strip().lower()
            if rt_dt in _PJRT_DEVICES_ALLOWED:
                pjrt_dev = rt_dt
        except Exception:
            pass

    if pjrt_dev is None and active_xla:
        xm = _import_xla_model()
        if xm is not None and hasattr(xm, "xla_device_hw"):
            try:
                hw = str(xm.xla_device_hw(get_xla_device()) or "").strip().lower()
                if hw in _PJRT_DEVICES_ALLOWED:
                    pjrt_dev = hw
            except Exception:
                pass

    xla_runtime: str | None = f"pjrt:{pjrt_dev}" if pjrt_dev else ("xla" if (tx is not None or native_tpu or active_xla) else None)

    raw_kind_candidates: list[Any] = []
    if native_tpu or (tx is not None and (active_xla or pjrt_dev == "tpu")):
        # Prefer explicit TPU_ACCELERATOR_TYPE (e.g. 'v5e-1') over chip family ('TPU v5e') when available.
        for env_k in ("TPU_ACCELERATOR_TYPE", "TPU_CHIPS_PER_HOST_BOUNDS"):
            v = env_map.get(env_k)
            if v:
                raw_kind_candidates.append(v)
        if native_tpu and hasattr(torch, "tpu") and hasattr(torch.tpu, "get_device_name"):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    raw_kind_candidates.append(torch.tpu.get_device_name(0))
            except Exception:
                pass
        if rt is not None:
            for attr in ("tpu_device_kind", "device_type"):
                fn = getattr(rt, attr, None)
                if callable(fn):
                    try:
                        raw_kind_candidates.append(fn())
                    except Exception:
                        pass
    else:
        v = env_map.get("TPU_ACCELERATOR_TYPE")
        if v:
            raw_kind_candidates.append(v)

    tpu_device_kind: str | None = None
    arch_name: str | None = None
    marketing_name: str | None = None
    for cand in raw_kind_candidates:
        kind, arch, mkt = normalize_tpu_device_kind(cand)
        if kind is not None:
            tpu_device_kind, arch_name, marketing_name = kind, arch, mkt
            break

    # If on TPU without a specific chip model string, probe torch_xla._XLAC metadata fallback safely.
    if (active_xla or pjrt_dev == "tpu") and tpu_device_kind is None:
        xlac = getattr(tx, "_XLAC", None) if tx is not None else None
        if xlac is not None and hasattr(xlac, "_xla_get_device_attributes"):
            try:
                attrs = xlac._xla_get_device_attributes(str(get_xla_device()))
                if isinstance(attrs, Mapping):
                    for k in ("device_kind", "name", "tpu_version"):
                        kind, arch, mkt = normalize_tpu_device_kind(attrs.get(k))
                        if kind is not None:
                            tpu_device_kind, arch_name, marketing_name = kind, arch, mkt
                            break
            except Exception:
                pass

    device_count = 0
    if active_xla or native_tpu or pjrt_dev == "tpu":
        if native_tpu:
            accel = getattr(torch, "accelerator", None)
            if accel is not None and hasattr(accel, "device_count"):
                try:
                    device_count = int(accel.device_count())
                except Exception:
                    pass
        if device_count == 0 and tx is not None and hasattr(tx, "devices"):
            try:
                devs = tx.devices()
                if isinstance(devs, (list, tuple)):
                    device_count = len(devs)
            except Exception:
                pass
        if device_count == 0 and rt is not None and hasattr(rt, "world_size"):
            try:
                device_count = int(rt.world_size())
            except Exception:
                pass
        if device_count == 0:
            xm = _import_xla_model()
            if xm is not None and hasattr(xm, "get_xla_supported_devices"):
                try:
                    device_count = len(xm.get_xla_supported_devices())
                except Exception:
                    pass
        if device_count == 0 and (active_xla or native_tpu):
            device_count = 1

    matmul_prec = get_xla_matmul_precision() if (active_xla or native_tpu or pjrt_dev == "tpu") else None

    return {
        "torch_tpu_version": torch_tpu_ver,
        "torch_xla_version": torch_xla_ver,
        "jax_version": jax_ver,
        "libtpu_version": libtpu_ver,
        "xla_runtime": xla_runtime,
        "pjrt_device": pjrt_dev,
        "tpu_device_kind": tpu_device_kind,
        "arch_name": arch_name,
        "marketing_name": marketing_name,
        "device_count": device_count,
        "xla_matmul_precision": matmul_prec,
    }
