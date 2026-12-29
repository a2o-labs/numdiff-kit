# Copyright 2026 The numdiff-kit Authors
# SPDX-License-Identifier: Apache-2.0

"""Apple Metal / MLX / MPS device detection and strictly allowlisted fingerprinting.

All helpers degrade gracefully on non-macOS hosts or environments without `mlx` / `mlx-lm`.
No hostnames, IP addresses, filesystem paths, UUIDs, serial numbers, or measured performance
metrics are ever emitted.
"""

from __future__ import annotations

import importlib.metadata
import os
import platform
import re
import subprocess
from typing import Any, Mapping

METAL_MATH_MODES: frozenset[str] = frozenset({"safe", "relaxed", "fast"})
METAL_FP_FUNCTIONS: frozenset[str] = frozenset({"precise", "fast"})

_METAL_LANG_RE = re.compile(r"^metal[0-9]+\.[0-9]+$")
_APPLE_SILICON_FAMILY_RE = re.compile(r"^Apple M[1-9][0-9]?(?: (?:Pro|Max|Ultra))?$")
_MLX_ARCH_RE = re.compile(r"^applegpu_g[0-9]{2}[a-z0-9]{0,4}$")
_DISABLE_COMPILE_ZERO_VALUES: frozenset[str] = frozenset({"", "0", "false", "no", "off"})


def _import_mlx() -> Any | None:
    """Lazily import `mlx.core`, returning `None` if unavailable."""
    try:
        import mlx.core as mx  # type: ignore[import-not-found]

        return mx
    except Exception:
        return None


def _system() -> str:
    """Return `platform.system()` (module-level helper for test injection)."""
    return platform.system()


def _run_sysctl(key: str, timeout: float = 3.0) -> str | None:
    """Read a single `sysctl -n <key>` value, returning `None` on failure."""
    try:
        proc = subprocess.run(
            ["sysctl", "-n", key],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if proc.returncode != 0:
            return None
        out = (proc.stdout or "").strip()
        return out or None
    except Exception:
        return None


def _pkg_version(*dist_names: str) -> str | None:
    from .fingerprint import _sanitize_version_token

    for dist in dist_names:
        try:
            ver = importlib.metadata.version(dist)
            safe = _sanitize_version_token(ver)
            if safe:
                return safe
        except Exception:
            continue
    return None


def _sanitize_apple_silicon_family(raw: Any) -> str | None:
    if not isinstance(raw, str):
        return None
    cleaned = " ".join(raw.strip().split())
    if not cleaned:
        return None
    m = _APPLE_SILICON_FAMILY_RE.match(cleaned)
    return m.group(0) if m else None


def normalize_apple_arch_name(family: str | None) -> str | None:
    """Convert an allowlisted family like `'Apple M4'` into `'apple_m4'`."""
    safe = _sanitize_apple_silicon_family(family)
    if safe is None:
        return None
    return safe.lower().replace(" ", "_")


def _bytes_to_static_gib(raw: Any) -> float | None:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    if raw <= 0:
        return None
    gib = round(float(raw) / float(1024**3), 2)
    if not (0.0 < gib <= 4096.0):
        return None
    return gib


def _detect_mlx_default_device(mx: Any) -> str | None:
    if mx is None or not hasattr(mx, "default_device"):
        return None
    try:
        dev_str = str(mx.default_device()).strip().lower()
    except Exception:
        return None
    if "gpu" in dev_str or "metal" in dev_str:
        return "gpu"
    if "cpu" in dev_str:
        return "cpu"
    return None


def _read_mlx_device_info(mx: Any) -> Mapping[str, Any] | None:
    if mx is None:
        return None
    metal_mod = getattr(mx, "metal", None)
    # Prefer top-level mx.device_info() (mlx >= 0.33.0); mx.metal.device_info() is deprecated.
    for reader in (getattr(mx, "device_info", None), getattr(metal_mod, "device_info", None)):
        if not callable(reader):
            continue
        try:
            info = reader()
        except Exception:
            continue
        if isinstance(info, Mapping):
            return info
    return None


def is_mlx_metal_available(env: Mapping[str, str] | None = None) -> bool:
    """Return `True` when `mlx.core.metal.is_available()` reports an active Metal device."""
    del env
    if _system() != "Darwin":
        return False
    mx = _import_mlx()
    if mx is None:
        return False
    metal_mod = getattr(mx, "metal", None)
    if metal_mod is None or not hasattr(metal_mod, "is_available"):
        return False
    try:
        return bool(metal_mod.is_available())
    except Exception:
        return False


def _probe_wired_limit_modified(mx: Any, dev_info: Mapping[str, Any] | None) -> bool | None:
    if mx is None or not dev_info:
        return None
    metal_mod = getattr(mx, "metal", None)
    if metal_mod is None:
        return None
    default_ws = dev_info.get("max_recommended_working_set_size")
    if isinstance(default_ws, bool) or not isinstance(default_ws, int) or default_ws <= 0:
        return None
    getter = getattr(metal_mod, "get_wired_limit", None)
    if callable(getter):
        try:
            cur = getter()
            if isinstance(cur, bool) or not isinstance(cur, int) or cur <= 0:
                return None
            return cur != default_ws
        except Exception:
            return None
    return None


def _sanitize_mlx_architecture(raw: Any) -> str | None:
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip().lower()
    if not cleaned:
        return None
    m = _MLX_ARCH_RE.match(cleaned)
    return m.group(0) if m else None


def is_mlx_nax_available(mx: Any | None = None) -> bool | None:
    """Directly query ``mx.metal.is_nax_available()`` (returns ``None`` if unavailable)."""
    mod = _import_mlx() if mx is None else mx
    if mod is None:
        return None
    metal_mod = getattr(mod, "metal", None)
    fn = getattr(metal_mod, "is_nax_available", None) if metal_mod is not None else None
    if not callable(fn):
        return None
    try:
        return bool(fn())
    except Exception:
        return None


def probe_metal_info(
    env: Mapping[str, str] | None = None,
    active: bool = False,
) -> dict[str, Any]:
    """Collect the allowlisted Apple Metal / MLX / MPS fingerprint fields."""
    del active
    from .fingerprint import _normalize_enum_env, _sanitize_version_token

    env_map: Mapping[str, str] = os.environ if env is None else env
    is_darwin = _system() == "Darwin"

    mx = _import_mlx()
    mlx_ver: str | None = None
    if mx is not None:
        mlx_ver = _sanitize_version_token(getattr(mx, "__version__", None))
    if mlx_ver is None:
        mlx_ver = _pkg_version("mlx")
    mlx_lm_ver = _pkg_version("mlx-lm", "mlx_lm")

    raw_lang = env_map.get("NUMDIFF_METAL_LANGUAGE_VERSION")
    metal_lang_ver: str | None = None
    if isinstance(raw_lang, str):
        cleaned_lang = raw_lang.strip().lower()
        if _METAL_LANG_RE.match(cleaned_lang):
            metal_lang_ver = cleaned_lang

    mlx_default_dev = _detect_mlx_default_device(mx)
    mlx_is_nax = is_mlx_nax_available(mx)
    mlx_metal_fast_math = _normalize_enum_env(
        env_map, "MLX_METAL_FAST_MATH", {"0", "1", "true", "false"}, case_fold=True
    )
    mps_fallback_enabled = _normalize_enum_env(
        env_map, "PYTORCH_ENABLE_MPS_FALLBACK", {"0", "1"}, case_fold=True
    )
    # MLX checks `std::getenv("MLX_DISABLE_COMPILE") != nullptr`; NEVER use `_normalize_enum_env`!
    mlx_disable_compile_present = "MLX_DISABLE_COMPILE" in env_map
    raw_dc = env_map.get("MLX_DISABLE_COMPILE")
    mlx_disable_compile_zero_trap = bool(
        mlx_disable_compile_present
        and str("" if raw_dc is None else raw_dc).strip().lower() in _DISABLE_COMPILE_ZERO_VALUES
    )
    mlx_enable_tf32 = _normalize_enum_env(env_map, "MLX_ENABLE_TF32", {"0", "1"}, case_fold=True)
    mlx_enable_int8_qmm = _normalize_enum_env(env_map, "MLX_ENABLE_INT8_QMM", {"0", "1"}, case_fold=True)
    mlx_compile_recompute = _normalize_enum_env(env_map, "MLX_COMPILE_RECOMPUTE", {"0", "1"}, case_fold=True)
    mlx_metal_fast_synch = _normalize_enum_env(env_map, "MLX_METAL_FAST_SYNCH", {"0", "1"}, case_fold=True)

    if not is_darwin:
        return {
            "mlx_version": mlx_ver,
            "mlx_lm_version": mlx_lm_ver,
            "metal_language_version": metal_lang_ver,
            "metal_math_mode": None,
            "metal_fp_functions": None,
            "macos_version": None,
            "apple_silicon_family": None,
            "mlx_architecture": None,
            "mlx_is_nax_available": mlx_is_nax,
            "unified_memory_gib": None,
            "max_recommended_working_set_gib": None,
            "wired_limit_modified": None,
            "mlx_default_device": mlx_default_dev,
            "mlx_metal_fast_math": mlx_metal_fast_math,
            "mlx_disable_compile_present": mlx_disable_compile_present,
            "mlx_disable_compile_zero_trap": mlx_disable_compile_zero_trap,
            "mlx_enable_tf32": mlx_enable_tf32,
            "mlx_enable_int8_qmm": mlx_enable_int8_qmm,
            "mlx_compile_recompute": mlx_compile_recompute,
            "mlx_metal_fast_synch": mlx_metal_fast_synch,
            "mps_fallback_enabled": mps_fallback_enabled,
        }

    # On macOS, never fabricate "safe" or "precise" without explicit controlled proof.
    raw_mm = env_map.get("NUMDIFF_METAL_MATH_MODE")
    metal_math_mode = (
        raw_mm.strip().lower()
        if isinstance(raw_mm, str) and raw_mm.strip().lower() in METAL_MATH_MODES
        else "unknown"
    )
    raw_fp = env_map.get("NUMDIFF_METAL_FP_FUNCTIONS")
    metal_fp_functions = (
        raw_fp.strip().lower()
        if isinstance(raw_fp, str) and raw_fp.strip().lower() in METAL_FP_FUNCTIONS
        else "unknown"
    )

    macos_ver = _sanitize_version_token(platform.mac_ver()[0])

    dev_info = _read_mlx_device_info(mx)
    family: str | None = None
    mlx_arch: str | None = None
    if dev_info is not None:
        family = _sanitize_apple_silicon_family(dev_info.get("device_name"))
        mlx_arch = _sanitize_mlx_architecture(dev_info.get("architecture"))
    if family is None:
        family = _sanitize_apple_silicon_family(_run_sysctl("machdep.cpu.brand_string"))

    unified_gib: float | None = None
    if dev_info is not None:
        unified_gib = _bytes_to_static_gib(dev_info.get("memory_size"))
    if unified_gib is None:
        raw_mem = _run_sysctl("hw.memsize")
        if raw_mem is not None and raw_mem.isdigit():
            unified_gib = _bytes_to_static_gib(int(raw_mem))

    ws_gib: float | None = None
    if dev_info is not None:
        ws_gib = _bytes_to_static_gib(dev_info.get("max_recommended_working_set_size"))

    wired_mod = _probe_wired_limit_modified(mx, dev_info)

    return {
        "mlx_version": mlx_ver,
        "mlx_lm_version": mlx_lm_ver,
        "metal_language_version": metal_lang_ver,
        "metal_math_mode": metal_math_mode,
        "metal_fp_functions": metal_fp_functions,
        "macos_version": macos_ver,
        "apple_silicon_family": family,
        "mlx_architecture": mlx_arch,
        "mlx_is_nax_available": mlx_is_nax,
        "unified_memory_gib": unified_gib,
        "max_recommended_working_set_gib": ws_gib,
        "wired_limit_modified": wired_mod,
        "mlx_default_device": mlx_default_dev,
        "mlx_metal_fast_math": mlx_metal_fast_math,
        "mlx_disable_compile_present": mlx_disable_compile_present,
        "mlx_disable_compile_zero_trap": mlx_disable_compile_zero_trap,
        "mlx_enable_tf32": mlx_enable_tf32,
        "mlx_enable_int8_qmm": mlx_enable_int8_qmm,
        "mlx_compile_recompute": mlx_compile_recompute,
        "mlx_metal_fast_synch": mlx_metal_fast_synch,
        "mps_fallback_enabled": mps_fallback_enabled,
    }
