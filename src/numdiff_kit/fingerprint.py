# Copyright 2026 The numdiff-kit Authors
# SPDX-License-Identifier: Apache-2.0

"""Allowlist-only runtime environment fingerprinter.

Captures driver, CUDA or ROCm/HIP runtime, cuDNN or MIOpen, NCCL or RCCL,
accelerator architecture name, topology category, framework versions, and
deterministic switch settings. Uses sysfs fallbacks on AMD hosts so that
architecture, driver, and DRM device IDs are reported even when rocm-smi is
unavailable.

Never emits hostnames, IP addresses, usernames, home directory paths,
serial numbers, device UUIDs, machine IDs, account names, or measured
performance numbers.
"""

from __future__ import annotations

import contextlib
import ctypes
import glob
import importlib.metadata
import json
import os
import math
import platform
import re
import subprocess
import warnings
from typing import Any, Mapping

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - optional for torchless Apple Metal/MLX hosts
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

from .metal import is_mlx_metal_available, normalize_apple_arch_name, probe_metal_info
from .tpu import is_xla_device, probe_tpu_info, resolve_device

FINGERPRINT_SCHEMA_VERSION = "numdiff-kit.fingerprint.v1"

ALLOWED_SCHEMA: dict[str, set[str]] = {
    "root": {
        "schema_version",
        "run_device",
        "framework",
        "runtime",
        "accelerator",
        "topology",
        "cpu",
        "determinism_switches",
    },
    "framework": {
        "python_version",
        "torch_version",
        "torch_git_version",
        "torch_tpu_version",
        "torch_xla_version",
        "jax_version",
        "mlx_version",
        "mlx_lm_version",
    },
    "runtime": {
        "backend",
        "driver_version",
        "cuda_runtime",
        "hip_runtime",
        "xla_runtime",
        "libtpu_version",
        "cudnn_version",
        "cublas_version",
        "miopen_version",
        "nccl_version",
        "rccl_version",
        "metal_language_version",
        "metal_math_mode",
        "metal_fp_functions",
        "macos_version",
    },
    "accelerator": {
        "device_type",
        "device_count",
        "arch_name",
        "marketing_name",
        "compute_capability",
        "tpu_device_kind",
        "drm_vendor_device",
        "sysfs_telemetry_available",
        "apple_silicon_family",
        "mlx_architecture",
        "mlx_is_nax_available",
        "unified_memory_gib",
        "max_recommended_working_set_gib",
        "wired_limit_modified",
    },
    "topology": {
        "category",
    },
    "cpu": {
        "arch",
        "logical_cpus",
        "torch_num_threads",
        "mkldnn_available",
        "mkl_available",
    },
    "determinism_switches": {
        "torch_deterministic_algorithms",
        "torch_deterministic_fill_uninitialized_memory",
        "cublas_workspace_config",
        "cudnn_deterministic",
        "cudnn_benchmark",
        "cuda_matmul_allow_tf32",
        "cudnn_allow_tf32",
        "float32_matmul_precision",
        "preferred_blas_library",
        "sdpa_backends_available",
        "fp16_reduced_precision_reduction",
        "bf16_reduced_precision_reduction",
        "vllm_batch_invariant",
        "sglang_deterministic",
        "tokenizers_parallelism",
        "xla_matmul_precision",
        "xla_use_bf16",
        "xla_downcast_bf16",
        "xla_ir_debug",
        "xla_hlo_debug",
        "xla_tpu_spmd_enabled",
        "mlx_default_device",
        "mlx_metal_fast_math",
        "mlx_disable_compile_present",
        "mlx_disable_compile_zero_trap",
        "mlx_enable_tf32",
        "mlx_enable_int8_qmm",
        "mlx_compile_recompute",
        "mlx_metal_fast_synch",
        "mps_fallback_enabled",
    },
}

LEGACY_OPTIONAL_SCHEMA: dict[str, set[str]] = {
    "framework": {
        "torch_tpu_version",
        "torch_xla_version",
        "jax_version",
        "mlx_version",
        "mlx_lm_version",
    },
    "runtime": {
        "cublas_version",
        "xla_runtime",
        "libtpu_version",
        "metal_language_version",
        "metal_math_mode",
        "metal_fp_functions",
        "macos_version",
    },
    "accelerator": {
        "tpu_device_kind",
        "apple_silicon_family",
        "mlx_architecture",
        "mlx_is_nax_available",
        "unified_memory_gib",
        "max_recommended_working_set_gib",
        "wired_limit_modified",
    },
    "determinism_switches": {
        "float32_matmul_precision",
        "preferred_blas_library",
        "sdpa_backends_available",
        "xla_matmul_precision",
        "xla_use_bf16",
        "xla_downcast_bf16",
        "xla_ir_debug",
        "xla_hlo_debug",
        "xla_tpu_spmd_enabled",
        "mlx_default_device",
        "mlx_metal_fast_math",
        "mlx_disable_compile_present",
        "mlx_disable_compile_zero_trap",
        "mlx_enable_tf32",
        "mlx_enable_int8_qmm",
        "mlx_compile_recompute",
        "mlx_metal_fast_synch",
        "mps_fallback_enabled",
    },
}

_STATIC_CAPACITY_FLOAT_FIELDS: frozenset[str] = frozenset(
    {
        "accelerator.unified_memory_gib",
        "accelerator.max_recommended_working_set_gib",
    }
)

_FORBIDDEN_VALUE_PATTERNS: tuple[re.Pattern[str], ...] = (
    # IPv4 (4-part dotted decimal; version strings are stored in dedicated version fields,
    # so we check IPv4/IPv6/paths/UUIDs/BDFs/emails/URLs/Colab tokens & runtime IDs on all string values)
    re.compile(r"/" + r"ho" + r"me/[A-Za-z0-9._-]+"),
    re.compile(r"/" + r"Us" + r"ers/[A-Za-z0-9._-]+"),
    re.compile(r"/" + r"ro" + r"ot/[A-Za-z0-9._-]+"),
    re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+"),
    re.compile(r"\bGPU-[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-"),
    re.compile(r"\bGPU-[0-9A-Fa-f]{16}\b"),
    re.compile(
        r"\b[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}\b"
    ),
    re.compile(r"\b[0-9A-Fa-f]{4}:[0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}\.[0-7]\b"),
    re.compile(r"(?<![0-9A-Fa-f:])(?:[0-9A-Fa-f]{1,4}:){7}[0-9A-Fa-f]{1,4}(?![0-9A-Fa-f:])"),
    re.compile(r"https?://", flags=re.IGNORECASE),
    re.compile(r"googleusercontent\.com|colaboratory\.googleapis\.com", flags=re.IGNORECASE),
    re.compile(r"\bruntimes/[A-Za-z0-9._-]+"),
    re.compile(
        r"\b(?:Bearer\s+[A-Za-z0-9._~+/-]+|ya29\.[A-Za-z0-9._-]+|X-Colab-Runtime-Proxy-Token)\b",
        flags=re.IGNORECASE,
    ),
)

_ROCM_ARCH_BASE_RE = re.compile(r"^(gfx[0-9a-zA-Z_]+)(?::[A-Za-z0-9_+:=-]+)?$")
_VERSION_TOKEN_RE = re.compile(r"^[0-9]+(?:\.[0-9]+){1,3}(?:[-+][0-9A-Za-z._-]+)?$")
_IPV4_VALUE_RE = re.compile(
    r"(?<![\d.])(?:25[0-5]|2[0-4]\d|1?\d?\d)(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){3}(?![\d.])"
)
_SERIAL_HEX_RE = re.compile(r"\b(?:0x)?[0-9A-Fa-f]{12,}\b")


def _normalize_rocm_arch_name(raw: Any) -> str | None:
    """Normalize a ROCm ISA target such as 'gfx942:sramecc+:xnack-' to 'gfx942'."""
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    m = _ROCM_ARCH_BASE_RE.match(cleaned)
    return m.group(1) if m else None


def _sanitize_version_token(raw: Any) -> str | None:
    """Return a clean version string only when it matches a strict version-token shape."""
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    if not cleaned or not _VERSION_TOKEN_RE.match(cleaned):
        return None
    for rx in _FORBIDDEN_VALUE_PATTERNS:
        if rx.search(cleaned):
            return None
    return cleaned


def _sanitize_amd_marketing_name(raw: Any) -> str | None:
    """Accept a human-readable AMD product name only if free of paths, UUIDs, BDFs, IPs, and serials."""
    if not isinstance(raw, str):
        return None
    cleaned = " ".join(raw.strip().split())
    if not cleaned or len(cleaned) > 120:
        return None
    if _normalize_rocm_arch_name(cleaned) is not None:
        return None
    if cleaned.lower() in {"n/a", "na", "none", "unknown", "null"}:
        return None
    if "/" in cleaned or "\\" in cleaned:
        return None
    for rx in _FORBIDDEN_VALUE_PATTERNS:
        if rx.search(cleaned):
            return None
    if _IPV4_VALUE_RE.search(cleaned) or _SERIAL_HEX_RE.search(cleaned):
        return None
    return cleaned


def _probe_amd_smi() -> dict[str, Any]:
    """Read-only amd-smi fallback returning strictly allowlisted arch, marketing name, and versions."""
    arch_name: str | None = None
    marketing_name: str | None = None
    driver_version: str | None = None
    rocm_version: str | None = None
    device_count = 0

    static_out = _run_cmd(["amd-smi", "static", "--json"])
    if static_out:
        try:
            payload = json.loads(static_out)
        except (ValueError, TypeError):
            payload = None

        gpu_entries: list[Mapping[str, Any]] = []
        if isinstance(payload, list):
            gpu_entries = [item for item in payload if isinstance(item, Mapping)]
        elif isinstance(payload, Mapping):
            gpu_data = payload.get("gpu_data")
            if isinstance(gpu_data, list):
                gpu_entries = [item for item in gpu_data if isinstance(item, Mapping)]
            else:
                gpu_entries = [payload]

        device_count = len(gpu_entries)
        for entry in gpu_entries:
            asic = entry.get("asic") if isinstance(entry.get("asic"), Mapping) else {}
            driver = entry.get("driver") if isinstance(entry.get("driver"), Mapping) else {}

            if arch_name is None:
                for cand in (
                    asic.get("target_graphics_version"),
                    asic.get("gfx_version"),
                    entry.get("target_graphics_version"),
                    entry.get("gfx_version"),
                ):
                    norm = _normalize_rocm_arch_name(cand)
                    if norm:
                        arch_name = norm
                        break

            if marketing_name is None:
                for cand in (
                    asic.get("market_name"),
                    asic.get("marketing_name"),
                    entry.get("market_name"),
                    entry.get("marketing_name"),
                ):
                    safe_name = _sanitize_amd_marketing_name(cand)
                    if safe_name:
                        marketing_name = safe_name
                        break

            if driver_version is None:
                for cand in (
                    driver.get("version"),
                    entry.get("driver_version"),
                ):
                    safe_drv = _sanitize_version_token(cand)
                    if safe_drv:
                        driver_version = safe_drv
                        break

    if driver_version is None or rocm_version is None:
        ver_json_out = _run_cmd(["amd-smi", "version", "--json"])
        if ver_json_out:
            try:
                ver_payload = json.loads(ver_json_out)
            except (ValueError, TypeError):
                ver_payload = None
            records: list[Mapping[str, Any]] = []
            if isinstance(ver_payload, list):
                records = [r for r in ver_payload if isinstance(r, Mapping)]
            elif isinstance(ver_payload, Mapping):
                records = [ver_payload]
            for rec in records:
                if driver_version is None:
                    for key in ("amdgpu_version", "driver_version"):
                        safe_drv = _sanitize_version_token(rec.get(key))
                        if safe_drv:
                            driver_version = safe_drv
                            break
                if rocm_version is None:
                    for key in ("rocm_version", "rocm"):
                        safe_rocm = _sanitize_version_token(rec.get(key))
                        if safe_rocm:
                            rocm_version = safe_rocm
                            break

    if driver_version is None or rocm_version is None:
        ver_txt = _run_cmd(["amd-smi", "version"])
        if ver_txt:
            for line in ver_txt.splitlines():
                if driver_version is None:
                    m_drv = re.search(
                        r"AMDGPU\s+version:\s*([0-9]+(?:\.[0-9]+){1,3}(?:[-+][0-9A-Za-z._-]+)?)",
                        line,
                        flags=re.IGNORECASE,
                    )
                    if m_drv:
                        driver_version = _sanitize_version_token(m_drv.group(1))
                if rocm_version is None:
                    m_rocm = re.search(
                        r"ROCm\s+version:\s*([0-9]+(?:\.[0-9]+){1,3}(?:[-+][0-9A-Za-z._-]+)?)",
                        line,
                        flags=re.IGNORECASE,
                    )
                    if m_rocm:
                        rocm_version = _sanitize_version_token(m_rocm.group(1))

    return {
        "arch_name": arch_name,
        "marketing_name": marketing_name,
        "driver_version": driver_version,
        "rocm_version": rocm_version,
        "device_count": device_count,
    }


def _read_first_line(path: str) -> str | None:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            line = f.readline().strip()
            return line if line else None
    except OSError:
        return None


def _run_cmd(args: list[str], timeout: float = 3.0) -> str:
    try:
        out = subprocess.check_output(
            args,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=timeout,
        )
        return out
    except (OSError, subprocess.SubprocessError):
        return ""


def _normalize_enum_env(
    env: Mapping[str, str],
    key: str,
    allowed_literals: set[str],
    case_fold: bool = False,
) -> str:
    raw = env.get(key)
    if raw is None or raw == "":
        return "unset"
    check_val = raw.strip().lower() if case_fold else raw.strip()
    if check_val in allowed_literals:
        return check_val
    return "custom_set"


def _probe_amd_sysfs() -> dict[str, Any]:
    """Read-only AMD GPU discovery via sysfs, /opt/rocm, rocminfo, and amd-smi fallback."""
    drm_ids: list[str] = []
    sysfs_telemetry = False
    drm_patterns = ("/sys/class/drm/card*/device", "/sys/class/drm/renderD*/device")
    for pat in drm_patterns:
        for dev_dir in sorted(glob.glob(pat)):
            vendor = _read_first_line(os.path.join(dev_dir, "vendor"))
            device = _read_first_line(os.path.join(dev_dir, "device"))
            if vendor and device and vendor.lower() == "0x1002":
                pair = f"{vendor.lower()}:{device.lower()}"
                drm_ids.append(pair)
                if os.path.isfile(os.path.join(dev_dir, "gpu_busy_percent")) and os.path.isfile(
                    os.path.join(dev_dir, "mem_info_vram_used")
                ):
                    sysfs_telemetry = True
        if drm_ids:
            break

    amdgpu_ver = _read_first_line("/sys/module/amdgpu/version")
    if not amdgpu_ver and os.path.isdir("/sys/module/amdgpu"):
        km = re.match(r"^([0-9]+\.[0-9]+(?:\.[0-9]+)?)", platform.release())
        if km:
            amdgpu_ver = f"in-tree-{km.group(1)}"
    rocm_ver = _read_first_line("/opt/rocm/.info/version") or _read_first_line(
        "/opt/rocm/.info/version-rocm"
    )

    arch_name: str | None = None
    marketing_name: str | None = None
    gpu_agent_count = 0
    rocminfo_out = _run_cmd(["rocminfo"])
    if rocminfo_out:
        in_gpu_agent = False
        for line in rocminfo_out.splitlines():
            s = line.strip()
            if s.startswith("Name:"):
                candidate = s.split(":", 1)[1].strip()
                norm_arch = _normalize_rocm_arch_name(candidate)
                if norm_arch is not None:
                    gpu_agent_count += 1
                    if arch_name is None:
                        arch_name = norm_arch
                    in_gpu_agent = True
                else:
                    in_gpu_agent = False
            elif s.startswith("Marketing Name:") and in_gpu_agent and marketing_name is None:
                val = _sanitize_amd_marketing_name(s.split(":", 1)[1].strip())
                if val is not None:
                    marketing_name = val

    # Read-only amd-smi fallback strictly for missing allowlisted fields (no UUID/BDF/serial).
    if arch_name is None or marketing_name is None or amdgpu_ver is None or rocm_ver is None:
        smi = _probe_amd_smi()
        if arch_name is None and smi["arch_name"]:
            arch_name = smi["arch_name"]
        if marketing_name is None and smi["marketing_name"]:
            marketing_name = smi["marketing_name"]
        if amdgpu_ver is None and smi["driver_version"]:
            amdgpu_ver = smi["driver_version"]
        if rocm_ver is None and smi["rocm_version"]:
            rocm_ver = smi["rocm_version"]
        if gpu_agent_count == 0 and smi["device_count"]:
            gpu_agent_count = int(smi["device_count"])

    return {
        "drm_vendor_device": drm_ids,
        "sysfs_telemetry_available": sysfs_telemetry,
        "amdgpu_driver_version": amdgpu_ver,
        "rocm_info_version": rocm_ver,
        "arch_name": arch_name,
        "marketing_name": marketing_name,
        "device_count": max(len(drm_ids), gpu_agent_count),
    }


def _probe_nvidia_info() -> dict[str, Any]:
    """Read-only NVIDIA discovery via /proc/driver/nvidia/version and nvidia-smi (no UUID/serial)."""
    driver_ver: str | None = None
    proc_ver = _read_first_line("/proc/driver/nvidia/version")
    if proc_ver:
        m = re.search(r"\b([0-9]{3}\.[0-9]+(?:\.[0-9]+)?)\b", proc_ver)
        if m:
            driver_ver = m.group(1)

    marketing_name: str | None = None
    compute_cap: str | None = None
    arch_name: str | None = None
    dev_count = 0

    smi_out = _run_cmd(["nvidia-smi", "--query-gpu=name,compute_cap,driver_version", "--format=csv,noheader"])
    if smi_out:
        lines = [ln.strip() for ln in smi_out.splitlines() if ln.strip()]
        dev_count = len(lines)
        if lines:
            parts = [p.strip() for p in lines[0].split(",")]
            if len(parts) >= 1 and parts[0]:
                marketing_name = parts[0]
            if len(parts) >= 2 and re.match(r"^[0-9]+\.[0-9]+$", parts[1]):
                compute_cap = parts[1]
                arch_name = "sm_" + parts[1].replace(".", "")
            if len(parts) >= 3 and not driver_ver and re.match(r"^[0-9]+\.[0-9]+(?:\.[0-9]+)?$", parts[2]):
                driver_ver = parts[2]

    if not driver_ver:
        smi_drv = _run_cmd(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
        if smi_drv:
            first = smi_drv.splitlines()[0].strip()
            if re.match(r"^[0-9]+\.[0-9]+(?:\.[0-9]+)?$", first):
                driver_ver = first

    return {
        "driver_version": driver_ver,
        "marketing_name": marketing_name,
        "compute_capability": compute_cap,
        "arch_name": arch_name,
        "device_count": dev_count,
    }


def _probe_cublas_version(is_rocm: bool) -> str | None:
    """Query cuBLAS library version via cublasGetProperty or package metadata (None on ROCm/CPU)."""
    if is_rocm:
        return None
    for lib_name in ("libcublas.so.13", "libcublas.so.12", "libcublas.so.11", "libcublas.so"):
        try:
            lib = ctypes.CDLL(lib_name)
            get_prop = getattr(lib, "cublasGetProperty", None)
            if get_prop is not None:
                major = ctypes.c_int()
                minor = ctypes.c_int()
                patch = ctypes.c_int()
                rc0 = get_prop(0, ctypes.byref(major))
                rc1 = get_prop(1, ctypes.byref(minor))
                rc2 = get_prop(2, ctypes.byref(patch))
                if rc0 == 0 and rc1 == 0 and rc2 == 0:
                    return f"{major.value}.{minor.value}.{patch.value}"
        except Exception:
            continue
    for dist_name in ("nvidia-cublas-cu13", "nvidia-cublas-cu12", "nvidia-cublas-cu11"):
        try:
            ver = importlib.metadata.version(dist_name)
            if ver:
                return str(ver)
        except Exception:
            continue
    return None


@contextlib.contextmanager
def _single_sdpa_backend_ctx(backend_name: str):
    """Context manager forcing a single SDPA backend ('math', 'flash', 'efficient', 'cudnn')."""
    if hasattr(torch.nn, "attention") and hasattr(torch.nn.attention, "sdpa_kernel"):
        sdp_enum = torch.nn.attention.SDPBackend
        mapping = {
            "math": getattr(sdp_enum, "MATH", None),
            "flash": getattr(sdp_enum, "FLASH_ATTENTION", None),
            "efficient": getattr(sdp_enum, "EFFICIENT_ATTENTION", None),
            "cudnn": getattr(sdp_enum, "CUDNN_ATTENTION", None),
        }
        member = mapping.get(backend_name)
        if member is None:
            raise RuntimeError(f"Unsupported SDPA backend: {backend_name}")
        with torch.nn.attention.sdpa_kernel(member):
            yield
        return

    if hasattr(torch.backends.cuda, "sdp_kernel"):
        if backend_name == "cudnn":
            raise RuntimeError("cuDNN SDPA backend not supported via legacy sdp_kernel")
        kwargs = {
            "enable_math": backend_name == "math",
            "enable_flash": backend_name == "flash",
            "enable_mem_efficient": backend_name == "efficient",
        }
        with torch.backends.cuda.sdp_kernel(**kwargs):
            yield
        return

    raise RuntimeError("No SDPA kernel selector available in this PyTorch build")


def probe_sdpa_backends(
    dev_type: str,
    dtype: torch.dtype | None = None,
) -> list[str]:
    """Return the list of SDPA backends ('math', 'flash', 'efficient', 'cudnn') usable on `dev_type`."""
    if dev_type != "cuda" or not torch.cuda.is_available() or torch.cuda.device_count() <= 0:
        return ["math"]

    dtypes_to_try = [dtype] if dtype is not None else [torch.bfloat16, torch.float16, torch.float32]
    available: list[str] = []
    for cand in ("math", "flash", "efficient", "cudnn"):
        ok = False
        for dt in dtypes_to_try:
            try:
                q = torch.zeros((1, 2, 16, 64), device="cuda", dtype=dt)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    with _single_sdpa_backend_ctx(cand):
                        _ = F.scaled_dot_product_attention(q, q, q, is_causal=True)
                ok = True
                break
            except Exception:
                continue
        if ok:
            available.append(cand)
    return available if available else ["math"]


def _get_preferred_blas_library(is_rocm: bool, env_map: Mapping[str, str]) -> str | None:
    """Return the normalized preferred BLAS library identifier."""
    if is_rocm:
        hip_pref = _normalize_enum_env(env_map, "TORCH_BLAS_PREFER_HIPBLASLT", {"0", "1"})
        if hip_pref == "1":
            return "hipblaslt"
        if hip_pref == "0":
            return "hipblas"
    env_pref = _normalize_enum_env(env_map, "TORCH_BLAS_PREFER_CUBLASLT", {"0", "1"})
    if env_pref == "1":
        return "hipblaslt" if is_rocm else "cublaslt"
    if env_pref == "0":
        return "hipblas" if is_rocm else "cublas"
    if hasattr(torch.backends.cuda, "preferred_blas_library"):
        try:
            cur = torch.backends.cuda.preferred_blas_library()
            name = getattr(cur, "name", str(cur)).strip().lower()
            if name.endswith("hipblaslt"):
                return "hipblaslt"
            if name.endswith("hipblas"):
                return "hipblas"
            if name.endswith("cublaslt"):
                return "hipblaslt" if is_rocm else "cublaslt"
            if name.endswith("cublas"):
                return "hipblas" if is_rocm else "cublas"
            if name.endswith("ck"):
                return "ck"
            if name.endswith("default"):
                return "default"
        except Exception:
            pass
    return "default"


def _nccl_or_rccl_version(is_rocm: bool) -> tuple[str | None, str | None]:
    try:
        if hasattr(torch.cuda, "nccl") and hasattr(torch.cuda.nccl, "version"):
            v = torch.cuda.nccl.version()
            ver_str = ".".join(str(x) for x in v) if isinstance(v, (tuple, list)) else str(v)
            return (None, ver_str) if is_rocm else (ver_str, None)
    except Exception:
        pass
    return (None, None)


def _infer_topology_category(backend: str, device_count: int) -> str:
    if backend == "cpu" or device_count <= 0:
        return "cpu_only"
    if device_count == 1:
        return "single_accelerator"
    if backend in ("xla", "torch_tpu"):
        return "multi_accelerator_ici"
    if backend == "rocm":
        for pat in (
            "/sys/class/drm/card*/device/xgmi_physical_id",
            "/sys/class/drm/renderD*/device/xgmi_physical_id",
        ):
            for xgmi_dir in glob.glob(pat):
                if _read_first_line(xgmi_dir) is not None:
                    return "multi_accelerator_xgmi"
        return "multi_accelerator_pcie"
    smi_topo = _run_cmd(["nvidia-smi", "topo", "-m"])
    if "NV" in smi_topo:
        return "multi_accelerator_nvlink"
    return "multi_accelerator_pcie"


def _is_torch_mps_available() -> bool:
    if torch is None:
        return False
    mps = getattr(getattr(torch, "backends", None), "mps", None)
    if mps is None or not hasattr(mps, "is_available"):
        return False
    try:
        return bool(mps.is_available())
    except Exception:
        return False


def _collect_fingerprint_torchless(
    device_name: str,
    env_map: Mapping[str, str],
) -> dict[str, Any]:
    """Build a complete schema-valid fingerprint without importing PyTorch."""
    metal_info = probe_metal_info(env=env_map, active=(device_name in ("metal", "mlx")))
    is_metal_req = device_name in ("metal", "mlx")

    if is_metal_req:
        run_dev = device_name
        backend = "metal_mlx"
        dev_type = "metal"
        dev_count = 1 if is_mlx_metal_available(env=env_map) else 0
        family = metal_info["apple_silicon_family"]
        arch_name = normalize_apple_arch_name(family)
        marketing_name = family
    else:
        run_dev = "cpu"
        backend = "cpu"
        dev_type = "cpu"
        dev_count = 0
        arch_name = None
        marketing_name = None

    sglang_val = _normalize_enum_env(
        env_map, "SGLANG_DETERMINISTIC", {"0", "1", "true", "false"}, case_fold=True
    )
    if sglang_val == "unset":
        sglang_val = _normalize_enum_env(
            env_map, "SGLANG_ENABLE_DETERMINISTIC_INFERENCE", {"0", "1", "true", "false"}, case_fold=True
        )

    fp: dict[str, Any] = {
        "schema_version": FINGERPRINT_SCHEMA_VERSION,
        "run_device": run_dev,
        "framework": {
            "python_version": platform.python_version(),
            "torch_version": None,
            "torch_git_version": None,
            "torch_tpu_version": None,
            "torch_xla_version": None,
            "jax_version": None,
            "mlx_version": metal_info["mlx_version"],
            "mlx_lm_version": metal_info["mlx_lm_version"],
        },
        "runtime": {
            "backend": backend,
            "driver_version": None,
            "cuda_runtime": None,
            "hip_runtime": None,
            "xla_runtime": None,
            "libtpu_version": None,
            "cudnn_version": None,
            "cublas_version": None,
            "miopen_version": None,
            "nccl_version": None,
            "rccl_version": None,
            "metal_language_version": metal_info["metal_language_version"],
            "metal_math_mode": metal_info["metal_math_mode"],
            "metal_fp_functions": metal_info["metal_fp_functions"],
            "macos_version": metal_info["macos_version"],
        },
        "accelerator": {
            "device_type": dev_type,
            "device_count": dev_count,
            "arch_name": arch_name,
            "marketing_name": marketing_name,
            "compute_capability": None,
            "tpu_device_kind": None,
            "drm_vendor_device": [],
            "sysfs_telemetry_available": False,
            "apple_silicon_family": metal_info["apple_silicon_family"],
            "mlx_architecture": metal_info["mlx_architecture"],
            "mlx_is_nax_available": metal_info["mlx_is_nax_available"],
            "unified_memory_gib": metal_info["unified_memory_gib"],
            "max_recommended_working_set_gib": metal_info["max_recommended_working_set_gib"],
            "wired_limit_modified": metal_info["wired_limit_modified"],
        },
        "topology": {
            "category": _infer_topology_category(backend, dev_count),
        },
        "cpu": {
            "arch": platform.machine(),
            "logical_cpus": int(os.cpu_count() or 1),
            "torch_num_threads": None,
            "mkldnn_available": False,
            "mkl_available": False,
        },
        "determinism_switches": {
            "torch_deterministic_algorithms": False,
            "torch_deterministic_fill_uninitialized_memory": None,
            "cublas_workspace_config": _normalize_enum_env(
                env_map, "CUBLAS_WORKSPACE_CONFIG", {":4096:8", ":16:8"}
            ),
            "cudnn_deterministic": False,
            "cudnn_benchmark": False,
            "cuda_matmul_allow_tf32": False,
            "cudnn_allow_tf32": False,
            "float32_matmul_precision": None,
            "preferred_blas_library": None,
            "sdpa_backends_available": [],
            "fp16_reduced_precision_reduction": None,
            "bf16_reduced_precision_reduction": None,
            "vllm_batch_invariant": _normalize_enum_env(
                env_map, "VLLM_BATCH_INVARIANT", {"0", "1", "true", "false"}, case_fold=True
            ),
            "sglang_deterministic": sglang_val,
            "tokenizers_parallelism": _normalize_enum_env(
                env_map, "TOKENIZERS_PARALLELISM", {"true", "false", "0", "1"}, case_fold=True
            ),
            "xla_matmul_precision": None,
            "xla_use_bf16": _normalize_enum_env(env_map, "XLA_USE_BF16", {"0", "1"}),
            "xla_downcast_bf16": _normalize_enum_env(env_map, "XLA_DOWNCAST_BF16", {"0", "1"}),
            "xla_ir_debug": _normalize_enum_env(env_map, "XLA_IR_DEBUG", {"0", "1"}),
            "xla_hlo_debug": _normalize_enum_env(env_map, "XLA_HLO_DEBUG", {"0", "1"}),
            "xla_tpu_spmd_enabled": _normalize_enum_env(
                env_map, "XLA_USE_SPMD", {"0", "1", "true", "false"}, case_fold=True
            ),
            "mlx_default_device": metal_info["mlx_default_device"],
            "mlx_metal_fast_math": metal_info["mlx_metal_fast_math"],
            "mlx_disable_compile_present": metal_info["mlx_disable_compile_present"],
            "mlx_disable_compile_zero_trap": metal_info["mlx_disable_compile_zero_trap"],
            "mlx_enable_tf32": metal_info["mlx_enable_tf32"],
            "mlx_enable_int8_qmm": metal_info["mlx_enable_int8_qmm"],
            "mlx_compile_recompute": metal_info["mlx_compile_recompute"],
            "mlx_metal_fast_synch": metal_info["mlx_metal_fast_synch"],
            "mps_fallback_enabled": metal_info["mps_fallback_enabled"],
        },
    }

    validate_fingerprint_allowlist(fp, require_all_current_keys=True)
    return fp


def collect_fingerprint(
    device: str | Any = "auto",
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Collect an allowlisted runtime environment fingerprint."""
    env_map: Mapping[str, str] = os.environ if env is None else env

    if isinstance(device, str):
        dev_low = device.strip().lower()
        if dev_low in ("metal", "mlx"):
            return _collect_fingerprint_torchless(dev_low, env_map)
        if torch is None:
            if dev_low == "auto":
                target = "mlx" if is_mlx_metal_available(env=env_map) else "cpu"
                return _collect_fingerprint_torchless(target, env_map)
            if dev_low == "cpu":
                return _collect_fingerprint_torchless("cpu", env_map)
            raise RuntimeError(f"PyTorch is required for device {dev_low!r}")
        if dev_low == "auto" and platform.system() == "Darwin":
            if not torch.cuda.is_available():
                if is_mlx_metal_available(env=env_map):
                    return _collect_fingerprint_torchless("mlx", env_map)
                if _is_torch_mps_available():
                    return collect_fingerprint(device="mps", env=env_map)
        if dev_low == "mps":
            fp_mps = collect_fingerprint(device="cpu", env=env_map)
            metal_info = fp_mps["accelerator"]
            dev_count = 1 if _is_torch_mps_available() else 0
            family = metal_info.get("apple_silicon_family")
            fp_mps["run_device"] = "mps"
            fp_mps["runtime"]["backend"] = "mps"
            fp_mps["accelerator"]["device_type"] = "mps"
            fp_mps["accelerator"]["device_count"] = dev_count
            fp_mps["accelerator"]["arch_name"] = normalize_apple_arch_name(family)
            fp_mps["accelerator"]["marketing_name"] = family
            fp_mps["topology"]["category"] = _infer_topology_category("mps", dev_count)
            validate_fingerprint_allowlist(fp_mps, require_all_current_keys=True)
            return fp_mps

    if torch is None:
        raise RuntimeError("PyTorch is required for non-string torch.device fingerprints")

    if isinstance(device, torch.device):
        dev_type = device.type
        run_device_str = str(device)
    else:
        resolved_dev = resolve_device(device)
        dev_type = resolved_dev.type
        run_device_str = str(resolved_dev)

    on_xla = is_xla_device(dev_type)
    tpu_info = probe_tpu_info(env=env_map, active_xla=on_xla)
    metal_info = probe_metal_info(env=env_map, active=False)

    hip_ver = getattr(torch.version, "hip", None)
    cuda_ver = getattr(torch.version, "cuda", None)
    amd_info = (
        {
            "drm_vendor_device": [],
            "sysfs_telemetry_available": False,
            "amdgpu_driver_version": None,
            "rocm_info_version": None,
            "arch_name": None,
            "marketing_name": None,
            "device_count": 0,
        }
        if on_xla
        else _probe_amd_sysfs()
    )
    is_rocm = (not on_xla) and (
        bool(hip_ver)
        or (
            dev_type == "cuda"
            and (bool(amd_info["drm_vendor_device"]) or bool(amd_info["arch_name"]))
            and not cuda_ver
        )
    )

    if on_xla:
        backend = "torch_tpu" if (dev_type == "tpu" and tpu_info.get("torch_tpu_version")) else "xla"
    elif dev_type == "cpu":
        backend = (
            "rocm"
            if hip_ver
            else (
                "cuda"
                if cuda_ver
                else (
                    "torch_tpu"
                    if (tpu_info.get("torch_tpu_version") and tpu_info["pjrt_device"] == "tpu")
                    else ("xla" if tpu_info["pjrt_device"] == "tpu" else "cpu")
                )
            )
        )
    else:
        backend = "rocm" if is_rocm else "cuda"

    nv_info = (
        _probe_nvidia_info()
        if (backend == "cuda" and not is_rocm)
        else {
            "driver_version": None,
            "marketing_name": None,
            "compute_capability": None,
            "arch_name": None,
            "device_count": 0,
        }
    )

    if on_xla or backend in ("xla", "torch_tpu"):
        dev_count = int(tpu_info["device_count"] or (1 if on_xla else 0))
    elif torch.cuda.is_available():
        dev_count = int(torch.cuda.device_count())
    elif is_rocm or amd_info["drm_vendor_device"]:
        dev_count = int(amd_info.get("device_count") or len(amd_info["drm_vendor_device"]))
    else:
        dev_count = int(nv_info["device_count"] or 0)

    arch_name: str | None = None
    marketing_name: str | None = None
    compute_cap: str | None = None
    tpu_device_kind: str | None = tpu_info["tpu_device_kind"]

    if on_xla or backend in ("xla", "torch_tpu"):
        arch_name = tpu_info["arch_name"]
        marketing_name = tpu_info["marketing_name"]
    elif torch.cuda.is_available() and dev_count > 0:
        try:
            marketing_name = torch.cuda.get_device_name(0)
        except Exception:
            marketing_name = None
        try:
            props = torch.cuda.get_device_properties(0)
            gcn = getattr(props, "gcnArchName", None)
            if gcn and is_rocm:
                arch_name = _normalize_rocm_arch_name(str(gcn)) or str(gcn).split(":")[0]
            cc_major = getattr(props, "major", None)
            cc_minor = getattr(props, "minor", None)
            if cc_major is not None and cc_minor is not None:
                compute_cap = f"{cc_major}.{cc_minor}"
                if not arch_name and not is_rocm:
                    arch_name = f"sm_{cc_major}{cc_minor}"
        except Exception:
            pass

    if is_rocm or amd_info["drm_vendor_device"]:
        if not arch_name:
            arch_name = amd_info["arch_name"]
        if not marketing_name or (arch_name and marketing_name == arch_name):
            if amd_info["marketing_name"]:
                marketing_name = amd_info["marketing_name"]
    elif backend == "cuda":
        if not arch_name:
            arch_name = nv_info["arch_name"]
        if not marketing_name:
            marketing_name = nv_info["marketing_name"]
        if not compute_cap:
            compute_cap = nv_info["compute_capability"]

    driver_version: str | None = None
    if is_rocm or amd_info["drm_vendor_device"]:
        driver_version = amd_info["amdgpu_driver_version"] or amd_info["rocm_info_version"]
    elif backend == "cuda":
        driver_version = nv_info["driver_version"]

    cudnn_ver: str | None = None
    miopen_ver: str | None = None
    if not on_xla:
        try:
            if torch.backends.cudnn.is_available():
                raw_cudnn = str(torch.backends.cudnn.version())
                if is_rocm:
                    miopen_ver = raw_cudnn
                else:
                    cudnn_ver = raw_cudnn
        except Exception:
            pass

    cublas_ver = _probe_cublas_version(is_rocm=is_rocm) if backend == "cuda" else None
    nccl_ver, rccl_ver = (None, None) if on_xla else _nccl_or_rccl_version(is_rocm=is_rocm)

    fill_uninit: bool | None = None
    if hasattr(torch.utils, "deterministic") and hasattr(
        torch.utils.deterministic, "fill_uninitialized_memory"
    ):
        fill_uninit = bool(torch.utils.deterministic.fill_uninitialized_memory)

    f32_matmul_prec: str | None = None
    if hasattr(torch, "get_float32_matmul_precision"):
        try:
            f32_matmul_prec = str(torch.get_float32_matmul_precision())
        except Exception:
            f32_matmul_prec = None

    pref_blas = None if on_xla else _get_preferred_blas_library(is_rocm=is_rocm, env_map=env_map)
    sdpa_avail = probe_sdpa_backends(dev_type=dev_type)

    sglang_val = _normalize_enum_env(env_map, "SGLANG_DETERMINISTIC", {"0", "1", "true", "false"}, case_fold=True)
    if sglang_val == "unset":
        sglang_val = _normalize_enum_env(
            env_map, "SGLANG_ENABLE_DETERMINISTIC_INFERENCE", {"0", "1", "true", "false"}, case_fold=True
        )

    if on_xla:
        accel_dev_type = "tpu" if (tpu_info["pjrt_device"] == "tpu" or tpu_device_kind is not None) else "xla"
    else:
        accel_dev_type = "rocm" if (is_rocm and dev_type != "cpu") else dev_type

    fp: dict[str, Any] = {
        "schema_version": FINGERPRINT_SCHEMA_VERSION,
        "run_device": run_device_str,
        "framework": {
            "python_version": platform.python_version(),
            "torch_version": str(torch.__version__),
            "torch_git_version": str(getattr(torch.version, "git_version", "") or ""),
            "torch_tpu_version": tpu_info.get("torch_tpu_version"),
            "torch_xla_version": tpu_info["torch_xla_version"],
            "jax_version": tpu_info["jax_version"],
            "mlx_version": metal_info["mlx_version"],
            "mlx_lm_version": metal_info["mlx_lm_version"],
        },
        "runtime": {
            "backend": backend,
            "driver_version": driver_version,
            "cuda_runtime": str(cuda_ver) if cuda_ver else None,
            "hip_runtime": str(hip_ver) if hip_ver else amd_info["rocm_info_version"],
            "xla_runtime": tpu_info["xla_runtime"],
            "libtpu_version": tpu_info["libtpu_version"],
            "cudnn_version": cudnn_ver,
            "cublas_version": cublas_ver,
            "miopen_version": miopen_ver,
            "nccl_version": nccl_ver,
            "rccl_version": rccl_ver,
            "metal_language_version": metal_info["metal_language_version"],
            "metal_math_mode": metal_info["metal_math_mode"],
            "metal_fp_functions": metal_info["metal_fp_functions"],
            "macos_version": metal_info["macos_version"],
        },
        "accelerator": {
            "device_type": accel_dev_type,
            "device_count": dev_count,
            "arch_name": arch_name,
            "marketing_name": marketing_name,
            "compute_capability": compute_cap,
            "tpu_device_kind": tpu_device_kind,
            "drm_vendor_device": amd_info["drm_vendor_device"],
            "sysfs_telemetry_available": bool(amd_info["sysfs_telemetry_available"]),
            "apple_silicon_family": metal_info["apple_silicon_family"],
            "mlx_architecture": metal_info["mlx_architecture"],
            "mlx_is_nax_available": metal_info["mlx_is_nax_available"],
            "unified_memory_gib": metal_info["unified_memory_gib"],
            "max_recommended_working_set_gib": metal_info["max_recommended_working_set_gib"],
            "wired_limit_modified": metal_info["wired_limit_modified"],
        },
        "topology": {
            "category": _infer_topology_category(backend, dev_count),
        },
        "cpu": {
            "arch": platform.machine(),
            "logical_cpus": int(os.cpu_count() or 1),
            "torch_num_threads": int(torch.get_num_threads()),
            "mkldnn_available": bool(torch.backends.mkldnn.is_available()),
            "mkl_available": bool(torch.backends.mkl.is_available()),
        },
        "determinism_switches": {
            "torch_deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
            "torch_deterministic_fill_uninitialized_memory": fill_uninit,
            "cublas_workspace_config": _normalize_enum_env(
                env_map, "CUBLAS_WORKSPACE_CONFIG", {":4096:8", ":16:8"}
            ),
            "cudnn_deterministic": bool(getattr(torch.backends.cudnn, "deterministic", False)),
            "cudnn_benchmark": bool(getattr(torch.backends.cudnn, "benchmark", False)),
            "cuda_matmul_allow_tf32": bool(getattr(torch.backends.cuda.matmul, "allow_tf32", False)),
            "cudnn_allow_tf32": bool(getattr(torch.backends.cudnn, "allow_tf32", False)),
            "float32_matmul_precision": f32_matmul_prec,
            "preferred_blas_library": pref_blas,
            "sdpa_backends_available": sdpa_avail,
            "fp16_reduced_precision_reduction": bool(
                getattr(torch.backends.cuda.matmul, "allow_fp16_reduced_precision_reduction", True)
            ),
            "bf16_reduced_precision_reduction": bool(
                getattr(torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction", True)
            ),
            "vllm_batch_invariant": _normalize_enum_env(
                env_map, "VLLM_BATCH_INVARIANT", {"0", "1", "true", "false"}, case_fold=True
            ),
            "sglang_deterministic": sglang_val,
            "tokenizers_parallelism": _normalize_enum_env(
                env_map, "TOKENIZERS_PARALLELISM", {"true", "false", "0", "1"}, case_fold=True
            ),
            "xla_matmul_precision": tpu_info["xla_matmul_precision"],
            "xla_use_bf16": _normalize_enum_env(env_map, "XLA_USE_BF16", {"0", "1"}),
            "xla_downcast_bf16": _normalize_enum_env(env_map, "XLA_DOWNCAST_BF16", {"0", "1"}),
            "xla_ir_debug": _normalize_enum_env(env_map, "XLA_IR_DEBUG", {"0", "1"}),
            "xla_hlo_debug": _normalize_enum_env(env_map, "XLA_HLO_DEBUG", {"0", "1"}),
            "xla_tpu_spmd_enabled": _normalize_enum_env(
                env_map, "XLA_USE_SPMD", {"0", "1", "true", "false"}, case_fold=True
            ),
            "mlx_default_device": metal_info["mlx_default_device"],
            "mlx_metal_fast_math": metal_info["mlx_metal_fast_math"],
            "mlx_disable_compile_present": metal_info["mlx_disable_compile_present"],
            "mlx_disable_compile_zero_trap": metal_info["mlx_disable_compile_zero_trap"],
            "mlx_enable_tf32": metal_info["mlx_enable_tf32"],
            "mlx_enable_int8_qmm": metal_info["mlx_enable_int8_qmm"],
            "mlx_compile_recompute": metal_info["mlx_compile_recompute"],
            "mlx_metal_fast_synch": metal_info["mlx_metal_fast_synch"],
            "mps_fallback_enabled": metal_info["mps_fallback_enabled"],
        },
    }

    validate_fingerprint_allowlist(fp, require_all_current_keys=True)
    return fp


def validate_fingerprint_allowlist(
    fp: Mapping[str, Any],
    require_all_current_keys: bool = False,
) -> None:
    """Validate that a fingerprint dictionary contains only allowlisted keys and safe values."""
    if not isinstance(fp, Mapping):
        raise ValueError("Fingerprint root must be a mapping")

    root_keys = set(fp.keys())
    unknown_root = root_keys - ALLOWED_SCHEMA["root"]
    missing_root = ALLOWED_SCHEMA["root"] - root_keys
    if unknown_root:
        raise ValueError(f"Unallowlisted root keys in fingerprint: {sorted(unknown_root)}")
    if missing_root:
        raise ValueError(f"Missing required root keys in fingerprint: {sorted(missing_root)}")

    if fp.get("schema_version") != FINGERPRINT_SCHEMA_VERSION:
        raise ValueError(f"Unsupported fingerprint schema_version: {fp.get('schema_version')!r}")

    run_dev = fp.get("run_device")
    if not isinstance(run_dev, str) or not run_dev.strip():
        raise ValueError("Fingerprint run_device must be a non-empty string")
    _validate_value("run_device", run_dev)

    for section in ("framework", "runtime", "accelerator", "topology", "cpu", "determinism_switches"):
        sub = fp.get(section)
        if not isinstance(sub, Mapping):
            raise ValueError(f"Section {section!r} must be a mapping")
        sub_keys = set(sub.keys())
        unknown_sub = sub_keys - ALLOWED_SCHEMA[section]
        required_for_section = (
            ALLOWED_SCHEMA[section]
            if require_all_current_keys
            else (ALLOWED_SCHEMA[section] - LEGACY_OPTIONAL_SCHEMA.get(section, set()))
        )
        missing_sub = required_for_section - sub_keys
        if unknown_sub:
            raise ValueError(f"Unallowlisted keys in {section!r}: {sorted(unknown_sub)}")
        if missing_sub:
            raise ValueError(f"Missing keys in {section!r}: {sorted(missing_sub)}")
        for k, v in sub.items():
            _validate_value(f"{section}.{k}", v)


def _validate_value(path: str, val: Any) -> None:
    if path in _STATIC_CAPACITY_FLOAT_FIELDS:
        if val is None:
            return
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(f"Static capacity field {path} must be int, float, or None")
        fval = float(val)
        if not math.isfinite(fval) or not (0.0 < fval <= 4096.0):
            raise ValueError(f"Static capacity field {path} out of allowed range (0.0, 4096.0]: {val!r}")
        if isinstance(val, float) and round(val, 2) != val:
            raise ValueError(f"Static capacity field {path} must have at most 2 decimal places: {val!r}")
        return
    if val is None or isinstance(val, (bool, int)):
        return
    if isinstance(val, float):
        raise ValueError(f"Floating-point performance metric not allowed in fingerprint at {path}")
    if isinstance(val, list):
        for idx, item in enumerate(val):
            _validate_value(f"{path}[{idx}]", item)
        return
    if not isinstance(val, str):
        raise ValueError(f"Unsupported value type {type(val).__name__} at {path}")
    for rx in _FORBIDDEN_VALUE_PATTERNS:
        if rx.search(val):
            raise ValueError(f"Forbidden pattern matched in fingerprint value at {path}")
    # Reject IPv4 addresses in non-version fields
    if not path.endswith("_version") and path != "runtime.hip_runtime":
        if _IPV4_VALUE_RE.search(val):
            raise ValueError(f"IPv4-shaped address not allowed in fingerprint value at {path}")
    # Reject serial-like long hex tokens outside framework.torch_git_version
    if path != "framework.torch_git_version" and _SERIAL_HEX_RE.search(val):
        raise ValueError(f"Long hex/serial token not allowed in fingerprint value at {path}")
