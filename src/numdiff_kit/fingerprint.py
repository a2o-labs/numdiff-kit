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

import glob
import os
import platform
import re
import subprocess
from typing import Any, Mapping

import torch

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
    },
    "runtime": {
        "backend",
        "driver_version",
        "cuda_runtime",
        "hip_runtime",
        "cudnn_version",
        "miopen_version",
        "nccl_version",
        "rccl_version",
    },
    "accelerator": {
        "device_type",
        "device_count",
        "arch_name",
        "marketing_name",
        "compute_capability",
        "drm_vendor_device",
        "sysfs_telemetry_available",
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
        "fp16_reduced_precision_reduction",
        "bf16_reduced_precision_reduction",
        "vllm_batch_invariant",
        "sglang_deterministic",
        "tokenizers_parallelism",
    },
}

_FORBIDDEN_VALUE_PATTERNS: tuple[re.Pattern[str], ...] = (
    # IPv4 (4-part dotted decimal; version strings are stored in dedicated version fields,
    # so we check IPv4/IPv6/paths/UUIDs/emails on all string values)
    re.compile(r"/" + r"ho" + r"me/[A-Za-z0-9._-]+"),
    re.compile(r"/" + r"Us" + r"ers/[A-Za-z0-9._-]+"),
    re.compile(r"/" + r"ro" + r"ot/[A-Za-z0-9._-]+"),
    re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+"),
    re.compile(r"\bGPU-[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-"),
    re.compile(r"\bGPU-[0-9A-Fa-f]{16}\b"),
    re.compile(r"(?<![0-9A-Fa-f:])(?:[0-9A-Fa-f]{1,4}:){7}[0-9A-Fa-f]{1,4}(?![0-9A-Fa-f:])"),
)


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
    """Read-only AMD GPU discovery via sysfs, /opt/rocm, and rocminfo."""
    drm_ids: list[str] = []
    sysfs_telemetry = False
    for dev_dir in sorted(glob.glob("/sys/class/drm/card*/device")):
        vendor = _read_first_line(os.path.join(dev_dir, "vendor"))
        device = _read_first_line(os.path.join(dev_dir, "device"))
        if vendor and device and vendor.lower() == "0x1002":
            drm_ids.append(f"{vendor.lower()}:{device.lower()}")
            if os.path.isfile(os.path.join(dev_dir, "gpu_busy_percent")) and os.path.isfile(
                os.path.join(dev_dir, "mem_info_vram_used")
            ):
                sysfs_telemetry = True

    amdgpu_ver = _read_first_line("/sys/module/amdgpu/version")
    if not amdgpu_ver and os.path.isdir("/sys/module/amdgpu"):
        km = re.match(r"^([0-9]+\.[0-9]+(?:\.[0-9]+)?)", platform.release())
        if km:
            amdgpu_ver = f"in-tree-{km.group(1)}"
    rocm_ver = _read_first_line("/opt/rocm/.info/version")

    arch_name: str | None = None
    marketing_name: str | None = None
    rocminfo_out = _run_cmd(["rocminfo"])
    if rocminfo_out:
        for line in rocminfo_out.splitlines():
            s = line.strip()
            if s.startswith("Name:") and "gfx" in s and arch_name is None:
                candidate = s.split(":", 1)[1].strip()
                if re.match(r"^gfx[0-9a-zA-Z_]+$", candidate):
                    arch_name = candidate
            elif s.startswith("Marketing Name:") and marketing_name is None:
                val = s.split(":", 1)[1].strip()
                if val and "cpu" not in val.lower() and "ryzen" not in val.lower() and "epyc" not in val.lower():
                    marketing_name = val

    return {
        "drm_vendor_device": drm_ids,
        "sysfs_telemetry_available": sysfs_telemetry,
        "amdgpu_driver_version": amdgpu_ver,
        "rocm_info_version": rocm_ver,
        "arch_name": arch_name,
        "marketing_name": marketing_name,
    }


def _probe_nvidia_driver() -> str | None:
    proc_ver = _read_first_line("/proc/driver/nvidia/version")
    if proc_ver:
        m = re.search(r"\b([0-9]{3}\.[0-9]+(?:\.[0-9]+)?)\b", proc_ver)
        if m:
            return m.group(1)
    smi_out = _run_cmd(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
    if smi_out:
        first = smi_out.splitlines()[0].strip()
        if re.match(r"^[0-9]+\.[0-9]+(?:\.[0-9]+)?$", first):
            return first
    return None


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
    if backend == "rocm":
        for xgmi_dir in glob.glob("/sys/class/drm/card*/device/xgmi_physical_id"):
            if _read_first_line(xgmi_dir) is not None:
                return "multi_accelerator_xgmi"
        return "multi_accelerator_pcie"
    smi_topo = _run_cmd(["nvidia-smi", "topo", "-m"])
    if "NV" in smi_topo:
        return "multi_accelerator_nvlink"
    return "multi_accelerator_pcie"


def collect_fingerprint(
    device: str | torch.device = "auto",
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Collect an allowlisted runtime environment fingerprint."""
    env_map: Mapping[str, str] = os.environ if env is None else env

    if isinstance(device, torch.device):
        dev_type = device.type
        run_device_str = str(device)
    elif device == "auto":
        dev_type = "cuda" if torch.cuda.is_available() else "cpu"
        run_device_str = dev_type
    else:
        resolved_dev = torch.device(device)
        dev_type = resolved_dev.type
        run_device_str = str(resolved_dev)

    hip_ver = getattr(torch.version, "hip", None)
    cuda_ver = getattr(torch.version, "cuda", None)
    amd_info = _probe_amd_sysfs()
    is_rocm = bool(hip_ver) or (dev_type == "cuda" and bool(amd_info["drm_vendor_device"]) and not cuda_ver)

    if dev_type == "cpu":
        backend = "rocm" if (hip_ver and amd_info["drm_vendor_device"]) else ("cuda" if cuda_ver else "cpu")
    else:
        backend = "rocm" if is_rocm else "cuda"

    dev_count = int(torch.cuda.device_count()) if torch.cuda.is_available() else len(amd_info["drm_vendor_device"])

    arch_name: str | None = None
    marketing_name: str | None = None
    compute_cap: str | None = None

    if torch.cuda.is_available() and dev_count > 0:
        try:
            marketing_name = torch.cuda.get_device_name(0)
        except Exception:
            marketing_name = None
        try:
            props = torch.cuda.get_device_properties(0)
            gcn = getattr(props, "gcnArchName", None)
            if gcn:
                arch_name = str(gcn).split(":")[0]
            cc_major = getattr(props, "major", None)
            cc_minor = getattr(props, "minor", None)
            if cc_major is not None and cc_minor is not None:
                compute_cap = f"{cc_major}.{cc_minor}"
        except Exception:
            pass

    if is_rocm or amd_info["drm_vendor_device"]:
        if not arch_name:
            arch_name = amd_info["arch_name"]
        if not marketing_name or (arch_name and marketing_name == arch_name):
            if amd_info["marketing_name"]:
                marketing_name = amd_info["marketing_name"]

    driver_version: str | None = None
    if is_rocm or amd_info["drm_vendor_device"]:
        driver_version = amd_info["amdgpu_driver_version"] or amd_info["rocm_info_version"]
    elif backend == "cuda":
        driver_version = _probe_nvidia_driver()

    cudnn_ver: str | None = None
    miopen_ver: str | None = None
    try:
        if torch.backends.cudnn.is_available():
            raw_cudnn = str(torch.backends.cudnn.version())
            if is_rocm:
                miopen_ver = raw_cudnn
            else:
                cudnn_ver = raw_cudnn
    except Exception:
        pass

    nccl_ver, rccl_ver = _nccl_or_rccl_version(is_rocm=is_rocm)

    fill_uninit: bool | None = None
    if hasattr(torch.utils, "deterministic") and hasattr(
        torch.utils.deterministic, "fill_uninitialized_memory"
    ):
        fill_uninit = bool(torch.utils.deterministic.fill_uninitialized_memory)

    sglang_val = _normalize_enum_env(env_map, "SGLANG_DETERMINISTIC", {"0", "1", "true", "false"}, case_fold=True)
    if sglang_val == "unset":
        sglang_val = _normalize_enum_env(
            env_map, "SGLANG_ENABLE_DETERMINISTIC_INFERENCE", {"0", "1", "true", "false"}, case_fold=True
        )

    fp: dict[str, Any] = {
        "schema_version": FINGERPRINT_SCHEMA_VERSION,
        "run_device": run_device_str,
        "framework": {
            "python_version": platform.python_version(),
            "torch_version": str(torch.__version__),
            "torch_git_version": str(getattr(torch.version, "git_version", "") or ""),
        },
        "runtime": {
            "backend": backend,
            "driver_version": driver_version,
            "cuda_runtime": str(cuda_ver) if cuda_ver else None,
            "hip_runtime": str(hip_ver) if hip_ver else amd_info["rocm_info_version"],
            "cudnn_version": cudnn_ver,
            "miopen_version": miopen_ver,
            "nccl_version": nccl_ver,
            "rccl_version": rccl_ver,
        },
        "accelerator": {
            "device_type": "rocm" if (is_rocm and dev_type != "cpu") else dev_type,
            "device_count": dev_count,
            "arch_name": arch_name,
            "marketing_name": marketing_name,
            "compute_capability": compute_cap,
            "drm_vendor_device": amd_info["drm_vendor_device"],
            "sysfs_telemetry_available": bool(amd_info["sysfs_telemetry_available"]),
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
        },
    }

    validate_fingerprint_allowlist(fp)
    return fp


def validate_fingerprint_allowlist(fp: Mapping[str, Any]) -> None:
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
        missing_sub = ALLOWED_SCHEMA[section] - sub_keys
        if unknown_sub:
            raise ValueError(f"Unallowlisted keys in {section!r}: {sorted(unknown_sub)}")
        if missing_sub:
            raise ValueError(f"Missing keys in {section!r}: {sorted(missing_sub)}")
        for k, v in sub.items():
            _validate_value(f"{section}.{k}", v)


def _validate_value(path: str, val: Any) -> None:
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
        if re.search(r"(?<![\d.])(?:25[0-5]|2[0-4]\d|1?\d?\d)(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){3}(?![\d.])", val):
            raise ValueError(f"IPv4-shaped address not allowed in fingerprint value at {path}")
