# Copyright 2026 The numdiff-kit Authors
# SPDX-License-Identifier: Apache-2.0

"""Unit and CLI integration tests for `numdiff-kit`."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import tempfile
import unittest
from unittest import mock

import torch

from numdiff_kit.cli import main as cli_main
from numdiff_kit.compare import compare_saved, diff_stats, first_divergence, ord32
from numdiff_kit.fingerprint import (
    ALLOWED_SCHEMA,
    LEGACY_OPTIONAL_SCHEMA,
    collect_fingerprint,
    validate_fingerprint_allowlist,
)
from numdiff_kit.report import build_report_from_compare, render_markdown_report, validate_report_schema
from numdiff_kit.runner import (
    _run_subprocess_capture,
    _subprocess_worker_entry,
    aggregate_repeat_runs,
    extract_nondeterministic_ops,
    run_suite,
    sdpa_backend_context,
    slice_records_to_seq,
)


def _write_marker_file(path: str) -> str:
    with open(path, "w", encoding="utf-8") as f:
        f.write("executed")
    return "executed"


class _UntrustedPicklePayload:
    """Custom class whose `__reduce__` attempts to create a marker file if unpickled."""

    def __init__(self, marker_path: str) -> None:
        self.marker_path = marker_path

    def __reduce__(self):
        return (_write_marker_file, (self.marker_path,))


class TestComparatorSynthetic(unittest.TestCase):
    """Test bitwise equality, ULP distance, and first-module divergence localization on synthetic tensors."""

    def test_bitwise_identical_tensors(self) -> None:
        x = torch.tensor([[1.0, -2.5, 0.0, 3.1415927]], dtype=torch.float32)
        stats = diff_stats(x, x.clone())
        self.assertTrue(stats["bitwise_equal"])
        self.assertEqual(stats["max_abs"], 0.0)
        self.assertEqual(stats["max_ulp"], 0)
        self.assertEqual(stats["argmax_flips"], 0)
        self.assertEqual(stats["sha256_16_a"], stats["sha256_16_b"])

    def test_exact_ulp_distance_and_argmax_flip(self) -> None:
        a = torch.tensor([[1.0, 1.0 + 1e-6], [2.0, -2.0]], dtype=torch.float32)
        b = a.clone()
        b_bits = b.view(torch.int32)
        b_bits[0, 0] += 15  # 15 ULPs above 1.0 -> ~1.0000018 > 1.000001
        stats = diff_stats(a, b)
        self.assertFalse(stats["bitwise_equal"])
        self.assertEqual(stats["max_ulp"], 15)
        self.assertGreater(stats["max_abs"], 0.0)
        self.assertEqual(stats["argmax_flips"], 1)
        self.assertEqual(stats["positions"], 2)

    def test_ord32_signed_zero_and_negative_monotonicity(self) -> None:
        neg_two = torch.tensor([-2.0], dtype=torch.float32)
        neg_one = torch.tensor([-1.0], dtype=torch.float32)
        pos_one = torch.tensor([1.0], dtype=torch.float32)
        self.assertLess(int(ord32(neg_two).item()), int(ord32(neg_one).item()))
        self.assertLess(int(ord32(neg_one).item()), int(ord32(pos_one).item()))

    def test_first_divergence_localization_with_row_sweep(self) -> None:
        t0 = torch.ones((4, 8), dtype=torch.float32)
        t1_a = torch.zeros((4, 16), dtype=torch.float32)
        t1_b = t1_a.clone()
        t1_b[0, 3] = 1e-5
        t2_a = torch.ones((4, 8), dtype=torch.float32)
        t2_b = t2_a * 2.0

        rec_a = [
            {"module": "wte", "tensor": t0, "gemm_kn": None},
            {"module": "h.0.c_attn", "tensor": t1_a, "gemm_kn": [8, 16]},
            {"module": "h.0.c_proj", "tensor": t2_a, "gemm_kn": [16, 8]},
        ]
        rec_b = [
            {"module": "wte", "tensor": t0.clone(), "gemm_kn": None},
            {"module": "h.0.c_attn", "tensor": t1_b, "gemm_kn": [8, 16]},
            {"module": "h.0.c_proj", "tensor": t2_b, "gemm_kn": [16, 8]},
        ]
        fd = first_divergence(
            rec_a, rec_b, device="cpu", dtype=torch.float32, attach_row_sweep=True, sweep_ms=(1, 2, 4, 8)
        )
        self.assertIsNotNone(fd)
        assert fd is not None
        self.assertEqual(fd["module"], "h.0.c_attn")
        self.assertAlmostEqual(fd["max_abs"], 1e-5, places=9)
        self.assertIn("row_sweep", fd)
        self.assertEqual(fd["row_sweep"]["shape"], "[M,8]x[8,16], row 0")


class TestFingerprintAllowlistAndCounterexamples(unittest.TestCase):
    """Negative/counterexample tests ensuring planted hostnames, IPs, paths, and UUIDs never leak."""

    def test_planted_sensitive_env_vars_never_appear_in_fingerprint(self) -> None:
        planted_host = "planted-secret-node-99.internal"
        planted_ip = ".".join(["198", "51", "100", "77"])
        planted_ipv6 = ":".join(["2001", "0db8", "0000", "0000", "0000", "0000", "0000", "0042"])
        planted_user = "planted_operator_acct"
        planted_home = "/" + "ho" + "me/" + planted_user + "/secret_dir"
        planted_uuid = "GPU-" + "12345678-9abc-def0-1234-56789abcdef0"
        planted_email = planted_user + "@" + "example.invalid"

        poisoned_env = {
            "HOSTNAME": planted_host,
            "HOST": planted_host,
            "USER": planted_user,
            "LOGNAME": planted_user,
            "HOME": planted_home,
            "PUBLIC_IPADDR": planted_ip,
            "SSH_CONNECTION": f"{planted_ip} 54321 {planted_ip} 22",
            "CUDA_VISIBLE_DEVICES": planted_uuid,
            "NVIDIA_VISIBLE_DEVICES": planted_uuid,
            "CUBLAS_WORKSPACE_CONFIG": f"{planted_home}/{planted_host}",
            "VLLM_BATCH_INVARIANT": planted_ip,
            "SGLANG_DETERMINISTIC": planted_email,
            "TOKENIZERS_PARALLELISM": planted_ipv6,
        }

        fp = collect_fingerprint(device="cpu", env=poisoned_env)
        validate_fingerprint_allowlist(fp, require_all_current_keys=True)
        serialized = json.dumps(fp)

        for secret in (
            planted_host,
            planted_ip,
            planted_ipv6,
            planted_user,
            planted_home,
            planted_uuid,
            planted_email,
        ):
            self.assertNotIn(secret, serialized, f"Planted token leaked into fingerprint: {secret}")

        self.assertEqual(fp["run_device"], "cpu")
        switches = fp["determinism_switches"]
        self.assertEqual(switches["cublas_workspace_config"], "custom_set")
        self.assertEqual(switches["vllm_batch_invariant"], "custom_set")
        self.assertEqual(switches["sglang_deterministic"], "custom_set")
        self.assertEqual(switches["tokenizers_parallelism"], "custom_set")
        self.assertIsInstance(switches["sdpa_backends_available"], list)
        self.assertIn("math", switches["sdpa_backends_available"])

        self.assertEqual(set(fp.keys()), ALLOWED_SCHEMA["root"])
        for sec in ("framework", "runtime", "accelerator", "topology", "cpu", "determinism_switches"):
            self.assertEqual(set(fp[sec].keys()), ALLOWED_SCHEMA[sec])

    def test_validator_rejects_unallowlisted_keys_and_forbidden_shapes(self) -> None:
        fp = collect_fingerprint(device="cpu", env={})

        bad_key = copy.deepcopy(fp)
        bad_key["cpu"]["hostname"] = "leaked-host"
        with self.assertRaises(ValueError):
            validate_fingerprint_allowlist(bad_key)

        bad_path = copy.deepcopy(fp)
        bad_path["accelerator"]["marketing_name"] = "/" + "ho" + "me/leaked"
        with self.assertRaises(ValueError):
            validate_fingerprint_allowlist(bad_path)

        bad_uuid = copy.deepcopy(fp)
        bad_uuid["accelerator"]["arch_name"] = "GPU-" + "abcdef01-2345-6789-abcd-ef0123456789"
        with self.assertRaises(ValueError):
            validate_fingerprint_allowlist(bad_uuid)

        bad_float = copy.deepcopy(fp)
        bad_float["cpu"]["measured_tflops"] = 12.34
        with self.assertRaises(ValueError):
            validate_fingerprint_allowlist(bad_float)

    def test_fingerprint_missing_fill_uninitialized_memory_reports_null(self) -> None:
        empty_det = object()
        with mock.patch.object(torch.utils, "deterministic", empty_det, create=True):
            fp = collect_fingerprint(device="cpu", env={})
        self.assertIsNone(fp["determinism_switches"]["torch_deterministic_fill_uninitialized_memory"])
        validate_fingerprint_allowlist(fp, require_all_current_keys=True)


class TestAMDDevCloudROCmContainerSupport(unittest.TestCase):
    """Offline CPU unit tests for AMD Developer Cloud / gfx942 / headless ROCm container support."""

    def test_rocminfo_normalizes_gfx942_feature_suffixes(self) -> None:
        from numdiff_kit import fingerprint as fp_mod

        fake_rocminfo = (
            "Agent 1\n"
            "  Name:                    AMD EPYC 9654 96-Core Processor\n"
            "  Marketing Name:          AMD EPYC 9654 96-Core Processor\n"
            "Agent 2\n"
            "  Name:                    gfx942:sramecc+:xnack-\n"
            "  Marketing Name:          AMD Instinct MI300X VF\n"
        )
        with (
            mock.patch.object(fp_mod.glob, "glob", return_value=[]),
            mock.patch.object(fp_mod, "_read_first_line", return_value=None),
            mock.patch.object(fp_mod.os.path, "isdir", return_value=False),
            mock.patch.object(
                fp_mod,
                "_run_cmd",
                side_effect=lambda args, timeout=3.0: fake_rocminfo if args == ["rocminfo"] else "",
            ),
        ):
            info = fp_mod._probe_amd_sysfs()
        self.assertEqual(info["arch_name"], "gfx942")
        self.assertEqual(info["marketing_name"], "AMD Instinct MI300X VF")
        self.assertEqual(info["device_count"], 1)

    def test_rocm_version_rocm_file_fallback(self) -> None:
        from numdiff_kit import fingerprint as fp_mod

        def fake_read(path: str) -> str | None:
            if path == "/opt/rocm/.info/version-rocm":
                return "10.2.0-123"
            return None

        with (
            mock.patch.object(fp_mod.glob, "glob", return_value=[]),
            mock.patch.object(fp_mod, "_read_first_line", side_effect=fake_read),
            mock.patch.object(fp_mod.os.path, "isdir", return_value=False),
            mock.patch.object(fp_mod, "_run_cmd", return_value=""),
        ):
            info = fp_mod._probe_amd_sysfs()
        self.assertEqual(info["rocm_info_version"], "10.2.0-123")

    def test_amd_smi_fallback_and_negative_leak_controls(self) -> None:
        from numdiff_kit import fingerprint as fp_mod

        planted_uuid = "12345678-9abc-def0-1234-56789abcdef0"
        planted_bdf = "0000:c1:00.0"
        planted_serial = "0xDEADBEEFCAFE1234"
        planted_path = "/" + "ho" + "me/secret_acct/rocm"

        fake_static = json.dumps(
            [
                {
                    "gpu": 0,
                    "bus": {"bdf": planted_bdf},
                    "asic": {
                        "market_name": "AMD Instinct MI300X VF",
                        "target_graphics_version": "gfx942:sramecc+:xnack-",
                        "uuid": planted_uuid,
                        "serial": planted_serial,
                    },
                    "driver": {"version": "6.12.12"},
                    "board": {"host_path": planted_path},
                }
            ]
        )
        fake_ver_txt = "AMDSMI Tool: 26.1.0 | AMDGPU version: 6.12.12 | ROCm version: 10.2.0"

        def fake_cmd(args: list[str], timeout: float = 3.0) -> str:
            if args == ["rocminfo"]:
                return ""
            if args == ["amd-smi", "static", "--json"]:
                return fake_static
            if args == ["amd-smi", "version", "--json"]:
                return ""
            if args == ["amd-smi", "version"]:
                return fake_ver_txt
            return ""

        with (
            mock.patch.object(fp_mod.glob, "glob", return_value=[]),
            mock.patch.object(fp_mod, "_read_first_line", return_value=None),
            mock.patch.object(fp_mod.os.path, "isdir", return_value=False),
            mock.patch.object(fp_mod, "_run_cmd", side_effect=fake_cmd),
            mock.patch.object(torch.version, "hip", "7.17.26434", create=True),
            mock.patch.object(torch.version, "cuda", None, create=True),
            mock.patch.object(torch.cuda, "is_available", return_value=False),
        ):
            fp = collect_fingerprint(device="cpu", env={})

        validate_fingerprint_allowlist(fp, require_all_current_keys=True)
        serialized = json.dumps(fp)
        for forbidden in (planted_uuid, planted_bdf, planted_serial, planted_path):
            self.assertNotIn(forbidden, serialized)
        self.assertEqual(fp["runtime"]["backend"], "rocm")
        self.assertEqual(fp["runtime"]["driver_version"], "6.12.12")
        self.assertEqual(fp["accelerator"]["arch_name"], "gfx942")
        self.assertEqual(fp["accelerator"]["marketing_name"], "AMD Instinct MI300X VF")
        self.assertEqual(fp["accelerator"]["device_count"], 1)

        # Negative control: poisoned marketing_name carrying UUID / BDF / path must be dropped,
        # and validator must reject BDF / UUID directly if injected.
        poisoned_static = json.dumps(
            [
                {
                    "asic": {
                        "market_name": f"MI300X {planted_bdf} {planted_uuid} {planted_path}",
                        "target_graphics_version": "gfx942:sramecc+:xnack-",
                    },
                    "driver": {"version": f"{planted_path}/6.12"},
                }
            ]
        )
        with mock.patch.object(
            fp_mod,
            "_run_cmd",
            side_effect=lambda args, timeout=3.0: poisoned_static
            if args == ["amd-smi", "static", "--json"]
            else "",
        ):
            smi = fp_mod._probe_amd_smi()
        self.assertEqual(smi["arch_name"], "gfx942")
        self.assertIsNone(smi["marketing_name"])
        self.assertIsNone(smi["driver_version"])

        bad_bdf = copy.deepcopy(fp)
        bad_bdf["accelerator"]["marketing_name"] = f"AMD GPU {planted_bdf}"
        with self.assertRaises(ValueError):
            validate_fingerprint_allowlist(bad_bdf)

        bad_uuid = copy.deepcopy(fp)
        bad_uuid["accelerator"]["marketing_name"] = planted_uuid
        with self.assertRaises(ValueError):
            validate_fingerprint_allowlist(bad_uuid)

    def test_preferred_blas_library_recognizes_hipblaslt_env(self) -> None:
        from numdiff_kit.fingerprint import _get_preferred_blas_library

        default_enum = mock.MagicMock()
        default_enum.name = "Default"
        with mock.patch.object(
            torch.backends.cuda, "preferred_blas_library", return_value=default_enum, create=True
        ):
            self.assertEqual(
                _get_preferred_blas_library(is_rocm=True, env_map={"TORCH_BLAS_PREFER_HIPBLASLT": "1"}),
                "hipblaslt",
            )
            self.assertEqual(
                _get_preferred_blas_library(is_rocm=True, env_map={"TORCH_BLAS_PREFER_HIPBLASLT": "0"}),
                "hipblas",
            )
            self.assertEqual(
                _get_preferred_blas_library(is_rocm=True, env_map={"TORCH_BLAS_PREFER_CUBLASLT": "1"}),
                "hipblaslt",
            )
            self.assertEqual(
                _get_preferred_blas_library(is_rocm=False, env_map={"TORCH_BLAS_PREFER_HIPBLASLT": "1"}),
                "default",
            )
            self.assertEqual(
                _get_preferred_blas_library(is_rocm=False, env_map={"TORCH_BLAS_PREFER_CUBLASLT": "1"}),
                "cublaslt",
            )

    def test_headless_container_without_sys_class_drm_and_renderd_fallback(self) -> None:
        from numdiff_kit import fingerprint as fp_mod

        fake_props = mock.MagicMock()
        fake_props.gcnArchName = "gfx942:sramecc+:xnack-"
        fake_props.major = 9
        fake_props.minor = 4

        # Case 1: /sys/class/drm completely absent inside headless ROCm container
        with (
            mock.patch.object(fp_mod.glob, "glob", return_value=[]),
            mock.patch.object(fp_mod, "_read_first_line", return_value=None),
            mock.patch.object(fp_mod.os.path, "isdir", return_value=False),
            mock.patch.object(fp_mod, "_run_cmd", return_value=""),
            mock.patch.object(torch.version, "hip", "7.17.26434", create=True),
            mock.patch.object(torch.version, "cuda", None, create=True),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "device_count", return_value=1),
            mock.patch.object(torch.cuda, "get_device_name", return_value="AMD Instinct MI300X VF"),
            mock.patch.object(torch.cuda, "get_device_properties", return_value=fake_props),
            mock.patch.object(fp_mod, "probe_sdpa_backends", return_value=["math", "flash", "efficient"]),
        ):
            fp_nodrm = collect_fingerprint(device="cuda", env={"TORCH_BLAS_PREFER_HIPBLASLT": "1"})

        validate_fingerprint_allowlist(fp_nodrm, require_all_current_keys=True)
        self.assertEqual(fp_nodrm["runtime"]["backend"], "rocm")
        self.assertEqual(fp_nodrm["accelerator"]["device_type"], "rocm")
        self.assertEqual(fp_nodrm["accelerator"]["arch_name"], "gfx942")
        self.assertEqual(fp_nodrm["accelerator"]["drm_vendor_device"], [])
        self.assertFalse(fp_nodrm["accelerator"]["sysfs_telemetry_available"])
        self.assertEqual(fp_nodrm["determinism_switches"]["preferred_blas_library"], "hipblaslt")

        # Case 2: only /sys/class/drm/renderD128/device is exposed (no card*)
        def fake_glob(pat: str) -> list[str]:
            if pat == "/sys/class/drm/renderD*/device":
                return ["/sys/class/drm/renderD128/device"]
            return []

        def fake_read_render(path: str) -> str | None:
            if path.endswith("/vendor"):
                return "0x1002"
            if path.endswith("/device"):
                return "0x74b5"
            return None

        with (
            mock.patch.object(fp_mod.glob, "glob", side_effect=fake_glob),
            mock.patch.object(fp_mod, "_read_first_line", side_effect=fake_read_render),
            mock.patch.object(fp_mod.os.path, "isfile", return_value=False),
            mock.patch.object(fp_mod.os.path, "isdir", return_value=False),
            mock.patch.object(fp_mod, "_run_cmd", return_value=""),
        ):
            info_render = fp_mod._probe_amd_sysfs()
        self.assertEqual(info_render["drm_vendor_device"], ["0x1002:0x74b5"])
        self.assertFalse(info_render["sysfs_telemetry_available"])

    def test_amd_devcloud_smoke_script_syntax_and_no_rocm_guard(self) -> None:
        import subprocess
        from pathlib import Path

        script = Path(__file__).resolve().parents[1] / "scripts" / "amd_devcloud_smoke.sh"
        self.assertTrue(script.is_file(), f"Missing script: {script}")

        syn = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
        self.assertEqual(syn.returncode, 0, f"bash -n failed: {syn.stderr}")

        # Negative control: stub python with torch.version.hip = None must exit non-zero clearly
        with tempfile.TemporaryDirectory() as tmp_dir:
            stub_bin = Path(tmp_dir) / "fake_cpu_python.sh"
            stub_bin.write_text(
                "#!/usr/bin/env bash\n"
                "exec python3 -c '\n"
                "import sys, types\n"
                "t = types.SimpleNamespace(__version__=\"2.15.0+cpu\", version=types.SimpleNamespace(hip=None), "
                "cuda=types.SimpleNamespace(is_available=lambda: False))\n"
                "sys.modules[\"torch\"] = t\n"
                "exec(sys.stdin.read())\n"
                "'\n",
                encoding="utf-8",
            )
            os.chmod(stub_bin, 0o755)
            out_dir = Path(tmp_dir) / "out"
            env = {**os.environ, "PYTHON_BIN": str(stub_bin)}
            proc = subprocess.run(
                ["bash", str(script), str(out_dir)],
                capture_output=True,
                text=True,
                env=env,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("requires a ROCm-enabled PyTorch build", proc.stderr)
            self.assertIn("--no-deps", proc.stderr)
            self.assertFalse(out_dir.exists())


class TestNewProbeAxesUnitCPU(unittest.TestCase):
    """Unit tests for all new v0.2.0 probe axes (`E0_repeat_N`, `E5`, `E6`, `E7`, `E9`, `E10`, `E11`, `E13`)."""

    def test_e0_repeat_n_aggregation_logic(self) -> None:
        base_logits = torch.tensor([[1.0, 2.0, 3.0], [0.5, -0.5, 0.0]], dtype=torch.float32)
        t0 = torch.ones((2, 4), dtype=torch.float32)
        t1 = torch.zeros((2, 4), dtype=torch.float32)
        base_rec = [
            {"module": "wte", "tensor": t0, "gemm_kn": None},
            {"module": "h.0.c_proj", "tensor": t1, "gemm_kn": [4, 4]},
        ]

        # Run 1: identical
        r1_logits = base_logits.clone()
        r1_rec = [
            {"module": "wte", "tensor": t0.clone(), "gemm_kn": None},
            {"module": "h.0.c_proj", "tensor": t1.clone(), "gemm_kn": [4, 4]},
        ]

        # Run 2: small drift
        r2_logits = base_logits.clone()
        r2_logits[0, 0] += 1e-5
        t1_r2 = t1.clone()
        t1_r2[0, 1] = 1e-5
        r2_rec = [
            {"module": "wte", "tensor": t0.clone(), "gemm_kn": None},
            {"module": "h.0.c_proj", "tensor": t1_r2, "gemm_kn": [4, 4]},
        ]

        # Run 3: worst drift
        r3_logits = base_logits.clone()
        r3_logits[0, 0] += 1e-3
        t1_r3 = t1.clone()
        t1_r3[0, 1] = 2e-3
        r3_rec = [
            {"module": "wte", "tensor": t0.clone(), "gemm_kn": None},
            {"module": "h.0.c_proj", "tensor": t1_r3, "gemm_kn": [4, 4]},
        ]

        agg = aggregate_repeat_runs(
            base_logits,
            base_rec,
            [(r1_logits, r1_rec), (r2_logits, r2_rec), (r3_logits, r3_rec)],
            device="cpu",
            dtype=torch.float32,
            sweep_ms=(1, 2),
        )
        self.assertEqual(agg["n_runs"], 3)
        self.assertEqual(agg["n_bitwise_identical"], 1)
        self.assertFalse(agg["bitwise_equal"])
        self.assertAlmostEqual(agg["max_abs"], 1e-3, places=6)
        self.assertIsNotNone(agg["first_divergence"])
        self.assertEqual(agg["first_divergence"]["module"], "h.0.c_proj")
        self.assertAlmostEqual(agg["first_divergence"]["max_abs"], 2e-3, places=6)

    def test_e5_sdpa_backend_context_and_cpu_not_applicable(self) -> None:
        with sdpa_backend_context("auto"):
            q = torch.randn(1, 2, 4, 8)
            out_auto = torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal=True)
        with sdpa_backend_context("math"):
            out_math = torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal=True)
        self.assertEqual(out_auto.shape, out_math.shape)
        with self.assertRaises(ValueError):
            with sdpa_backend_context("invalid_backend"):
                pass

    def test_e7_extract_nondeterministic_ops_and_subprocess_worker(self) -> None:
        warnings_sample = [
            "cumsum_cuda_kernel does not have a deterministic implementation, but you set "
            "'torch.use_deterministic_algorithms(True, warn_only=True)'. "
            "(Triggered internally at /build/pytorch/aten/src/ATen/Context.cpp:123.)",
            "aten::index_add_ does not have a deterministic implementation, see docs.",
            "cumsum_cuda_kernel does not have a deterministic implementation (duplicate).",
            "Unrelated warning with /" + "ho" + "me/secret_user/file.py",
        ]
        ops = extract_nondeterministic_ops(warnings_sample)
        self.assertEqual(ops, ["cumsum_cuda_kernel", "aten::index_add_"])

        with tempfile.TemporaryDirectory() as tmp_dir:
            cfg = {
                "device": "cpu",
                "dtype": "float32",
                "hf_model": None,
                "seed": 0,
                "batch": 2,
                "seq": 4,
                "n_layer": 1,
                "d_model": 16,
                "n_head": 2,
                "vocab_size": 32,
                "ctx_len": 16,
                "sdpa_backend": "auto",
            }
            sub_res = _run_subprocess_capture(cfg, extra_env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}, deterministic_warn_only=True)
            self.assertIn("logits", sub_res)
            self.assertIn("records", sub_res)
            self.assertIn("warn_only_ops", sub_res)
            self.assertEqual(tuple(sub_res["logits"].shape), (4, 32))

    def test_e11_slice_records_to_seq(self) -> None:
        rec_base = [
            {"module": "wte", "tensor": torch.zeros((4, 8)), "gemm_kn": None},
            {"module": "attn_3d", "tensor": torch.zeros((2, 4, 8)), "gemm_kn": None},
            {"module": "wpe_pos0", "tensor": torch.zeros((8,)), "gemm_kn": None},
        ]
        t_long_2d = torch.arange(6 * 8, dtype=torch.float32).reshape(6, 8)
        t_long_3d = torch.arange(2 * 6 * 8, dtype=torch.float32).reshape(2, 6, 8)
        rec_long = [
            {"module": "wte", "tensor": t_long_2d, "gemm_kn": None},
            {"module": "attn_3d", "tensor": t_long_3d, "gemm_kn": None},
            {"module": "wpe_pos0", "tensor": torch.zeros((8,)), "gemm_kn": None},
        ]
        sliced = slice_records_to_seq(rec_base, rec_long, seq=4, long_seq=6)
        self.assertEqual(tuple(sliced[0]["tensor"].shape), (4, 8))
        self.assertTrue(torch.equal(sliced[0]["tensor"], t_long_2d[:4]))
        self.assertEqual(tuple(sliced[1]["tensor"].shape), (2, 4, 8))
        self.assertTrue(torch.equal(sliced[1]["tensor"], t_long_3d[:, :4, :]))
        self.assertEqual(tuple(sliced[2]["tensor"].shape), (8,))

    def test_e6_tf32_and_e10_reduced_precision_toggle_restoration(self) -> None:
        orig_tf32 = bool(getattr(torch.backends.cuda.matmul, "allow_tf32", False))
        orig_fp16 = bool(getattr(torch.backends.cuda.matmul, "allow_fp16_reduced_precision_reduction", True))
        orig_bf16 = bool(getattr(torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction", True))
        rocm_hidden_gpu = getattr(torch.version, "hip", None) is not None and not torch.cuda.is_available()
        try:
            if not rocm_hidden_gpu:
                torch.backends.cuda.matmul.allow_tf32 = not orig_tf32
                self.assertEqual(bool(torch.backends.cuda.matmul.allow_tf32), not orig_tf32)
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = not orig_fp16
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = not orig_bf16
            self.assertEqual(bool(torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction), not orig_fp16)
            self.assertEqual(bool(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction), not orig_bf16)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = orig_tf32
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = orig_fp16
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = orig_bf16
        self.assertEqual(bool(torch.backends.cuda.matmul.allow_tf32), orig_tf32)
        self.assertEqual(bool(torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction), orig_fp16)
        self.assertEqual(bool(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction), orig_bf16)

    def test_e9_blas_backend_fingerprint_normalization(self) -> None:
        from numdiff_kit.fingerprint import _get_preferred_blas_library

        fake_enum = mock.MagicMock()
        fake_enum.name = "Cublaslt"
        with mock.patch.object(torch.backends.cuda, "preferred_blas_library", return_value=fake_enum, create=True):
            self.assertEqual(_get_preferred_blas_library(is_rocm=False, env_map={}), "cublaslt")
            self.assertEqual(_get_preferred_blas_library(is_rocm=True, env_map={}), "hipblaslt")

    def test_cpu_run_suite_populates_all_new_axes_and_mocked_compile(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            with mock.patch("torch.compile", side_effect=lambda m, dynamic=False: m):
                res = run_suite(
                    tag="cpu_v020",
                    out_dir=tmp_dir,
                    device_str="cpu",
                    dtype_str="float32",
                    n_layer=1,
                    d_model=16,
                    n_head=2,
                    vocab_size=32,
                    ctx_len=16,
                    batch=2,
                    seq=4,
                    gen_steps=2,
                    repeat=3,
                    seqlens=(5, 8, 20),
                    compile_model=True,
                    sweep_ms=(1, 2),
                )
            exps = res["experiments"]
            self.assertEqual(exps["E0_repeat_N"]["n_runs"], 3)
            self.assertEqual(exps["E0_repeat_N"]["n_bitwise_identical"], 3)
            self.assertEqual(exps["E5_sdpa_auto_vs_alt"]["status"], "not_applicable")
            self.assertEqual(exps["E6_tf32_off_vs_on"]["status"], "not_applicable")
            self.assertEqual(exps["E7_deterministic_on_vs_off"]["status"], "not_applicable")
            self.assertEqual(exps["E9_blas_backend"]["status"], "not_applicable")
            self.assertEqual(exps["E10_reduced_precision_reduction_off_vs_on"]["status"], "not_applicable")
            self.assertIn("bitwise_equal", exps["E11_seqlen_invariance_L4_vs_L5"])
            self.assertIn("bitwise_equal", exps["E11_seqlen_invariance_L4_vs_L8"])
            self.assertEqual(exps["E11_seqlen_invariance_L4_vs_L20"]["status"], "not_applicable")
            self.assertTrue(exps["E13_eager_vs_compile"]["bitwise_equal"])

    def test_compositor_guardrail_flags_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            with self.assertRaises(ValueError):
                run_suite(tag="bad_mem", out_dir=tmp_dir, device_str="cpu", max_gpu_mem_fraction=1.5)
            with self.assertRaises(ValueError):
                run_suite(tag="bad_sleep", out_dir=tmp_dir, device_str="cpu", inter_step_sleep_ms=-1.0)
            res = run_suite(
                tag="paced_cpu",
                out_dir=tmp_dir,
                device_str="cpu",
                dtype_str="float32",
                n_layer=1,
                d_model=16,
                n_head=2,
                vocab_size=32,
                ctx_len=16,
                batch=2,
                seq=4,
                gen_steps=1,
                repeat=2,
                seqlens=(5,),
                max_gpu_mem_fraction=0.60,
                inter_step_sleep_ms=2.0,
                sweep_ms=(1, 2),
            )
            self.assertEqual(res["config"]["max_gpu_mem_fraction"], 0.60)
            self.assertEqual(res["config"]["inter_step_sleep_ms"], 2.0)

    def test_gemma4_micro_config_hooks_and_seqlen_slicing_cpu(self) -> None:
        try:
            from transformers import Gemma4Config, Gemma4ForConditionalGeneration, Gemma4TextConfig
        except ImportError:
            self.skipTest("transformers with Gemma4Config not installed in current PYTHONPATH")

        tcfg = Gemma4TextConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            global_head_dim=8,
            hidden_size_per_layer_input=8,
            vocab_size_per_layer_input=64,
            layer_types=["sliding_attention", "full_attention"],
            sliding_window=8,
            max_position_embeddings=64,
            use_cache=False,
        )
        cfg = Gemma4Config(text_config=tcfg, vision_config=None, audio_config=None)
        torch.manual_seed(0)
        micro_model = Gemma4ForConditionalGeneration(cfg).eval()

        with tempfile.TemporaryDirectory() as tmp_dir:
            model_dir = os.path.join(tmp_dir, "micro_gemma4")
            out_dir = os.path.join(tmp_dir, "out")
            micro_model.save_pretrained(model_dir)
            res = run_suite(
                tag="gemma4_micro_bf16",
                out_dir=out_dir,
                device_str="cpu",
                dtype_str="bfloat16",
                hf_model=model_dir,
                batch=2,
                seq=8,
                gen_steps=2,
                repeat=2,
                seqlens=(9, 16),
                max_gpu_mem_fraction=0.60,
                inter_step_sleep_ms=1.0,
                sweep_ms=(1, 2),
            )
            exps = res["experiments"]
            self.assertEqual(res["config"]["vocab_size"], 64)
            self.assertEqual(res["config"]["d_model"], 32)
            self.assertEqual(exps["E0_repeat_N"]["n_runs"], 2)
            self.assertIn("bitwise_equal", exps["E1_batch1_vs_batch2"])
            self.assertIn("bitwise_equal", exps["E11_seqlen_invariance_L8_vs_L9"])
            self.assertIn("bitwise_equal", exps["E11_seqlen_invariance_L8_vs_L16"])
            saved_pt = torch.load(os.path.join(out_dir, "gemma4_micro_bf16.pt"), map_location="cpu", weights_only=True)
            mod_names = [r["module"] for r in saved_pt["records"]]
            self.assertTrue(any(m.endswith("embed_tokens_per_layer") for m in mod_names))
            self.assertTrue(any(m.endswith("per_layer_model_projection") for m in mod_names))


class TestReportSchemaAndExitCodes(unittest.TestCase):
    """Test report schema validation, weights_only=True safety, run_device reporting, legacy compatibility, and CLI exit codes."""

    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.base_dir = self.tmp_dir.name
        self.fp = collect_fingerprint(device="cpu", env={})

        logits_a = torch.tensor([[0.1, 0.9, -0.5], [1.2, 0.3, -0.1]], dtype=torch.float32)
        logits_b = logits_a.clone()
        logits_b[0, 0] += 1e-4  # small perturbation, no argmax flip

        rec_a = [{"module": "h.0.c_attn", "tensor": logits_a, "gemm_kn": [4, 4]}]
        rec_b = [{"module": "h.0.c_attn", "tensor": logits_b, "gemm_kn": [4, 4]}]

        self.pt_a = os.path.join(self.base_dir, "a.pt")
        self.pt_b_same = os.path.join(self.base_dir, "b_same.pt")
        self.pt_b_diff = os.path.join(self.base_dir, "b_diff.pt")

        torch.save(
            {"config": {"device": "cpu"}, "env": self.fp, "logits": logits_a, "records": rec_a},
            self.pt_a,
        )
        torch.save(
            {"config": {"device": "cpu"}, "env": self.fp, "logits": logits_a.clone(), "records": rec_a},
            self.pt_b_same,
        )
        torch.save(
            {"config": {"device": "cpu"}, "env": self.fp, "logits": logits_b, "records": rec_b},
            self.pt_b_diff,
        )

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_compare_rejects_untrusted_pickle_payload_weights_only(self) -> None:
        marker_path = os.path.join(self.base_dir, "pwned_marker.txt")
        malicious_pt = os.path.join(self.base_dir, "malicious.pt")
        out_json = os.path.join(self.base_dir, "malicious_cmp.json")

        torch.save({"payload": _UntrustedPicklePayload(marker_path)}, malicious_pt)
        self.assertFalse(os.path.exists(marker_path))

        err_buf = io.StringIO()
        with contextlib.redirect_stderr(err_buf):
            rc = cli_main(["compare", malicious_pt, self.pt_a, "--json", out_json])

        err_msg = err_buf.getvalue()
        self.assertEqual(rc, 2)
        self.assertIn("Rejected untrusted or invalid artifact", err_msg)
        self.assertIn("weights_only=True", err_msg)
        self.assertFalse(os.path.exists(marker_path))

    def test_legacy_v010_artifact_compatibility(self) -> None:
        legacy_fp = copy.deepcopy(self.fp)
        for sec, opt_keys in LEGACY_OPTIONAL_SCHEMA.items():
            for k in opt_keys:
                legacy_fp[sec].pop(k, None)
        legacy_pt = os.path.join(self.base_dir, "legacy_v010.pt")
        logits = torch.tensor([[0.1, 0.9, -0.5]], dtype=torch.float32)
        rec = [{"module": "h.0.c_attn", "tensor": logits, "gemm_kn": [4, 4]}]
        torch.save({"config": {"device": "cpu"}, "env": legacy_fp, "logits": logits, "records": rec}, legacy_pt)

        cmp_doc = compare_saved(legacy_pt, legacy_pt, sweep_ms=(1, 2))
        rep_doc = build_report_from_compare(cmp_doc)
        validate_report_schema(rep_doc)
        md = render_markdown_report(rep_doc)
        self.assertIn("# numdiff-kit Comparison Report", md)

    def test_report_records_actual_run_device_cpu(self) -> None:
        run_out = os.path.join(self.base_dir, "cpu_runs")
        run_suite(
            tag="r1",
            out_dir=run_out,
            device_str="cpu",
            dtype_str="float32",
            n_layer=1,
            d_model=16,
            n_head=2,
            vocab_size=64,
            ctx_len=16,
            batch=2,
            seq=4,
            gen_steps=0,
            seed=0,
            sweep_ms=(1, 2),
        )
        cmp_doc = compare_saved(
            os.path.join(run_out, "r1.pt"),
            os.path.join(run_out, "r1.pt"),
            sweep_ms=(1, 2),
        )
        rep_doc = build_report_from_compare(cmp_doc)
        validate_report_schema(rep_doc)
        self.assertEqual(rep_doc["a_env"]["run_device"], "cpu")
        self.assertEqual(rep_doc["b_env"]["run_device"], "cpu")

        md = render_markdown_report(rep_doc)
        self.assertIn("| Run Device (`run_device`) | `cpu` | `cpu` |", md)
        self.assertIn("| Torch Build Backend |", md)

        missing_dev = copy.deepcopy(rep_doc)
        del missing_dev["a_env"]["run_device"]
        with self.assertRaises(ValueError):
            validate_report_schema(missing_dev)

    def test_report_schema_validation_and_markdown_rendering(self) -> None:
        cmp_doc = compare_saved(self.pt_a, self.pt_b_diff, sweep_ms=(1, 2, 4))
        rep_doc = build_report_from_compare(cmp_doc, max_abs_threshold=1e-3)
        validate_report_schema(rep_doc)
        self.assertEqual(rep_doc["status"], "pass")
        self.assertTrue(rep_doc["within_threshold"])
        self.assertEqual(rep_doc["exit_code"], 0)

        md = render_markdown_report(rep_doc)
        self.assertIn("# numdiff-kit Comparison Report", md)
        self.assertIn("`h.0.c_attn`", md)

        corrupted = copy.deepcopy(rep_doc)
        corrupted["schema_version"] = "invalid.v0"
        with self.assertRaises(ValueError):
            validate_report_schema(corrupted)

    def test_cli_exit_code_0_1_2(self) -> None:
        cmp_same_json = os.path.join(self.base_dir, "cmp_same.json")
        cmp_diff_json = os.path.join(self.base_dir, "cmp_diff.json")
        rep_json = os.path.join(self.base_dir, "rep.json")
        rep_md = os.path.join(self.base_dir, "rep.md")

        rc_cmp_same = cli_main(["compare", self.pt_a, self.pt_b_same, "--json", cmp_same_json])
        self.assertEqual(rc_cmp_same, 0)
        rc_rep_0 = cli_main(["report", cmp_same_json, "--out-json", rep_json, "--out-md", rep_md])
        self.assertEqual(rc_rep_0, 0)

        rc_cmp_diff = cli_main(["compare", self.pt_a, self.pt_b_diff, "--json", cmp_diff_json, "--no-row-sweep"])
        self.assertEqual(rc_cmp_diff, 0)
        rc_rep_1 = cli_main(["report", cmp_diff_json])
        self.assertEqual(rc_rep_1, 1)

        rc_rep_pass = cli_main(["report", cmp_diff_json, "--max-abs-threshold", "0.001"])
        self.assertEqual(rc_rep_pass, 0)

        rc_rep_fail = cli_main(["report", cmp_diff_json, "--max-abs-threshold", "1e-6"])
        self.assertEqual(rc_rep_fail, 1)

        rc_err_missing = cli_main(["report", os.path.join(self.base_dir, "nonexistent.json")])
        self.assertEqual(rc_err_missing, 2)

        rc_err_args = cli_main(["unknown-subcommand"])
        self.assertEqual(rc_err_args, 2)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA/ROCm GPU required for GPU probe integration tests")
class TestGPUProbesIntegration(unittest.TestCase):
    """GPU integration tests skipped automatically when no CUDA/ROCm device is available."""

    def test_gpu_fingerprint_and_planted_uuid_counterexample(self) -> None:
        planted_uuid = "GPU-" + "fedcba98-7654-3210-fedc-ba9876543210"
        planted_host = "gpu-secret-host.local"
        planted_home = "/" + "ho" + "me/gpu_secret_operator"
        fp = collect_fingerprint(
            device="cuda",
            env={
                "CUDA_VISIBLE_DEVICES": planted_uuid,
                "HOSTNAME": planted_host,
                "HOME": planted_home,
            },
        )
        validate_fingerprint_allowlist(fp, require_all_current_keys=True)
        raw = json.dumps(fp)
        self.assertNotIn(planted_uuid, raw)
        self.assertNotIn(planted_host, raw)
        self.assertNotIn(planted_home, raw)
        self.assertEqual(fp["run_device"], "cuda")

    def test_gpu_run_suite_fp32_and_bf16_probes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            res_fp32 = run_suite(
                tag="gpu_ut_fp32",
                out_dir=tmp_dir,
                device_str="cuda",
                dtype_str="float32",
                n_layer=1,
                d_model=32,
                n_head=2,
                vocab_size=64,
                ctx_len=32,
                batch=2,
                seq=8,
                gen_steps=2,
                repeat=2,
                seqlens=(9, 16),
                sweep_ms=(1, 2),
            )
            exps32 = res_fp32["experiments"]
            self.assertEqual(exps32["E0_repeat_N"]["n_runs"], 2)
            self.assertIn("bitwise_equal", exps32["E6_tf32_off_vs_on"])
            self.assertIn("bitwise_equal", exps32["E7_deterministic_on_vs_off"])
            self.assertEqual(exps32["E10_reduced_precision_reduction_off_vs_on"]["status"], "not_applicable")
            self.assertIn("bitwise_equal", exps32["E11_seqlen_invariance_L8_vs_L9"])
            self.assertIn("bitwise_equal", exps32["E11_seqlen_invariance_L8_vs_L16"])

            res_bf16 = run_suite(
                tag="gpu_ut_bf16",
                out_dir=tmp_dir,
                device_str="cuda",
                dtype_str="bfloat16",
                n_layer=1,
                d_model=32,
                n_head=2,
                vocab_size=64,
                ctx_len=32,
                batch=2,
                seq=8,
                gen_steps=0,
                repeat=2,
                seqlens=(9, 16),
                sweep_ms=(1, 2),
            )
            exps16 = res_bf16["experiments"]
            self.assertEqual(exps16["E6_tf32_off_vs_on"]["status"], "not_applicable")
            self.assertIn("bitwise_equal", exps16["E10_reduced_precision_reduction_off_vs_on"])


class TestReadmeNumbersScript(unittest.TestCase):
    """Tests scripts/check_readme_numbers.py rendering and cell-by-cell verification."""

    def test_check_readme_numbers_render_and_verify(self) -> None:
        import importlib.util
        import io
        from contextlib import redirect_stdout
        from pathlib import Path

        script_path = Path(__file__).resolve().parents[1] / "scripts" / "check_readme_numbers.py"
        spec = importlib.util.spec_from_file_location("check_readme_numbers", script_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            amd_dir = tmp_path / "amd"
            nv_dir = tmp_path / "nvidia"
            amd_dir.mkdir()
            nv_dir.mkdir()

            sample_doc = {
                "env": {
                    "accelerator": {"arch_name": "gfx1101", "marketing_name": "AMD Radeon RX 7800 XT"},
                    "runtime": {"backend": "rocm"},
                    "framework": {"torch_version": "2.16.0+rocm7.14"},
                },
                "experiments": {
                    "E0_repeat_N": {"n_runs": 20, "n_bitwise_identical": 20, "bitwise_equal": True, "max_abs": 0.0, "max_ulp": 0, "argmax_flips": 0, "first_divergence": None},
                    "E1_batch1_vs_batch8": {"bitwise_equal": True, "max_abs": 0.0, "max_ulp": 0, "argmax_flips": 0, "first_divergence": None},
                    "E1b_decode_shape_batch1_vs_batch8": {"bitwise_equal": True, "max_abs": 0.0, "max_ulp": 0, "argmax_flips": 0, "first_divergence": None},
                    "E5_sdpa_auto_vs_math": {"bitwise_equal": False, "max_abs": 1.25e-5, "max_ulp": 128, "argmax_flips": 0, "first_divergence": {"module": "h.0.attn_out"}},
                    "E6_tf32_off_vs_on": {"bitwise_equal": True, "max_abs": 0.0, "max_ulp": 0, "argmax_flips": 0, "first_divergence": None},
                    "E7_deterministic_on_vs_off": {"bitwise_equal": True, "max_abs": 0.0, "max_ulp": 0, "argmax_flips": 0, "first_divergence": None},
                    "E9_blas_backend_hipblaslt_vs_hipblas": {"bitwise_equal": False, "max_abs": 1.5e-4, "max_ulp": 1024, "argmax_flips": 0, "first_divergence": {"module": "h.0.c_attn"}},
                    "E10_reduced_precision_reduction_off_vs_on": {"status": "not_applicable", "reason": "FP32 run."},
                    "E11_seqlen_invariance_L64_vs_L65": {"bitwise_equal": True, "max_abs": 0.0, "max_ulp": 0, "argmax_flips": 0, "first_divergence": None},
                    "E11_seqlen_invariance_L64_vs_L128": {"bitwise_equal": True, "max_abs": 0.0, "max_ulp": 0, "argmax_flips": 0, "first_divergence": None},
                },
            }
            nv_doc = json.loads(json.dumps(sample_doc))
            nv_doc["env"]["accelerator"] = {"arch_name": "sm_75", "marketing_name": "Tesla T4"}
            nv_doc["env"]["runtime"] = {"backend": "cuda"}
            nv_doc["env"]["framework"] = {"torch_version": "2.5.1+cu124"}

            for tag in ("tinygpt_fp32", "tinygpt_bf16", "qwen25_05b_bf16", "gemma4_e4b_bf16"):
                (amd_dir / f"{tag}.json").write_text(json.dumps(sample_doc), encoding="utf-8")
                (nv_dir / f"{tag}.json").write_text(json.dumps(nv_doc), encoding="utf-8")

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_render = mod.main(["--amd-dir", str(amd_dir), "--nvidia-dir", str(nv_dir), "--render"])
            self.assertEqual(rc_render, 0)
            rendered = buf.getvalue()

            readme_file = tmp_path / "README.md"
            readme_file.write_text(f"# Header\n\n{rendered}\n", encoding="utf-8")
            out_json = tmp_path / "check.json"
            buf_chk = io.StringIO()
            with redirect_stdout(buf_chk):
                rc_chk = mod.main([
                    "--readme", str(readme_file),
                    "--amd-dir", str(amd_dir),
                    "--nvidia-dir", str(nv_dir),
                    "--out-json", str(out_json),
                ])
            self.assertEqual(rc_chk, 0)
            chk_report = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(chk_report["mismatched_cells"], 0)
            self.assertGreater(chk_report["total_cells_checked"], 30)

            corrupted = readme_file.read_text(encoding="utf-8").replace("`True`", "`False`", 1)
            readme_file.write_text(corrupted, encoding="utf-8")
            with redirect_stdout(io.StringIO()):
                rc_bad = mod.main([
                    "--readme", str(readme_file),
                    "--amd-dir", str(amd_dir),
                    "--nvidia-dir", str(nv_dir),
                    "--out-json", str(out_json),
                ])
            self.assertEqual(rc_bad, 1)
            bad_report = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(bad_report["mismatched_cells"], 1)


class TestMultiDeviceTPUSupport(unittest.TestCase):
    """Offline CPU unit tests for PyTorch/XLA TPU fingerprinting, schema allowlist, and perturbation axes."""

    def test_tpu_device_kind_normalization_and_leak_rejection(self) -> None:
        from numdiff_kit.tpu import normalize_tpu_device_kind

        self.assertEqual(
            normalize_tpu_device_kind("TPU v5 lite"),
            ("TPU v5e", "tpu_v5e", "Google Cloud TPU v5e"),
        )
        self.assertEqual(
            normalize_tpu_device_kind("v5litepod-1"),
            ("TPU v5e-1", "tpu_v5e", "Google Cloud TPU v5e"),
        )
        self.assertEqual(
            normalize_tpu_device_kind("v6e-1"),
            ("TPU v6e-1", "tpu_v6e", "Google Cloud TPU v6e"),
        )
        # Reject URLs, tokens, runtime IDs, paths, and arbitrary strings
        planted_ip = ".".join(("10", "0", "0", "1")) + ":8470"
        planted_tok = "Bearer " + "ya" + "29.fake-token"
        for bad in (
            "https://foo-colab.googleusercontent.com",
            "runtimes/tpu-secret-1234",
            planted_tok,
            planted_ip,
            "/dev/accel0",
            "arbitrary_hostname.internal",
        ):
            self.assertEqual(normalize_tpu_device_kind(bad), (None, None, None))

    def test_tpu_fingerprint_schema_allowlist_and_secret_counterexamples(self) -> None:
        from unittest import mock

        from numdiff_kit.fingerprint import _infer_topology_category, validate_fingerprint_allowlist

        fake_tpu_info = {
            "torch_xla_version": "2.6.0",
            "jax_version": "0.5.0",
            "libtpu_version": "0.0.12",
            "xla_runtime": "pjrt:tpu",
            "pjrt_device": "tpu",
            "tpu_device_kind": "TPU v5e-1",
            "arch_name": "tpu_v5e",
            "marketing_name": "Google Cloud TPU v5e",
            "device_count": 1,
            "xla_matmul_precision": "default",
        }
        planted_oauth = "Bearer " + "ya" + "29.secret_token_value"
        fake_env = {
            "PJRT_DEVICE": "TPU",
            "XLA_USE_BF16": "0",
            "XLA_DOWNCAST_BF16": "1",
            "XLA_IR_DEBUG": "0",
            "XLA_HLO_DEBUG": "0",
            "XLA_USE_SPMD": "false",
            "COLAB_TPU_ADDR": "https://secret-proxy.googleusercontent.com",
            "COLAB_RUNTIME_TOKEN": planted_oauth,
            "HOSTNAME": "colab-tpu-worker-secret",
        }
        fake_dev = mock.MagicMock(spec=torch.device)
        fake_dev.type = "xla"
        fake_dev.__str__.return_value = "xla:0"

        with (
            mock.patch("numdiff_kit.fingerprint.resolve_device", return_value=fake_dev),
            mock.patch("numdiff_kit.fingerprint.probe_tpu_info", return_value=fake_tpu_info),
        ):
            fp = collect_fingerprint(device="tpu", env=fake_env)

        validate_fingerprint_allowlist(fp, require_all_current_keys=True)
        self.assertEqual(fp["run_device"], "xla:0")
        self.assertEqual(fp["framework"]["torch_xla_version"], "2.6.0")
        self.assertEqual(fp["framework"]["jax_version"], "0.5.0")
        self.assertEqual(fp["runtime"]["backend"], "xla")
        self.assertEqual(fp["runtime"]["xla_runtime"], "pjrt:tpu")
        self.assertEqual(fp["runtime"]["libtpu_version"], "0.0.12")
        self.assertEqual(fp["accelerator"]["device_type"], "tpu")
        self.assertEqual(fp["accelerator"]["device_count"], 1)
        self.assertEqual(fp["accelerator"]["arch_name"], "tpu_v5e")
        self.assertEqual(fp["accelerator"]["marketing_name"], "Google Cloud TPU v5e")
        self.assertEqual(fp["accelerator"]["tpu_device_kind"], "TPU v5e-1")
        self.assertEqual(fp["topology"]["category"], "single_accelerator")
        self.assertEqual(fp["determinism_switches"]["xla_matmul_precision"], "default")
        self.assertEqual(fp["determinism_switches"]["xla_use_bf16"], "0")
        self.assertEqual(fp["determinism_switches"]["xla_downcast_bf16"], "1")
        self.assertEqual(fp["determinism_switches"]["xla_tpu_spmd_enabled"], "false")

        raw = json.dumps(fp)
        for secret in ("googleusercontent.com", "ya29.secret", "colab-tpu-worker-secret"):
            self.assertNotIn(secret, raw)

        # Negative counterexamples: planted Colab URLs, tokens, or runtime IDs must fail allowlist validation
        for bad_val in (
            "https://tpu-proxy.colab.googleusercontent.com/api",
            "runtimes/abc-123-def",
            "Bearer " + "ya" + "29.planted-oauth-token",
            "X-Colab-Runtime-Proxy-Token=secret",
        ):
            bad_fp = copy.deepcopy(fp)
            bad_fp["accelerator"]["marketing_name"] = bad_val
            with self.assertRaises(ValueError):
                validate_fingerprint_allowlist(bad_fp, require_all_current_keys=True)

        # Backward compatibility: legacy v0.2 fingerprint lacking TPU optional keys still validates
        legacy_fp = copy.deepcopy(fp)
        for sec, keys in (
            ("framework", ("torch_tpu_version", "torch_xla_version", "jax_version")),
            ("runtime", ("xla_runtime", "libtpu_version")),
            ("accelerator", ("tpu_device_kind",)),
            (
                "determinism_switches",
                (
                    "xla_matmul_precision",
                    "xla_use_bf16",
                    "xla_downcast_bf16",
                    "xla_ir_debug",
                    "xla_hlo_debug",
                    "xla_tpu_spmd_enabled",
                ),
            ),
        ):
            for k in keys:
                legacy_fp[sec].pop(k, None)
        validate_fingerprint_allowlist(legacy_fp, require_all_current_keys=False)

        # Topology ICI check for multi-chip TPU
        self.assertEqual(_infer_topology_category("xla", 1), "single_accelerator")
        self.assertEqual(_infer_topology_category("xla", 4), "multi_accelerator_ici")

    def test_tpu_resolve_device_unavailable_and_auto(self) -> None:
        from unittest import mock

        from numdiff_kit.tpu import resolve_device

        with mock.patch("numdiff_kit.tpu._import_torch_xla", return_value=None):
            with self.assertRaises(RuntimeError):
                resolve_device("tpu")
            with self.assertRaises(RuntimeError):
                resolve_device("xla:0")

        fake_xla = torch.device("cpu")
        with (
            mock.patch("torch.cuda.is_available", return_value=False),
            mock.patch("numdiff_kit.tpu.is_tpu_available", return_value=True),
            mock.patch("numdiff_kit.tpu.get_xla_device", return_value=fake_xla),
        ):
            self.assertEqual(resolve_device("auto"), fake_xla)
            self.assertEqual(resolve_device("tpu"), fake_xla)

    def test_tpu_run_suite_stub_precision_axes_and_single_process(self) -> None:
        from unittest import mock

        from numdiff_kit.fingerprint import validate_fingerprint_allowlist

        prec_state = {"current": "default", "history": []}

        def _fake_get_prec() -> str:
            return str(prec_state["current"])

        def _fake_set_prec(val: str) -> bool:
            prec_state["current"] = val
            prec_state["history"].append(val)
            return True

        fake_tpu_info = {
            "torch_xla_version": "2.6.0",
            "jax_version": None,
            "libtpu_version": "0.0.12",
            "xla_runtime": "pjrt:tpu",
            "pjrt_device": "tpu",
            "tpu_device_kind": "TPU v5e-1",
            "arch_name": "tpu_v5e",
            "marketing_name": "Google Cloud TPU v5e",
            "device_count": 1,
            "xla_matmul_precision": "default",
        }
        sync_calls = {"n": 0}

        def _fake_sync(_dev=None) -> None:
            sync_calls["n"] += 1

        with tempfile.TemporaryDirectory() as tmp_dir:
            with (
                mock.patch("numdiff_kit.runner.resolve_device", return_value=torch.device("cpu")),
                mock.patch("numdiff_kit.compare.resolve_device", return_value=torch.device("cpu")),
                mock.patch("numdiff_kit.fingerprint.resolve_device", return_value=torch.device("cpu")),
                mock.patch("numdiff_kit.runner.is_xla_device", return_value=True),
                mock.patch("numdiff_kit.compare.is_xla_device", return_value=True),
                mock.patch("numdiff_kit.fingerprint.is_xla_device", return_value=True),
                mock.patch("numdiff_kit.runner.sync_xla", side_effect=_fake_sync),
                mock.patch("numdiff_kit.compare.sync_xla", side_effect=_fake_sync),
                mock.patch("numdiff_kit.runner.get_xla_matmul_precision", side_effect=_fake_get_prec),
                mock.patch("numdiff_kit.runner.set_xla_matmul_precision", side_effect=_fake_set_prec),
                mock.patch("numdiff_kit.fingerprint.probe_tpu_info", return_value=fake_tpu_info),
                mock.patch("numdiff_kit.runner._run_subprocess_capture") as sub_mock,
            ):
                res_fp32 = run_suite(
                    tag="tpu_stub_fp32",
                    out_dir=tmp_dir,
                    device_str="tpu",
                    dtype_str="float32",
                    n_layer=1,
                    d_model=32,
                    n_head=2,
                    vocab_size=64,
                    ctx_len=32,
                    batch=2,
                    seq=8,
                    gen_steps=2,
                    repeat=2,
                    seqlens=(9, 16),
                    sweep_ms=(1, 2),
                )
                res_bf16 = run_suite(
                    tag="tpu_stub_bf16",
                    out_dir=tmp_dir,
                    device_str="tpu",
                    dtype_str="bfloat16",
                    n_layer=1,
                    d_model=32,
                    n_head=2,
                    vocab_size=64,
                    ctx_len=32,
                    batch=2,
                    seq=8,
                    gen_steps=2,
                    repeat=2,
                    seqlens=(9, 16),
                    sweep_ms=(1, 2),
                )

            # Single-process TPU invariant: subprocess worker must NEVER be invoked
            sub_mock.assert_not_called()
            self.assertGreater(sync_calls["n"], 0)
            self.assertEqual(prec_state["current"], "default")
            self.assertIn("high", prec_state["history"])
            self.assertIn("highest", prec_state["history"])

            validate_fingerprint_allowlist(res_fp32["env"], require_all_current_keys=True)
            exps32 = res_fp32["experiments"]
            self.assertIn("E6_tpu_matmul_precision_default_vs_high", exps32)
            self.assertIn("E6_tpu_matmul_precision_default_vs_highest", exps32)
            self.assertEqual(exps32["E6_tf32_off_vs_on"]["status"], "not_applicable")
            self.assertEqual(exps32["E7_deterministic_on_vs_off"]["status"], "not_applicable")
            self.assertEqual(exps32["E9_blas_backend"]["status"], "not_applicable")
            self.assertEqual(exps32["E10_reduced_precision_reduction_off_vs_on"]["status"], "not_applicable")
            self.assertIn("bitwise_equal", exps32["E0_repeat_N"])
            self.assertIn("bitwise_equal", exps32["E3_fp32_vs_bf16"])
            self.assertIn("bitwise_equal", exps32["E11_seqlen_invariance_L8_vs_L9"])

            exps16 = res_bf16["experiments"]
            self.assertEqual(exps16["E6_tpu_matmul_precision"]["status"], "not_applicable")

            # Verify compare + report work directly on saved TPU artifacts
            cmp_json = os.path.join(tmp_dir, "cmp.json")
            rc_cmp = cli_main([
                "compare",
                os.path.join(tmp_dir, "tpu_stub_fp32.pt"),
                os.path.join(tmp_dir, "tpu_stub_fp32.pt"),
                "--json",
                cmp_json,
                "--no-row-sweep",
            ])
            self.assertEqual(rc_cmp, 0)
            rc_rep = cli_main(["report", cmp_json])
            self.assertEqual(rc_rep, 0)

    def test_colab_tpu_smoke_script_syntax_and_no_tpu_guard(self) -> None:
        import subprocess
        import sys
        from pathlib import Path

        repo_root = Path(__file__).resolve().parents[1]
        smoke_script = repo_root / "scripts" / "colab_tpu_smoke.sh"
        self.assertTrue(smoke_script.is_file())

        proc_syntax = subprocess.run(["bash", "-n", str(smoke_script)], capture_output=True, text=True)
        self.assertEqual(proc_syntax.returncode, 0, proc_syntax.stderr)

        # Without torch_xla / active TPU, the smoke script must fail fast with exit code 2
        with tempfile.TemporaryDirectory() as tmp_dir:
            env = dict(os.environ)
            env["PYTHONPATH"] = str(repo_root / "src")
            env["PYTHON_BIN"] = sys.executable
            proc_guard = subprocess.run(
                ["bash", str(smoke_script), tmp_dir],
                capture_output=True,
                text=True,
                env=env,
            )
            self.assertEqual(proc_guard.returncode, 2)
            self.assertIn("PyTorch/XLA runtime with an active TPU", proc_guard.stderr)

    def test_native_torch_tpu_backend_fingerprint_and_precision_mapping(self) -> None:
        from unittest import mock

        from numdiff_kit.fingerprint import _infer_topology_category, collect_fingerprint, validate_fingerprint_allowlist
        from numdiff_kit.tpu import (
            get_xla_matmul_precision,
            is_xla_device,
            probe_tpu_info,
            set_xla_matmul_precision,
        )

        self.assertTrue(is_xla_device("tpu"))
        self.assertTrue(is_xla_device("tpu:0"))

        fake_accel = mock.MagicMock()
        fake_accel.is_available.return_value = True
        cur_dev = mock.MagicMock()
        cur_dev.type = "tpu"
        fake_accel.current_accelerator.return_value = cur_dev
        fake_accel.device_count.return_value = 1

        fake_tpu_mod = mock.MagicMock()
        fake_tpu_mod.get_device_name.return_value = "TPU v5e"

        prec_box = {"val": "medium"}

        def _fake_get_f32() -> str:
            return prec_box["val"]

        def _fake_set_f32(v: str) -> None:
            prec_box["val"] = v

        def _fake_pkg(*names: str) -> str | None:
            m = {"torch_tpu": "0.2.0", "libtpu": "0.0.50", "jax": "0.11.2"}
            for n in names:
                if n in m:
                    return m[n]
            return None

        fake_dev = mock.MagicMock(spec=torch.device)
        fake_dev.type = "tpu"
        fake_dev.__str__.return_value = "tpu:0"

        with (
            mock.patch.object(torch, "tpu", fake_tpu_mod, create=True),
            mock.patch.object(torch, "accelerator", fake_accel, create=True),
            mock.patch("numdiff_kit.tpu._import_torch_xla", return_value=None),
            mock.patch("numdiff_kit.tpu._pkg_version", side_effect=_fake_pkg),
            mock.patch("torch.get_float32_matmul_precision", side_effect=_fake_get_f32),
            mock.patch("torch.set_float32_matmul_precision", side_effect=_fake_set_f32),
            mock.patch("numdiff_kit.fingerprint.resolve_device", return_value=fake_dev),
        ):
            self.assertEqual(get_xla_matmul_precision(), "default")
            self.assertTrue(set_xla_matmul_precision("high"))
            self.assertEqual(prec_box["val"], "high")
            self.assertEqual(get_xla_matmul_precision(), "high")
            self.assertTrue(set_xla_matmul_precision("highest"))
            self.assertEqual(prec_box["val"], "highest")
            self.assertTrue(set_xla_matmul_precision("default"))
            self.assertEqual(prec_box["val"], "medium")

            info = probe_tpu_info(env={"PJRT_DEVICE": "TPU", "TPU_ACCELERATOR_TYPE": "v5e-1"}, active_xla=True)
            self.assertEqual(info["torch_tpu_version"], "0.2.0")
            self.assertIsNone(info["torch_xla_version"])
            self.assertEqual(info["libtpu_version"], "0.0.50")
            self.assertEqual(info["tpu_device_kind"], "TPU v5e-1")
            self.assertEqual(info["arch_name"], "tpu_v5e")
            self.assertEqual(info["device_count"], 1)

            fp = collect_fingerprint(device="tpu", env={"PJRT_DEVICE": "TPU", "TPU_ACCELERATOR_TYPE": "v5e-1"})
            validate_fingerprint_allowlist(fp, require_all_current_keys=True)
            self.assertEqual(fp["runtime"]["backend"], "torch_tpu")
            self.assertEqual(fp["framework"]["torch_tpu_version"], "0.2.0")
            self.assertEqual(fp["accelerator"]["device_type"], "tpu")
            self.assertEqual(fp["accelerator"]["tpu_device_kind"], "TPU v5e-1")
            self.assertEqual(_infer_topology_category("torch_tpu", 4), "multi_accelerator_ici")


if __name__ == "__main__":
    unittest.main()
