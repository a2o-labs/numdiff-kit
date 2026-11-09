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
        try:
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


if __name__ == "__main__":
    unittest.main()
