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
from numdiff_kit.fingerprint import ALLOWED_SCHEMA, collect_fingerprint, validate_fingerprint_allowlist
from numdiff_kit.report import build_report_from_compare, render_markdown_report, validate_report_schema
from numdiff_kit.runner import run_suite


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
        validate_fingerprint_allowlist(fp)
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
        validate_fingerprint_allowlist(fp)


class TestReportSchemaAndExitCodes(unittest.TestCase):
    """Test report schema validation, weights_only=True safety, run_device reporting, and CLI exit codes."""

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


if __name__ == "__main__":
    unittest.main()
