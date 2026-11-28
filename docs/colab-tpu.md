# Cloud TPU & Colab TPU (`v5e-1`, PyTorch/XLA) Guide

`numdiff-kit` supports Google Cloud TPU and Colab TPU runtimes (such as `v5e-1`) via **native PyTorch `torch_tpu`** (`PrivateUse1 -> 'tpu'`, `torch.device("tpu")`, shipped on 2026 Colab TPU v5e-1 runtimes with `libtpu`) and **PyTorch/XLA** (`torch_xla`, `torch.device("xla")`). Using native PyTorch on TPU keeps the exact `nn.Module` architecture, deterministic CPU weight seeding (`TinyGPT` and optional Hugging Face causal LMs), leaf-module forward-hook capture, and `weights_only=True` `.pt` artifact layout identical across CPU, NVIDIA CUDA, AMD ROCm, and Google Cloud TPU — so a `.pt` artifact captured on TPU can be compared directly against CPU or GPU runs via `numdiff-kit compare` and `numdiff-kit report`.

---

## 1. Installation (Preserve Preinstalled `torch`, `torch_xla`, and `libtpu`)

Colab TPU runtimes ship with a matched `torch` / `torch_xla` / `libtpu` stack. Install `numdiff-kit` with `--no-deps` so PyPI does not overwrite preinstalled packages:

```bash
pip install --no-deps -e .
```

Verify that PyTorch/XLA sees the TPU device before running probes:

```bash
python3 -c "import torch, torch_xla; print(torch.__version__, torch_xla.__version__, torch_xla.device())"
```

---

## 2. Running the Smoke Test

Use the dedicated single-process TPU smoke script:

```bash
bash scripts/colab_tpu_smoke.sh out_colab_tpu
```

The script:

1. Verifies an active PyTorch/XLA TPU runtime (exits `2` rather than silently falling back to CPU).
2. Captures an allowlisted TPU environment fingerprint (`numdiff-kit fingerprint --device tpu`).
3. Runs small seeded `TinyGPT` suites in `float32` (including TPU MXU matmul precision tiers) and `bfloat16`.
4. Runs `numdiff-kit compare` and `numdiff-kit report` and validates every emitted fingerprint against the strict zero-leak allowlist.

---

## 3. Allowlisted TPU Fingerprint Fields

The closed allowlist (`ALLOWED_SCHEMA` in `src/numdiff_kit/fingerprint.py`) explicitly includes the following TPU/XLA keys (also listed in `LEGACY_OPTIONAL_SCHEMA` for backward compatibility with v0.1/v0.2 artifacts):

- `framework.torch_tpu_version`: sanitized native `torch_tpu` package version if installed (or `null`).
- `framework.torch_xla_version`: sanitized `torch_xla` package version (or `null`).
- `framework.jax_version`: sanitized `jax` package metadata version if installed (or `null`, read without importing `jax` so single-process TPU ownership is never contested).
- `runtime.xla_runtime`: normalized PJRT/XLA runtime tag (e.g., `"pjrt:tpu"`).
- `runtime.libtpu_version`: sanitized `libtpu` package metadata version (or `null`).
- `accelerator.tpu_device_kind`: normalized TPU chip kind (e.g., `"TPU v5e"`), alongside `device_type="tpu"`, `arch_name="tpu_v5e"`, and `marketing_name="Google Cloud TPU v5e"`.
- `determinism_switches`: `xla_matmul_precision`, `xla_use_bf16`, `xla_downcast_bf16`, `xla_ir_debug`, `xla_hlo_debug`, and `xla_tpu_spmd_enabled`.

Proxy URLs, proxy tokens (`X-Colab-Runtime-Proxy-Token`, `Bearer`, `ya29.*`), Colab runtime IDs (`runtimes/...`), hostnames, IP addresses, and filesystem paths are never read or emitted and are explicitly rejected by `validate_fingerprint_allowlist()`.

---

## 4. Perturbation Axes on TPU/XLA

- **Native TPU/XLA axes**:
  - `E0_repeat` / `E0_repeat_N`: back-to-back XLA repeatability.
  - `E1_batch1_vs_batch<B>` and `E1b_decode_shape_batch1_vs_batch<B>`: prefill and 1-token decode batch invariance across MXU tiling shapes.
  - `E3_fp32_vs_bf16`: `float32` vs `bfloat16` reference scale.
  - `E4_greedy_alone_vs_batch`: multi-step greedy decode alone vs batched.
  - **`E6_tpu_matmul_precision_<base>_vs_<alt>`** (when `dtype == float32`): switches TPU MXU float32 matmul precision across `"default"` (1-pass BF16 on MXU), `"high"` (3-pass BF16), and `"highest"` (6-pass full FP32 emulation) via `torch_xla._XLAC._xla_set_mat_mul_precision`.
  - `E11_seqlen_invariance_L<L>_vs_L<L2>`: causal prefix invariance across sequence lengths.
  - `E13_eager_vs_compile`: uses `backend="openxla"` when `--compile` is passed.
  - `micro` (`c_attn`, `c_fc`, `mlp_proj`, `lm_head`, `row_count_sweep_c_attn`): micro-GEMM batch/row-count equivalence classes on TPU MXU tiles.
- **Explicitly `not_applicable` on TPU/XLA** (GPU/CPU-only):
  - `E2_threads` (CPU intra-op threads), `E5_sdpa_*` (CUDA/ROCm SDPA kernel selector), `E6_tf32_off_vs_on` (CUDA/ROCm TF32 toggle; replaced by `E6_tpu_matmul_precision_*`), `E7_deterministic_on_vs_off` (CUDA `CUBLAS_WORKSPACE_CONFIG` subprocess; skipped because TPU device ownership is single-process), `E9_blas_backend` (cuBLAS/hipBLAS), and `E10_reduced_precision_reduction_off_vs_on` (CUDA/ROCm GEMM reduction flags).
