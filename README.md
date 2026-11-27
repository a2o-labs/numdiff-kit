# numdiff-kit

`numdiff-kit` is a command-line tool and Python library for testing numerical reproducibility in PyTorch inference. It changes one setting at a time (batch size, decode-step matrix shape, thread count, dtype, or saved artifact across versions/machines), compares outputs bit-for-bit and by ULP distance, pinpoints the **first leaf module** in execution order where outputs diverge, sweeps GEMM row counts (`M`) at the diverging projection shape, and records an **allowlist-only** runtime environment fingerprint.

---

## What It Does (Four Subcommands)

1. **`numdiff-kit fingerprint`** — Records runtime environment metadata strictly by key allowlist: actual execution device (`run_device`), driver version, CUDA or ROCm/HIP runtime, cuDNN or MIOpen, NCCL or RCCL, accelerator architecture (`gfx...` / `sm_...`), topology category, framework version, and deterministic switch states (`torch.are_deterministic_algorithms_enabled()`, `CUBLAS_WORKSPACE_CONFIG`, vLLM batch-invariance flag, SGLang deterministic flag, etc.). Uses `/sys/class/drm` and `/sys/module/amdgpu` sysfs fallbacks on AMD hosts when `rocm-smi` is unavailable. Never emits hostnames, IP addresses, usernames, home paths, serial numbers, device UUIDs, or performance numbers.
2. **`numdiff-kit run`** — Runs single-variable perturbation experiments against a baseline forward pass and saves `<out>/<tag>.pt` and `<out>/<tag>.json`. Defaults to a seeded random-weight GPT-2-shaped model (`TinyGPT`, no network download required); pass `--hf-model <repo_id>` to run on any public Hugging Face causal LM.
3. **`numdiff-kit compare`** — Compares two saved `.pt` artifacts (across versions, settings, or machines) layer by layer, loading checkpoints strictly with `torch.load(..., weights_only=True)`. Reports 16-hex SHA-256 tensor digests, bitwise equality, `max_abs`, `max_rel`, `max_ulp` (float32 ULP distance), `argmax_flips`, the first diverging leaf module in execution order, and a GEMM row-count sweep (`[M, K] x [K, N]`) at the first diverging linear projection. No thresholds are hardcoded; thresholds are supplied by the caller.
4. **`numdiff-kit report`** — Validates and renders a versioned JSON report (`numdiff-kit.report.v1`) and Markdown report from `compare` output, exiting with CI-ready status codes:
   - `0`: within caller-supplied thresholds (or bitwise identical when no threshold flags are passed)
   - `1`: divergence exceeds caller-supplied thresholds
   - `2`: usage, file, untrusted artifact, or schema validation error

---

## Installation

```bash
pip install git+https://github.com/a2o-labs/numdiff-kit.git
```

For local development and running the test suite:

```bash
git clone https://github.com/a2o-labs/numdiff-kit.git
cd numdiff-kit
pip install -e ".[dev]"
pytest -v
```

To use `--hf-model` with Hugging Face Hub models:

```bash
pip install -e ".[hf]"
```

On AMD Developer Cloud MI300X (`gfx942`) or prebuilt ROCm PyTorch containers, install with `--no-deps` so PyPI CUDA wheels do not overwrite the preinstalled ROCm PyTorch build; see [`docs/amd-devcloud.md`](docs/amd-devcloud.md) and [`scripts/amd_devcloud_smoke.sh`](scripts/amd_devcloud_smoke.sh).

On Google Cloud TPU / Colab TPU (`v5e-1`, PyTorch/XLA), install with `--no-deps` so the preinstalled `torch` / `torch_xla` / `libtpu` stack is preserved; see [`docs/colab-tpu.md`](docs/colab-tpu.md) and [`scripts/colab_tpu_smoke.sh`](scripts/colab_tpu_smoke.sh).

---

## 3-Line Quickstart

```bash
numdiff-kit run --tag run_a --out out --device cpu --n-layer 2 --d-model 64 --n-head 4 --vocab-size 512
numdiff-kit run --tag run_b --out out --device cpu --n-layer 2 --d-model 64 --n-head 4 --vocab-size 512
numdiff-kit compare out/run_a.pt out/run_b.pt --json out/compare.json && numdiff-kit report out/compare.json --out-json out/report.json --out-md out/report.md
```

---

## Using `numdiff-kit` in GitHub Actions CI

Drop the following job into `.github/workflows/numerical-regression.yml` to gate pull requests or dependency upgrades on bitwise equality or caller-specified ULP / absolute-difference thresholds:

```yaml
name: Numerical Reproducibility Check

on:
  pull_request:
  push:
    branches: ["main"]

jobs:
  numdiff-gate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"

      - name: Install PyTorch (CPU) and numdiff-kit
        run: |
          pip install --index-url https://download.pytorch.org/whl/cpu torch
          pip install git+https://github.com/a2o-labs/numdiff-kit.git

      - name: Run baseline and candidate checks
        run: |
          numdiff-kit fingerprint --device cpu --out fingerprint.json
          numdiff-kit run --tag run_a --out out --device cpu --n-layer 2 --d-model 64 --n-head 4 --vocab-size 512
          numdiff-kit run --tag run_b --out out --device cpu --n-layer 2 --d-model 64 --n-head 4 --vocab-size 512
          numdiff-kit compare out/run_a.pt out/run_b.pt --json out/compare.json
          # Exit code 0 if within caller threshold (or bitwise equal when omitted), 1 if diverged, 2 on error:
          numdiff-kit report out/compare.json \
            --max-abs-threshold 0.0 \
            --max-ulp-threshold 0 \
            --max-argmax-flips 0 \
            --out-json out/report.json \
            --out-md out/report.md

      - name: Upload numerical diff report
        if: always()
        uses: actions/upload-artifact@v4
        with:
          name: numdiff-report
          path: |
            fingerprint.json
            out/compare.json
            out/report.json
            out/report.md
```

---

## What It Measures vs. What It Does Not Measure

### What It Measures

- **Single-variable output drift**: Whether changing a single axis (batch size `1` vs `N` on prefill or 1-token decode shapes, CPU thread count, dtype `float32` vs `bfloat16`, or software/hardware environment across two saved `.pt` runs) alters output logits. Note that because float32 ULP spacing near zero is very small, values near zero can show a large `max_ulp` distance even when `max_abs` is tiny; always inspect `max_ulp` together with `max_abs`.
- **First diverging module**: Which leaf module in forward execution order first departs from bitwise equality, along with the `max_abs`, `max_rel`, and float32 `max_ulp` distance at that module.
- **GEMM row-count equivalence classes**: For `[M, K] x [K, N]` matrix multiplications at the diverging projection shape, which batch/row counts `M` produce bitwise-identical row-0 outputs and where kernel dispatch boundaries occur.
- **Allowlisted environment metadata**: Actual execution device (`run_device`), software versions, accelerator architecture, topology category, and deterministic switch states (`docs/report-format.md`).

### What It Does Not Measure

- **Model quality or task accuracy**: Bitwise-identical outputs can still be inaccurate on downstream tasks, and non-zero ULP differences may be benign for task metrics.
- **Throughput, latency, or hardware benchmarks**: `numdiff-kit` is a numerical diff tool and never records FLOP/s, tokens/s, bandwidth, or timing benchmarks.
- **Built-in pass/fail tolerances**: `numdiff-kit` does not prescribe what tolerance is acceptable for your application; all thresholds (`--max-abs-threshold`, `--max-ulp-threshold`, `--max-argmax-flips`) are supplied explicitly by the caller.

---

## GPU Probes

When run on a GPU (`--device cuda`), `numdiff-kit run` executes single-variable perturbation probes in addition to batch-size (`E1_batch1_vs_batch<B>`) and single-token decode shape (`E1b_decode_shape_batch1_vs_batch<B>`) checks:

- **Same-setting repeatability (`E0_repeat_N`, `--repeat N`, default `20`)**: Runs `N` identical forward passes back to back and records `n_bitwise_identical_to_run0`, `n_unique_logit_sha16`, `worst_max_abs`, `worst_max_ulp`, `total_argmax_flips`, and the first diverging leaf module across repeats.
- **SDPA attention kernel selection (`E5_sdpa_<base>_vs_<alt>`, `--sdpa-backend`)**: Compares default (`auto`) scaled dot-product attention against each available backend (`math`, `flash`, `efficient`, `cudnn`) via `torch.nn.attention.sdpa_kernel`.
- **TF32 matmul/cuDNN toggle (`E6_tf32_off_vs_on`)**: Compares `allow_tf32 = False` (`float32_matmul_precision = "highest"`) vs `allow_tf32 = True` (`"high"`) on `cuda` + `float32`; emits `status: "not_applicable"` on `bfloat16`/`float16` or when TF32 is unsupported.
- **Deterministic algorithms toggle (`E7_deterministic_on_vs_off`)**: Compares `torch.use_deterministic_algorithms(False)` against `torch.use_deterministic_algorithms(True, warn_only=True)` in a clean pre-CUDA-init subprocess (`CUBLAS_WORKSPACE_CONFIG=:4096:8`), capturing any `warn_only` operator names in `warn_only_ops`.
- **BLAS library switching (`E9_blas_backend_<a>_vs_<b>`)**: Compares `cublas` vs `cublaslt` on CUDA and `hipblaslt` vs `hipblas` on ROCm via `torch.backends.cuda.preferred_blas_library`.
- **Reduced-precision GEMM reduction accumulator (`E10_reduced_precision_reduction_off_vs_on`)**: Toggles `allow_fp16_reduced_precision_reduction` and `allow_bf16_reduced_precision_reduction` on `cuda` with `float16` or `bfloat16`.
- **Sequence-length causal prefix invariance (`E11_seqlen_invariance_L<L>_vs_L<L2>`, `--seqlens`)**: Evaluates prompts of length `L` and `L2 > L` that share an identical `L`-token prefix and compares the first `L` output positions and module activations.
- **Eager vs `torch.compile` (`E13_eager_vs_compile`, `--compile`)**: Opt-in comparison of eager execution against `torch.compile(..., mode="default")`.
- **Local GPU compositor guardrails (`--max-gpu-mem-fraction`, `--inter-step-sleep-ms`)**: Optional per-process GPU memory cap and inter-step synchronization sleep for running on workstation GPUs without starving a desktop compositor.

---

## Sample Results

The tables below are generated directly from single-GPU `numdiff-kit run` artifacts on an AMD (`gfx1101`, `rocm`) stack and an NVIDIA (`sm_89`, `cuda`) stack across seeded `TinyGPT` (`float32` and `bfloat16`), `Qwen/Qwen2.5-0.5B` (`bfloat16`), and `google/gemma-4-E4B` (`bfloat16`). Every cell is verified against the artifact JSONs by `scripts/check_readme_numbers.py`.

### Two-Vendor Summary Table

<!-- BEGIN_SAMPLE_RESULTS_SUMMARY_TABLE -->
| Vendor / Stack | E0_repeat_N (N=20, fp32) | E1_batch (fp32) | E1b_decode_shape (fp32) | E5_sdpa (bf16) | E6_tf32_off_vs_on (fp32) | E7_deterministic_on_vs_off (fp32) | E9_blas_backend (fp32) | E10_reduced_precision_reduction (bf16) | E11_seqlen_invariance (fp32) | Qwen2.5-0.5B E1_batch (bf16) | Gemma-4-E4B E1_batch (bf16) | Gemma-4-E4B E5_sdpa (bf16) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| AMD (`gfx1101`, `rocm`) | eq=True; mod=none; abs=0.0; ulp=0; flips=0 | eq=False; mod=h.0.c_proj; abs=5.8413e-06; ulp=1795920476; flips=0 | eq=True; mod=none; abs=0.0; ulp=0; flips=0 | not_applicable | eq=True; mod=none; abs=0.0; ulp=0; flips=0 | eq=True; mod=none; abs=0.0; ulp=0; flips=0 | eq=False; mod=h.0.c_attn; abs=6.7130e-06; ulp=1793272778; flips=0 | eq=True; mod=none; abs=0.0; ulp=0; flips=0 | eq=False; mod=h.0.c_attn; abs=6.1989e-06; ulp=1773478827; flips=0 | eq=True; mod=none; abs=0.0; ulp=0; flips=0 | eq=True; mod=none; abs=0.0; ulp=0; flips=0 | not_applicable |
| NVIDIA (`sm_89`, `cuda`) | eq=True; mod=none; abs=0.0; ulp=0; flips=0 | eq=False; mod=h.0.c_proj; abs=3.6955e-06; ulp=1763995846; flips=0 | eq=False; mod=h.0.c_attn; abs=1.7881e-06; ulp=2949120; flips=0 | eq=False; mod=h.0.attn_core; abs=4.0039e-02; ulp=2027552768; flips=1 | eq=False; mod=h.0.c_attn; abs=2.1362e-03; ulp=1953059038; flips=0 | eq=True; mod=none; abs=0.0; ulp=0; flips=0 | eq=True; mod=none; abs=0.0; ulp=0; flips=0 | eq=False; mod=h.0.mlp_proj; abs=3.5156e-02; ulp=2024341504; flips=1 | eq=False; mod=h.0.c_attn; abs=4.2915e-06; ulp=1765744004; flips=0 | eq=True; mod=none; abs=0.0; ulp=0; flips=0 | eq=False; mod=model.language_model.layers.5.self_attn.k_proj; abs=2.9609e+00; ulp=2135425024; flips=2 | eq=False; mod=model.language_model.layers.0.self_attn.o_proj; abs=2.0688e+01; ulp=2185953280; flips=5 |
<!-- END_SAMPLE_RESULTS_SUMMARY_TABLE -->

<!-- BEGIN_SAMPLE_RESULTS_DETAIL_TABLE -->
| Vendor | Model / Dtype | Probe Axis | Bitwise Identical | First Diverging Module | max_abs | max_ulp | argmax_flips |
|---|---|---|---|---|---|---|---|
| AMD (`gfx1101`, `rocm`) | TinyGPT (float32) | `E0_repeat_N` | `True` | `none` | `0.0` | `0` | `0` |
| AMD (`gfx1101`, `rocm`) | TinyGPT (float32) | `E1_batch1_vs_batch8` | `False` | `h.0.c_proj` | `5.8413e-06` | `1795920476` | `0` |
| AMD (`gfx1101`, `rocm`) | TinyGPT (float32) | `E1b_decode_shape_batch1_vs_batch8` | `True` | `none` | `0.0` | `0` | `0` |
| AMD (`gfx1101`, `rocm`) | TinyGPT (float32) | `E5_sdpa_auto_vs_alt` | `not_applicable` | `not_applicable` | `not_applicable` | `not_applicable` | `not_applicable` |
| AMD (`gfx1101`, `rocm`) | TinyGPT (float32) | `E6_tf32_off_vs_on` | `True` | `none` | `0.0` | `0` | `0` |
| AMD (`gfx1101`, `rocm`) | TinyGPT (float32) | `E7_deterministic_on_vs_off` | `True` | `none` | `0.0` | `0` | `0` |
| AMD (`gfx1101`, `rocm`) | TinyGPT (float32) | `E9_blas_backend_hipblaslt_vs_hipblas` | `False` | `h.0.c_attn` | `6.7130e-06` | `1793272778` | `0` |
| AMD (`gfx1101`, `rocm`) | TinyGPT (float32) | `E10_reduced_precision_reduction_off_vs_on` | `not_applicable` | `not_applicable` | `not_applicable` | `not_applicable` | `not_applicable` |
| AMD (`gfx1101`, `rocm`) | TinyGPT (float32) | `E11_seqlen_invariance_L64_vs_L65` | `False` | `h.0.c_attn` | `6.1989e-06` | `1773478827` | `0` |
| AMD (`gfx1101`, `rocm`) | TinyGPT (float32) | `E11_seqlen_invariance_L64_vs_L128` | `False` | `h.0.c_attn` | `6.1989e-06` | `1773478827` | `0` |
| AMD (`gfx1101`, `rocm`) | TinyGPT (bfloat16) | `E0_repeat_N` | `True` | `none` | `0.0` | `0` | `0` |
| AMD (`gfx1101`, `rocm`) | TinyGPT (bfloat16) | `E1_batch1_vs_batch8` | `False` | `h.0.c_proj` | `3.1250e-02` | `2024144896` | `0` |
| AMD (`gfx1101`, `rocm`) | TinyGPT (bfloat16) | `E1b_decode_shape_batch1_vs_batch8` | `True` | `none` | `0.0` | `0` | `0` |
| AMD (`gfx1101`, `rocm`) | TinyGPT (bfloat16) | `E5_sdpa_auto_vs_alt` | `not_applicable` | `not_applicable` | `not_applicable` | `not_applicable` | `not_applicable` |
| AMD (`gfx1101`, `rocm`) | TinyGPT (bfloat16) | `E6_tf32_off_vs_on` | `not_applicable` | `not_applicable` | `not_applicable` | `not_applicable` | `not_applicable` |
| AMD (`gfx1101`, `rocm`) | TinyGPT (bfloat16) | `E7_deterministic_on_vs_off` | `True` | `none` | `0.0` | `0` | `0` |
| AMD (`gfx1101`, `rocm`) | TinyGPT (bfloat16) | `E9_blas_backend_hipblaslt_vs_hipblas` | `False` | `h.0.c_proj` | `3.1250e-02` | `2022899712` | `0` |
| AMD (`gfx1101`, `rocm`) | TinyGPT (bfloat16) | `E10_reduced_precision_reduction_off_vs_on` | `True` | `none` | `0.0` | `0` | `0` |
| AMD (`gfx1101`, `rocm`) | TinyGPT (bfloat16) | `E11_seqlen_invariance_L64_vs_L65` | `False` | `h.0.c_proj` | `3.1250e-02` | `2024144896` | `0` |
| AMD (`gfx1101`, `rocm`) | TinyGPT (bfloat16) | `E11_seqlen_invariance_L64_vs_L128` | `False` | `h.0.c_proj` | `3.1250e-02` | `2024144896` | `0` |
| AMD (`gfx1101`, `rocm`) | Qwen/Qwen2.5-0.5B (bfloat16) | `E0_repeat_N` | `True` | `none` | `0.0` | `0` | `0` |
| AMD (`gfx1101`, `rocm`) | Qwen/Qwen2.5-0.5B (bfloat16) | `E1_batch1_vs_batch2` | `True` | `none` | `0.0` | `0` | `0` |
| AMD (`gfx1101`, `rocm`) | Qwen/Qwen2.5-0.5B (bfloat16) | `E1b_decode_shape_batch1_vs_batch2` | `True` | `none` | `0.0` | `0` | `0` |
| AMD (`gfx1101`, `rocm`) | Qwen/Qwen2.5-0.5B (bfloat16) | `E5_sdpa_auto_vs_alt` | `not_applicable` | `not_applicable` | `not_applicable` | `not_applicable` | `not_applicable` |
| AMD (`gfx1101`, `rocm`) | Qwen/Qwen2.5-0.5B (bfloat16) | `E6_tf32_off_vs_on` | `not_applicable` | `not_applicable` | `not_applicable` | `not_applicable` | `not_applicable` |
| AMD (`gfx1101`, `rocm`) | Qwen/Qwen2.5-0.5B (bfloat16) | `E7_deterministic_on_vs_off` | `True` | `none` | `0.0` | `0` | `0` |
| AMD (`gfx1101`, `rocm`) | Qwen/Qwen2.5-0.5B (bfloat16) | `E9_blas_backend_hipblaslt_vs_hipblas` | `False` | `model.layers.0.self_attn.v_proj` | `4.0625e-01` | `2085158912` | `1` |
| AMD (`gfx1101`, `rocm`) | Qwen/Qwen2.5-0.5B (bfloat16) | `E10_reduced_precision_reduction_off_vs_on` | `True` | `none` | `0.0` | `0` | `0` |
| AMD (`gfx1101`, `rocm`) | Qwen/Qwen2.5-0.5B (bfloat16) | `E11_seqlen_invariance_L32_vs_L33` | `True` | `none` | `0.0` | `0` | `0` |
| AMD (`gfx1101`, `rocm`) | Qwen/Qwen2.5-0.5B (bfloat16) | `E11_seqlen_invariance_L32_vs_L64` | `True` | `none` | `0.0` | `0` | `0` |
| AMD (`gfx1101`, `rocm`) | Qwen/Qwen2.5-0.5B (bfloat16) | `E11_seqlen_invariance_L32_vs_L96` | `False` | `model.layers.0.mlp.down_proj` | `3.1250e-01` | `2076573696` | `0` |
| AMD (`gfx1101`, `rocm`) | google/gemma-4-E4B (bfloat16) | `E0_repeat_N` | `True` | `none` | `0.0` | `0` | `0` |
| AMD (`gfx1101`, `rocm`) | google/gemma-4-E4B (bfloat16) | `E1_batch1_vs_batch2` | `True` | `none` | `0.0` | `0` | `0` |
| AMD (`gfx1101`, `rocm`) | google/gemma-4-E4B (bfloat16) | `E1b_decode_shape_batch1_vs_batch2` | `True` | `none` | `0.0` | `0` | `0` |
| AMD (`gfx1101`, `rocm`) | google/gemma-4-E4B (bfloat16) | `E5_sdpa_auto_vs_alt` | `not_applicable` | `not_applicable` | `not_applicable` | `not_applicable` | `not_applicable` |
| AMD (`gfx1101`, `rocm`) | google/gemma-4-E4B (bfloat16) | `E6_tf32_off_vs_on` | `not_applicable` | `not_applicable` | `not_applicable` | `not_applicable` | `not_applicable` |
| AMD (`gfx1101`, `rocm`) | google/gemma-4-E4B (bfloat16) | `E7_deterministic_on_vs_off` | `True` | `model.language_model.rotary_emb vs model.language_model.rotary_emb` | `0.0` | `0` | `0` |
| AMD (`gfx1101`, `rocm`) | google/gemma-4-E4B (bfloat16) | `E9_blas_backend_hipblaslt_vs_hipblas` | `False` | `model.language_model.layers.0.self_attn.k_proj` | `3.7969e+00` | `2143879168` | `4` |
| AMD (`gfx1101`, `rocm`) | google/gemma-4-E4B (bfloat16) | `E10_reduced_precision_reduction_off_vs_on` | `True` | `none` | `0.0` | `0` | `0` |
| AMD (`gfx1101`, `rocm`) | google/gemma-4-E4B (bfloat16) | `E11_seqlen_invariance_L32_vs_L33` | `False` | `model.language_model.layers.0.self_attn.o_proj` | `1.9766e+00` | `2123497472` | `2` |
| AMD (`gfx1101`, `rocm`) | google/gemma-4-E4B (bfloat16) | `E11_seqlen_invariance_L32_vs_L64` | `True` | `none` | `0.0` | `0` | `0` |
| AMD (`gfx1101`, `rocm`) | google/gemma-4-E4B (bfloat16) | `E11_seqlen_invariance_L32_vs_L96` | `False` | `model.language_model.layers.0.self_attn.k_proj` | `3.1250e+00` | `2135031808` | `1` |
| NVIDIA (`sm_89`, `cuda`) | TinyGPT (float32) | `E0_repeat_N` | `True` | `none` | `0.0` | `0` | `0` |
| NVIDIA (`sm_89`, `cuda`) | TinyGPT (float32) | `E1_batch1_vs_batch8` | `False` | `h.0.c_proj` | `3.6955e-06` | `1763995846` | `0` |
| NVIDIA (`sm_89`, `cuda`) | TinyGPT (float32) | `E1b_decode_shape_batch1_vs_batch8` | `False` | `h.0.c_attn` | `1.7881e-06` | `2949120` | `0` |
| NVIDIA (`sm_89`, `cuda`) | TinyGPT (float32) | `E5_sdpa_auto_vs_math` | `False` | `h.0.attn_core` | `3.8147e-06` | `1765193461` | `0` |
| NVIDIA (`sm_89`, `cuda`) | TinyGPT (float32) | `E5_sdpa_auto_vs_efficient` | `True` | `none` | `0.0` | `0` | `0` |
| NVIDIA (`sm_89`, `cuda`) | TinyGPT (float32) | `E6_tf32_off_vs_on` | `False` | `h.0.c_attn` | `2.1362e-03` | `1953059038` | `0` |
| NVIDIA (`sm_89`, `cuda`) | TinyGPT (float32) | `E7_deterministic_on_vs_off` | `True` | `none` | `0.0` | `0` | `0` |
| NVIDIA (`sm_89`, `cuda`) | TinyGPT (float32) | `E9_blas_backend_cublas_vs_cublaslt` | `True` | `none` | `0.0` | `0` | `0` |
| NVIDIA (`sm_89`, `cuda`) | TinyGPT (float32) | `E10_reduced_precision_reduction_off_vs_on` | `not_applicable` | `not_applicable` | `not_applicable` | `not_applicable` | `not_applicable` |
| NVIDIA (`sm_89`, `cuda`) | TinyGPT (float32) | `E11_seqlen_invariance_L64_vs_L65` | `False` | `h.0.c_attn` | `3.8147e-06` | `1779628176` | `0` |
| NVIDIA (`sm_89`, `cuda`) | TinyGPT (float32) | `E11_seqlen_invariance_L64_vs_L128` | `False` | `h.0.c_attn` | `4.2915e-06` | `1765744004` | `0` |
| NVIDIA (`sm_89`, `cuda`) | TinyGPT (bfloat16) | `E0_repeat_N` | `True` | `none` | `0.0` | `0` | `0` |
| NVIDIA (`sm_89`, `cuda`) | TinyGPT (bfloat16) | `E1_batch1_vs_batch8` | `False` | `h.0.mlp_proj` | `3.5156e-02` | `2026438656` | `1` |
| NVIDIA (`sm_89`, `cuda`) | TinyGPT (bfloat16) | `E1b_decode_shape_batch1_vs_batch8` | `False` | `h.0.c_attn` | `2.9297e-02` | `2019491840` | `0` |
| NVIDIA (`sm_89`, `cuda`) | TinyGPT (bfloat16) | `E5_sdpa_auto_vs_math` | `False` | `h.0.attn_core` | `4.0039e-02` | `2027552768` | `1` |
| NVIDIA (`sm_89`, `cuda`) | TinyGPT (bfloat16) | `E5_sdpa_auto_vs_flash` | `True` | `none` | `0.0` | `0` | `0` |
| NVIDIA (`sm_89`, `cuda`) | TinyGPT (bfloat16) | `E5_sdpa_auto_vs_efficient` | `False` | `h.1.attn_core` | `3.2227e-02` | `2020540416` | `0` |
| NVIDIA (`sm_89`, `cuda`) | TinyGPT (bfloat16) | `E5_sdpa_auto_vs_cudnn` | `False` | `h.1.attn_core` | `2.9297e-02` | `2019426304` | `1` |
| NVIDIA (`sm_89`, `cuda`) | TinyGPT (bfloat16) | `E6_tf32_off_vs_on` | `not_applicable` | `not_applicable` | `not_applicable` | `not_applicable` | `not_applicable` |
| NVIDIA (`sm_89`, `cuda`) | TinyGPT (bfloat16) | `E7_deterministic_on_vs_off` | `True` | `none` | `0.0` | `0` | `0` |
| NVIDIA (`sm_89`, `cuda`) | TinyGPT (bfloat16) | `E9_blas_backend_cublas_vs_cublaslt` | `True` | `none` | `0.0` | `0` | `0` |
| NVIDIA (`sm_89`, `cuda`) | TinyGPT (bfloat16) | `E10_reduced_precision_reduction_off_vs_on` | `False` | `h.0.mlp_proj` | `3.5156e-02` | `2024341504` | `1` |
| NVIDIA (`sm_89`, `cuda`) | TinyGPT (bfloat16) | `E11_seqlen_invariance_L64_vs_L65` | `False` | `h.0.mlp_proj` | `3.5156e-02` | `2022965248` | `1` |
| NVIDIA (`sm_89`, `cuda`) | TinyGPT (bfloat16) | `E11_seqlen_invariance_L64_vs_L128` | `False` | `h.0.mlp_proj` | `3.9062e-02` | `2022440960` | `1` |
| NVIDIA (`sm_89`, `cuda`) | Qwen/Qwen2.5-0.5B (bfloat16) | `E0_repeat_N` | `True` | `none` | `0.0` | `0` | `0` |
| NVIDIA (`sm_89`, `cuda`) | Qwen/Qwen2.5-0.5B (bfloat16) | `E1_batch1_vs_batch2` | `True` | `none` | `0.0` | `0` | `0` |
| NVIDIA (`sm_89`, `cuda`) | Qwen/Qwen2.5-0.5B (bfloat16) | `E1b_decode_shape_batch1_vs_batch2` | `False` | `model.layers.0.mlp.gate_proj` | `7.5781e-01` | `2105802752` | `0` |
| NVIDIA (`sm_89`, `cuda`) | Qwen/Qwen2.5-0.5B (bfloat16) | `E5_sdpa_auto_vs_math` | `False` | `model.layers.0.self_attn.o_proj` | `5.3125e-01` | `2087976960` | `0` |
| NVIDIA (`sm_89`, `cuda`) | Qwen/Qwen2.5-0.5B (bfloat16) | `E5_sdpa_auto_vs_flash` | `True` | `none` | `0.0` | `0` | `0` |
| NVIDIA (`sm_89`, `cuda`) | Qwen/Qwen2.5-0.5B (bfloat16) | `E5_sdpa_auto_vs_efficient` | `False` | `model.layers.13.self_attn.o_proj` | `2.0677e-01` | `2068905984` | `0` |
| NVIDIA (`sm_89`, `cuda`) | Qwen/Qwen2.5-0.5B (bfloat16) | `E5_sdpa_auto_vs_cudnn` | `False` | `model.layers.13.self_attn.o_proj` | `2.0677e-01` | `2068905984` | `0` |
| NVIDIA (`sm_89`, `cuda`) | Qwen/Qwen2.5-0.5B (bfloat16) | `E6_tf32_off_vs_on` | `not_applicable` | `not_applicable` | `not_applicable` | `not_applicable` | `not_applicable` |
| NVIDIA (`sm_89`, `cuda`) | Qwen/Qwen2.5-0.5B (bfloat16) | `E7_deterministic_on_vs_off` | `True` | `none` | `0.0` | `0` | `0` |
| NVIDIA (`sm_89`, `cuda`) | Qwen/Qwen2.5-0.5B (bfloat16) | `E9_blas_backend_cublas_vs_cublaslt` | `False` | `model.layers.0.mlp.down_proj` | `1.4922e+00` | `2115698688` | `1` |
| NVIDIA (`sm_89`, `cuda`) | Qwen/Qwen2.5-0.5B (bfloat16) | `E10_reduced_precision_reduction_off_vs_on` | `False` | `model.layers.0.self_attn.k_proj` | `1.7109e+00` | `2122776576` | `1` |
| NVIDIA (`sm_89`, `cuda`) | Qwen/Qwen2.5-0.5B (bfloat16) | `E11_seqlen_invariance_L32_vs_L33` | `True` | `none` | `0.0` | `0` | `0` |
| NVIDIA (`sm_89`, `cuda`) | Qwen/Qwen2.5-0.5B (bfloat16) | `E11_seqlen_invariance_L32_vs_L64` | `True` | `none` | `0.0` | `0` | `0` |
| NVIDIA (`sm_89`, `cuda`) | Qwen/Qwen2.5-0.5B (bfloat16) | `E11_seqlen_invariance_L32_vs_L96` | `False` | `model.layers.0.self_attn.k_proj` | `1.4580e+00` | `2115371008` | `1` |
| NVIDIA (`sm_89`, `cuda`) | google/gemma-4-E4B (bfloat16) | `E0_repeat_N` | `True` | `none` | `0.0` | `0` | `0` |
| NVIDIA (`sm_89`, `cuda`) | google/gemma-4-E4B (bfloat16) | `E1_batch1_vs_batch2` | `False` | `model.language_model.layers.5.self_attn.k_proj` | `2.9609e+00` | `2135425024` | `2` |
| NVIDIA (`sm_89`, `cuda`) | google/gemma-4-E4B (bfloat16) | `E1b_decode_shape_batch1_vs_batch2` | `False` | `model.language_model.per_layer_model_projection` | `9.6875e-01` | `2103050240` | `0` |
| NVIDIA (`sm_89`, `cuda`) | google/gemma-4-E4B (bfloat16) | `E5_sdpa_auto_vs_math` | `False` | `model.language_model.layers.0.self_attn.o_proj` | `2.0688e+01` | `2185953280` | `5` |
| NVIDIA (`sm_89`, `cuda`) | google/gemma-4-E4B (bfloat16) | `E5_sdpa_auto_vs_efficient` | `False` | `model.language_model.layers.7.self_attn.o_proj` | `1.6641e+00` | `2120876032` | `2` |
| NVIDIA (`sm_89`, `cuda`) | google/gemma-4-E4B (bfloat16) | `E6_tf32_off_vs_on` | `not_applicable` | `not_applicable` | `not_applicable` | `not_applicable` | `not_applicable` |
| NVIDIA (`sm_89`, `cuda`) | google/gemma-4-E4B (bfloat16) | `E7_deterministic_on_vs_off` | `True` | `none` | `0.0` | `0` | `0` |
| NVIDIA (`sm_89`, `cuda`) | google/gemma-4-E4B (bfloat16) | `E9_blas_backend_cublas_vs_cublaslt` | `False` | `model.language_model.layers.0.self_attn.k_proj` | `1.8562e+01` | `2182414336` | `3` |
| NVIDIA (`sm_89`, `cuda`) | google/gemma-4-E4B (bfloat16) | `E10_reduced_precision_reduction_off_vs_on` | `False` | `model.language_model.layers.0.self_attn.k_proj` | `6.6719e+00` | `2154561536` | `2` |
| NVIDIA (`sm_89`, `cuda`) | google/gemma-4-E4B (bfloat16) | `E11_seqlen_invariance_L32_vs_L33` | `False` | `model.language_model.layers.5.self_attn.k_proj` | `2.9609e+00` | `2135425024` | `2` |
| NVIDIA (`sm_89`, `cuda`) | google/gemma-4-E4B (bfloat16) | `E11_seqlen_invariance_L32_vs_L64` | `False` | `model.language_model.layers.5.self_attn.k_proj` | `2.9609e+00` | `2135425024` | `2` |
| NVIDIA (`sm_89`, `cuda`) | google/gemma-4-E4B (bfloat16) | `E11_seqlen_invariance_L32_vs_L96` | `False` | `model.language_model.layers.0.self_attn.k_proj` | `6.6719e+00` | `2154561536` | `2` |
<!-- END_SAMPLE_RESULTS_DETAIL_TABLE -->

---

## Limitations

- **Single-accelerator scope**: `numdiff-kit` probes single-GPU and single-CPU execution only; it does not test multi-GPU collective communication (`NCCL` / `RCCL`) or tensor/pipeline parallelism.
- **PyTorch ATen / SDPA / BLAS scope**: Probes exercise PyTorch operators, `torch.nn.functional.scaled_dot_product_attention`, and CUDA/ROCm BLAS libraries (`cuBLAS`/`cuBLASLt`, `hipBLASLt`/`hipBLAS`); custom serving-engine kernels (`vLLM`, `SGLang`, custom Triton/CUDA kernels) and CUDA graphs are not included.
- **Software-stack specificity**: Every reported digest, ULP distance, and first diverging module applies strictly to the exact hardware architecture, driver, runtime, and PyTorch build recorded in the artifact fingerprint.

---

## Documentation & License

- Report and fingerprint schema specification: [`docs/report-format.md`](docs/report-format.md)
- AMD Developer Cloud (`gfx942` / MI300X / ROCm container) guide: [`docs/amd-devcloud.md`](docs/amd-devcloud.md)
- Google Cloud TPU / Colab TPU (`v5e-1`, PyTorch/XLA) guide: [`docs/colab-tpu.md`](docs/colab-tpu.md)
- Security policy: [`SECURITY.md`](SECURITY.md)
- Contributing guide: [`CONTRIBUTING.md`](CONTRIBUTING.md)
- License: Apache License 2.0 ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE))
