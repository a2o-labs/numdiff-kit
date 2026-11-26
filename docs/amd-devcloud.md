# Running `numdiff-kit` on AMD Developer Cloud (MI300X / `gfx942` / ROCm Containers)

This guide covers installing and running `numdiff-kit` inside headless AMD Developer Cloud MI300X (`gfx942`) instances and ROCm PyTorch containers without disturbing the preinstalled ROCm PyTorch build.

---

## 1. Preserving the Preinstalled ROCm PyTorch Build

AMD Developer Cloud PyTorch images ship with a matched ROCm PyTorch wheel already installed inside the container runtime. Standard `pip install .` or `pip install -e .` resolves `torch>=2.2.0` against PyPI and may replace the preinstalled ROCm build with a CUDA wheel.

Install `numdiff-kit` with `--no-deps` so the preinstalled ROCm PyTorch build stays untouched:

```bash
# Record PyTorch / HIP versions before install
python3 -c "import torch; print(torch.__version__, torch.version.hip, torch.cuda.is_available())"

# Editable install from a local checkout (preserves preinstalled ROCm torch)
pip install --no-deps -e .

# Or install directly from Git without pulling PyPI torch
pip install --no-deps git+https://github.com/a2o-labs/numdiff-kit.git

# Verify PyTorch / HIP versions are unchanged after install
python3 -c "import torch; print(torch.__version__, torch.version.hip, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

If you also plan to run `--hf-model`, install `transformers` (and its tokenizer/hub dependencies) with `--no-deps` or `--upgrade-strategy only-if-needed`, then re-check that `torch.__version__` and `torch.version.hip` did not change.

---

## 2. Single-GPU Isolation and Headless Smoke Run

Pin execution to a single accelerator with `HIP_VISIBLE_DEVICES=0` (matching `numdiff-kit`'s single-accelerator scope) and run the dedicated datacenter smoke script:

```bash
export HIP_VISIBLE_DEVICES=0
bash scripts/amd_devcloud_smoke.sh out_amd_devcloud
```

Key differences between `scripts/amd_devcloud_smoke.sh` and the workstation script `scripts/gpu_smoke.sh`:

- **ROCm preflight check**: Verifies `torch.version.hip` is non-empty and `torch.cuda.is_available()` is `True` before starting, exiting with a clear diagnostic if a CPU or CUDA wheel is detected.
- **No desktop compositor throttling**: Sets `--inter-step-sleep-ms 0` by default (override via `INTER_STEP_SLEEP_MS=<ms>` if needed) and omits the workstation `/sys/class/drm` VRAM deduction. Pass `MAX_GPU_MEM_FRACTION=0.80` explicitly if you want a per-process memory cap.
- **Optional Hugging Face model probe**: Set `HF_MODEL=<public-repo-id>` (with optional `HF_BATCH`, `HF_SEQ`, `HF_GEN_STEPS`) to append a `bfloat16` run on a public causal LM after the seeded `TinyGPT` `float32` and `bfloat16` runs.
- **Allowlist hygiene check**: Validates `fingerprint.json` and all run artifact `env` blocks against `validate_fingerprint_allowlist(..., require_all_current_keys=True)`.

---

## 3. Headless ROCm Container Fingerprinting (`gfx942`)

Headless datacenter containers differ from desktop Linux workstations in a few ways that `numdiff-kit fingerprint` handles automatically:

- **ISA feature suffix normalization**: On CDNA3 GPUs, `rocminfo`, `amd-smi`, and `torch.cuda.get_device_properties(0).gcnArchName` commonly report target strings such as `gfx942:sramecc+:xnack-`. `numdiff-kit` strips the colon-delimited feature suffix and records the normalized architecture token `gfx942` in `accelerator.arch_name`.
- **ROCm version and `amd-smi` fallbacks**: When `/opt/rocm/.info/version` is absent, `numdiff-kit` checks `/opt/rocm/.info/version-rocm`. When `rocminfo` or sysfs nodes are unavailable (or when `rocm-smi` is deprecated/absent in newer ROCm stacks), `numdiff-kit` falls back to read-only `amd-smi static --json` and `amd-smi version` strictly for allowlisted fields (`arch_name`, `marketing_name`, `driver_version`), discarding UUIDs, PCI BDFs, serial numbers, and node identifiers.
- **Minimal `/sys/class/drm` mounts**: Inside containers where `/sys/class/drm/card*` is absent or only `renderD*` nodes are exposed, `fingerprint` does not fail and continues to report `runtime.backend: "rocm"` and normalized `accelerator.arch_name`.
- **BLAS preference environment variable**: `determinism_switches.preferred_blas_library` inspects `torch.backends.cuda.preferred_blas_library()` and falls back to `TORCH_BLAS_PREFER_HIPBLASLT` (on ROCm) as well as `TORCH_BLAS_PREFER_CUBLASLT`.

---

## 4. Interpreting Key Probe Axes on `gfx942` / ROCm

- **`E5` SDPA (`E5_sdpa_auto_vs_<backend>`)**: Unlike some consumer ROCm stacks where only the `math` fallback is enabled (`not_applicable`), datacenter `gfx942` ROCm PyTorch builds commonly expose AOTriton or Composable Kernel `flash` and/or `efficient` SDPA backends alongside `math`. Inspect `determinism_switches.sdpa_backends_available` in `fingerprint.json` together with every emitted `E5_sdpa_auto_vs_*` entry to see which attention kernels are active and whether switching backends changes logits or argmax tokens.
- **`E9` BLAS (`E9_blas_backend_hipblaslt_vs_hipblas`)**: Switches between `hipblaslt` and `hipblas` via `torch.backends.cuda.preferred_blas_library()`. Kernel selection differences between `hipblaslt` and `hipblas` (and across GEMM row counts `M` in `E1`/`E1b`/`E11`) are a common source of non-zero ULP drift in both `float32` and `bfloat16`; inspect `first_divergence` and the attached `row_sweep` equivalence classes.
- **`E6` TF32 (`E6_tf32_off_vs_on`)**: Runs only on `float32` (`status: "not_applicable"` on `bfloat16` / `float16`). On ROCm builds where `torch.backends.cuda.matmul.allow_tf32` toggles the PyTorch flag without enabling TF32 downcasting on FP32 GEMMs, `E6_tf32_off_vs_on` is expected to report `bitwise_equal: true` (`max_abs: 0.0`, `max_ulp: 0`), in contrast to NVIDIA CUDA GPUs where enabling TF32 truncates float32 mantissas. Always verify the actual recorded result in the run JSON for your exact ROCm and PyTorch build.
