# Report & Fingerprint Format (`v1`)

`numdiff-kit` emits versioned, machine-validated JSON documents alongside human-readable Markdown summaries. Every output schema is designed for automated CI gating without leaking host-identifying metadata.

---

## 1. Environment Fingerprint (`numdiff-kit.fingerprint.v1`)

Produced by `numdiff-kit fingerprint` and embedded inside every `run` and `compare` artifact.

### Strict Key Allowlist

`collect_fingerprint` enforces a closed schema (`ALLOWED_SCHEMA`). Only the following sections and keys are permitted:

- **`schema_version`**: `"numdiff-kit.fingerprint.v1"`
- **`run_device`**: Target execution device string (e.g., `"cpu"`, `"cuda"`, `"cuda:0"`, `"xla:0"`), recording the actual device on which tensors are evaluated rather than the host's installed build backend.
- **`framework`**:
  - `python_version`: Python interpreter version string.
  - `torch_version`: PyTorch package version string.
  - `torch_git_version`: PyTorch build git commit hash.
  - `torch_xla_version`: PyTorch/XLA version string or `null`.
  - `jax_version`: JAX package version metadata string (if installed) or `null`.
- **`runtime`**:
  - `backend`: PyTorch build/runtime backend (`"cuda"`, `"rocm"`, `"xla"`, or `"cpu"`).
  - `driver_version`: Kernel module or driver version string (uses `/sys/module/amdgpu`, `/opt/rocm/.info/version{,-rocm}`, and read-only `amd-smi` fallbacks on AMD hosts when `rocm-smi` is unavailable).
  - `cuda_runtime`: CUDA runtime version or `null`.
  - `hip_runtime`: HIP/ROCm runtime version or `null`.
  - `xla_runtime`: Normalized XLA/PJRT runtime identifier (e.g., `"pjrt:tpu"`) or `null`.
  - `libtpu_version`: `libtpu` package version string or `null`.
  - `cudnn_version`: cuDNN version or `null`.
  - `cublas_version`: cuBLAS library version (read via `cublasGetProperty` or package metadata on CUDA hosts) or `null`.
  - `miopen_version`: MIOpen version or `null`.
  - `nccl_version`: NCCL version or `null`.
  - `rccl_version`: RCCL version or `null`.
- **`accelerator`**:
  - `device_type`: `"cuda"`, `"rocm"`, `"tpu"`, `"xla"`, or `"cpu"`.
  - `device_count`: Number of visible accelerators.
  - `arch_name`: Architecture identifier (e.g., `gfx1101`, `gfx942`, `sm_75`, `sm_80`, `sm_89`, `sm_90`, `tpu_v5e`) or `null`.
  - `marketing_name`: Device model name or `null`.
  - `compute_capability`: Compute capability string or `null`.
  - `tpu_device_kind`: Normalized TPU device kind (e.g., `"TPU v5e"`) or `null`.
  - `drm_vendor_device`: List of PCI vendor/device ID pairs read from `/sys/class/drm/card*/device` on AMD hosts.
  - `sysfs_telemetry_available`: Boolean indicating whether sysfs telemetry nodes are readable.
- **`topology`**:
  - `category`: One of `"cpu_only"`, `"single_accelerator"`, `"multi_accelerator_pcie"`, `"multi_accelerator_nvlink"`, `"multi_accelerator_xgmi"`, `"multi_accelerator_ici"`.
- **`cpu`**:
  - `arch`: CPU instruction set architecture (e.g., `x86_64`, `aarch64`).
  - `logical_cpus`: Logical CPU count.
  - `torch_num_threads`: Active PyTorch intra-op thread count.
  - `mkldnn_available`: Boolean.
  - `mkl_available`: Boolean.
- **`determinism_switches`**:
  - `torch_deterministic_algorithms`: Boolean (`torch.are_deterministic_algorithms_enabled()`).
  - `torch_deterministic_fill_uninitialized_memory`: Boolean (`true` / `false`) when `torch.utils.deterministic.fill_uninitialized_memory` is present, or `null` when the installed PyTorch build does not expose that switch.
  - `cublas_workspace_config`: Normalized enum (`":4096:8"`, `":16:8"`, `"unset"`, or `"custom_set"`).
  - `cudnn_deterministic`: Boolean.
  - `cudnn_benchmark`: Boolean.
  - `cuda_matmul_allow_tf32`: Boolean.
  - `cudnn_allow_tf32`: Boolean.
  - `float32_matmul_precision`: String (`"highest"`, `"high"`, `"medium"`) from `torch.get_float32_matmul_precision()`, or `null`.
  - `preferred_blas_library`: Normalized BLAS backend string (`"default"`, `"cublas"`, `"cublaslt"`, `"hipblas"`, `"hipblaslt"`, `"ck"`) from `torch.backends.cuda.preferred_blas_library()` / `TORCH_BLAS_PREFER_HIPBLASLT` / `TORCH_BLAS_PREFER_CUBLASLT`.
  - `sdpa_backends_available`: List of scaled dot-product attention backend names (`"math"`, `"flash"`, `"efficient"`, `"cudnn"`) available on `run_device`.
  - `fp16_reduced_precision_reduction`: Boolean.
  - `bf16_reduced_precision_reduction`: Boolean.
  - `vllm_batch_invariant`: Normalized enum (`"0"`, `"1"`, `"true"`, `"false"`, `"unset"`, or `"custom_set"`).
  - `sglang_deterministic`: Normalized enum (`"0"`, `"1"`, `"true"`, `"false"`, `"unset"`, or `"custom_set"`).
  - `tokenizers_parallelism`: Normalized enum (`"0"`, `"1"`, `"true"`, `"false"`, `"unset"`, or `"custom_set"`).
  - `xla_matmul_precision`: Active TPU/XLA float32 matmul precision (`"default"`, `"high"`, `"highest"`) or `null`.
  - `xla_use_bf16`: Normalized enum (`"0"`, `"1"`, `"unset"`, or `"custom_set"`) for `XLA_USE_BF16`.
  - `xla_downcast_bf16`: Normalized enum (`"0"`, `"1"`, `"unset"`, or `"custom_set"`) for `XLA_DOWNCAST_BF16`.
  - `xla_ir_debug`: Normalized enum (`"0"`, `"1"`, `"unset"`, or `"custom_set"`) for `XLA_IR_DEBUG`.
  - `xla_hlo_debug`: Normalized enum (`"0"`, `"1"`, `"unset"`, or `"custom_set"`) for `XLA_HLO_DEBUG`.
  - `xla_tpu_spmd_enabled`: Normalized enum (`"0"`, `"1"`, `"true"`, `"false"`, `"unset"`, or `"custom_set"`) for `XLA_USE_SPMD`.

> **Backward Compatibility**: Because only allowlisted keys were added without changing the structural nesting of `numdiff-kit.fingerprint.v1`, `numdiff-kit.run.v1`, or `numdiff-kit.report.v1`, artifacts saved by `v0.1.0` and `v0.2.0` continue to validate and render cleanly under `numdiff-kit compare` and `numdiff-kit report`.

### What Is Never Emitted

`fingerprint` never reads or outputs hostnames, IPv4/IPv6 addresses, usernames, home directory paths, device serial numbers, GPU UUIDs, machine IDs, account names, Colab runtime proxy URLs or tokens, runtime IDs, or measured runtime performance numbers. Environment-variable switches are normalized to fixed enum literals so arbitrary environment strings cannot pass through.

---

## 2. Single-Setting Perturbation Run (`numdiff-kit.run.v1`)

Produced by `numdiff-kit run --tag <tag> --out <dir>` as `<dir>/<tag>.json` alongside `<dir>/<tag>.pt`. Because `v0.2.0` only adds optional `config` fields (`repeat`, `sdpa_backend`, `seqlens`, `compile`, `max_gpu_mem_fraction`, `inter_step_sleep_ms`) and new experiment keys under `experiments` without altering the structural layout of `numdiff-kit.run.v1` or the `.pt` checkpoint dictionary, `v0.1.0` and `v0.2.0` artifacts remain backward-compatible under `numdiff-kit compare` and `numdiff-kit report`.

### Experiment Keys (`experiments`)

Each applicable probe records `bitwise_equal`, 16-hex SHA-256 digests (`sha256_16_a`, `sha256_16_b`), `elements_differing_pct`, `max_abs`, `max_rel`, `max_ulp` (float32 ULP distance), `argmax_flips`, `positions`, and `first_divergence` (including leaf module name and optional GEMM `row_sweep`). Probes that do not apply to the active device or dtype emit `{"status": "not_applicable", "reason": "<explanation>"}`:

- **`E0_repeat`** and **`E0_repeat_N`**: Same-setting back-to-back repeatability (`--repeat N`, default `20`), reporting `n_runs`, `n_bitwise_identical_to_run0`, `n_unique_logit_sha16`, `unique_logit_sha16s`, `worst_max_abs`, `worst_max_rel`, `worst_max_ulp`, `total_argmax_flips`, and `first_diverging_modules`.
- **`E1_batch1_vs_batch<B>`**: Prefill batch-size invariance (`[1, L]` vs row 0 of `[B, L]`).
- **`E1b_decode_shape_batch1_vs_batch<B>`**: Single-token decode projection shape (`[1, 1]` vs row 0 of `[B, 1]`).
- **`E2_threads1_vs_<T>`**: CPU intra-op thread count invariance (`status: "not_applicable"` on GPU).
- **`E3_fp32_vs_bf16`**: `float32` vs `bfloat16` reference scale (`status: "not_applicable"` when baseline dtype is not `float32`).
- **`E4_greedy_alone_vs_batch`**: Greedy multi-step token generation alone vs padded batch (`steps`, `first_token_divergence`).
- **`E5_sdpa_<base>_vs_<alt>`**: Scaled dot-product attention backend comparison across available kernels (`math`, `flash`, `efficient`, `cudnn`).
- **`E6_tf32_off_vs_on`**: TensorFloat-32 matmul/cuDNN toggle on `cuda` + `float32` (`status: "not_applicable"` on `bfloat16`/`float16`, TPU/XLA, or when TF32 is unsupported).
- **`E6_tpu_matmul_precision_<base>_vs_<alt>`**: Cloud TPU / PyTorch/XLA float32 MXU matmul precision tier comparison (`"default"` vs `"high"` and `"highest"` on `tpu`/`xla` + `float32`; `status: "not_applicable"` on non-`float32` TPU runs).
- **`E7_deterministic_on_vs_off`**: `torch.use_deterministic_algorithms(False)` vs `True` (with `warn_only=True` in an isolated pre-CUDA-init subprocess and `warn_only_ops` capture).
- **`E9_blas_backend_<a>_vs_<b>`**: GPU BLAS library switching (`cublas` vs `cublaslt` on CUDA; `hipblaslt` vs `hipblas` on ROCm).
- **`E10_reduced_precision_reduction_off_vs_on`**: Reduced-precision FP16/BF16 GEMM reduction accumulator toggle (`allow_fp16_reduced_precision_reduction` / `allow_bf16_reduced_precision_reduction`).
- **`E11_seqlen_invariance_L<L>_vs_L<L2>`**: Prefix causal invariance comparing the first `min(L, L2)` positions across prompt lengths `--seqlens`.
- **`E13_eager_vs_compile`**: Eager execution vs `torch.compile(..., mode="default")` when `--compile` is passed.

---

## 3. Comparison Report (`numdiff-kit.report.v1`)

Produced by `numdiff-kit report <compare.json>` and validated against `src/numdiff_kit/schema/report.v1.schema.json`.

### Top-Level Fields

| Field | Type | Description |
|---|---|---|
| `schema_version` | `string` | Always `"numdiff-kit.report.v1"`. |
| `status` | `"pass" \| "diverged"` | Overall comparison outcome under caller thresholds. |
| `within_threshold` | `boolean` | `true` when within caller-supplied thresholds (or bitwise identical when no thresholds are supplied). |
| `exit_code` | `0 \| 1` | Process exit code (`0` for pass, `1` for diverged). |
| `caller_thresholds` | `object` | `{ "max_abs": number\|null, "max_ulp": integer\|null, "max_argmax_flips": integer\|null }`. |
| `summary` | `object` | Bitwise equality, 16-hex SHA-256 digests (`sha256_16_a`, `sha256_16_b`), `elements_differing_pct`, `max_abs`, `max_rel`, `max_ulp`, `argmax_flips`, `positions`, `modules_compared`, `modules_differing`. |
| `first_divergence` | `object \| null` | First leaf module in execution order whose output differs, including its `max_abs`, `max_ulp`, `elements_differing_pct`, and optional GEMM `row_sweep`. |
| `a_env` | `object` | Allowlisted `numdiff-kit.fingerprint.v1` of artifact A, with required `"run_device"` populated from `config.device`. |
| `b_env` | `object` | Allowlisted `numdiff-kit.fingerprint.v1` of artifact B, with required `"run_device"` populated from `config.device`. |

### Interpreting `max_ulp` Alongside `max_abs`

In IEEE-754 floating-point arithmetic, the spacing of one ULP (Unit in the Last Place) scales with exponent magnitude. Near zero, one float32 ULP is extremely small, so two values on either side of zero or near zero can be separated by a large ULP count while their absolute difference (`max_abs`) remains negligible. Always read `max_ulp` together with `max_abs`.

---

## 4. Exit Codes for CI

`numdiff-kit report` returns deterministic process exit codes suitable for CI steps:

- **`0`**: Output matches bitwise (when no threshold flags are given) or satisfies all caller-supplied threshold flags (`--max-abs-threshold`, `--max-ulp-threshold`, `--max-argmax-flips`).
- **`1`**: Output diverges beyond caller-supplied thresholds (or differs by 1+ ULP when no threshold flags are given).
- **`2`**: Usage error, unreadable/missing input file, untrusted `.pt` rejected under `weights_only=True`, or schema validation failure.
