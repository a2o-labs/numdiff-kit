# Report & Fingerprint Format (`v1`)

`numdiff-kit` emits versioned, machine-validated JSON documents alongside human-readable Markdown summaries. Every output schema is designed for automated CI gating without leaking host-identifying metadata.

---

## 1. Environment Fingerprint (`numdiff-kit.fingerprint.v1`)

Produced by `numdiff-kit fingerprint` and embedded inside every `run` and `compare` artifact.

### Strict Key Allowlist

`collect_fingerprint` enforces a closed schema (`ALLOWED_SCHEMA`). Only the following sections and keys are permitted:

- **`schema_version`**: `"numdiff-kit.fingerprint.v1"`
- **`run_device`**: Target execution device string (e.g., `"cpu"`, `"cuda"`, `"cuda:0"`), recording the actual device on which tensors are evaluated rather than the host's installed build backend.
- **`framework`**:
  - `python_version`: Python interpreter version string.
  - `torch_version`: PyTorch package version string.
  - `torch_git_version`: PyTorch build git commit hash.
- **`runtime`**:
  - `backend`: PyTorch build/runtime backend (`"cuda"`, `"rocm"`, or `"cpu"`).
  - `driver_version`: Kernel module or driver version string (uses `/sys/module/amdgpu` sysfs fallback on AMD hosts when `rocm-smi` is unavailable).
  - `cuda_runtime`: CUDA runtime version or `null`.
  - `hip_runtime`: HIP/ROCm runtime version or `null`.
  - `cudnn_version`: cuDNN version or `null`.
  - `miopen_version`: MIOpen version or `null`.
  - `nccl_version`: NCCL version or `null`.
  - `rccl_version`: RCCL version or `null`.
- **`accelerator`**:
  - `device_type`: `"cuda"`, `"rocm"`, or `"cpu"`.
  - `device_count`: Number of visible accelerators.
  - `arch_name`: Architecture identifier (e.g., `gfx1101`, `sm_90`) or `null`.
  - `marketing_name`: Device model name or `null`.
  - `compute_capability`: Compute capability string or `null`.
  - `drm_vendor_device`: List of PCI vendor/device ID pairs read from `/sys/class/drm/card*/device` on AMD hosts.
  - `sysfs_telemetry_available`: Boolean indicating whether sysfs telemetry nodes are readable.
- **`topology`**:
  - `category`: One of `"cpu_only"`, `"single_accelerator"`, `"multi_accelerator_pcie"`, `"multi_accelerator_nvlink"`, `"multi_accelerator_xgmi"`.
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
  - `fp16_reduced_precision_reduction`: Boolean.
  - `bf16_reduced_precision_reduction`: Boolean.
  - `vllm_batch_invariant`: Normalized enum (`"0"`, `"1"`, `"true"`, `"false"`, `"unset"`, or `"custom_set"`).
  - `sglang_deterministic`: Normalized enum (`"0"`, `"1"`, `"true"`, `"false"`, `"unset"`, or `"custom_set"`).
  - `tokenizers_parallelism`: Normalized enum (`"0"`, `"1"`, `"true"`, `"false"`, `"unset"`, or `"custom_set"`).

### What Is Never Emitted

`fingerprint` never reads or outputs hostnames, IPv4/IPv6 addresses, usernames, home directory paths, device serial numbers, GPU UUIDs, machine IDs, account names, or measured runtime performance numbers. Environment-variable switches are normalized to fixed enum literals so arbitrary environment strings cannot pass through.

---

## 2. Comparison Report (`numdiff-kit.report.v1`)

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

## 3. Exit Codes for CI

`numdiff-kit report` returns deterministic process exit codes suitable for CI steps:

- **`0`**: Output matches bitwise (when no threshold flags are given) or satisfies all caller-supplied threshold flags (`--max-abs-threshold`, `--max-ulp-threshold`, `--max-argmax-flips`).
- **`1`**: Output diverges beyond caller-supplied thresholds (or differs by 1+ ULP when no threshold flags are given).
- **`2`**: Usage error, unreadable/missing input file, untrusted `.pt` rejected under `weights_only=True`, or schema validation failure.
