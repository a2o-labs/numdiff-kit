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

## Documentation & License

- Report and fingerprint schema specification: [`docs/report-format.md`](docs/report-format.md)
- Security policy: [`SECURITY.md`](SECURITY.md)
- Contributing guide: [`CONTRIBUTING.md`](CONTRIBUTING.md)
- License: Apache License 2.0 ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE))
