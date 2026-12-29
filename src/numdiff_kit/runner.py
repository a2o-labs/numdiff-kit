# Copyright 2026 The numdiff-kit Authors
# SPDX-License-Identifier: Apache-2.0

"""Single-setting numerical perturbation runner."""

from __future__ import annotations

import contextlib
import gc
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import warnings
from typing import Any, Sequence

import torch

from .compare import _safe_load_artifact, capture, diff_stats, first_divergence, micro_gemm, row_sweep
from .fingerprint import _single_sdpa_backend_ctx, collect_fingerprint
from .model import DEFAULT_CTX, DEFAULT_VOCAB, load_model
from .tpu import (
    TPU_MATMUL_PRECISIONS,
    get_xla_matmul_precision,
    is_xla_device,
    resolve_device,
    set_xla_matmul_precision,
    sync_xla,
)

SDPA_CANDIDATES: tuple[str, ...] = ("math", "flash", "efficient", "cudnn")


@contextlib.contextmanager
def sdpa_backend_context(backend_name: str = "auto"):
    """Context manager selecting an explicit SDPA backend or default ('auto') dispatch."""
    if backend_name == "auto":
        yield
        return
    if backend_name not in SDPA_CANDIDATES:
        raise ValueError(f"Unsupported SDPA backend: {backend_name!r}")
    with _single_sdpa_backend_ctx(backend_name):
        yield


def _apply_gpu_mem_cap(device: torch.device, max_gpu_mem_fraction: float | None) -> None:
    """Apply per-process GPU memory fraction cap before allocating model weights."""
    if max_gpu_mem_fraction is None:
        return
    frac = float(max_gpu_mem_fraction)
    if not (0.05 <= frac <= 1.0):
        raise ValueError(f"max_gpu_mem_fraction must be in [0.05, 1.0] (got {max_gpu_mem_fraction})")
    if device.type == "cuda" and torch.cuda.is_available() and hasattr(torch.cuda, "set_per_process_memory_fraction"):
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        torch.cuda.set_per_process_memory_fraction(frac, dev_idx)


def _pace_gpu(device: torch.device, inter_step_sleep_ms: float = 0.0, empty_cache: bool = False) -> None:
    """Synchronize accelerator, optionally release cached allocator blocks, and yield to desktop compositor."""
    if empty_cache:
        gc.collect()
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif is_xla_device(device):
            sync_xla(device)
        try:
            import ctypes

            libc = ctypes.CDLL("libc.so.6")
            if hasattr(libc, "malloc_trim"):
                libc.malloc_trim(0)
        except Exception:
            pass
    if inter_step_sleep_ms > 0.0:
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(device)
        elif is_xla_device(device):
            sync_xla(device)
        time.sleep(float(inter_step_sleep_ms) / 1000.0)


def greedy_decode(
    model: Any,
    prompt: torch.Tensor,
    steps: int,
    batch_rows: torch.Tensor | None = None,
    inter_step_sleep_ms: float = 0.0,
) -> list[int]:
    """Run greedy decoding for `steps` tokens either alone or padded with `batch_rows`."""
    seq = prompt.clone()
    dev = prompt.device
    on_xla = is_xla_device(dev)
    forward_fn = getattr(model, "forward_logits", model)
    with torch.no_grad():
        for _ in range(steps):
            x = seq if batch_rows is None else torch.cat([seq, batch_rows[:, : seq.shape[1]]], dim=0)
            nxt = forward_fn(x)[0, -1].argmax()
            if on_xla:
                sync_xla(dev)
            seq = torch.cat([seq, nxt.view(1, 1)], dim=1)
            if inter_step_sleep_ms > 0.0:
                _pace_gpu(dev, inter_step_sleep_ms, empty_cache=False)
    if on_xla:
        sync_xla(dev)
    return seq[0, prompt.shape[1] :].cpu().tolist()


def aggregate_repeat_runs(
    base_logits: torch.Tensor,
    base_rec: Sequence[dict[str, Any]],
    repeat_outputs: Sequence[tuple[torch.Tensor, Sequence[dict[str, Any]]]],
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    sweep_ms: Sequence[int] = (1, 2, 3, 4, 5, 8, 16, 32, 64, 128, 512),
) -> dict[str, Any]:
    """Aggregate N repeat runs against baseline logits/records (for `E0_repeat_N`)."""
    if not repeat_outputs:
        raise ValueError("repeat_outputs must contain at least 1 run")

    n_runs = len(repeat_outputs)
    n_bitwise = 0
    all_stats: list[dict[str, Any]] = []
    worst_idx = 0
    worst_key: tuple[float, int, float, int] = (-1.0, -1, -1.0, -1)

    for idx, (l_i, r_i) in enumerate(repeat_outputs):
        st_i = diff_stats(base_logits, l_i)
        all_stats.append(st_i)
        mods_eq = len(base_rec) == len(r_i) and all(
            a["module"] == b["module"]
            and a["tensor"].shape == b["tensor"].shape
            and torch.equal(a["tensor"], b["tensor"])
            for a, b in zip(base_rec, r_i)
        )
        is_identical = bool(st_i["bitwise_equal"] and mods_eq)
        if is_identical:
            n_bitwise += 1

        cand_key = (
            float(st_i["max_abs"]),
            int(st_i["max_ulp"]),
            float(st_i["elements_differing_pct"]),
            0 if is_identical else 1,
        )
        if cand_key > worst_key:
            worst_key = cand_key
            worst_idx = idx

    worst_st = all_stats[worst_idx]
    worst_fd = (
        None
        if n_bitwise == n_runs
        else first_divergence(
            base_rec,
            repeat_outputs[worst_idx][1],
            device=device,
            dtype=dtype,
            sweep_ms=sweep_ms,
        )
    )
    return {
        "n_runs": n_runs,
        "n_bitwise_identical": n_bitwise,
        "bitwise_equal": bool(n_bitwise == n_runs),
        "sha256_16_a": worst_st["sha256_16_a"],
        "sha256_16_b": worst_st["sha256_16_b"],
        "elements_differing_pct": max(float(s["elements_differing_pct"]) for s in all_stats),
        "max_abs": max(float(s["max_abs"]) for s in all_stats),
        "max_rel": max(float(s["max_rel"]) for s in all_stats),
        "max_ulp": max(int(s["max_ulp"]) for s in all_stats),
        "argmax_flips": max(int(s["argmax_flips"]) for s in all_stats),
        "positions": int(worst_st["positions"]),
        "first_divergence": worst_fd,
    }


def slice_records_to_seq(
    rec_base: Sequence[dict[str, Any]],
    rec_long: Sequence[dict[str, Any]],
    seq: int,
    long_seq: int,
) -> list[dict[str, Any]]:
    """Slice leaf module records from sequence length `long_seq` down to prefix length `seq`."""
    sliced: list[dict[str, Any]] = []
    for a, b in zip(rec_base, rec_long):
        ta: torch.Tensor = a["tensor"]
        tb: torch.Tensor = b["tensor"]
        if ta.dim() == tb.dim() and ta.shape != tb.shape:
            idx_slices = []
            can_slice = True
            for sa, sb in zip(ta.shape, tb.shape):
                if sa == sb:
                    idx_slices.append(slice(None))
                elif sa == seq and sb == long_seq:
                    idx_slices.append(slice(0, seq))
                else:
                    can_slice = False
                    break
            if can_slice:
                tb = tb[tuple(idx_slices)].contiguous()
        sliced.append({**b, "tensor": tb})
    return sliced


def extract_nondeterministic_ops(warning_messages: Sequence[str]) -> list[str]:
    """Extract only operator names from PyTorch `use_deterministic_algorithms(..., warn_only=True)` warnings."""
    ops: list[str] = []
    patterns = (
        re.compile(r"^([A-Za-z0-9_.:]+)\s+does not have a deterministic implementation"),
        re.compile(r"deterministic implementation[^\n]*?\bfor\s+['\"]?([A-Za-z0-9_.:]+)['\"]?"),
    )
    for msg in warning_messages:
        text = str(msg).strip()
        for pat in patterns:
            m = pat.search(text)
            if m:
                op_name = m.group(1).strip().strip(".")
                if re.match(r"^[A-Za-z0-9_.:]+$", op_name) and op_name not in ops:
                    ops.append(op_name)
                break
    return ops


def _subprocess_worker_entry(cfg_json_path: str, out_pt_path: str) -> int:
    """Subprocess entrypoint for pre-CUDA-init environment/determinism probes (`E7` and `E9` fallback)."""
    with open(cfg_json_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    if cfg.get("deterministic_warn_only"):
        torch.use_deterministic_algorithms(True, warn_only=True)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True

    device = torch.device(cfg["device"])
    _apply_gpu_mem_cap(device, cfg.get("max_gpu_mem_fraction"))
    dtype = getattr(torch, cfg["dtype"])
    seed = int(cfg["seed"])
    batch = int(cfg["batch"])
    seq = int(cfg["seq"])
    sdpa_backend = str(cfg.get("sdpa_backend", "auto"))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        torch.manual_seed(seed)
        model = load_model(
            device=device,
            dtype=dtype,
            seed=seed,
            hf_model=cfg.get("hf_model"),
            n_layer=int(cfg["n_layer"]),
            d_model=int(cfg["d_model"]),
            n_head=int(cfg["n_head"]),
            vocab_size=int(cfg["vocab_size"]),
            ctx_len=int(cfg["ctx_len"]),
        )
        eff_vocab = int(getattr(model, "vocab_size", cfg["vocab_size"]))
        gen = torch.Generator(device="cpu").manual_seed(seed + 1)
        rows = torch.randint(0, eff_vocab, (batch, seq), generator=gen).to(device)
        prompt = rows[:1]
        with sdpa_backend_context(sdpa_backend):
            logits, records = capture(model, prompt)

    warn_ops = extract_nondeterministic_ops([str(w.message) for w in caught])
    torch.save(
        {
            "logits": logits,
            "records": records,
            "warn_only_ops": warn_ops,
        },
        out_pt_path,
    )
    return 0


def _run_subprocess_capture(
    config_args: dict[str, Any],
    extra_env: dict[str, str],
    deterministic_warn_only: bool = False,
    save_to_pt: str | None = None,
) -> dict[str, Any]:
    """Run baseline model capture in a fresh child process with `extra_env` set before CUDA init."""
    payload = {**config_args, "deterministic_warn_only": bool(deterministic_warn_only)}
    src_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    child_env = dict(os.environ)
    existing_py_path = child_env.get("PYTHONPATH", "")
    child_env["PYTHONPATH"] = f"{src_root}:{existing_py_path}" if existing_py_path else src_root
    child_env.update(extra_env)

    with tempfile.TemporaryDirectory() as tmp_dir:
        cfg_path = os.path.join(tmp_dir, "worker_cfg.json")
        out_pt = save_to_pt if save_to_pt is not None else os.path.join(tmp_dir, "worker_out.pt")
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(payload, f)

        cmd = [
            sys.executable,
            "-c",
            "import sys; from numdiff_kit.runner import _subprocess_worker_entry; "
            "raise SystemExit(_subprocess_worker_entry(sys.argv[1], sys.argv[2]))",
            cfg_path,
            out_pt,
        ]
        proc = subprocess.run(cmd, env=child_env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Subprocess worker failed (rc={proc.returncode}): {proc.stderr[-1500:]}")
        if save_to_pt is not None:
            return {"pt_path": save_to_pt}
        return _safe_load_artifact(out_pt)


def _resolve_seqlens(seq: int, seqlens: Sequence[int] | None) -> list[int]:
    raw = list(seqlens) if seqlens is not None else [seq + 1, seq + 64, 2 * seq]
    dedup: list[int] = []
    for val in raw:
        v = int(val)
        if v not in dedup:
            dedup.append(v)
    return dedup


def run_suite(
    tag: str,
    out_dir: str = "out",
    device_str: str = "auto",
    dtype_str: str = "float32",
    hf_model: str | None = None,
    seed: int = 0,
    batch: int = 8,
    seq: int = 64,
    gen_steps: int = 32,
    n_layer: int = 12,
    d_model: int = 768,
    n_head: int = 12,
    vocab_size: int = DEFAULT_VOCAB,
    ctx_len: int = DEFAULT_CTX,
    repeat: int = 1,
    sdpa_backend: str = "auto",
    seqlens: Sequence[int] | None = None,
    compile_model: bool = False,
    max_gpu_mem_fraction: float | None = None,
    inter_step_sleep_ms: float = 0.0,
    sweep_ms: Sequence[int] = (1, 2, 3, 4, 5, 8, 16, 32, 64, 128, 512),
) -> dict[str, Any]:
    """Run single-variable numerical comparison experiments and save `.pt` and `.json` artifacts."""
    if repeat < 1:
        raise ValueError(f"repeat must be >= 1 (got {repeat})")
    if sdpa_backend not in ("auto", *SDPA_CANDIDATES):
        raise ValueError(f"Unsupported sdpa_backend: {sdpa_backend!r}")
    if max_gpu_mem_fraction is not None and not (0.05 <= float(max_gpu_mem_fraction) <= 1.0):
        raise ValueError(f"max_gpu_mem_fraction must be in [0.05, 1.0] (got {max_gpu_mem_fraction})")
    if inter_step_sleep_ms < 0.0:
        raise ValueError(f"inter_step_sleep_ms must be >= 0 (got {inter_step_sleep_ms})")

    device = resolve_device(device_str)
    on_xla = is_xla_device(device)
    dtype = getattr(torch, dtype_str)

    # Run E7 subprocess BEFORE initializing GPU context / loading model in the parent process
    # so only one GPU context is active at a time under strict memory caps.
    # Never spawn a second process on TPU/XLA because a single process owns the TPU device lock.
    e7_tmp_fd, e7_tmp_pt = (None, None)
    if device.type == "cuda":
        e7_tmp_fd, e7_tmp_pt = tempfile.mkstemp(prefix="numdiff_e7_", suffix=".pt")
        os.close(e7_tmp_fd)
        try:
            _run_subprocess_capture(
                config_args={
                    "tag": tag,
                    "device": str(device),
                    "dtype": dtype_str,
                    "hf_model": hf_model,
                    "seed": seed,
                    "batch": batch,
                    "seq": seq,
                    "gen_steps": gen_steps,
                    "n_layer": n_layer,
                    "d_model": d_model,
                    "n_head": n_head,
                    "vocab_size": vocab_size,
                    "ctx_len": ctx_len,
                    "sdpa_backend": sdpa_backend,
                    "max_gpu_mem_fraction": max_gpu_mem_fraction,
                },
                extra_env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
                deterministic_warn_only=True,
                save_to_pt=e7_tmp_pt,
            )
        except Exception:
            if e7_tmp_pt is not None and os.path.exists(e7_tmp_pt):
                try:
                    os.unlink(e7_tmp_pt)
                except OSError:
                    pass
            raise
        if inter_step_sleep_ms > 0.0:
            time.sleep(float(inter_step_sleep_ms) / 1000.0)

    _apply_gpu_mem_cap(device, max_gpu_mem_fraction)
    torch.manual_seed(seed)
    model = load_model(
        device=device,
        dtype=dtype,
        seed=seed,
        hf_model=hf_model,
        n_layer=n_layer,
        d_model=d_model,
        n_head=n_head,
        vocab_size=vocab_size,
        ctx_len=ctx_len,
    )
    eff_vocab = int(getattr(model, "vocab_size", vocab_size))
    eff_d = int(getattr(model, "d", d_model))
    eff_ctx = int(getattr(model, "ctx_len", ctx_len))
    eff_seqlens = _resolve_seqlens(seq, seqlens)

    gen = torch.Generator(device="cpu").manual_seed(seed + 1)
    rows = torch.randint(0, eff_vocab, (batch, seq), generator=gen).to(device)
    prompt = rows[:1]

    max_target_seq = max([seq, *eff_seqlens])
    if max_target_seq > seq:
        extra_rows = torch.randint(0, eff_vocab, (batch, max_target_seq - seq), generator=gen).to(device)
        rows_long = torch.cat([rows, extra_rows], dim=1)
    else:
        rows_long = rows

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with sdpa_backend_context(sdpa_backend):
            base_logits, base_rec = capture(model, prompt)
    _pace_gpu(device, inter_step_sleep_ms, empty_cache=True)

    env_fp = collect_fingerprint(device)

    config_record: dict[str, Any] = {
        "tag": tag,
        "device": str(device),
        "dtype": dtype_str,
        "hf_model": hf_model,
        "seed": seed,
        "batch": batch,
        "seq": seq,
        "gen_steps": gen_steps,
        "n_layer": n_layer,
        "d_model": eff_d,
        "n_head": n_head,
        "vocab_size": eff_vocab,
        "ctx_len": eff_ctx,
        "repeat": int(repeat),
        "sdpa_backend": sdpa_backend,
        "seqlens": eff_seqlens,
        "compile": bool(compile_model),
    }
    if max_gpu_mem_fraction is not None:
        config_record["max_gpu_mem_fraction"] = float(max_gpu_mem_fraction)
    if inter_step_sleep_ms > 0.0:
        config_record["inter_step_sleep_ms"] = float(inter_step_sleep_ms)

    result: dict[str, Any] = {
        "schema_version": "numdiff-kit.run.v1",
        "env": env_fp,
        "config": config_record,
        "experiments": {},
        "micro": {},
    }
    exps = result["experiments"]

    # E0: identical settings twice (noise floor) + E0_repeat_N (N repeat runs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with sdpa_backend_context(sdpa_backend):
            l2, r2 = capture(model, prompt)
            _pace_gpu(device, inter_step_sleep_ms, empty_cache=False)
            repeat_runs: list[tuple[torch.Tensor, list[dict[str, Any]]]] = [(l2, r2)]
            for _ in range(repeat - 1):
                li, ri = capture(model, prompt)
                _pace_gpu(device, inter_step_sleep_ms, empty_cache=False)
                if torch.equal(base_logits, li) and all(
                    a["module"] == b["module"]
                    and a["tensor"].shape == b["tensor"].shape
                    and torch.equal(a["tensor"], b["tensor"])
                    for a, b in zip(base_rec, ri)
                ):
                    repeat_runs.append((base_logits, base_rec))
                else:
                    repeat_runs.append((li, ri))

    exps["E0_repeat"] = {
        **diff_stats(base_logits, l2),
        "first_divergence": first_divergence(base_rec, r2, device=device, dtype=dtype, sweep_ms=sweep_ms),
    }
    exps["E0_repeat_N"] = aggregate_repeat_runs(
        base_logits,
        base_rec,
        repeat_runs,
        device=device,
        dtype=dtype,
        sweep_ms=sweep_ms,
    )
    del repeat_runs, l2, r2
    _pace_gpu(device, inter_step_sleep_ms, empty_cache=True)

    # E1: prompt alone vs row 0 of a batch (full sequence forward)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with sdpa_backend_context(sdpa_backend):
            lb, rb = capture(model, rows)
    exps[f"E1_batch1_vs_batch{batch}"] = {
        **diff_stats(base_logits, lb),
        "first_divergence": first_divergence(base_rec, rb, device=device, dtype=dtype, sweep_ms=sweep_ms),
    }
    del lb, rb
    _pace_gpu(device, inter_step_sleep_ms, empty_cache=True)

    # E1b: one-token forward (decode step matrix shape: rows = batch size)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with sdpa_backend_context(sdpa_backend):
            l1, r1 = capture(model, rows[:1, :1])
            _pace_gpu(device, inter_step_sleep_ms, empty_cache=False)
            l_batch1, r_batch1 = capture(model, rows[:, :1])
    exps[f"E1b_decode_shape_batch1_vs_batch{batch}"] = {
        **diff_stats(l1, l_batch1),
        "first_divergence": first_divergence(r1, r_batch1, device=device, dtype=dtype, sweep_ms=sweep_ms),
    }

    # E2: thread count perturbation (CPU only)
    if device.type == "cpu":
        n0 = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            with sdpa_backend_context(sdpa_backend):
                l1t, r1t = capture(model, prompt)
                l1t1, r1t1 = capture(model, rows[:1, :1])
        finally:
            torch.set_num_threads(n0)
        exps[f"E2_threads_{n0}_vs_1"] = {
            **diff_stats(base_logits, l1t),
            "first_divergence": first_divergence(base_rec, r1t, device=device, dtype=dtype, sweep_ms=sweep_ms),
        }
        exps[f"E2b_threads_{n0}_vs_1_decode_shape"] = {
            **diff_stats(l1, l1t1),
            "first_divergence": first_divergence(r1, r1t1, device=device, dtype=dtype, sweep_ms=sweep_ms),
        }
        del l1t, r1t, l1t1, r1t1
    else:
        exps["E2_threads"] = {
            "status": "not_applicable",
            "reason": "CPU intra-op thread count axis applies only to CPU execution.",
        }
    del l1, r1, l_batch1, r_batch1
    _pace_gpu(device, inter_step_sleep_ms, empty_cache=True)

    # E3: float32 vs bfloat16 reference scale
    if dtype_str == "float32":
        mb = load_model(
            device=device,
            dtype=torch.bfloat16,
            seed=seed,
            hf_model=hf_model,
            n_layer=n_layer,
            d_model=d_model,
            n_head=n_head,
            vocab_size=vocab_size,
            ctx_len=ctx_len,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with sdpa_backend_context(sdpa_backend):
                lbf, rbf = capture(mb, prompt)
        exps["E3_fp32_vs_bf16"] = diff_stats(base_logits, lbf)
        del mb, lbf, rbf
        _pace_gpu(device, inter_step_sleep_ms, empty_cache=True)
    else:
        exps["E3_fp32_vs_bf16"] = {
            "status": "not_applicable",
            "reason": f"FP32 vs BF16 reference scale requires baseline dtype float32 (current dtype: {dtype_str}).",
        }

    # E4: greedy decoding alone vs batched
    if gen_steps > 0:
        reps = math.ceil((seq + gen_steps) / seq)
        others = rows[1:].repeat(1, reps)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with sdpa_backend_context(sdpa_backend):
                alone = greedy_decode(model, prompt, gen_steps, inter_step_sleep_ms=inter_step_sleep_ms)
                in_batch = greedy_decode(
                    model, prompt, gen_steps, batch_rows=others, inter_step_sleep_ms=inter_step_sleep_ms
                )
        first_tok = next((i for i, (a, b) in enumerate(zip(alone, in_batch)) if a != b), None)
        exps["E4_greedy_alone_vs_batch"] = {
            "steps": gen_steps,
            "first_token_divergence": first_tok,
        }
        del others
        _pace_gpu(device, inter_step_sleep_ms, empty_cache=True)
    else:
        exps["E4_greedy_alone_vs_batch"] = {
            "status": "not_applicable",
            "reason": "Greedy decode probe disabled (gen_steps=0).",
        }

    # E5: SDPA backend comparison (`E5_sdpa_<base>_vs_<alt>`)
    has_sdpa_selector = (
        hasattr(torch.nn, "attention") and hasattr(torch.nn.attention, "sdpa_kernel")
    ) or hasattr(torch.backends.cuda, "sdp_kernel")
    model_attn_impl = str(getattr(model, "attn_implementation", "sdpa"))
    if device.type != "cuda":
        exps[f"E5_sdpa_{sdpa_backend}_vs_alt"] = {
            "status": "not_applicable",
            "reason": (
                "SDPA kernel selector applies only to CUDA/ROCm GPU execution; TPU/XLA lowers attention via XLA."
                if on_xla
                else "SDPA backend comparison axis applies only to GPU execution."
            ),
        }
    elif not has_sdpa_selector:
        exps[f"E5_sdpa_{sdpa_backend}_vs_alt"] = {
            "status": "not_applicable",
            "reason": "Installed PyTorch build does not expose sdpa_kernel or sdp_kernel.",
        }
    elif model_attn_impl != "sdpa":
        exps[f"E5_sdpa_{sdpa_backend}_vs_alt"] = {
            "status": "not_applicable",
            "reason": f"Model attention implementation is {model_attn_impl!r} (requires 'sdpa').",
        }
    else:
        avail_names: list[str] = []
        alt_entries: dict[str, dict[str, Any]] = {}
        for cand in SDPA_CANDIDATES:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    with sdpa_backend_context(cand):
                        lc, rc = capture(model, prompt)
                _pace_gpu(device, inter_step_sleep_ms, empty_cache=False)
                avail_names.append(cand)
                if cand != sdpa_backend:
                    alt_entries[f"E5_sdpa_{sdpa_backend}_vs_{cand}"] = {
                        **diff_stats(base_logits, lc),
                        "first_divergence": first_divergence(
                            base_rec, rc, device=device, dtype=dtype, sweep_ms=sweep_ms
                        ),
                    }
                del lc, rc
            except Exception:
                continue
        if len(avail_names) < 2 or not alt_entries:
            exps[f"E5_sdpa_{sdpa_backend}_vs_alt"] = {
                "status": "not_applicable",
                "reason": f"No alternative SDPA kernel available on this device/dtype (available={avail_names}).",
            }
        else:
            exps.update(alt_entries)
        del avail_names, alt_entries
        _pace_gpu(device, inter_step_sleep_ms, empty_cache=True)

    # E6: TF32 off vs on (`cuda` + `float32`) OR TPU MXU matmul precision tiers (`xla` + `float32`)
    if device.type != "cuda" or dtype_str != "float32":
        exps["E6_tf32_off_vs_on"] = {
            "status": "not_applicable",
            "reason": (
                "TF32 toggle applies only to CUDA/ROCm GPUs; see E6_tpu_matmul_precision_* on TPU/XLA."
                if on_xla
                else f"TF32 toggle requires device='cuda' and dtype='float32' (got device={device.type!r}, dtype={dtype_str!r})."
            ),
        }
    else:
        orig_matmul_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
        orig_cudnn_tf32 = bool(torch.backends.cudnn.allow_tf32)
        orig_prec = str(torch.get_float32_matmul_precision())
        toggled_tf32 = not orig_matmul_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = toggled_tf32
            torch.backends.cudnn.allow_tf32 = toggled_tf32
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with sdpa_backend_context(sdpa_backend):
                    l_tf32, r_tf32 = capture(model, prompt)
            toggled_prec = str(torch.get_float32_matmul_precision())
        finally:
            torch.backends.cuda.matmul.allow_tf32 = orig_matmul_tf32
            torch.backends.cudnn.allow_tf32 = orig_cudnn_tf32
            torch.set_float32_matmul_precision(orig_prec)

        exps["E6_tf32_off_vs_on"] = {
            **diff_stats(base_logits, l_tf32),
            "float32_matmul_precision_base": orig_prec,
            "float32_matmul_precision_alt": toggled_prec,
            "first_divergence": first_divergence(
                base_rec, r_tf32, device=device, dtype=dtype, sweep_ms=sweep_ms
            ),
        }
        del l_tf32, r_tf32
        _pace_gpu(device, inter_step_sleep_ms, empty_cache=True)

    # E6 (MLX/NAX): Dual-subprocess isolated MLX_ENABLE_TF32=0 vs 1 probe
    from .mlx_tf32_probe import run_e6_mlx_tf32_probe

    exps["E6_mlx_tf32_off_vs_on"] = run_e6_mlx_tf32_probe(seed=seed)

    # E6 (TPU/XLA): MXU float32 matmul precision tiers (`default` / `high` / `highest`)
    if on_xla:
        if dtype_str != "float32":
            exps["E6_tpu_matmul_precision"] = {
                "status": "not_applicable",
                "reason": (
                    "TPU float32 matmul precision tiers ('default', 'high', 'highest') apply only when "
                    f"baseline dtype is float32 (got dtype={dtype_str!r})."
                ),
            }
        else:
            orig_tpu_prec = get_xla_matmul_precision() or "default"
            tpu_prec_entries: dict[str, dict[str, Any]] = {}
            for alt_prec in TPU_MATMUL_PRECISIONS:
                if alt_prec == orig_tpu_prec:
                    continue
                applied = False
                try:
                    applied = set_xla_matmul_precision(alt_prec)
                    if not applied:
                        continue
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        l_tpu_prec, r_tpu_prec = capture(model, prompt)
                    tpu_prec_entries[f"E6_tpu_matmul_precision_{orig_tpu_prec}_vs_{alt_prec}"] = {
                        **diff_stats(base_logits, l_tpu_prec),
                        "tpu_matmul_precision_base": orig_tpu_prec,
                        "tpu_matmul_precision_alt": alt_prec,
                        "first_divergence": first_divergence(
                            base_rec, r_tpu_prec, device=device, dtype=dtype, sweep_ms=sweep_ms
                        ),
                    }
                    del l_tpu_prec, r_tpu_prec
                    _pace_gpu(device, inter_step_sleep_ms, empty_cache=True)
                except Exception:
                    continue
                finally:
                    if applied:
                        try:
                            set_xla_matmul_precision(orig_tpu_prec)
                        except Exception:
                            pass
            if tpu_prec_entries:
                exps.update(tpu_prec_entries)
            else:
                exps["E6_tpu_matmul_precision"] = {
                    "status": "not_applicable",
                    "reason": "Installed torch_xla build does not expose runtime matmul precision switching.",
                }

    # E7: deterministic algorithms on vs off + CUBLAS_WORKSPACE_CONFIG=:4096:8 in subprocess
    if device.type != "cuda":
        exps["E7_deterministic_on_vs_off"] = {
            "status": "not_applicable",
            "reason": (
                "GPU CUBLAS_WORKSPACE_CONFIG subprocess probe does not apply to single-process TPU/XLA runtimes."
                if on_xla
                else "GPU deterministic workspace probe applies only to GPU execution."
            ),
        }
    else:
        try:
            if e7_tmp_pt is not None and os.path.isfile(e7_tmp_pt):
                sub_out = _safe_load_artifact(e7_tmp_pt)
            else:
                sub_out = _run_subprocess_capture(
                    config_args=config_record,
                    extra_env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
                    deterministic_warn_only=True,
                )
        finally:
            if e7_tmp_pt is not None and os.path.exists(e7_tmp_pt):
                try:
                    os.unlink(e7_tmp_pt)
                except OSError:
                    pass
        det_logits = sub_out["logits"]
        det_rec = sub_out["records"]
        warn_ops = list(sub_out.get("warn_only_ops", []))
        exps["E7_deterministic_on_vs_off"] = {
            **diff_stats(base_logits, det_logits),
            "warn_only_ops": warn_ops,
            "first_divergence": first_divergence(
                base_rec, det_rec, device=device, dtype=dtype, sweep_ms=sweep_ms
            ),
        }
        del sub_out, det_logits, det_rec
        _pace_gpu(device, inter_step_sleep_ms, empty_cache=True)

    # E9: BLAS backend switching (`E9_blas_backend_<a>_vs_<b>`)
    if device.type != "cuda":
        exps["E9_blas_backend"] = {
            "status": "not_applicable",
            "reason": (
                "GPU cuBLAS/hipBLAS backend switching does not apply to TPU/XLA MXU execution."
                if on_xla
                else "GPU BLAS backend comparison applies only to GPU execution."
            ),
        }
    elif hasattr(torch.backends.cuda, "preferred_blas_library"):
        is_rocm = bool(getattr(torch.version, "hip", None))
        blas_candidates = ("hipblaslt", "hipblas") if is_rocm else ("cublas", "cublaslt")
        orig_blas = torch.backends.cuda.preferred_blas_library()
        avail_blas: list[str] = []
        base_blas_name: str | None = None
        pending_runs: list[tuple[str, torch.Tensor, list[dict[str, Any]]]] = []
        try:
            for b_cand in blas_candidates:
                try:
                    torch.backends.cuda.preferred_blas_library(b_cand)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        with sdpa_backend_context(sdpa_backend):
                            lb_c, rb_c = capture(model, prompt)
                    _pace_gpu(device, inter_step_sleep_ms, empty_cache=False)
                    avail_blas.append(b_cand)
                    if base_blas_name is None and torch.equal(base_logits, lb_c):
                        base_blas_name = b_cand
                        del lb_c, rb_c
                        _pace_gpu(device, inter_step_sleep_ms, empty_cache=True)
                    elif base_blas_name is not None:
                        exps[f"E9_blas_backend_{base_blas_name}_vs_{b_cand}"] = {
                            **diff_stats(base_logits, lb_c),
                            "first_divergence": first_divergence(
                                base_rec, rb_c, device=device, dtype=dtype, sweep_ms=sweep_ms
                            ),
                        }
                        del lb_c, rb_c
                        _pace_gpu(device, inter_step_sleep_ms, empty_cache=True)
                    else:
                        pending_runs.append((b_cand, lb_c, rb_c))
                except Exception:
                    continue
        finally:
            try:
                torch.backends.cuda.preferred_blas_library(orig_blas)
            except Exception:
                pass

        if len(avail_blas) < 2:
            exps["E9_blas_backend"] = {
                "status": "not_applicable",
                "reason": f"Fewer than two BLAS backends succeeded on this GPU (available={avail_blas}).",
            }
        else:
            if base_blas_name is None:
                base_blas_name = avail_blas[0]
            for alt_blas_name, lb_alt, rb_alt in pending_runs:
                if alt_blas_name == base_blas_name:
                    continue
                exps[f"E9_blas_backend_{base_blas_name}_vs_{alt_blas_name}"] = {
                    **diff_stats(base_logits, lb_alt),
                    "first_divergence": first_divergence(
                        base_rec, rb_alt, device=device, dtype=dtype, sweep_ms=sweep_ms
                    ),
                }
        del pending_runs
        _pace_gpu(device, inter_step_sleep_ms, empty_cache=True)
    else:
        sub_lt = _run_subprocess_capture(
            config_args=config_record,
            extra_env={"TORCH_BLAS_PREFER_CUBLASLT": "1"},
            deterministic_warn_only=False,
        )
        exps["E9_blas_backend_cublas_vs_cublaslt"] = {
            **diff_stats(base_logits, sub_lt["logits"]),
            "first_divergence": first_divergence(
                base_rec, sub_lt["records"], device=device, dtype=dtype, sweep_ms=sweep_ms
            ),
        }
        del sub_lt
        _pace_gpu(device, inter_step_sleep_ms, empty_cache=True)

    # E10: reduced precision GEMM reduction off vs on (`cuda` and `float16`/`bfloat16`)
    if device.type != "cuda" or dtype_str not in ("float16", "bfloat16"):
        exps["E10_reduced_precision_reduction_off_vs_on"] = {
            "status": "not_applicable",
            "reason": (
                "CUDA/ROCm reduced-precision GEMM reduction flags do not apply to TPU/XLA; see E6_tpu_matmul_precision_*."
                if on_xla
                else (
                    "Reduced-precision GEMM reduction toggle requires device='cuda' and "
                    f"dtype in ('float16', 'bfloat16') (got device={device.type!r}, dtype={dtype_str!r})."
                )
            ),
        }
    else:
        orig_fp16_red = bool(getattr(torch.backends.cuda.matmul, "allow_fp16_reduced_precision_reduction", True))
        orig_bf16_red = bool(getattr(torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction", True))
        try:
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = not orig_fp16_red
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = not orig_bf16_red
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with sdpa_backend_context(sdpa_backend):
                    l_red, r_red = capture(model, prompt)
        finally:
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = orig_fp16_red
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = orig_bf16_red

        exps["E10_reduced_precision_reduction_off_vs_on"] = {
            **diff_stats(base_logits, l_red),
            "fp16_reduced_precision_reduction_base": orig_fp16_red,
            "bf16_reduced_precision_reduction_base": orig_bf16_red,
            "first_divergence": first_divergence(
                base_rec, r_red, device=device, dtype=dtype, sweep_ms=sweep_ms
            ),
        }
        del l_red, r_red
        _pace_gpu(device, inter_step_sleep_ms, empty_cache=True)

    # E11: sequence-length causal prefix invariance (`E11_seqlen_invariance_L<seq>_vs_L<L>`)
    for target_l in eff_seqlens:
        key_e11 = f"E11_seqlen_invariance_L{seq}_vs_L{target_l}"
        if target_l <= seq:
            exps[key_e11] = {
                "status": "not_applicable",
                "reason": f"Target sequence length {target_l} must be greater than baseline seq={seq}.",
            }
        elif target_l > eff_ctx:
            exps[key_e11] = {
                "status": "not_applicable",
                "reason": f"Target sequence length {target_l} exceeds model context length {eff_ctx}.",
            }
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with sdpa_backend_context(sdpa_backend):
                    l_long, r_long = capture(model, rows_long[:1, :target_l])
            l_prefix = l_long[:seq].contiguous()
            r_prefix = slice_records_to_seq(base_rec, r_long, seq=seq, long_seq=target_l)
            exps[key_e11] = {
                **diff_stats(base_logits, l_prefix),
                "first_divergence": first_divergence(
                    base_rec, r_prefix, device=device, dtype=dtype, sweep_ms=sweep_ms
                ),
            }
            del l_long, r_long, l_prefix, r_prefix
            _pace_gpu(device, inter_step_sleep_ms, empty_cache=True)

    # E13: eager vs torch.compile (`--compile`)
    if not compile_model:
        exps["E13_eager_vs_compile"] = {
            "status": "not_applicable",
            "reason": "torch.compile probe not enabled (pass --compile to run).",
        }
    elif not hasattr(torch, "compile"):
        exps["E13_eager_vs_compile"] = {
            "status": "not_applicable",
            "reason": "torch.compile is not available in this PyTorch build.",
        }
    else:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if on_xla:
                    compiled_model = torch.compile(model, backend="openxla", dynamic=False)
                else:
                    compiled_model = torch.compile(model, dynamic=False)
                if not hasattr(compiled_model, "forward_logits"):
                    compiled_model.forward_logits = lambda idx: (
                        compiled_model(idx).logits if hasattr(compiled_model(idx), "logits") else compiled_model(idx)
                    )
                with sdpa_backend_context(sdpa_backend):
                    l_comp, r_comp = capture(compiled_model, prompt)
            exps["E13_eager_vs_compile"] = {
                **diff_stats(base_logits, l_comp),
                "first_divergence": first_divergence(
                    base_rec, r_comp, device=device, dtype=dtype, sweep_ms=sweep_ms
                ),
            }
            del l_comp, r_comp
            _pace_gpu(device, inter_step_sleep_ms, empty_cache=True)
        except Exception:
            exps["E13_eager_vs_compile"] = {
                "status": "not_applicable",
                "reason": "torch.compile backend failed or is unavailable in this runtime.",
            }

    if not hf_model:
        shapes = {
            "c_attn": (eff_d, 3 * eff_d),
            "c_fc": (eff_d, 4 * eff_d),
            "mlp_proj": (4 * eff_d, eff_d),
            "lm_head": (eff_d, eff_vocab),
        }
        for name, (k_dim, n_dim) in shapes.items():
            result["micro"][name] = micro_gemm(device, dtype, k_dim, n_dim, m_big=batch)
        result["micro"]["row_count_sweep_c_attn"] = row_sweep(
            device, dtype, eff_d, 3 * eff_d, ms=sweep_ms
        )

    os.makedirs(out_dir, exist_ok=True)
    pt_path = os.path.join(out_dir, f"{tag}.pt")
    json_path = os.path.join(out_dir, f"{tag}.json")
    torch.save(
        {
            "env": env_fp,
            "config": config_record,
            "logits": base_logits,
            "records": base_rec,
        },
        pt_path,
    )
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return result
