# Copyright 2026 The numdiff-kit Authors
# SPDX-License-Identifier: Apache-2.0

"""Single-setting numerical perturbation runner."""

from __future__ import annotations

import json
import math
import os
from typing import Any, Sequence

import torch

from .compare import capture, diff_stats, first_divergence, micro_gemm, row_sweep
from .fingerprint import collect_fingerprint
from .model import DEFAULT_CTX, DEFAULT_VOCAB, load_model


def greedy_decode(
    model: Any,
    prompt: torch.Tensor,
    steps: int,
    batch_rows: torch.Tensor | None = None,
) -> list[int]:
    """Run greedy decoding for `steps` tokens either alone or padded with `batch_rows`."""
    seq = prompt.clone()
    forward_fn = getattr(model, "forward_logits", model)
    with torch.no_grad():
        for _ in range(steps):
            x = seq if batch_rows is None else torch.cat([seq, batch_rows[:, : seq.shape[1]]], dim=0)
            nxt = forward_fn(x)[0, -1].argmax()
            seq = torch.cat([seq, nxt.view(1, 1)], dim=1)
    return seq[0, prompt.shape[1] :].tolist()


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
    sweep_ms: Sequence[int] = (1, 2, 3, 4, 5, 8, 16, 32, 64, 128, 512),
) -> dict[str, Any]:
    """Run single-variable numerical comparison experiments and save `.pt` and `.json` artifacts."""
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
    dtype = getattr(torch, dtype_str)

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

    gen = torch.Generator(device="cpu").manual_seed(seed + 1)
    rows = torch.randint(0, eff_vocab, (batch, seq), generator=gen).to(device)
    prompt = rows[:1]

    base_logits, base_rec = capture(model, prompt)
    env_fp = collect_fingerprint(device)

    config_record = {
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
    }
    result: dict[str, Any] = {
        "schema_version": "numdiff-kit.run.v1",
        "env": env_fp,
        "config": config_record,
        "experiments": {},
        "micro": {},
    }
    exps = result["experiments"]

    # E0: identical settings twice (noise floor)
    l2, r2 = capture(model, prompt)
    exps["E0_repeat"] = {
        **diff_stats(base_logits, l2),
        "first_divergence": first_divergence(base_rec, r2, device=device, dtype=dtype, sweep_ms=sweep_ms),
    }

    # E1: prompt alone vs row 0 of a batch (full sequence forward)
    lb, rb = capture(model, rows)
    exps[f"E1_batch1_vs_batch{batch}"] = {
        **diff_stats(base_logits, lb),
        "first_divergence": first_divergence(base_rec, rb, device=device, dtype=dtype, sweep_ms=sweep_ms),
    }

    # E1b: one-token forward (decode step matrix shape: rows = batch size)
    l1, r1 = capture(model, rows[:1, :1])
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
        lbf, _ = capture(mb, prompt)
        exps["E3_fp32_vs_bf16"] = diff_stats(base_logits, lbf)
        del mb

    # E4: greedy decoding alone vs batched
    if gen_steps > 0:
        reps = math.ceil((seq + gen_steps) / seq)
        others = rows[1:].repeat(1, reps)
        alone = greedy_decode(model, prompt, gen_steps)
        in_batch = greedy_decode(model, prompt, gen_steps, batch_rows=others)
        first_tok = next((i for i, (a, b) in enumerate(zip(alone, in_batch)) if a != b), None)
        exps["E4_greedy_alone_vs_batch"] = {
            "steps": gen_steps,
            "first_token_divergence": first_tok,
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
