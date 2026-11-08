# Copyright 2026 The numdiff-kit Authors
# SPDX-License-Identifier: Apache-2.0

"""Seeded GPT-2-shaped reference model and optional Hugging Face causal LM loader."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_VOCAB = 50257
DEFAULT_CTX = 1024


class Block(nn.Module):
    """Transformer decoder block with an explicit hook point after scaled dot-product attention."""

    def __init__(self, d: int, h: int) -> None:
        super().__init__()
        self.h = h
        self.ln_1 = nn.LayerNorm(d)
        self.c_attn = nn.Linear(d, 3 * d)
        self.attn_core = nn.Identity()
        self.c_proj = nn.Linear(d, d)
        self.ln_2 = nn.LayerNorm(d)
        self.c_fc = nn.Linear(d, 4 * d)
        self.act = nn.GELU(approximate="tanh")
        self.mlp_proj = nn.Linear(4 * d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = self.c_attn(self.ln_1(x)).split(d, dim=2)
        q, k, v = (tensor.view(b, t, self.h, d // self.h).transpose(1, 2) for tensor in (q, k, v))
        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn_out = self.attn_core(attn_out.transpose(1, 2).reshape(b, t, d))
        x = x + self.c_proj(attn_out)
        return x + self.mlp_proj(self.act(self.c_fc(self.ln_2(x))))


class TinyGPT(nn.Module):
    """GPT-2-shaped causal language model initialized deterministically on CPU from a seed."""

    def __init__(
        self,
        n_layer: int = 12,
        d: int = 768,
        h: int = 12,
        vocab_size: int = DEFAULT_VOCAB,
        ctx_len: int = DEFAULT_CTX,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.n_layer = n_layer
        self.d = d
        self.h_heads = h
        self.vocab_size = vocab_size
        self.ctx_len = ctx_len

        gen = torch.Generator(device="cpu").manual_seed(seed)
        self.wte = nn.Embedding(vocab_size, d)
        self.wpe = nn.Embedding(ctx_len, d)
        self.h = nn.ModuleList(Block(d, h) for _ in range(n_layer))
        self.ln_f = nn.LayerNorm(d)

        with torch.no_grad():
            for name, param in self.named_parameters():
                if param.dim() == 1:
                    if name.endswith("bias"):
                        param.zero_()
                    else:
                        param.fill_(1.0)
                else:
                    is_residual_proj = name.endswith(("c_proj.weight", "mlp_proj.weight"))
                    std = 0.02 / math.sqrt(2 * n_layer) if is_residual_proj else 0.02
                    param.copy_(torch.randn(param.shape, generator=gen) * std)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        t = idx.shape[1]
        pos = torch.arange(t, device=idx.device)
        x = self.wte(idx) + self.wpe(pos)
        for blk in self.h:
            x = blk(x)
        return self.ln_f(x) @ self.wte.weight.t()


def load_model(
    device: torch.device,
    dtype: torch.dtype,
    seed: int = 0,
    hf_model: str | None = None,
    n_layer: int = 12,
    d_model: int = 768,
    n_head: int = 12,
    vocab_size: int = DEFAULT_VOCAB,
    ctx_len: int = DEFAULT_CTX,
) -> Any:
    """Load either a seeded TinyGPT (no download) or a public Hugging Face causal LM."""
    if hf_model:
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(
            hf_model,
            torch_dtype=dtype,
            attn_implementation="sdpa",
        )
        model.forward_logits = lambda idx: model(idx).logits
        model.vocab_size = int(getattr(model.config, "vocab_size", vocab_size))
        model.d = int(getattr(model.config, "hidden_size", d_model))
        return model.to(device).eval()

    model = TinyGPT(
        n_layer=n_layer,
        d=d_model,
        h=n_head,
        vocab_size=vocab_size,
        ctx_len=ctx_len,
        seed=seed,
    ).to(device=device, dtype=dtype).eval()
    model.forward_logits = model.forward
    return model
