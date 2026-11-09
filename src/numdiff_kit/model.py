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
        import types
        import warnings
        from transformers import AutoConfig, AutoModelForCausalLM

        cfg = AutoConfig.from_pretrained(hf_model)
        if hasattr(cfg, "vision_config"):
            cfg.vision_config = None
        if hasattr(cfg, "audio_config"):
            cfg.audio_config = None
        text_cfg = (
            cfg.get_text_config()
            if hasattr(cfg, "get_text_config")
            else (getattr(cfg, "text_config", None) or cfg)
        )
        for c_obj in (cfg, text_cfg):
            if hasattr(c_obj, "use_cache"):
                c_obj.use_cache = False
            if hasattr(c_obj, "_attn_implementation"):
                c_obj._attn_implementation = "sdpa"

        has_ple = bool(getattr(text_cfg, "hidden_size_per_layer_input", 0))
        load_kwargs: dict[str, Any] = {
            "config": cfg,
            "attn_implementation": "sdpa",
        }
        if device.type == "cuda" and has_ple:
            load_kwargs["device_map"] = {"": "cpu"}

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                model = AutoModelForCausalLM.from_pretrained(hf_model, dtype=dtype, **load_kwargs)
            except TypeError:
                model = AutoModelForCausalLM.from_pretrained(hf_model, torch_dtype=dtype, **load_kwargs)

        if "device_map" in load_kwargs:
            try:
                from accelerate.hooks import remove_hook_from_submodules

                remove_hook_from_submodules(model)
            except Exception:
                pass
            for name, param in model.named_parameters():
                if "embed_tokens_per_layer" not in name:
                    param.data = param.data.clone().to(device)
            for name, buf in model.named_buffers():
                if "embed_tokens_per_layer" not in name:
                    buf.data = buf.data.clone().to(device)
            try:
                import ctypes
                import gc
                import os

                gc.collect()
                libc = ctypes.CDLL("libc.so.6")
                libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
                libc.madvise.restype = ctypes.c_int
                with open("/proc/self/maps", encoding="utf-8") as f_maps:
                    for map_line in f_maps:
                        if "huggingface/hub" in map_line or ".safetensors" in map_line:
                            parts = map_line.strip().split(None, 5)
                            if len(parts) == 6:
                                rng, _, _, _, _, sf_path = parts
                                start_s, end_s = rng.split("-")
                                start, end = int(start_s, 16), int(end_s, 16)
                                libc.madvise(ctypes.c_void_p(start), ctypes.c_size_t(end - start), 4)
                                if os.path.isfile(sf_path) and hasattr(os, "posix_fadvise"):
                                    fd = os.open(sf_path, os.O_RDONLY)
                                    try:
                                        os.posix_fadvise(fd, 0, 0, getattr(os, "POSIX_FADV_DONTNEED", 4))
                                    finally:
                                        os.close(fd)
                if hasattr(libc, "malloc_trim"):
                    libc.malloc_trim(0)
            except Exception:
                pass
            for name, mod in model.named_modules():
                if name.endswith("embed_tokens_per_layer") and getattr(mod, "weight", None) is not None:
                    if mod.weight.device.type == "cpu":

                        def _ple_cpu_forward(self_emb: Any, input_ids: torch.Tensor) -> torch.Tensor:
                            out = F.embedding(input_ids.to("cpu"), self_emb.weight, self_emb.padding_idx)
                            out = out.to(device=input_ids.device, dtype=self_emb.weight.dtype)
                            scale = getattr(self_emb, "embed_scale", 1.0)
                            if isinstance(scale, torch.Tensor):
                                scale = scale.to(device=input_ids.device, dtype=self_emb.weight.dtype)
                            return out * scale

                        mod.forward = types.MethodType(_ple_cpu_forward, mod)
        else:
            model = model.to(device)

        if hasattr(model, "config") and hasattr(model.config, "use_cache"):
            model.config.use_cache = False
        model.forward_logits = lambda idx: model(input_ids=idx, use_cache=False).logits
        model.vocab_size = int(getattr(text_cfg, "vocab_size", getattr(model.config, "vocab_size", vocab_size)))
        model.d = int(getattr(text_cfg, "hidden_size", getattr(model.config, "hidden_size", d_model)))
        model.ctx_len = int(
            getattr(
                text_cfg,
                "max_position_embeddings",
                getattr(
                    model.config,
                    "max_position_embeddings",
                    getattr(model.config, "n_positions", ctx_len),
                ),
            )
        )
        model.n_layer = int(
            getattr(
                text_cfg,
                "num_hidden_layers",
                getattr(model.config, "num_hidden_layers", getattr(model.config, "n_layer", n_layer)),
            )
        )
        model.h_heads = int(
            getattr(
                text_cfg,
                "num_attention_heads",
                getattr(model.config, "num_attention_heads", getattr(model.config, "n_head", n_head)),
            )
        )
        model.attn_implementation = str(
            getattr(text_cfg, "_attn_implementation", None)
            or getattr(model.config, "_attn_implementation", None)
            or "sdpa"
        )
        return model.eval()

    model = TinyGPT(
        n_layer=n_layer,
        d=d_model,
        h=n_head,
        vocab_size=vocab_size,
        ctx_len=ctx_len,
        seed=seed,
    ).to(device=device, dtype=dtype).eval()
    model.forward_logits = model.forward
    model.attn_implementation = "sdpa"
    return model
