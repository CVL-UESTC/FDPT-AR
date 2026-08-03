"""Straight-through replay utilities for FD post-training of GigaTok.

The forward sample remains the exact hard sequence produced by GigaTok's
native autoregressive sampler.  A teacher-forced replay supplies surrogate
gradients to the GPT logits, while the frozen 1D tokenizer maps the resulting
straight-through codebook vectors back to pixels.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from autoregressive.models.generate import generate


def unwrap_model(model: nn.Module) -> nn.Module:
    """Remove DDP/torch.compile wrappers without changing the module."""
    if hasattr(model, "module"):
        model = model.module
    if hasattr(model, "_orig_mod"):
        model = model._orig_mod
    return model


def clear_kv_cache(model: nn.Module) -> None:
    """Remove mutable sampling caches before a full teacher-forced replay."""
    raw = unwrap_model(model)
    for block in raw.layers:
        block.attention.kv_cache = None
    raw.max_batch_size = -1
    raw.max_seq_length = -1


def disable_all_dropout(model: nn.Module) -> None:
    """Disable stochastic layers while retaining the learned null-class row."""
    raw = unwrap_model(model)
    for module in raw.modules():
        if isinstance(module, nn.Dropout):
            module.p = 0.0
    if hasattr(raw.cls_embedding, "dropout_prob"):
        raw.cls_embedding.dropout_prob = 0.0


def _cfg_value(
    ratio: float,
    cfg_scale: float,
    schedule: str,
    step_start_ratio: float,
    rectangular_start: float,
    rectangular_end: float,
    triangular_peak: float,
) -> float:
    """Mirror the schedules implemented by GigaTok's native generator."""
    if schedule == "constant":
        return cfg_scale
    if schedule == "linear":
        return 1.0 + (cfg_scale - 1.0) * ratio + 1e-4
    if schedule == "linear_re":
        return 1.0 + (cfg_scale - 1.0) * (1.0 - ratio) + 1e-4
    if schedule == "step":
        return cfg_scale if ratio >= step_start_ratio else 1.0 + 1e-4
    if schedule == "rectangular":
        if rectangular_start <= ratio <= rectangular_end:
            return cfg_scale
        return 1.0 + 1e-4
    if schedule == "triangular":
        peak = min(max(triangular_peak, 1e-6), 1.0 - 1e-6)
        if ratio < peak:
            return 1.0 + (cfg_scale - 1.0) * ratio / peak + 1e-4
        return 1.0 + (cfg_scale - 1.0) * (1.0 - ratio) / (1.0 - peak) + 1e-4
    if schedule == "cosine":
        return 1.0 + (cfg_scale - 1.0) * 0.5 * (1.0 + math.cos(math.pi * ratio))
    raise ValueError(f"Unsupported CFG schedule: {schedule}")


def build_cfg_scales(
    length: int,
    cfg_scale: float,
    schedule: str = "constant",
    step_start_ratio: float = 0.18,
    rectangular_start: float = 0.05,
    rectangular_end: float = 1.0,
    triangular_peak: float = 0.5,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Return the per-token CFG scales used by hard GigaTok sampling.

    GigaTok samples token zero during prefill with the full ``cfg_scale``.  Its
    schedule is applied only to the remaining ``length - 1`` decode steps.
    """
    if length < 1:
        raise ValueError("Token sequence length must be positive")
    values = [float(cfg_scale)]
    denominator = max(length - 1, 1)
    for position in range(1, length):
        ratio = float(position) / float(denominator)
        values.append(
            _cfg_value(
                ratio,
                float(cfg_scale),
                schedule,
                float(step_start_ratio),
                float(rectangular_start),
                float(rectangular_end),
                float(triangular_peak),
            )
        )
    return torch.tensor(values, device=device, dtype=torch.float32).view(1, length, 1)


def _native_schedule_kwargs(
    schedule: str,
    step_start_ratio: float,
    rectangular_start: float,
    rectangular_end: float,
    triangular_peak: float,
) -> dict[str, float]:
    if schedule == "step":
        return {"window_start": float(step_start_ratio)}
    if schedule == "rectangular":
        return {
            "window_start": float(rectangular_start),
            "window_end": float(rectangular_end),
        }
    if schedule == "triangular":
        return {"peak": float(triangular_peak)}
    return {}


@torch.no_grad()
def sample_hard_tokens(
    model: nn.Module,
    labels: torch.Tensor,
    num_tokens: int,
    cfg_scale: float = 2.0,
    cfg_schedule: str = "constant",
    step_start_ratio: float = 0.18,
    rectangular_start: float = 0.05,
    rectangular_end: float = 1.0,
    triangular_peak: float = 0.5,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
) -> torch.Tensor:
    """Sample on-policy hard tokens with GigaTok's unmodified sampler."""
    raw = unwrap_model(model)
    was_training = raw.training
    raw.eval()
    tokens = generate(
        raw,
        labels,
        max_new_tokens=num_tokens,
        cfg_scale=cfg_scale,
        cfg_interval=-1,
        cfg_schedule=cfg_schedule,
        cfg_schedule_kwargs=_native_schedule_kwargs(
            cfg_schedule,
            step_start_ratio,
            rectangular_start,
            rectangular_end,
            triangular_peak,
        ),
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        sample_logits=True,
    )
    clear_kv_cache(raw)
    if was_training:
        raw.train()
    return tokens.long()


def replay_cfg_logits(
    model: nn.Module,
    sampled_tokens: torch.Tensor,
    labels: torch.Tensor,
    cfg_scale: float = 2.0,
    cfg_schedule: str = "constant",
    step_start_ratio: float = 0.18,
    rectangular_start: float = 0.05,
    rectangular_end: float = 1.0,
    triangular_peak: float = 0.5,
) -> torch.Tensor:
    """Teacher-force a hard sequence and return per-position guided logits."""
    raw = unwrap_model(model)
    prefix = sampled_tokens[:, :-1]

    if cfg_scale > 1.0:
        null_labels = torch.full_like(labels, raw.num_classes)
        logits_both, _ = model(
            idx=torch.cat([prefix, prefix], dim=0),
            cond_idx=torch.cat([labels, null_labels], dim=0),
            targets=None,
        )
        cond_logits, uncond_logits = logits_both.chunk(2, dim=0)
        scales = build_cfg_scales(
            sampled_tokens.shape[1],
            cfg_scale,
            schedule=cfg_schedule,
            step_start_ratio=step_start_ratio,
            rectangular_start=rectangular_start,
            rectangular_end=rectangular_end,
            triangular_peak=triangular_peak,
            device=logits_both.device,
        ).to(dtype=logits_both.dtype)
        logits = uncond_logits + scales * (cond_logits - uncond_logits)
    else:
        logits, _ = model(idx=prefix, cond_idx=labels, targets=None)

    if logits.shape[:2] != sampled_tokens.shape:
        raise RuntimeError(
            f"Replay shape mismatch: logits={tuple(logits.shape)}, "
            f"tokens={tuple(sampled_tokens.shape)}. The GPT must be in train mode."
        )
    return logits


def sparse_st_vq_decode(
    logits: torch.Tensor,
    sampled_tokens: torch.Tensor,
    tokenizer_model: nn.Module,
    surrogate_topk: int = 64,
    tau: float = 1.0,
) -> torch.Tensor:
    """Decode hard 1D VQ samples with sparse softmax gradients backward.

    Forward values exactly equal the sampled codebook entries.  The surrogate
    backward path uses the sampled entry plus the top-k entries at every token
    position.  GigaTok's 1D tokenizer expects ``[B, C, 1, L]`` latents.
    """
    vocab_size = logits.shape[-1]
    k = min(max(int(surrogate_topk), 1), vocab_size)

    sampled_logits = logits.gather(-1, sampled_tokens.unsqueeze(-1))
    top_logits, top_ids = logits.topk(k, dim=-1)

    duplicate = top_ids.eq(sampled_tokens.unsqueeze(-1))
    top_logits = top_logits.masked_fill(duplicate, -torch.inf)
    candidate_ids = torch.cat([sampled_tokens.unsqueeze(-1), top_ids], dim=-1)
    candidate_logits = torch.cat([sampled_logits, top_logits], dim=-1)

    soft = F.softmax(candidate_logits.float() / max(float(tau), 1e-5), dim=-1)
    hard = torch.zeros_like(soft)
    hard[..., 0] = 1.0
    weights_st = soft + (hard - soft).detach()

    quantizer = tokenizer_model.quantize
    codebook = quantizer.get_emb() if hasattr(quantizer, "get_emb") else quantizer.embedding.weight
    if quantizer.l2_norm:
        codebook = F.normalize(codebook, p=2, dim=-1)
    candidates = F.embedding(candidate_ids, codebook)
    quant = (weights_st.unsqueeze(-1) * candidates).sum(dim=-2)

    batch, length, embed_dim = quant.shape
    expected = int(tokenizer_model.config.num_latent_tokens)
    if length != expected:
        raise RuntimeError(f"Expected {expected} 1D tokens, got {length}")
    if embed_dim != int(tokenizer_model.config.codebook_embed_dim):
        raise RuntimeError(
            f"Expected codebook dim {tokenizer_model.config.codebook_embed_dim}, got {embed_dim}"
        )

    quant = quant.permute(0, 2, 1).unsqueeze(2).contiguous()
    decoded = tokenizer_model.decode(quant)
    if isinstance(decoded, (tuple, list)):
        decoded = decoded[0]
    return decoded
