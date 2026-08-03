"""Straight-through replay utilities for FD post-training of LlamaGen.

The hard autoregressive rollout stays identical to standard LlamaGen sampling.
We then replay the sampled sequence with teacher forcing and build a sparse
straight-through VQ latent so image-space FD gradients can reach GPT logits.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from autoregressive.models.generate import generate


def unwrap_model(model):
    if hasattr(model, "module"):
        model = model.module
    if hasattr(model, "_orig_mod"):
        model = model._orig_mod
    return model


def clear_kv_cache(model):
    raw = unwrap_model(model)
    for block in raw.layers:
        block.attention.kv_cache = None
    raw.max_batch_size = -1
    raw.max_seq_length = -1


def disable_all_dropout(model):
    """Disable post-training dropout without removing the learned null class."""
    raw = unwrap_model(model)
    for module in raw.modules():
        if isinstance(module, nn.Dropout):
            module.p = 0.0
    # Keep the existing 1001-row embedding table, but stop random label drops.
    if hasattr(raw.cls_embedding, "dropout_prob"):
        raw.cls_embedding.dropout_prob = 0.0


@torch.no_grad()
def sample_hard_tokens(
    model,
    labels,
    num_tokens,
    cfg_scale=2.0,
    temperature=1.0,
    top_k=0,
    top_p=1.0,
):
    """Sample on-policy hard tokens with the original LlamaGen sampler."""
    raw = unwrap_model(model)
    was_training = raw.training
    raw.eval()
    tokens = generate(
        raw,
        labels,
        max_new_tokens=num_tokens,
        cfg_scale=cfg_scale,
        cfg_interval=-1,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        sample_logits=True,
    )
    # generate() installs mutable KV caches; training forward must not see them.
    clear_kv_cache(raw)
    if was_training:
        raw.train()
    return tokens.long()


def replay_cfg_logits(model, sampled_tokens, labels, cfg_scale=2.0):
    """Replay a hard sequence once and return per-position CFG logits."""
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
        logits = uncond_logits + cfg_scale * (cond_logits - uncond_logits)
    else:
        logits, _ = model(idx=prefix, cond_idx=labels, targets=None)

    if logits.shape[:2] != sampled_tokens.shape:
        raise RuntimeError(
            f"Replay shape mismatch: logits={tuple(logits.shape)}, "
            f"tokens={tuple(sampled_tokens.shape)}. The GPT must be in train mode."
        )
    return logits


def sparse_st_vq_decode(
    logits,
    sampled_tokens,
    vq_model,
    latent_size,
    surrogate_topk=64,
    tau=1.0,
):
    """Decode exact hard samples forward, with sparse softmax gradients backward."""
    vocab_size = logits.shape[-1]
    k = min(max(int(surrogate_topk), 1), vocab_size)

    sampled_logits = logits.gather(-1, sampled_tokens.unsqueeze(-1))
    top_logits, top_ids = logits.topk(k, dim=-1)

    # Candidate 0 is always the actual hard sample. Mask duplicate top-k entry.
    duplicate = top_ids.eq(sampled_tokens.unsqueeze(-1))
    top_logits = top_logits.masked_fill(duplicate, -torch.inf)
    candidate_ids = torch.cat([sampled_tokens.unsqueeze(-1), top_ids], dim=-1)
    candidate_logits = torch.cat([sampled_logits, top_logits], dim=-1)

    soft = F.softmax(candidate_logits.float() / max(float(tau), 1e-5), dim=-1)
    hard = torch.zeros_like(soft)
    hard[..., 0] = 1.0
    weights_st = soft + (hard - soft).detach()

    codebook = vq_model.quantize.embedding.weight
    if vq_model.quantize.l2_norm:
        codebook = F.normalize(codebook, p=2, dim=-1)
    candidates = F.embedding(candidate_ids, codebook)
    quant = (weights_st.unsqueeze(-1) * candidates).sum(dim=-2)

    batch, length, embed_dim = quant.shape
    expected = latent_size * latent_size
    if length != expected:
        raise RuntimeError(f"Expected {expected} tokens, got {length}")
    quant = quant.view(batch, latent_size, latent_size, embed_dim)
    quant = quant.permute(0, 3, 1, 2).contiguous()
    return vq_model.decode(quant)
