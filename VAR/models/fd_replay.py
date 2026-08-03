"""Straight-through replay for FD-Loss post-training of VAR.

The forward sample is the unmodified next-scale VAR sampler.  Gradients are
introduced only afterward: sampled scales are replayed with teacher forcing,
the exact scale-dependent CFG logits are reconstructed, and hard VQ embeddings
are given softmax gradients through a straight-through estimator.
"""

import torch
import torch.nn.functional as F

from frechet_distance.posttrain import unwrap_model
from models.helpers import sample_with_top_k_top_p_

class _ExactHardForwardSoftBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hard_embedding, soft_embedding):
        return hard_embedding.clone()

    @staticmethod
    def backward(ctx, grad_output):
        return None, grad_output
    
@torch.no_grad()
def sample_hard_multiscale(
    model,
    labels,
    cfg=1.5,
    top_k=900,
    top_p=0.96,
    rng=None,
):
    """Run the official VAR next-scale sampler and return every hard token map."""
    raw = unwrap_model(model)
    was_training = raw.training
    raw.eval()
    batch = labels.shape[0]

    cond = raw.class_emb(
        torch.cat([labels, torch.full_like(labels, raw.num_classes)], dim=0)
    )
    sos = cond
    lvl_pos = raw.lvl_embed(raw.lvl_1L) + raw.pos_1LC
    next_token_map = (
        sos.unsqueeze(1).expand(2 * batch, raw.first_l, -1)
        + raw.pos_start.expand(2 * batch, raw.first_l, -1)
        + lvl_pos[:, : raw.first_l]
    )
    f_hat = sos.new_zeros(
        batch, raw.Cvae, raw.patch_nums[-1], raw.patch_nums[-1]
    )
    tokens = []
    cur_l = 0

    for block in raw.blocks:
        block.attn.kv_caching(True)
    try:
        for si, pn in enumerate(raw.patch_nums):
            ratio = si / max(raw.num_stages_minus_1, 1)
            cur_l += pn * pn
            cond_or_gss = raw.shared_ada_lin(cond)
            x = next_token_map
            for block in raw.blocks:
                x = block(x=x, cond_BD=cond_or_gss, attn_bias=None)
            logits = raw.get_logits(x, cond)
            cond_logits, uncond_logits = logits[:batch], logits[batch:]
            scale = cfg * ratio
            logits = (1.0 + scale) * cond_logits - scale * uncond_logits
            idx = sample_with_top_k_top_p_(
                logits,
                rng=rng,
                top_k=top_k,
                top_p=top_p,
                num_samples=1,
            )[:, :, 0]
            tokens.append(idx.long())

            quant = raw.vae_quant_proxy[0]
            h = quant.embedding(idx).transpose(1, 2).reshape(
                batch, raw.Cvae, pn, pn
            )
            f_hat, next_token_map = quant.get_next_autoregressive_input(
                si, len(raw.patch_nums), f_hat, h
            )
            if si != raw.num_stages_minus_1:
                next_token_map = next_token_map.view(batch, raw.Cvae, -1).transpose(1, 2)
                next_token_map = (
                    raw.word_embed(next_token_map)
                    + lvl_pos[:, cur_l : cur_l + raw.patch_nums[si + 1] ** 2]
                )
                next_token_map = next_token_map.repeat(2, 1, 1)
    finally:
        for block in raw.blocks:
            block.attn.kv_caching(False)
        raw.train(was_training)
    return tokens


def replay_cfg_logits(model, sampled_scales, labels, cfg=1.5):
    """Teacher-force all sampled scales and recover the sampler's CFG logits."""
    raw = unwrap_model(model)
    quant = raw.vae_quant_proxy[0]
    teacher_input = quant.idxBl_to_var_input(sampled_scales)
    null_labels = torch.full_like(labels, raw.num_classes)
    logits_both = model(
        torch.cat([labels, null_labels], dim=0),
        torch.cat([teacher_input, teacher_input], dim=0),
    )
    cond_logits, uncond_logits = logits_both.chunk(2, dim=0)

    scales = []
    for si, pn in enumerate(raw.patch_nums):
        ratio = si / max(raw.num_stages_minus_1, 1)
        scales.append(
            cond_logits.new_full((pn * pn,), cfg * ratio)
        )
    scale = torch.cat(scales).view(1, -1, 1)
    logits = (1.0 + scale) * cond_logits - scale * uncond_logits
    sampled = torch.cat(sampled_scales, dim=1)
    if logits.shape[:2] != sampled.shape:
        raise RuntimeError(
            f"VAR replay mismatch: logits={tuple(logits.shape)}, tokens={tuple(sampled.shape)}"
        )
    return logits


def _straight_through_embeddings(logits, sampled_tokens, codebook, topk, tau):
    """Hard codebook lookup forward; dense or sparse softmax surrogate backward."""
    vocab = logits.shape[-1]
    k = min(max(int(topk), 1), vocab)
    temperature = max(float(tau), 1e-5)
    codebook_f = codebook.float()
    hard_embedding = F.embedding(sampled_tokens, codebook_f)

    if k == vocab:
        soft = F.softmax(logits.float() / temperature, dim=-1)
        soft_embedding = soft @ codebook_f
    else:
        sampled_logits = logits.gather(-1, sampled_tokens.unsqueeze(-1))
        top_logits, top_ids = logits.topk(k, dim=-1)
        duplicate = top_ids.eq(sampled_tokens.unsqueeze(-1))
        top_logits = top_logits.masked_fill(duplicate, -torch.inf)
        candidate_ids = torch.cat([sampled_tokens.unsqueeze(-1), top_ids], dim=-1)
        candidate_logits = torch.cat([sampled_logits, top_logits], dim=-1)
        soft = F.softmax(candidate_logits.float() / temperature, dim=-1)
        candidates = F.embedding(candidate_ids, codebook_f)
        soft_embedding = (soft.unsqueeze(-1) * candidates).sum(dim=-2)
    return _ExactHardForwardSoftBackward.apply(
        hard_embedding, soft_embedding
    )


def straight_through_decode(
    logits,
    sampled_scales,
    vae,
    surrogate_topk=4096,
    tau=1.0,
):
    """Decode an exact hard VAR sample while sending gradients to replay logits."""
    sampled = torch.cat(sampled_scales, dim=1)
    codebook = vae.quantize.embedding.weight
    quantized = _straight_through_embeddings(
        logits, sampled, codebook, surrogate_topk, tau
    )

    batch = sampled.shape[0]
    max_hw = vae.quantize.v_patch_nums[-1]
    f_hat = quantized.new_zeros(batch, vae.Cvae, max_hw, max_hw)
    begin = 0
    stages = len(vae.quantize.v_patch_nums)
    for si, pn in enumerate(vae.quantize.v_patch_nums):
        end = begin + pn * pn
        h = quantized[:, begin:end].transpose(1, 2).reshape(
            batch, vae.Cvae, pn, pn
        )
        if si != stages - 1:
            h = F.interpolate(h, size=(max_hw, max_hw), mode="bicubic")
        h = vae.quantize.quant_resi[si / max(stages - 1, 1)](h)
        f_hat = f_hat + h
        begin = end
    return torch.clamp(vae.decoder(vae.post_quant_conv(f_hat)), -1.0, 1.0)
