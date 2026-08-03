"""Hard-rollout / straight-through replay for TiTok's MaskGIT generator.

TiTok's released class-conditional generator is iterative masked generation,
not an autoregressive model.  We therefore record each hard mask state and the
step at which every final token is accepted.  Teacher-forced replay uses the
same CFG and temperature schedules, while the TiTok decoder sees exactly the
same hard final token sequence in the forward pass.
"""

import math

import numpy as np
import torch
import torch.nn.functional as F

from frechet_distance.posttrain import unwrap_model


def _cfg_logits(
    cond_logits,
    uncond_logits,
    step,
    num_steps,
    guidance_scale,
    guidance_decay,
    guidance_scale_pow,
):
    if guidance_decay == "power-cosine":
        scale_step = (
            1
            - torch.cos(
                torch.tensor(
                    (step / num_steps) ** guidance_scale_pow * math.pi,
                    device=cond_logits.device,
                )
            )
        ) * 0.5
        scale = (guidance_scale - 1.0) * scale_step + 1.0
        return uncond_logits + (cond_logits - uncond_logits) * scale
    scale = guidance_scale if guidance_decay == "constant" else (
        0.0 if step == 0 else (step / num_steps) * guidance_scale
    )
    # Preserve the released TiTok implementation exactly.  Its constant/linear
    # branch uses cond + scale * (cond - uncond), unlike the power-cosine branch.
    return cond_logits + (cond_logits - uncond_logits) * scale


def _gumbel_noise(tensor, rng=None):
    uniform = torch.rand(
        tensor.shape,
        dtype=tensor.dtype,
        device=tensor.device,
        generator=rng,
    )
    return -torch.log(-torch.log(uniform.clamp(min=1e-20)))


@torch.no_grad()
def sample_hard_maskgit(
    model,
    labels,
    guidance_scale,
    guidance_decay,
    guidance_scale_pow,
    randomize_temperature,
    softmax_temperature_annealing,
    num_sample_steps,
    rng=None,
):
    """Run the released TiTok MaskGIT schedule and record replay information."""
    raw = unwrap_model(model)
    was_training = raw.training
    raw.eval()
    if guidance_decay not in ("constant", "linear", "power-cosine"):
        raise ValueError(f"Unsupported guidance decay: {guidance_decay}")

    ids = torch.full(
        (labels.shape[0], raw.image_seq_len),
        raw.mask_token_id,
        device=labels.device,
        dtype=torch.long,
    )
    states = []
    accepted_masks = []

    for step in range(num_sample_steps):
        states.append(ids.clone())
        ratio = float(step + 1) / num_sample_steps
        annealed_temp = randomize_temperature * (1.0 - ratio)
        is_mask = ids.eq(raw.mask_token_id)

        use_cfg = guidance_scale != 0 or guidance_decay == "power-cosine"
        if use_cfg:
            cond_logits = raw(ids, labels, cond_drop_prob=0.0)
            uncond_logits = raw(ids, labels, cond_drop_prob=1.0)
            logits = _cfg_logits(
                cond_logits,
                uncond_logits,
                step,
                num_sample_steps,
                guidance_scale,
                guidance_decay,
                guidance_scale_pow,
            )
        else:
            logits = raw(ids, labels, cond_drop_prob=0.0)

        if softmax_temperature_annealing:
            logits = logits / (0.5 + 0.8 * (1.0 - ratio))
        sampled = (logits + annealed_temp * _gumbel_noise(logits, rng)).argmax(dim=-1)
        sampled_logits = logits.gather(-1, sampled.unsqueeze(-1)).squeeze(-1)
        sampled = torch.where(is_mask, sampled, ids)
        sampled_logits = torch.where(is_mask, sampled_logits, torch.inf).float()

        mask_ratio = np.arccos(ratio) / (math.pi * 0.5)
        mask_len = torch.tensor(
            [np.floor(raw.image_seq_len * mask_ratio)], device=ids.device
        )
        mask_len = torch.maximum(
            torch.tensor([1.0], device=ids.device),
            torch.minimum(is_mask.sum(dim=-1, keepdim=True) - 1, mask_len),
        )[0].squeeze()
        confidence = sampled_logits + annealed_temp * _gumbel_noise(sampled_logits, rng)
        sorted_confidence, _ = torch.sort(confidence, dim=-1)
        cut_off = sorted_confidence[:, mask_len.long() - 1 : mask_len.long()]
        masking = confidence <= cut_off
        if step == num_sample_steps - 1:
            next_ids = sampled
        else:
            next_ids = torch.where(masking, raw.mask_token_id, sampled)
        accepted_masks.append(is_mask & next_ids.ne(raw.mask_token_id))
        ids = next_ids

    accepted_count = torch.stack(accepted_masks).sum(dim=0)
    if not torch.all(accepted_count == 1):
        raise RuntimeError("Every TiTok position must be accepted exactly once")
    raw.train(was_training)
    return ids.long(), states, accepted_masks


def choose_replay_steps(num_steps, max_steps, iteration):
    """Use all steps, or a rotating evenly-spaced subset for long schedules."""
    if max_steps <= 0 or max_steps >= num_steps:
        return list(range(num_steps))
    offset = iteration % num_steps
    return sorted({(offset + i * num_steps // max_steps) % num_steps for i in range(max_steps)})


def replay_maskgit_logits(
    model,
    states,
    labels,
    replay_steps,
    guidance_scale,
    guidance_decay,
    guidance_scale_pow,
    softmax_temperature_annealing,
):
    """Replay selected hard mask states in one DDP forward call."""
    raw = unwrap_model(model)
    num_steps = len(states)
    batch = labels.shape[0]
    selected_states = torch.cat([states[index] for index in replay_steps], dim=0)
    selected_labels = labels.repeat(len(replay_steps))
    both_states = torch.cat([selected_states, selected_states], dim=0)
    both_labels = torch.cat([selected_labels, selected_labels], dim=0)
    drop_prob = torch.cat([
        torch.zeros_like(selected_labels, dtype=torch.float32),
        torch.ones_like(selected_labels, dtype=torch.float32),
    ])
    logits_both = model(both_states, both_labels, cond_drop_prob=drop_prob)
    cond_logits, uncond_logits = logits_both.chunk(2, dim=0)
    cond_logits = cond_logits.view(len(replay_steps), batch, raw.image_seq_len, -1)
    uncond_logits = uncond_logits.view_as(cond_logits)

    replayed = []
    for slot, step in enumerate(replay_steps):
        use_cfg = guidance_scale != 0 or guidance_decay == "power-cosine"
        if use_cfg:
            logits = _cfg_logits(
                cond_logits[slot],
                uncond_logits[slot],
                step,
                num_steps,
                guidance_scale,
                guidance_decay,
                guidance_scale_pow,
            )
        else:
            logits = cond_logits[slot]
        if softmax_temperature_annealing:
            ratio = float(step + 1) / num_steps
            logits = logits / (0.5 + 0.8 * (1.0 - ratio))
        replayed.append(logits)
    return torch.stack(replayed, dim=0)


def _straight_through_embeddings(
    logits,
    hard_tokens,
    hard_embedding,
    codebook,
    topk,
    tau,
):
    vocab = logits.shape[-1]
    k = min(max(int(topk), 1), vocab)
    temperature = max(float(tau), 1e-5)
    codebook_f = codebook.float()
    if k == vocab:
        soft = F.softmax(logits.float() / temperature, dim=-1)
        soft_embedding = soft @ codebook_f
    else:
        hard_logits = logits.gather(-1, hard_tokens.unsqueeze(-1))
        top_logits, top_ids = logits.topk(k, dim=-1)
        duplicate = top_ids.eq(hard_tokens.unsqueeze(-1))
        top_logits = top_logits.masked_fill(duplicate, -torch.inf)
        ids = torch.cat([hard_tokens.unsqueeze(-1), top_ids], dim=-1)
        values = torch.cat([hard_logits, top_logits], dim=-1)
        weights = F.softmax(values.float() / temperature, dim=-1)
        candidates = F.embedding(ids, codebook_f)
        soft_embedding = (weights.unsqueeze(-1) * candidates).sum(dim=-2)
    # Exact hard forward, soft backward.  This ordering avoids the floating
    # cancellation error of soft + (hard - soft).detach() in FP32.
    return hard_embedding + (soft_embedding - soft_embedding.detach())


def straight_through_titok_decode(
    replay_logits,
    final_tokens,
    accepted_masks,
    replay_steps,
    tokenizer,
    surrogate_topk,
    tau,
):
    """Decode exact final tokens and attach gradients at their acceptance step."""
    raw_codebook = tokenizer.quantize.embedding.weight
    if tokenizer.quantize.use_l2_norm:
        codebook = F.normalize(raw_codebook.float(), dim=-1)
    else:
        codebook = raw_codebook.float()

    batch, seq_len = final_tokens.shape
    hard = tokenizer.quantize.get_codebook_entry(final_tokens.reshape(-1))
    hard = hard.reshape(batch, seq_len, -1).float().detach()
    quantized = hard
    surrogate_scale = len(accepted_masks) / len(replay_steps)
    for slot, step in enumerate(replay_steps):
        st = _straight_through_embeddings(
            replay_logits[slot],
            final_tokens,
            hard,
            codebook,
            surrogate_topk,
            tau,
        )
        mask = accepted_masks[step].unsqueeze(-1).to(st.dtype)
        # (st - hard) is exactly zero forward.  Scaling only affects backward and
        # compensates approximately when a subset of long MaskGIT schedules is replayed.
        quantized = quantized + surrogate_scale * mask * (st - hard)

    batch, seq_len, channels = quantized.shape
    quantized = quantized.reshape(batch, 1, seq_len, channels)
    quantized = quantized.permute(0, 3, 1, 2).contiguous()
    return tokenizer.decode(quantized)
