import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from autoregressive.models.generate import top_k_top_p_filtering


def unwrap_model(model):
    if hasattr(model, "module"):
        model = model.module
    if hasattr(model, "_orig_mod"):
        model = model._orig_mod
    return model


def disable_teacher_forcing_dropout(model):
    """
    保持 model.train()，但关闭所有随机 dropout。

    LlamaGen 在 train 模式下才按照训练方式对齐 256 个 next-token logits，
    因此不能直接切换成 model.eval()。
    """
    model = unwrap_model(model)

    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.p = 0.0

    if hasattr(model, "cls_embedding"):
        if hasattr(model.cls_embedding, "dropout_prob"):
            model.cls_embedding.dropout_prob = 0.0


def teacher_forced_cfg_logits(
    model,
    gt_tokens,
    class_labels,
    cfg_scale,
    num_classes,
):
    """
    gt_tokens:    [B, 256]
    class_labels: [B]
    return:       [B, 256, 16384]

    GT token 只作为前缀：
        [class, z_1, ..., z_255] -> logits for [z_1, ..., z_256]

    不传 targets，因此不会计算 CE。
    """
    assert gt_tokens.ndim == 2
    assert gt_tokens.shape[1] == 256

    gt_prefix = gt_tokens[:, :-1]

    if cfg_scale > 1.0:
        null_labels = torch.full_like(class_labels, num_classes)

        prefix_combined = torch.cat(
            [gt_prefix, gt_prefix],
            dim=0,
        )
        labels_combined = torch.cat(
            [class_labels, null_labels],
            dim=0,
        )

        logits_combined, ce_loss = model(
            idx=prefix_combined,
            cond_idx=labels_combined,
            targets=None,
        )
        assert ce_loss is None

        cond_logits, uncond_logits = logits_combined.chunk(2, dim=0)
        logits = uncond_logits + cfg_scale * (
            cond_logits - uncond_logits
        )
    else:
        logits, ce_loss = model(
            idx=gt_prefix,
            cond_idx=class_labels,
            targets=None,
        )
        assert ce_loss is None

    assert logits.shape[:2] == gt_tokens.shape
    return logits


def sample_teacher_forced_tokens(
    logits,
    temperature=1.0,
    top_k=0,
    top_p=1.0,
):
    """
    从 teacher-forced logits 独立采样每个位置的 hard token。
    hard sampling 不参与反向传播。
    """
    batch_size, seq_len, vocab_size = logits.shape

    with torch.no_grad():
        sample_logits = logits.detach().float()
        sample_logits = sample_logits / max(temperature, 1e-5)
        sample_logits = sample_logits.reshape(-1, vocab_size).clone()

        if top_k > 0 or top_p < 1.0:
            sample_logits = top_k_top_p_filtering(
                sample_logits,
                top_k=top_k,
                top_p=top_p,
            )

        probs = F.softmax(sample_logits, dim=-1)
        hard_tokens = torch.multinomial(
            probs,
            num_samples=1,
        )

    return hard_tokens.reshape(batch_size, seq_len)


def teacher_forced_soft_st_decode(
    vq_model,
    logits,
    st_topk=16384,
    st_tau=1.0,
    temperature=1.0,
    sample_top_k=0,
    top_p=1.0,
):
    """
    Forward:
        使用从 teacher-forced logits 采样的 hard VQ embedding。

    Backward:
        使用 softmax(logits / tau) 对 VQ codebook embedding 的期望。

    z_ST = z_soft + stop_gradient(z_hard - z_soft)
    """
    batch_size, seq_len, vocab_size = logits.shape

    latent_size = math.isqrt(seq_len)
    assert latent_size * latent_size == seq_len

    hard_tokens = sample_teacher_forced_tokens(
        logits,
        temperature=temperature,
        top_k=sample_top_k,
        top_p=top_p,
    )

    codebook = vq_model.quantize.embedding.weight

    if getattr(vq_model.quantize, "l2_norm", False):
        codebook = F.normalize(
            codebook.float(),
            p=2,
            dim=-1,
        )
    else:
        codebook = codebook.float()

    if st_topk <= 0 or st_topk >= vocab_size:
        # 完整 16384 码本的软梯度。
        soft_probs = F.softmax(
            logits.float() / max(st_tau, 1e-5),
            dim=-1,
        )
        soft_embeddings = torch.matmul(
            soft_probs,
            codebook,
        )
    else:
        top_values, top_indices = torch.topk(
            logits.float(),
            k=st_topk,
            dim=-1,
        )
        top_probs = F.softmax(
            top_values / max(st_tau, 1e-5),
            dim=-1,
        )
        top_embeddings = F.embedding(
            top_indices,
            codebook,
        )
        soft_embeddings = torch.sum(
            top_probs.unsqueeze(-1) * top_embeddings,
            dim=-2,
        )

    hard_embeddings = F.embedding(
        hard_tokens,
        codebook,
    )

    # Forward 为 hard，backward 为 soft。
    st_embeddings = soft_embeddings + (
        hard_embeddings - soft_embeddings
    ).detach()

    st_latents = st_embeddings.reshape(
        batch_size,
        latent_size,
        latent_size,
        -1,
    )
    st_latents = st_latents.permute(
        0, 3, 1, 2
    ).contiguous()

    # 这里绝对不能使用 torch.no_grad()。
    # VQ 参数被冻结，但必须保留图像到 GPT logits 的梯度链。
    decoded_images = vq_model.decode(st_latents)

    return decoded_images, hard_tokens