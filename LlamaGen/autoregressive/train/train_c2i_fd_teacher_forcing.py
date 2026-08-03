"""Teacher-forced FD-Loss post-training for class-conditional LlamaGen.

This ablation starts from a released LlamaGen checkpoint and uses real
ImageNet VQ-token prefixes as the autoregressive context. It deliberately
does not compute cross entropy: each position samples a hard prediction from
the teacher-forced logits, the VQ decoder receives hard embeddings in the
forward pass, and a soft straight-through surrogate carries the three-
representation FD gradient back into GPT.

The VQ tokenizer and all representation models are frozen. Generated feature
moments are warm-started from baseline PNGs and then tracked by EMA.
"""

import argparse
import math
import os
import random
import time
from glob import glob

import numpy as np
from PIL import Image
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, Subset
from torch.utils.data.distributed import DistributedSampler
from torchvision.transforms import functional as TF

from dataset.build import build_dataset
from autoregressive.models.gpt import GPT_models
from autoregressive.models.fd_replay import disable_all_dropout, unwrap_model
from autoregressive.models.generate import top_k_top_p_filtering
from frechet_distance.losses import (
    compute_frechet_distance_loss,
    diff_all_gather,
    load_mu_and_sigma_reference,
    precompute_sigma_ref_sqrt,
)

from frechet_distance.queue import FeatureQueue
from frechet_distance.repr_models import load_repr_model, model_short_name
from tokenizer.tokenizer_image.vq_model import VQ_models
from utils.distributed import init_distributed_mode


class PngDataset(Dataset):
    def __init__(self, folder, limit=0):
        self.files = sorted(glob(os.path.join(folder, "*.png")))
        if limit > 0:
            self.files = self.files[:limit]
        if not self.files:
            raise FileNotFoundError(f"No PNG files found in: {folder}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        with Image.open(self.files[index]) as image:
            return TF.to_tensor(image.convert("RGB"))


def rank0_print(rank, message):
    if rank == 0:
        print(message, flush=True)


def extract_model_state(checkpoint):
    if "model" in checkpoint:
        return checkpoint["model"]
    if "module" in checkpoint:
        return checkpoint["module"]
    if "state_dict" in checkpoint:
        return checkpoint["state_dict"]
    return checkpoint


def disable_teacher_forcing_dropout(model):
    """Keep train-mode token alignment while removing every stochastic dropout."""
    module = unwrap_model(model)
    disable_all_dropout(module)
    for child in module.modules():
        if isinstance(child, nn.Dropout):
            child.p = 0.0
    if hasattr(module, "cls_embedding"):
        module.cls_embedding.dropout_prob = 0.0


def _flatten_code_batch(codes, latent_tokens):
    """Normalize imagenet_code batches to integer [B, T] token tensors."""
    if not torch.is_tensor(codes):
        codes = torch.as_tensor(codes)
    codes = codes.long()
    if codes.ndim < 2:
        raise ValueError(f"Expected batched VQ codes, got shape {tuple(codes.shape)}")
    codes = codes.reshape(codes.shape[0], -1)
    if codes.shape[1] != latent_tokens:
        raise ValueError(
            f"Expected {latent_tokens} VQ tokens per image, got {codes.shape[1]}. "
            "Check --image-size, --downsample-size, and --code-path."
        )
    return codes


def _flatten_label_batch(labels):
    """Normalize ImageNet labels to integer [B] tensors."""
    if not torch.is_tensor(labels):
        labels = torch.as_tensor(labels)
    labels = labels.long().reshape(labels.shape[0], -1)
    if labels.shape[1] != 1:
        raise ValueError(f"Expected one class label per image, got shape {tuple(labels.shape)}")
    return labels[:, 0]


def _model_logits(output):
    if isinstance(output, tuple):
        return output[0]
    if hasattr(output, "logits"):
        return output.logits
    return output


def teacher_forced_cfg_logits(model, gt_prefix, labels, cfg_scale, num_classes):
    """Compute position-aligned logits using only ground-truth prefixes.

    LlamaGen's train-mode C2I forward prepends the class embedding and shifts
    the supplied token sequence internally. Passing [B, T-1] ground-truth
    prefix codes therefore produces T logits: position t sees y and x_<t,
    never x_t.
    """
    if cfg_scale > 1.0:
        null_labels = torch.full_like(labels, num_classes)
        model_tokens = torch.cat([gt_prefix, gt_prefix], dim=0)
        model_labels = torch.cat([labels, null_labels], dim=0)
        cond_logits, uncond_logits = _model_logits(
            model(model_tokens, model_labels)
        ).chunk(2, dim=0)
        return uncond_logits + cfg_scale * (cond_logits - uncond_logits)
    return _model_logits(model(gt_prefix, labels))


def sample_teacher_forced_tokens(
    logits,
    temperature=1.0,
    top_k=0,
    top_p=1.0,
):
    """Independently sample every token from its teacher-forced distribution."""
    if temperature <= 0:
        raise ValueError("--temperature must be positive")
    sample_logits = (logits.detach().float() / temperature).reshape(
        -1,
        logits.shape[-1],
    )
    sample_logits = top_k_top_p_filtering(
        sample_logits,
        top_k=top_k,
        top_p=top_p,
    )
    probs = F.softmax(sample_logits, dim=-1)
    tokens = torch.multinomial(probs, 1)
    return tokens.reshape(logits.shape[0], logits.shape[1])


def teacher_forced_soft_st_decode(
    logits,
    hard_tokens,
    vq_model,
    latent_size,
    surrogate_topk=16384,
    tau=1.0,
):
    """Hard-forward/soft-backward VQ decode for teacher-forced predictions."""
    if tau <= 0:
        raise ValueError("--st-tau must be positive")
    if logits.ndim != 3 or hard_tokens.ndim != 2:
        raise ValueError(
            f"Expected logits [B,T,V] and tokens [B,T], got "
            f"{tuple(logits.shape)} and {tuple(hard_tokens.shape)}"
        )
    if logits.shape[:2] != hard_tokens.shape:
        raise ValueError("Logit and hard-token batch/sequence dimensions do not match")

    quantizer = vq_model.quantize
    codebook = quantizer.embedding.weight
    if getattr(quantizer, "l2_norm", False):
        codebook = F.normalize(codebook, p=2, dim=-1)

    hard_embeddings = F.embedding(hard_tokens, codebook)
    vocab_size = logits.shape[-1]
    k = min(max(int(surrogate_topk), 1), vocab_size)

    if k == vocab_size:
        soft_probs = F.softmax(logits.float() / tau, dim=-1)
        soft_embeddings = torch.matmul(soft_probs, codebook.float())
    else:
        top_logits, top_indices = torch.topk(logits.float(), k=k, dim=-1)
        top_probs = F.softmax(top_logits / tau, dim=-1)
        selected_codebook = F.embedding(top_indices, codebook.float())
        soft_embeddings = torch.sum(top_probs.unsqueeze(-1) * selected_codebook, dim=-2)

    # Forward value is exactly the sampled hard embedding; only the backward
    # derivative comes from the differentiable soft expectation.
    st_embeddings = soft_embeddings + (hard_embeddings.float() - soft_embeddings).detach()
    st_embeddings = st_embeddings.to(codebook.dtype)
    batch_size, token_count, embed_dim = st_embeddings.shape
    if token_count != latent_size * latent_size:
        raise ValueError(
            f"Expected {latent_size ** 2} predicted tokens, got {token_count}"
        )
    quant = st_embeddings.transpose(1, 2).reshape(
        batch_size,
        embed_dim,
        latent_size,
        latent_size,
    )
    return vq_model.decode(quant.contiguous())


FD_SIM_MODELS = [
    "vit_so400m_patch16_siglip_256.v2_webli",
    "vit_large_patch16_224.mae",
    "inception",
]
FD_SIM_TARGET_SIZES = [224, 224, 256]
FD_SIM_POOL_TYPES = ["cls", "cls", "cls"]


def _default_target_size(name):
    low = name.lower()
    if "siglip" in low or "mae" in low or name == "convnext":
        return 224
    return 256


def _infer_stats_path(name, image_size, target_size, inception_stats_path):
    if name == "inception":
        return inception_stats_path
    safe = name.replace("/", "_").replace(".", "_")
    return f"data/fid_stats/{safe}_in{image_size}_t{target_size}_stats.npz"


def resolve_fd_specs(args):
    """Resolve Inception, paper FD-SIM, or a custom representation mixture."""
    if args.fd_repr_preset == "inception":
        models = ["inception"]
        targets = [256]
        pools = ["cls"]
    elif args.fd_repr_preset == "fd-sim":
        models = list(FD_SIM_MODELS)
        targets = list(FD_SIM_TARGET_SIZES)
        pools = list(FD_SIM_POOL_TYPES)
    else:
        if not args.fd_repr_models:
            raise ValueError("--fd-repr-models is required with --fd-repr-preset custom")
        models = list(args.fd_repr_models)
        targets = (
            list(args.fd_target_sizes)
            if args.fd_target_sizes is not None
            else [_default_target_size(name) for name in models]
        )
        pools = (
            list(args.fd_repr_pool_types)
            if args.fd_repr_pool_types is not None
            else ["cls"] * len(models)
        )

    if args.fd_repr_models is not None and args.fd_repr_preset != "custom":
        raise ValueError(
            "Do not combine a named --fd-repr-preset with --fd-repr-models; "
            "use --fd-repr-preset custom for an explicit list."
        )

    stats_paths = (
        list(args.fd_repr_stats_paths)
        if args.fd_repr_stats_paths is not None
        else [
            _infer_stats_path(name, args.image_size, target, args.fd_stats_path)
            for name, target in zip(models, targets)
        ]
    )
    weights = (
        list(args.fd_repr_weights)
        if args.fd_repr_weights is not None
        else [1.0] * len(models)
    )

    expected = len(models)
    for label, values in (
        ("fd target sizes", targets),
        ("fd pool types", pools),
        ("fd stats paths", stats_paths),
        ("fd weights", weights),
    ):
        if len(values) != expected:
            raise ValueError(f"Expected {expected} {label}, got {len(values)}")

    specs = []
    for name, stats_path, weight, pool, target in zip(
        models, stats_paths, weights, pools, targets
    ):
        if pool not in ("cls", "avg"):
            raise ValueError(f"Unsupported pool type '{pool}' for {name}")
        if not os.path.exists(stats_path):
            raise FileNotFoundError(
                f"Reference statistics for '{name}' not found: {stats_path}"
            )
        specs.append({
            "model_name": name,
            "name": model_short_name(name),
            "stats_path": stats_path,
            "weight": float(weight),
            "pool_type": pool,
            "target_size": int(target),
        })
    return specs


def extract_judge_features(judge, images):
    primary, secondary = judge["model"](images)
    if judge["pool_type"] == "avg":
        if secondary is None:
            raise RuntimeError(f"Judge '{judge['name']}' has no avg-pooled output")
        return secondary
    return primary


def gather_no_grad(tensor):
    if dist.get_world_size() == 1:
        return tensor
    gathered = [torch.empty_like(tensor) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, tensor.contiguous())
    return torch.cat(gathered, dim=0)


@torch.no_grad()
def warm_start_fd_queues(args, judges, device, rank, world_size):
    """Compute exact initial moments for every judge from baseline PNGs."""
    dataset = PngDataset(args.fd_init_image_dir, args.fd_init_samples)
    indices = list(range(rank, len(dataset), world_size))
    loader = DataLoader(
        Subset(dataset, indices),
        batch_size=args.fd_init_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )
    local_steps = len(loader)
    steps = torch.tensor([local_steps], device=device, dtype=torch.long)
    all_steps = [torch.zeros_like(steps) for _ in range(world_size)]
    dist.all_gather(all_steps, steps)
    if len({int(x.item()) for x in all_steps}) != 1:
        raise RuntimeError(
            "Warm-start shards have different numbers of batches. Choose an "
            "fd-init-samples value divisible by world_size and compatible with "
            "fd-init-batch-size (50000 works for 2 GPUs)."
        )

    seen_global = 0
    for i, images in enumerate(loader):
        images = images.to(device, non_blocking=True)
        batch_count = None
        for judge in judges:
            with torch.autocast(
                "cuda",
                enabled=args.mixed_precision != "none",
                dtype=args.autocast_dtype,
            ):
                features = extract_judge_features(judge, images)
            all_features = gather_no_grad(features.detach())
            judge["queue"].accumulate_batch(all_features)
            batch_count = all_features.shape[0]
        seen_global += batch_count
        if rank == 0 and (i % 50 == 0 or i + 1 == len(loader)):
            print(f"[FD warm start] {seen_global}/{len(dataset)} features", flush=True)

    for judge in judges:
        judge["queue"]._finalize_streaming_init()
    dist.barrier()


def set_learning_rate(optimizer, step, args):
    if args.warmup_steps > 0 and step < args.warmup_steps:
        scale = float(step + 1) / float(args.warmup_steps)
        lr = args.lr * scale
    else:
        progress = (step - args.warmup_steps) / max(1, args.max_steps - args.warmup_steps)
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        lr = args.min_lr + (args.lr - args.min_lr) * cosine
    for group in optimizer.param_groups:
        group["lr"] = lr
    return lr


def save_checkpoint(path, model, optimizer, judges, step, args):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "model": unwrap_model(model).state_dict(),
            "optimizer": optimizer.state_dict(),
            "fd_queue_states": [
                {"name": judge["name"], "queue": judge["queue"].state_dict()}
                for judge in judges
            ],
            "step": step,
            "args": args,
        },
        path,
    )


def main(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    init_distributed_mode(args)
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = torch.device("cuda", args.gpu)
    torch.cuda.set_device(device)

    seed = args.global_seed * world_size + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    args.autocast_dtype = {
        "none": torch.float32,
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
    }[args.mixed_precision]
    latent_size = args.image_size // args.downsample_size
    if latent_size * latent_size != 256 and rank == 0:
        print(f"Warning: this run uses {latent_size ** 2} AR tokens, not 256")

    # Build with the null-class embedding row, then disable random dropping.
    model = GPT_models[args.gpt_model](
        vocab_size=args.codebook_size,
        block_size=latent_size ** 2,
        num_classes=args.num_classes,
        cls_token_num=1,
        model_type="c2i",
        class_dropout_prob=0.1,
        resid_dropout_p=0.0,
        ffn_dropout_p=0.0,
        token_dropout_p=0.0,
        attn_dropout_p=0.0,
    ).to(device)

    source_path = args.resume if args.resume else args.gpt_ckpt
    # Released/user-trained checkpoints are trusted and may contain
    # argparse.Namespace, optimizer state, and queue state (PyTorch >= 2.6).
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    model_state = extract_model_state(source)
    model_state.pop("freqs_cis", None)
    model.load_state_dict(model_state, strict=True)
    disable_all_dropout(model)
    rank0_print(rank, f"Loaded GPT from {source_path}")

    model = DDP(
        model,
        device_ids=[args.gpu],
        output_device=args.gpu,
        broadcast_buffers=False,
    )

    vq_model = VQ_models[args.vq_model](
        codebook_size=args.codebook_size,
        codebook_embed_dim=args.codebook_embed_dim,
    ).to(device)
    vq_ckpt = torch.load(args.vq_ckpt, map_location="cpu", weights_only=False)
    vq_model.load_state_dict(extract_model_state(vq_ckpt), strict=True)
    del vq_ckpt
    vq_model.eval().requires_grad_(False)

    fd_specs = resolve_fd_specs(args)
    judges = []
    for spec in fd_specs:
        repr_model, feat_dim, _, _ = load_repr_model(
            spec["model_name"], device=device, target_size=spec["target_size"]
        )
        repr_model.eval().requires_grad_(False)
        mu_ref, sigma_ref = load_mu_and_sigma_reference(
            spec["stats_path"], pool_type=spec["pool_type"]
        )
        judge = {
            **spec,
            "model": repr_model,
            "feat_dim": feat_dim,
            "mu_ref": mu_ref,
            "sigma_ref": sigma_ref,
            "sigma_ref_sqrt": precompute_sigma_ref_sqrt(sigma_ref),
            "queue": FeatureQueue(
                size=max(args.fd_init_samples, 1),
                feat_dim=feat_dim,
                online_accum=True,
                ema_beta=args.fd_ema_beta,
            ).to(device),
        }
        judges.append(judge)
        rank0_print(
            rank,
            f"[FD judge] {judge['name']}: model={judge['model_name']} "
            f"pool={judge['pool_type']} target={judge['target_size']} "
            f"weight={judge['weight']} stats={judge['stats_path']}",
        )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=0.0,
    )
    scaler = torch.cuda.amp.GradScaler(enabled=args.mixed_precision == "fp16")

    start_step = 0
    queues_restored = False
    if args.resume:
        if "optimizer" in source:
            optimizer.load_state_dict(source["optimizer"])
        if "fd_queue_states" in source:
            state_by_name = {
                item["name"]: item["queue"] for item in source["fd_queue_states"]
            }
            queues_restored = all(judge["name"] in state_by_name for judge in judges)
            if queues_restored:
                for judge in judges:
                    judge["queue"].load_state_dict(state_by_name[judge["name"]])
        elif "fd_queue" in source and len(judges) == 1:
            # Backward compatibility with the original single-Inception script.
            judges[0]["queue"].load_state_dict(source["fd_queue"])
            queues_restored = True
        start_step = int(source.get("step", 0))
        rank0_print(rank, f"Resuming at step {start_step}")
    del source

    if not queues_restored:
        if not args.fd_init_image_dir:
            raise ValueError("--fd-init-image-dir is required for a fresh run")
        warm_start_fd_queues(args, judges, device, rank, world_size)
    else:
        dist.barrier()

    with torch.no_grad():
        for judge in judges:
            queue = judge["queue"]
            sigma0 = queue.m2_ema - queue.mu_ema[:, None] * queue.mu_ema[None, :]
            init_fd = compute_frechet_distance_loss(
                judge["mu_ref"], judge["sigma_ref"],
                mu=queue.mu_ema, sigma=sigma0,
                sigma_ref_sqrt=judge["sigma_ref_sqrt"],
            )
            rank0_print(
                rank,
                f"Initial generated-distribution FD/{judge['name']}: "
                f"{init_fd.item():.6f}",
            )

    dataset = build_dataset(args)
    data_sampler = DistributedSampler(
        dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        seed=args.global_seed,
        drop_last=False,
    )
    data_loader = DataLoader(
        dataset,
        batch_size=args.per_proc_batch_size,
        shuffle=False,
        sampler=data_sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=args.num_workers > 0,
    )
    if len(data_loader) == 0:
        raise RuntimeError(
            "Teacher-forcing DataLoader is empty. Reduce --per-proc-batch-size "
            "or check --code-path."
        )
    data_epoch = start_step // len(data_loader)
    data_sampler.set_epoch(data_epoch)
    data_iterator = iter(data_loader)
    rank0_print(
        rank,
        f"Teacher-forcing dataset: {len(dataset):,} samples from {args.code_path}; "
        f"{len(data_loader):,} steps/epoch/rank",
    )

    os.makedirs(args.results_dir, exist_ok=True)
    model.train()
    disable_teacher_forcing_dropout(model)
    start_time = time.time()

    for step in range(start_step, args.max_steps):
        lr = set_learning_rate(optimizer, step, args)
        try:
            gt_codes, class_labels = next(data_iterator)
        except StopIteration:
            data_epoch += 1
            data_sampler.set_epoch(data_epoch)
            data_iterator = iter(data_loader)
            gt_codes, class_labels = next(data_iterator)

        gt_tokens = _flatten_code_batch(
            gt_codes,
            latent_size ** 2,
        ).to(device, non_blocking=True)
        labels = _flatten_label_batch(class_labels).to(device, non_blocking=True)
        if gt_tokens.shape[0] != labels.shape[0]:
            raise RuntimeError("Teacher-forcing code/label batch sizes do not match")
        if gt_tokens.min().item() < 0 or gt_tokens.max().item() >= args.codebook_size:
            raise ValueError("Teacher-forcing VQ code is outside the configured codebook")
        if labels.min().item() < 0 or labels.max().item() >= args.num_classes:
            raise ValueError("Teacher-forcing class label is outside the configured classes")

        model.train()
        disable_teacher_forcing_dropout(model)
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast("cuda", enabled=args.mixed_precision != "none", dtype=args.autocast_dtype):
            # No targets are passed and no CE is formed: GT tokens serve only
            # as x_<t context for the position-t prediction.
            logits = teacher_forced_cfg_logits(
                model,
                gt_tokens[:, :-1],
                labels,
                cfg_scale=args.cfg_scale,
                num_classes=args.num_classes,
            )
            if logits.shape[:2] != gt_tokens.shape:
                raise RuntimeError(
                    f"Teacher-forced logits have shape {tuple(logits.shape)} but "
                    f"ground-truth codes have shape {tuple(gt_tokens.shape)}"
                )
            predicted_tokens = sample_teacher_forced_tokens(
                logits,
                temperature=args.temperature,
                top_k=args.sample_top_k,
                top_p=args.top_p,
            )
            generated = teacher_forced_soft_st_decode(
                logits, predicted_tokens, vq_model, latent_size,
                surrogate_topk=args.st_topk, tau=args.st_tau,
            )
            generated_01 = generated * 0.5 + 0.5

        all_features_per_judge = []
        raw_fds = []
        normalized_fds = []
        for judge in judges:
            with torch.autocast(
                "cuda",
                enabled=args.mixed_precision != "none",
                dtype=args.autocast_dtype,
            ):
                features = extract_judge_features(judge, generated_01)
            all_features = diff_all_gather(features)
            mu_g, sigma_g = judge["queue"].build_feats_stats(all_features)
            raw_fd = compute_frechet_distance_loss(
                judge["mu_ref"], judge["sigma_ref"],
                mu=mu_g, sigma=sigma_g,
                sigma_ref_sqrt=judge["sigma_ref_sqrt"],
            )
            normalized_fd = raw_fd / (raw_fd.detach() + args.fd_norm_eps)
            all_features_per_judge.append(all_features)
            raw_fds.append(raw_fd)
            normalized_fds.append(normalized_fd)

        # Paper's diff_all_gather keeps only the local feature graph. DDP averages
        # ranks afterward, so world_size restores the gradient of the global FD.
        combined_fd = sum(
            judge["weight"] * normalized_fd
            for judge, normalized_fd in zip(judges, normalized_fds)
        )
        loss = args.fd_weight * world_size * combined_fd
        scaler.scale(loss).backward()
        if args.mixed_precision == "fp16":
            scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)

        finite = torch.tensor(
            [int(torch.isfinite(grad_norm).item())], device=device, dtype=torch.int32
        )
        dist.all_reduce(finite, op=dist.ReduceOp.MIN)
        if finite.item() == 1:
            scaler.step(optimizer)
            scaler.update()
            for judge, all_features in zip(judges, all_features_per_judge):
                judge["queue"].enqueue(all_features.detach())
        else:
            optimizer.zero_grad(set_to_none=True)
            scaler.update()
            rank0_print(rank, f"Step {step + 1}: non-finite gradient; update skipped")

        if step == start_step:
            grad = unwrap_model(model).output.weight.grad
            if grad is None or not torch.isfinite(grad).all() or grad.abs().sum() == 0:
                raise RuntimeError("FD gradient did not reach GPT output.weight")
            qzshape = [
                predicted_tokens.shape[0],
                args.codebook_embed_dim,
                latent_size,
                latent_size,
            ]
            with torch.no_grad():
                with torch.autocast(
                    "cuda",
                    enabled=args.mixed_precision != "none",
                    dtype=args.autocast_dtype,
                ):
                    hard_image = vq_model.decode_code(predicted_tokens, qzshape)
                max_error = (hard_image - generated.detach()).abs().max()
            error_t = max_error.detach().clone()
            dist.all_reduce(error_t, op=dist.ReduceOp.MAX)
            rank0_print(rank, f"ST vs hard decode max error: {error_t.item():.3e}")
            if error_t.item() > 1e-5:
                raise RuntimeError("ST forward is not identical to hard VQ decode")
            if any(p.grad is not None for p in vq_model.parameters()):
                raise RuntimeError("Frozen VQ parameters unexpectedly received gradients")
            for judge in judges:
                if any(p.grad is not None for p in judge["model"].parameters()):
                    raise RuntimeError(
                        f"Frozen representation '{judge['name']}' unexpectedly received gradients"
                    )

        current_step = step + 1
        if current_step % args.log_every == 0 or current_step == start_step + 1:
            elapsed = time.time() - start_time
            fd_text = " ".join(
                f"fd/{judge['name']}={raw_fd.item():.6f}"
                for judge, raw_fd in zip(judges, raw_fds)
            )
            rank0_print(
                rank,
                f"step={current_step:07d} {fd_text} "
                f"norm_sum={combined_fd.item():.6f} grad={float(grad_norm):.4f} "
                f"lr={lr:.3e} sec/step={elapsed / (current_step - start_step):.2f}",
            )

        if current_step % args.ckpt_every == 0 or current_step == args.max_steps:
            dist.barrier()
            if rank == 0:
                path = os.path.join(args.results_dir, f"{current_step:07d}.pt")
                save_checkpoint(path, model, optimizer, judges, current_step, args)
                print(f"Saved {path}", flush=True)
            dist.barrier()

    dist.destroy_process_group()


def build_parser():
    p = argparse.ArgumentParser("LlamaGen teacher-forced FD-Loss post-training")
    p.add_argument("--gpt-ckpt", required=True)
    p.add_argument("--vq-ckpt", required=True)
    p.add_argument("--resume", default="")
    p.add_argument("--gpt-model", choices=list(GPT_models.keys()), default="GPT-B")
    p.add_argument("--vq-model", choices=list(VQ_models.keys()), default="VQ-16")
    p.add_argument("--image-size", type=int, default=256)
    p.add_argument("--downsample-size", type=int, default=16)
    p.add_argument("--codebook-size", type=int, default=16384)
    p.add_argument("--codebook-embed-dim", type=int, default=8)
    p.add_argument("--num-classes", type=int, default=1000)

    p.add_argument(
        "--fd-stats-path", required=True,
        help="Inception reference statistics; retained for single-Inception and FD-SIM presets",
    )
    p.add_argument(
        "--fd-repr-preset",
        choices=["inception", "fd-sim", "custom"],
        default="inception",
        help="inception: one judge; fd-sim: paper SigLIP2+MAE+Inception; custom: explicit lists",
    )
    p.add_argument(
        "--fd-repr-models", nargs="+", default=None,
        help="Representation model names for --fd-repr-preset custom",
    )
    p.add_argument(
        "--fd-repr-stats-paths", nargs="+", default=None,
        help="One reference .npz per representation; defaults are inferred",
    )
    p.add_argument(
        "--fd-repr-weights", type=float, nargs="+", default=None,
        help="Per-representation normalized-FD weights; paper default is 1 for each",
    )
    p.add_argument(
        "--fd-repr-pool-types", choices=["cls", "avg"], nargs="+", default=None,
    )
    p.add_argument("--fd-target-sizes", type=int, nargs="+", default=None)
    p.add_argument("--fd-init-image-dir", default="")
    p.add_argument("--fd-init-samples", type=int, default=50000)
    p.add_argument("--fd-init-batch-size", type=int, default=32)
    p.add_argument("--fd-ema-beta", type=float, default=0.999)
    p.add_argument("--fd-norm-eps", type=float, default=0.01)
    p.add_argument("--fd-weight", type=float, default=1.0)

    p.add_argument("--cfg-scale", type=float, default=2.0)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--sample-top-k", type=int, default=0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--st-topk", type=int, default=16384)
    p.add_argument("--st-tau", type=float, default=1.0)
    p.add_argument("--per-proc-batch-size", type=int, default=1)

    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--min-lr", type=float, default=1e-7)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--max-steps", type=int, default=50000)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--mixed-precision", choices=["none", "bf16", "fp16"], default="bf16")

    p.add_argument("--results-dir", default="results_fd/GPT-B-Inception")
    p.add_argument("--global-seed", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--ckpt-every", type=int, default=5000)

    p.add_argument(
        "--code-path",
        type=str,
        required=True,
        help="Parent directory containing imagenet256_codes and imagenet256_labels",
    )
    p.add_argument(
        "--dataset",
        type=str,
        default="imagenet_code",
        choices=["imagenet_code"],
    )
    return p


if __name__ == "__main__":
    main(build_parser().parse_args())