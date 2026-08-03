"""FD-Loss post-training for class-conditional 1D GigaTok generators.

This is a separate post-training entrypoint.  It starts from a released
GigaTok GPT checkpoint, freezes the tokenizer and representation networks,
initializes generated feature moments from baseline PNGs, and updates only the
GPT through hard rollout + teacher-forced sparse straight-through VQ replay.
"""

from __future__ import annotations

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
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.transforms import functional as TF
import yaml

from autoregressive.models.fd_replay import (
    disable_all_dropout,
    replay_cfg_logits,
    sample_hard_tokens,
    sparse_st_vq_decode,
    unwrap_model,
)
from autoregressive.models.gpt_1d import GPT_models
from frechet_distance.losses import (
    compute_frechet_distance_loss,
    diff_all_gather,
    load_mu_and_sigma_reference,
    precompute_sigma_ref_sqrt,
)
from frechet_distance.queue import FeatureQueue
from frechet_distance.repr_models import load_repr_model, model_short_name
from utils.distributed import init_distributed_mode
from utils.fd_checkpoint import (
    extract_gpt_state,
    extract_tokenizer_state,
    load_state_strict,
    trusted_torch_load,
)
from utils.model_init import load_model_from_config


class PngDataset(Dataset):
    def __init__(self, folder: str, limit: int = 0):
        self.files = sorted(glob(os.path.join(folder, "*.png")))
        if limit > 0:
            self.files = self.files[:limit]
        if not self.files:
            raise FileNotFoundError(f"No PNG files found in: {folder}")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> torch.Tensor:
        with Image.open(self.files[index]) as image:
            return TF.to_tensor(image.convert("RGB"))


def rank0_print(rank: int, message: str) -> None:
    if rank == 0:
        print(message, flush=True)


FD_SIM_MODELS = [
    "vit_so400m_patch16_siglip_256.v2_webli",
    "vit_large_patch16_224.mae",
    "inception",
]
FD_SIM_TARGET_SIZES = [224, 224, 256]
FD_SIM_POOL_TYPES = ["cls", "cls", "cls"]


def _default_target_size(name: str) -> int:
    low = name.lower()
    if "siglip" in low or "mae" in low or name == "convnext":
        return 224
    return 256


def _infer_stats_path(
    name: str,
    image_size: int,
    target_size: int,
    inception_stats_path: str,
) -> str:
    if name == "inception":
        return inception_stats_path
    safe = name.replace("/", "_").replace(".", "_")
    return f"data/fid_stats/{safe}_in{image_size}_t{target_size}_stats.npz"


def resolve_fd_specs(args: argparse.Namespace) -> list[dict]:
    if args.fd_repr_preset == "inception":
        models, targets, pools = ["inception"], [256], ["cls"]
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
            "use --fd-repr-preset custom."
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
        ("target sizes", targets),
        ("pool types", pools),
        ("statistics paths", stats_paths),
        ("weights", weights),
    ):
        if len(values) != expected:
            raise ValueError(f"Expected {expected} FD {label}, got {len(values)}")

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
        specs.append(
            {
                "model_name": name,
                "name": model_short_name(name),
                "stats_path": stats_path,
                "weight": float(weight),
                "pool_type": pool,
                "target_size": int(target),
            }
        )
    return specs


def extract_judge_features(judge: dict, images: torch.Tensor) -> torch.Tensor:
    primary, secondary = judge["model"](images)
    if judge["pool_type"] == "avg":
        if secondary is None:
            raise RuntimeError(f"Judge '{judge['name']}' has no average-pooled output")
        return secondary
    return primary


def gather_no_grad(tensor: torch.Tensor) -> torch.Tensor:
    if dist.get_world_size() == 1:
        return tensor
    gathered = [torch.empty_like(tensor) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, tensor.contiguous())
    return torch.cat(gathered, dim=0)


@torch.no_grad()
def warm_start_fd_queues(
    args: argparse.Namespace,
    judges: list[dict],
    device: torch.device,
    rank: int,
    world_size: int,
) -> None:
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

    local_steps = torch.tensor([len(loader)], device=device, dtype=torch.long)
    all_steps = [torch.zeros_like(local_steps) for _ in range(world_size)]
    dist.all_gather(all_steps, local_steps)
    if len({int(value.item()) for value in all_steps}) != 1:
        raise RuntimeError(
            "Warm-start shards have different batch counts. Use a sample count "
            "divisible by world_size and compatible with --fd-init-batch-size."
        )

    seen_global = 0
    for index, images in enumerate(loader):
        images = images.to(device, non_blocking=True)
        batch_count = 0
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
        if rank == 0 and (index % 50 == 0 or index + 1 == len(loader)):
            print(f"[FD warm start] {seen_global}/{len(dataset)} features", flush=True)

    for judge in judges:
        judge["queue"]._finalize_streaming_init()
    dist.barrier()


def set_learning_rate(
    optimizer: torch.optim.Optimizer,
    step: int,
    args: argparse.Namespace,
) -> float:
    if args.warmup_steps > 0 and step < args.warmup_steps:
        scale = float(step + 1) / float(args.warmup_steps)
        lr = args.lr * scale
    else:
        horizon = args.lr_horizon_steps or args.max_steps
        progress = (step - args.warmup_steps) / max(
            1, horizon - args.warmup_steps
        )
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        lr = args.min_lr + (args.lr - args.min_lr) * cosine
    for group in optimizer.param_groups:
        group["lr"] = lr
    return lr


def _serializable_args(args: argparse.Namespace) -> dict:
    result = {}
    for key, value in vars(args).items():
        if key == "autocast_dtype":
            continue
        if isinstance(value, (str, int, float, bool, type(None), list, tuple, dict)):
            result[key] = value
        else:
            result[key] = str(value)
    return result


def save_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    judges: list[dict],
    step: int,
    args: argparse.Namespace,
) -> None:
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
            "args": _serializable_args(args),
        },
        path,
    )


def _load_tokenizer(args: argparse.Namespace, device: torch.device) -> nn.Module:
    tokenizer = load_model_from_config(args.tok_config)
    checkpoint = trusted_torch_load(args.vq_ckpt)
    state = extract_tokenizer_state(checkpoint, args.vq_weight_key)
    load_state_strict(tokenizer, state, "Tokenizer")
    del checkpoint, state
    tokenizer.to(device).eval().requires_grad_(False)
    return tokenizer


def _load_config_values(args: argparse.Namespace) -> tuple[int, int, int]:
    with open(args.tok_config, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    init_args = config["model"]["init_args"]
    return (
        int(init_args["num_latent_tokens"]),
        int(init_args["codebook_size"]),
        int(init_args["codebook_embed_dim"]),
    )


def main(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if "RANK" not in os.environ:
        raise RuntimeError(
            "Launch with torchrun, including for one GPU: "
            "torchrun --standalone --nproc_per_node=1 ..."
        )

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

    num_tokens, codebook_size, codebook_embed_dim = _load_config_values(args)
    rank0_print(
        rank,
        f"Tokenizer config: tokens={num_tokens}, codebook={codebook_size}, "
        f"embed_dim={codebook_embed_dim}",
    )

    model = GPT_models[args.gpt_model](
        vocab_size=codebook_size,
        block_size=num_tokens,
        num_classes=args.num_classes,
        cls_token_num=1,
        model_type="c2i",
        class_dropout_prob=0.1,
        resid_dropout_p=0.0,
        ffn_dropout_p=0.0,
        token_dropout_p=0.0,
        attn_dropout_p=0.0,
        drop_path_rate=0.0,
        rope=args.rope,
        use_adaLN=args.adaLN,
        use_simple_adaLN=args.simple_adaLN,
        use_qk_norm=args.qk_norm,
        use_flash_attn=False,
    ).to(device)

    source_path = args.resume if args.resume else args.gpt_ckpt
    source = trusted_torch_load(source_path)
    weight_key = "model" if args.resume else args.gpt_weight_key
    load_state_strict(model, extract_gpt_state(source, weight_key), "GPT")
    disable_all_dropout(model)
    rank0_print(rank, f"Loaded GPT from {source_path}")

    model = DDP(
        model,
        device_ids=[args.gpu],
        output_device=args.gpu,
        broadcast_buffers=False,
    )

    tokenizer = _load_tokenizer(args, device)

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
        start_step = int(source.get("step", source.get("steps", 0)))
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
            sigma0 = queue.m2_ema - torch.outer(queue.mu_ema, queue.mu_ema)
            init_fd = compute_frechet_distance_loss(
                judge["mu_ref"],
                judge["sigma_ref"],
                mu=queue.mu_ema,
                sigma=sigma0,
                sigma_ref_sqrt=judge["sigma_ref_sqrt"],
            )
            rank0_print(
                rank,
                f"Initial generated-distribution FD/{judge['name']}: "
                f"{init_fd.item():.6f}",
            )

    os.makedirs(args.results_dir, exist_ok=True)
    model.train()
    disable_all_dropout(model)
    start_time = time.time()

    for step in range(start_step, args.max_steps):
        lr = set_learning_rate(optimizer, step, args)
        labels = torch.randint(
            0, args.num_classes, (args.per_proc_batch_size,), device=device
        )

        with torch.autocast(
            "cuda",
            enabled=args.mixed_precision != "none",
            dtype=args.autocast_dtype,
        ):
            sampled_tokens = sample_hard_tokens(
                model,
                labels,
                num_tokens,
                cfg_scale=args.cfg_scale,
                cfg_schedule=args.cfg_schedule,
                step_start_ratio=args.step_start_ratio,
                rectangular_start=args.rectangular_start,
                rectangular_end=args.rectangular_end,
                triangular_peak=args.triangular_peak,
                temperature=args.temperature,
                top_k=args.sample_top_k,
                top_p=args.top_p,
            )

        model.train()
        disable_all_dropout(model)
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            "cuda",
            enabled=args.mixed_precision != "none",
            dtype=args.autocast_dtype,
        ):
            logits = replay_cfg_logits(
                model,
                sampled_tokens,
                labels,
                cfg_scale=args.cfg_scale,
                cfg_schedule=args.cfg_schedule,
                step_start_ratio=args.step_start_ratio,
                rectangular_start=args.rectangular_start,
                rectangular_end=args.rectangular_end,
                triangular_peak=args.triangular_peak,
            )
            generated = sparse_st_vq_decode(
                logits,
                sampled_tokens,
                tokenizer,
                surrogate_topk=args.st_topk,
                tau=args.st_tau,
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
                judge["mu_ref"],
                judge["sigma_ref"],
                mu=mu_g,
                sigma=sigma_g,
                sigma_ref_sqrt=judge["sigma_ref_sqrt"],
            )
            normalized_fd = raw_fd / (raw_fd.detach() + args.fd_norm_eps)
            all_features_per_judge.append(all_features)
            raw_fds.append(raw_fd)
            normalized_fds.append(normalized_fd)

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
            [int(torch.isfinite(grad_norm).item())],
            device=device,
            dtype=torch.int32,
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
                sampled_tokens.shape[0],
                codebook_embed_dim,
                1,
                num_tokens,
            ]
            with torch.no_grad(), torch.autocast(
                "cuda",
                enabled=args.mixed_precision != "none",
                dtype=args.autocast_dtype,
            ):
                hard_image = tokenizer.decode_code(sampled_tokens, qzshape)
                max_error = (hard_image - generated.detach()).abs().max()
            dist.all_reduce(max_error, op=dist.ReduceOp.MAX)
            rank0_print(rank, f"ST vs hard decode max error: {max_error.item():.3e}")
            if max_error.item() > 1e-5:
                raise RuntimeError("ST forward is not identical to hard GigaTok VQ decode")
            if any(parameter.grad is not None for parameter in tokenizer.parameters()):
                raise RuntimeError("Frozen tokenizer unexpectedly received gradients")
            for judge in judges:
                if any(
                    parameter.grad is not None
                    for parameter in judge["model"].parameters()
                ):
                    raise RuntimeError(
                        f"Frozen representation '{judge['name']}' received gradients"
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("GigaTok 1D FD-Loss post-training")
    parser.add_argument("--gpt-ckpt", required=True)
    parser.add_argument("--vq-ckpt", required=True)
    parser.add_argument("--tok-config", required=True)
    parser.add_argument("--resume", default="")
    parser.add_argument("--gpt-model", choices=list(GPT_models.keys()), default="GPT-B")
    parser.add_argument("--gpt-weight-key", default="auto")
    parser.add_argument("--vq-weight-key", default="auto")
    parser.add_argument("--rope", action="store_true")
    parser.add_argument("--adaLN", action="store_true")
    parser.add_argument("--simple-adaLN", action="store_true")
    parser.add_argument("--qk-norm", action="store_true")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--num-classes", type=int, default=1000)

    parser.add_argument(
        "--fd-stats-path",
        required=True,
        help="Inception/ImageNet reference statistics",
    )
    parser.add_argument(
        "--fd-repr-preset",
        choices=["inception", "fd-sim", "custom"],
        default="fd-sim",
    )
    parser.add_argument("--fd-repr-models", nargs="+", default=None)
    parser.add_argument("--fd-repr-stats-paths", nargs="+", default=None)
    parser.add_argument("--fd-repr-weights", type=float, nargs="+", default=None)
    parser.add_argument(
        "--fd-repr-pool-types", choices=["cls", "avg"], nargs="+", default=None
    )
    parser.add_argument("--fd-target-sizes", type=int, nargs="+", default=None)
    parser.add_argument("--fd-init-image-dir", default="")
    parser.add_argument("--fd-init-samples", type=int, default=50000)
    parser.add_argument("--fd-init-batch-size", type=int, default=4)
    parser.add_argument("--fd-ema-beta", type=float, default=0.999)
    parser.add_argument("--fd-norm-eps", type=float, default=0.01)
    parser.add_argument("--fd-weight", type=float, default=1.0)

    parser.add_argument("--cfg-scale", type=float, default=2.0)
    parser.add_argument(
        "--cfg-schedule",
        choices=[
            "constant",
            "linear",
            "linear_re",
            "step",
            "rectangular",
            "triangular",
            "cosine",
        ],
        default="constant",
    )
    parser.add_argument("--step-start-ratio", type=float, default=0.18)
    parser.add_argument("--rectangular-start", type=float, default=0.05)
    parser.add_argument("--rectangular-end", type=float, default=1.0)
    parser.add_argument("--triangular-peak", type=float, default=0.5)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--sample-top-k", type=int, default=0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--st-topk", type=int, default=16384)
    parser.add_argument("--st-tau", type=float, default=1.0)
    parser.add_argument("--per-proc-batch-size", type=int, default=1)

    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--min-lr", type=float, default=1e-7)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--max-steps", type=int, default=50000)
    parser.add_argument(
        "--lr-horizon-steps",
        type=int,
        default=0,
        help="Cosine schedule horizon; 0 uses --max-steps",
    )
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument(
        "--mixed-precision",
        choices=["none", "bf16", "fp16"],
        default="bf16",
    )

    parser.add_argument("--results-dir", default="results_fd/gigatok_ss_gptb")
    parser.add_argument("--global-seed", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--ckpt-every", type=int, default=5000)
    return parser


if __name__ == "__main__":
    main(build_parser().parse_args())
