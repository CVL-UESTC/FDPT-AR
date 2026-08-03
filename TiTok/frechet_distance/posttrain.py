"""Shared FD-Loss post-training utilities.

This module is deliberately generator-agnostic.  A generator-specific script
only has to produce differentiable images in ``[0, 1]``; this file handles the
paper's EMA population estimator, frozen representation models, warm start,
multi-GPU feature gathering, loss normalization, and checkpoint state.
"""

import math
import os
from glob import glob

from PIL import Image
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.transforms import functional as TF

from frechet_distance.losses import (
    compute_frechet_distance_loss,
    diff_all_gather,
    load_mu_and_sigma_reference,
    precompute_sigma_ref_sqrt,
)
from frechet_distance.queue import FeatureQueue
from frechet_distance.repr_models import load_repr_model, model_short_name


FD_SIM_MODELS = [
    "vit_so400m_patch16_siglip_256.v2_webli",
    "vit_large_patch16_224.mae",
    "inception",
]
FD_SIM_TARGET_SIZES = [224, 224, 256]
FD_SIM_POOL_TYPES = ["cls", "cls", "cls"]


class PngDataset(Dataset):
    def __init__(self, folder: str, limit: int = 0):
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


def distributed_info():
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    if "RANK" in os.environ:
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
    else:
        rank, world_size = 0, 1

    return rank, world_size, local_rank, device


def rank0_print(rank, message):
    if rank == 0:
        print(message, flush=True)


def judge_autocast(args):
    """Autocast policy for frozen FD representation networks only."""
    precision = args.fd_judge_precision
    dtype = {
        "none": torch.float32,
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
    }[precision]
    return torch.autocast("cuda", enabled=precision != "none", dtype=dtype)


def unwrap_model(model):
    if hasattr(model, "module"):
        model = model.module
    if hasattr(model, "_orig_mod"):
        model = model._orig_mod
    return model


def extract_model_state(checkpoint):
    """Accept official weights, normal training checkpoints, or FD checkpoints."""
    if not isinstance(checkpoint, dict):
        return checkpoint
    if "model" in checkpoint:
        return checkpoint["model"]
    if "module" in checkpoint:
        return checkpoint["module"]
    if "state_dict" in checkpoint:
        return checkpoint["state_dict"]
    if "trainer" in checkpoint and "var_wo_ddp" in checkpoint["trainer"]:
        return checkpoint["trainer"]["var_wo_ddp"]
    return checkpoint


def clean_state_dict(state):
    cleaned = {}
    for key, value in state.items():
        for prefix in ("module.", "_orig_mod."):
            if key.startswith(prefix):
                key = key[len(prefix):]
        cleaned[key] = value
    return cleaned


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
    if args.fd_repr_preset == "inception":
        models, targets, pools = ["inception"], [256], ["cls"]
    elif args.fd_repr_preset == "fd-sim":
        models = list(FD_SIM_MODELS)
        targets = list(FD_SIM_TARGET_SIZES)
        pools = list(FD_SIM_POOL_TYPES)
    else:
        if not args.fd_repr_models:
            raise ValueError("--fd-repr-models is required for preset=custom")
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
        raise ValueError("Use preset=custom when --fd-repr-models is specified")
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
    for name, path, weight, pool, target in zip(
        models, stats_paths, weights, pools, targets
    ):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Reference statistics for {name} not found: {path}")
        specs.append({
            "model_name": name,
            "name": model_short_name(name),
            "stats_path": path,
            "weight": float(weight),
            "pool_type": pool,
            "target_size": int(target),
        })
    return specs


def extract_judge_features(judge, images):
    primary, secondary = judge["model"](images)
    if judge["pool_type"] == "avg":
        if secondary is None:
            raise RuntimeError(f"Judge {judge['name']} has no average-pooled output")
        return secondary
    return primary


def build_judges(args, device, rank):
    judges = []
    for spec in resolve_fd_specs(args):
        model, feat_dim, _, _ = load_repr_model(
            spec["model_name"], device=device, target_size=spec["target_size"]
        )
        model.eval().requires_grad_(False)
        mu_ref, sigma_ref = load_mu_and_sigma_reference(
            spec["stats_path"], pool_type=spec["pool_type"]
        )
        judge = {
            **spec,
            "model": model,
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
            f"[FD judge] {judge['name']}: {judge['model_name']} "
            f"pool={judge['pool_type']} target={judge['target_size']} "
            f"weight={judge['weight']} stats={judge['stats_path']}",
        )
    return judges


def _gather_no_grad(tensor, world_size):
    if world_size == 1:
        return tensor
    gathered = [torch.empty_like(tensor) for _ in range(world_size)]
    dist.all_gather(gathered, tensor.contiguous())
    return torch.cat(gathered, dim=0)


@torch.no_grad()
def warm_start_fd_queues(args, judges, device, rank, world_size):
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
    if world_size > 1:
        steps = torch.tensor([len(loader)], device=device, dtype=torch.long)
        all_steps = [torch.zeros_like(steps) for _ in range(world_size)]
        dist.all_gather(all_steps, steps)
        if len({int(x.item()) for x in all_steps}) != 1:
            raise RuntimeError(
                "Warm-start shards have different batch counts; choose an init "
                "sample count divisible by world size and compatible with init batch size"
            )

    seen = 0
    for i, images in enumerate(loader):
        images = images.to(device, non_blocking=True)
        gathered_count = 0
        for judge in judges:
            with judge_autocast(args):
                features = extract_judge_features(judge, images)
            features = _gather_no_grad(features.detach(), world_size)
            judge["queue"].accumulate_batch(features)
            gathered_count = features.shape[0]
        seen += gathered_count
        if rank == 0 and (i % 50 == 0 or i + 1 == len(loader)):
            print(f"[FD warm start] {seen}/{len(dataset)} features", flush=True)
    for judge in judges:
        judge["queue"]._finalize_streaming_init()
    if world_size > 1:
        dist.barrier()


def restore_queue_states(checkpoint, judges):
    if "fd_queue_states" in checkpoint:
        by_name = {item["name"]: item["queue"] for item in checkpoint["fd_queue_states"]}
        if all(judge["name"] in by_name for judge in judges):
            for judge in judges:
                judge["queue"].load_state_dict(by_name[judge["name"]])
            return True
    if "fd_queue" in checkpoint and len(judges) == 1:
        judges[0]["queue"].load_state_dict(checkpoint["fd_queue"])
        return True
    return False


@torch.no_grad()
def print_initial_fds(judges, rank):
    for judge in judges:
        queue = judge["queue"]
        sigma = queue.m2_ema - torch.outer(queue.mu_ema, queue.mu_ema)
        value = compute_frechet_distance_loss(
            judge["mu_ref"],
            judge["sigma_ref"],
            mu=queue.mu_ema,
            sigma=sigma,
            sigma_ref_sqrt=judge["sigma_ref_sqrt"],
        )
        rank0_print(rank, f"Initial generated-distribution FD/{judge['name']}: {value.item():.6f}")


def compute_fd_step(images_01, judges, args, world_size):
    all_features_per_judge = []
    raw_fds = []
    normalized_fds = []
    for judge in judges:
        with judge_autocast(args):
            features = extract_judge_features(judge, images_01)
        all_features = diff_all_gather(features)
        mu_g, sigma_g = judge["queue"].build_feats_stats(all_features)
        raw_fd = compute_frechet_distance_loss(
            judge["mu_ref"],
            judge["sigma_ref"],
            mu=mu_g,
            sigma=sigma_g,
            sigma_ref_sqrt=judge["sigma_ref_sqrt"],
        )
        normalized = raw_fd / (raw_fd.detach() + args.fd_norm_eps)
        all_features_per_judge.append(all_features)
        raw_fds.append(raw_fd)
        normalized_fds.append(normalized)

    combined = sum(
        judge["weight"] * normalized
        for judge, normalized in zip(judges, normalized_fds)
    )
    # DDP averages parameter gradients. diff_all_gather keeps the graph only for
    # the local feature chunk, so this restores the global-FD gradient scale.
    loss = args.fd_weight * combined
    return loss, combined, raw_fds, all_features_per_judge


@torch.no_grad()
def update_fd_queues(judges, all_features_per_judge):
    for judge, features in zip(judges, all_features_per_judge):
        judge["queue"].enqueue(features.detach())


def set_learning_rate(optimizer, step, args):
    if args.warmup_steps > 0 and step < args.warmup_steps:
        lr = args.lr * float(step + 1) / float(args.warmup_steps)
    else:
        horizon = args.lr_horizon_steps or args.max_steps
        progress = (step - args.warmup_steps) / max(1, horizon - args.warmup_steps)
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        lr = args.min_lr + (args.lr - args.min_lr) * cosine
    for group in optimizer.param_groups:
        group["lr"] = lr
    return lr


def save_checkpoint(path, model, optimizer, judges, step, args, extra=None):
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    payload = {
        "model": unwrap_model(model).state_dict(),
        "optimizer": optimizer.state_dict(),
        "fd_queue_states": [
            {"name": judge["name"], "queue": judge["queue"].state_dict()}
            for judge in judges
        ],
        "step": step,
        "args": vars(args),
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def add_fd_arguments(parser):
    parser.add_argument("--fd-stats-path", required=True)
    parser.add_argument(
        "--fd-repr-preset", choices=["inception", "fd-sim", "custom"], default="fd-sim"
    )
    parser.add_argument("--fd-repr-models", nargs="+", default=None)
    parser.add_argument("--fd-repr-stats-paths", nargs="+", default=None)
    parser.add_argument("--fd-repr-weights", type=float, nargs="+", default=None)
    parser.add_argument("--fd-repr-pool-types", choices=["cls", "avg"], nargs="+", default=None)
    parser.add_argument("--fd-target-sizes", type=int, nargs="+", default=None)
    parser.add_argument("--fd-init-image-dir", default="")
    parser.add_argument("--fd-init-samples", type=int, default=50000)
    parser.add_argument("--fd-init-batch-size", type=int, default=32)
    parser.add_argument(
        "--fd-ema-beta",
        type=float,
        default=0.999,
        help="Per-training-step EMA decay; use the same literal value in controlled experiments",
    )
    parser.add_argument("--fd-norm-eps", type=float, default=0.01)
    parser.add_argument("--fd-weight", type=float, default=1.0)
    parser.add_argument("--st-topk", type=int, default=4096)
    parser.add_argument("--st-tau", type=float, default=1.0)
    parser.add_argument("--per-proc-batch-size", type=int, default=8)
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
    parser.add_argument("--mixed-precision", choices=["none", "bf16", "fp16"], default="none")
    parser.add_argument(
        "--fd-judge-precision",
        choices=["none", "bf16", "fp16"],
        default="bf16",
        help="Precision for frozen FD feature extractors, independent of TiTok sampling precision",
    )
    parser.add_argument("--results-dir", default="results_fd")
    parser.add_argument("--global-seed", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--ckpt-every", type=int, default=5000)
    return parser
