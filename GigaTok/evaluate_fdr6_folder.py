"""Evaluate paper-style FDr6 from an existing folder of generated images.

The six representation spaces and default validation normalizers match the
released FD-Loss evaluator. Models are loaded one at a time to keep VRAM use
reasonable on two 24-GB GPUs.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass

import numpy as np
from PIL import Image
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.transforms import functional as TF
from tqdm import tqdm

from frechet_distance.metrics import compute_fid
from frechet_distance.repr_models import load_repr_model


@dataclass(frozen=True)
class ReprSpec:
    label: str
    model: str
    stats_name: str | None
    target_size: int
    valfd: float


SPECS = [
    ReprSpec("Inception", "inception", None, 256, 1.68),
    ReprSpec("ConvNeXt", "convnext", "convnext_in256_t224_stats.npz", 224, 56.87),
    ReprSpec(
        "DINOv2", "vit_large_patch14_dinov2.lvd142m",
        "vit_large_patch14_dinov2_lvd142m_in256_t256_stats.npz", 256, 14.19,
    ),
    ReprSpec(
        "MAE", "vit_large_patch16_224.mae",
        "vit_large_patch16_224_mae_in256_t224_stats.npz", 224, 0.04,
    ),
    ReprSpec(
        "SigLIP", "vit_so400m_patch16_siglip_256.v2_webli",
        "vit_so400m_patch16_siglip_256_v2_webli_in256_t224_stats.npz", 224, 0.60,
    ),
    ReprSpec(
        "CLIP", "vit_large_patch14_clip_224.openai",
        "vit_large_patch14_clip_224_openai_in256_t256_stats.npz", 256, 5.60,
    ),
]


class FlatImageDataset(Dataset):
    def __init__(self, folder, limit):
        exts = {".png", ".jpg", ".jpeg", ".webp"}
        self.paths = sorted(
            os.path.join(folder, name)
            for name in os.listdir(folder)
            if os.path.splitext(name)[1].lower() in exts
        )
        if limit > 0:
            self.paths = self.paths[:limit]
        if not self.paths:
            raise FileNotFoundError(f"No images found in {folder}")
        if limit > 0 and len(self.paths) < limit:
            raise RuntimeError(f"Requested {limit} images, found {len(self.paths)}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            image = image.convert("RGB")
            if image.size != (256, 256):
                image = image.resize((256, 256), Image.Resampling.BICUBIC)
            return TF.to_tensor(image)


def setup_distributed():
    if "RANK" in os.environ:
        dist.init_process_group("nccl")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
    else:
        rank, world_size, local_rank = 0, 1, 0
    torch.cuda.set_device(local_rank)
    return rank, world_size, torch.device("cuda", local_rank)


def load_valfds(path):
    values = {spec.label: spec.valfd for spec in SPECS}
    if not path:
        return values
    with open(path, "r", encoding="utf-8") as handle:
        rows = json.load(handle)
    if isinstance(rows, dict) and "results" in rows:
        rows = rows["results"]
    for row in rows:
        values[row["representation"]] = float(row["valfd"])
    return values


@torch.inference_mode()
def compute_generated_stats(spec, dataset, args, rank, world_size, device):
    indices = list(range(rank, len(dataset), world_size))
    loader = DataLoader(
        Subset(dataset, indices),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )
    model, feat_dim, _, _ = load_repr_model(
        spec.model, device=device, target_size=spec.target_size
    )
    model.eval().requires_grad_(False)

    feat_sum = torch.zeros(feat_dim, dtype=torch.float64, device=device)
    feat_outer = torch.zeros(feat_dim, feat_dim, dtype=torch.float64, device=device)
    count = torch.zeros((), dtype=torch.long, device=device)

    iterator = tqdm(loader, desc=spec.label, disable=rank != 0)
    for images in iterator:
        images = images.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            features, _ = model(images)
        features = features.double()
        feat_sum.add_(features.sum(0))
        feat_outer.addmm_(features.T, features)
        count.add_(features.shape[0])

    if world_size > 1:
        dist.all_reduce(feat_sum)
        dist.all_reduce(feat_outer)
        dist.all_reduce(count)

    n = int(count.item())
    mu = feat_sum / n
    sigma = (feat_outer - n * torch.outer(mu, mu)) / (n - 1)
    result = (mu.cpu().numpy(), sigma.cpu().numpy(), n)
    del model, loader, feat_sum, feat_outer
    torch.cuda.empty_cache()
    return result


def main(args):
    rank, world_size, device = setup_distributed()
    dataset = FlatImageDataset(args.image_folder, args.num_images)
    valfds = load_valfds(args.valfd_json)
    rows = []

    for spec in SPECS:
        stats_path = (
            args.inception_stats_path
            if spec.model == "inception"
            else os.path.join(args.stats_dir, spec.stats_name)
        )
        if not os.path.exists(stats_path):
            raise FileNotFoundError(f"Missing reference stats for {spec.label}: {stats_path}")

        mu, sigma, n = compute_generated_stats(
            spec, dataset, args, rank, world_size, device
        )
        if rank == 0:
            ref = np.load(stats_path)
            fd = compute_fid(mu, sigma, ref["mu"], ref["sigma"])
            fdr = fd / valfds[spec.label]
            rows.append({
                "representation": spec.label,
                "fd": float(fd),
                "valfd": float(valfds[spec.label]),
                "fdr": float(fdr),
                "n": n,
            })
            print(
                f"{spec.label:10s} FD={fd:.6f} "
                f"valFD={valfds[spec.label]:.6f} FDr={fdr:.6f}",
                flush=True,
            )
        if world_size > 1:
            dist.barrier()

    if rank == 0:
        # The first representation is the paper-compatible Inception feature
        # space, so its FD is the conventional FID reported for ImageNet-256.
        fid = float(rows[0]["fd"])
        fdr6 = float(np.mean([row["fdr"] for row in rows]))
        print(f"FID={fid:.6f}", flush=True)
        print(f"FDr6={fdr6:.6f}", flush=True)
        result = {
            "image_folder": args.image_folder,
            "fid": fid,
            "fdr6": fdr6,
            "rows": rows,
        }
        output_dir = os.path.dirname(args.output_json)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, ensure_ascii=False)
        print(f"Saved {args.output_json}", flush=True)

    if world_size > 1:
        dist.destroy_process_group()


def build_parser():
    parser = argparse.ArgumentParser("Evaluate FDr6 from a generated-image folder")
    parser.add_argument("--image-folder", required=True)
    parser.add_argument("--inception-stats-path", required=True)
    parser.add_argument("--stats-dir", default="data/fid_stats")
    parser.add_argument("--valfd-json", default="")
    parser.add_argument("--num-images", type=int, default=50000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--output-json", default="fdr6_results.json")
    return parser


if __name__ == "__main__":
    main(build_parser().parse_args())
