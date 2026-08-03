"""Compute ImageNet-train reference statistics for an FD representation."""

import argparse
import os

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from frechet_distance.repr_models import load_repr_model
from utils.data import center_crop_arr
from utils.distributed import init_distributed_mode


def main(args):
    init_distributed_mode(args)
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.device("cuda", args.gpu)
    torch.cuda.set_device(device)

    transform = transforms.Compose([
        transforms.Lambda(lambda image: center_crop_arr(image, args.image_size)),
        transforms.ToTensor(),
    ])
    dataset = datasets.ImageFolder(args.data_path, transform=transform)
    indices = list(range(rank, len(dataset), world))
    loader = DataLoader(
        Subset(dataset, indices), batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True, drop_last=False,
    )

    model, dim, has_logits, _ = load_repr_model(args.model, device=device)
    sum1 = torch.zeros(dim, device=device, dtype=torch.float64)
    outer = torch.zeros(dim, dim, device=device, dtype=torch.float64)
    count = torch.zeros(1, device=device, dtype=torch.long)

    with torch.inference_mode():
        for i, (images, _) in enumerate(loader):
            images = images.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                features, _ = model(images)
            f = features.double()
            sum1.add_(f.sum(0))
            outer.addmm_(f.T, f)
            count += f.shape[0]
            if rank == 0 and i % 100 == 0:
                print(f"rank0 batches: {i}/{len(loader)}", flush=True)

    dist.reduce(sum1, dst=0, op=dist.ReduceOp.SUM)
    dist.reduce(outer, dst=0, op=dist.ReduceOp.SUM)
    dist.reduce(count, dst=0, op=dist.ReduceOp.SUM)
    if rank == 0:
        n = int(count.item())
        s = sum1.cpu().numpy()
        mu = s / n
        sigma = (outer.cpu().numpy() - np.outer(s, s) / n) / (n - 1)
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        np.savez(args.output, mu=mu, sigma=sigma)
        print(f"Saved {args.output}: n={n}, dim={dim}", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-path", required=True, help="ImageFolder path, e.g. /data/ImageNet/train")
    p.add_argument("--output", required=True)
    p.add_argument("--model", default="inception")
    p.add_argument("--image-size", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=8)
    main(p.parse_args())
