"""Generate a fixed ImageNet class with an official or FD-post-trained VAR.

This script is intended for qualitative visualization. It runs on one GPU,
saves every generated image as PNG, and also writes a contact-sheet grid.
"""

import argparse
import math
import os
import random

import numpy as np
from PIL import Image
import torch

from frechet_distance.posttrain import clean_state_dict, extract_model_state
from models import build_vae_var
from models.fd_replay import sample_hard_multiscale


def parse_patch_nums(value):
    return tuple(int(x) for x in value.replace("-", "_").split("_"))


def load_state(path):
    checkpoint = torch.load(path, map_location="cpu")
    state = clean_state_dict(extract_model_state(checkpoint))
    return state


def save_grid(images, path, columns, padding=4):
    if not images:
        return
    columns = columns if columns > 0 else math.ceil(math.sqrt(len(images)))
    columns = min(columns, len(images))
    rows = math.ceil(len(images) / columns)
    width, height = images[0].size
    canvas = Image.new(
        "RGB",
        (
            columns * width + (columns - 1) * padding,
            rows * height + (rows - 1) * padding,
        ),
        color=(255, 255, 255),
    )
    for index, image in enumerate(images):
        x = (index % columns) * (width + padding)
        y = (index // columns) * (height + padding)
        canvas.paste(image, (x, y))
    canvas.save(path)


def main(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if not 0 <= args.class_id < 1000:
        raise ValueError("--class-id must be between 0 and 999")
    if args.num_images <= 0 or args.batch_size <= 0:
        raise ValueError("--num-images and --batch-size must be positive")

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    patch_nums = parse_patch_nums(args.patch_nums)
    vae, var = build_vae_var(
        V=4096,
        Cvae=32,
        ch=160,
        share_quant_resi=4,
        device=device,
        patch_nums=patch_nums,
        num_classes=1000,
        depth=args.depth,
        shared_aln=args.shared_aln,
        attn_l2_norm=True,
        flash_if_available=args.fuse,
        fused_if_available=args.fuse,
        init_adaln=0.5,
        init_adaln_gamma=1e-5,
        init_head=0.02,
        init_std=-1,
    )

    vae.load_state_dict(load_state(args.vae_ckpt), strict=True)
    var.load_state_dict(load_state(args.var_ckpt), strict=True)
    vae.eval().requires_grad_(False)
    var.eval().requires_grad_(False)
    var.cond_drop_rate = 0.0

    os.makedirs(args.output_dir, exist_ok=True)
    rng = torch.Generator(device=device)
    rng.manual_seed(args.seed)
    saved_images = []
    generated_count = 0

    with torch.inference_mode():
        while generated_count < args.num_images:
            current_batch = min(
                args.batch_size, args.num_images - generated_count
            )
            labels = torch.full(
                (current_batch,),
                args.class_id,
                device=device,
                dtype=torch.long,
            )
            with torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=args.bf16
            ):
                sampled_scales = sample_hard_multiscale(
                    var,
                    labels,
                    cfg=args.cfg_scale,
                    top_k=args.top_k,
                    top_p=args.top_p,
                    rng=rng,
                )
                images = vae.idxBl_to_img(
                    sampled_scales,
                    same_shape=True,
                    last_one=True,
                )
                images = ((images + 1.0) * 0.5).clamp(0.0, 1.0)

            images = (
                (images * 255.0)
                .round()
                .to(torch.uint8)
                .permute(0, 2, 3, 1)
                .cpu()
                .numpy()
            )
            for image_array in images:
                image = Image.fromarray(image_array, mode="RGB")
                image_path = os.path.join(
                    args.output_dir,
                    f"class_{args.class_id:04d}_{generated_count:04d}.png",
                )
                image.save(image_path)
                saved_images.append(image)
                generated_count += 1
            print(
                f"generated {generated_count}/{args.num_images}",
                flush=True,
            )

    grid_path = os.path.join(
        args.output_dir,
        f"class_{args.class_id:04d}_grid.png",
    )
    save_grid(saved_images, grid_path, args.grid_columns)
    print(f"Saved {args.num_images} images to {args.output_dir}", flush=True)
    print(f"Saved grid to {grid_path}", flush=True)


def build_parser():
    parser = argparse.ArgumentParser(
        "Generate fixed-class images with VAR"
    )
    parser.add_argument("--var-ckpt", required=True)
    parser.add_argument("--vae-ckpt", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--depth", type=int, required=True)
    parser.add_argument("--class-id", type=int, required=True)
    parser.add_argument("--num-images", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grid-columns", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cfg-scale", type=float, default=1.5)
    parser.add_argument("--top-k", type=int, default=900)
    parser.add_argument("--top-p", type=float, default=0.96)
    parser.add_argument(
        "--patch-nums",
        default="1_2_3_4_5_6_8_10_13_16",
    )
    parser.add_argument(
        "--shared-aln",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--fuse",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--bf16",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser


if __name__ == "__main__":
    main(build_parser().parse_args())