"""Generate a fixed ImageNet class with an official or FD-post-trained TiTok.

This script is intended for qualitative visualization. It runs on one GPU,
saves every generated image as PNG, and also writes a contact-sheet grid.
Both official generator ``.bin`` files and FD training ``.pt`` checkpoints
are accepted.
"""

import argparse
import math
import os
import random

import numpy as np
from omegaconf import OmegaConf
from PIL import Image
import torch

from frechet_distance.posttrain import clean_state_dict, extract_model_state
from modeling.maskgit import ImageBert, UViTBert
from modeling.titok import TiTok


def load_state(path):
    checkpoint = torch.load(path, map_location="cpu")
    return clean_state_dict(extract_model_state(checkpoint))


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


def build_models(config, generator_ckpt, tokenizer_ckpt, device):
    tokenizer = TiTok(config)
    tokenizer.load_state_dict(load_state(tokenizer_ckpt), strict=True)
    tokenizer.to(device).eval().requires_grad_(False)

    model_type = str(config.model.generator.model_type)
    if model_type == "ViT":
        generator_cls = ImageBert
    elif model_type == "UViT":
        generator_cls = UViTBert
    else:
        raise ValueError(f"Unsupported TiTok generator: {model_type}")

    generator = generator_cls(config)
    generator.load_state_dict(load_state(generator_ckpt), strict=True)
    generator.to(device).eval().requires_grad_(False)
    return tokenizer, generator


def resolve_sampling_args(config, args):
    generator_config = config.model.generator
    guidance_scale = (
        float(generator_config.guidance_scale)
        if args.guidance_scale is None
        else args.guidance_scale
    )
    guidance_decay = (
        str(generator_config.get("guidance_decay", "constant"))
        if args.guidance_decay is None
        else args.guidance_decay
    )
    guidance_scale_pow = (
        float(generator_config.get("guidance_scale_pow", 3.0))
        if args.guidance_scale_pow is None
        else args.guidance_scale_pow
    )
    randomize_temperature = (
        float(generator_config.randomize_temperature)
        if args.randomize_temperature is None
        else args.randomize_temperature
    )
    num_sample_steps = (
        int(generator_config.num_steps)
        if args.num_sample_steps is None
        else args.num_sample_steps
    )
    softmax_temperature_annealing = (
        bool(generator_config.get("softmax_temperature_annealing", False))
        if args.softmax_temperature_annealing is None
        else args.softmax_temperature_annealing
    )
    return {
        "guidance_scale": guidance_scale,
        "guidance_decay": guidance_decay,
        "guidance_scale_pow": guidance_scale_pow,
        "randomize_temperature": randomize_temperature,
        "num_sample_steps": num_sample_steps,
        "softmax_temperature_annealing": softmax_temperature_annealing,
    }


def main(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if args.num_images <= 0 or args.batch_size <= 0:
        raise ValueError("--num-images and --batch-size must be positive")

    config = OmegaConf.load(args.config)
    num_classes = int(config.model.generator.condition_num_classes)
    if not 0 <= args.class_id < num_classes:
        raise ValueError(
            f"--class-id must be between 0 and {num_classes - 1}"
        )

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    tokenizer, generator = build_models(
        config,
        generator_ckpt=args.generator_ckpt,
        tokenizer_ckpt=args.tokenizer_ckpt,
        device=device,
    )
    sampling_args = resolve_sampling_args(config, args)

    os.makedirs(args.output_dir, exist_ok=True)
    saved_images = []
    generated_count = 0

    print(
        "Sampling settings: "
        f"class={args.class_id}, steps={sampling_args['num_sample_steps']}, "
        f"guidance={sampling_args['guidance_scale']}, "
        f"guidance_decay={sampling_args['guidance_decay']}, "
        f"temperature={sampling_args['randomize_temperature']}, "
        f"temperature_annealing="
        f"{sampling_args['softmax_temperature_annealing']}, "
        f"bf16={args.bf16}",
        flush=True,
    )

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
                tokens = generator.generate(
                    condition=labels,
                    **sampling_args,
                )
                images = tokenizer.decode_tokens(
                    tokens.view(tokens.shape[0], -1)
                ).clamp(0.0, 1.0)

            image_arrays = (
                (images.float() * 255.0)
                .round()
                .to(torch.uint8)
                .permute(0, 2, 3, 1)
                .cpu()
                .numpy()
            )
            for image_array in image_arrays:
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
        "Generate fixed-class images with TiTok"
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--generator-ckpt", required=True)
    parser.add_argument("--tokenizer-ckpt", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--class-id", type=int, required=True)
    parser.add_argument("--num-images", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grid-columns", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--guidance-scale", type=float, default=None)
    parser.add_argument(
        "--guidance-decay",
        choices=["constant", "linear", "power-cosine"],
        default=None,
    )
    parser.add_argument("--guidance-scale-pow", type=float, default=None)
    parser.add_argument("--randomize-temperature", type=float, default=None)
    parser.add_argument("--num-sample-steps", type=int, default=None)
    parser.add_argument(
        "--softmax-temperature-annealing",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument(
        "--bf16",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser


if __name__ == "__main__":
    main(build_parser().parse_args())