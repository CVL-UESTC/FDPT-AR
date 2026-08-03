"""Generate a fixed ImageNet class with an official or FD-post-trained GigaTok.

This script runs on one GPU, saves every generated image as PNG, and writes a
contact-sheet grid. It supports the official GigaTok checkpoints and common
FD-post-training checkpoint wrappers.
"""

import argparse
import math
import os
import random
import socket

import numpy as np
from PIL import Image
import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml

from autoregressive.models.generate import generate
from autoregressive.models.gpt_1d import GPT_models
from utils.model_init import load_model_from_config


def init_single_process_group():
    """GigaTok generate() calls dist.get_rank(), even for one-GPU inference."""
    if dist.is_initialized():
        return False

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    dist.init_process_group(
        backend="nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=0,
        world_size=1,
    )
    return True


def is_state_dict(value):
    return (
        isinstance(value, dict)
        and len(value) > 0
        and all(isinstance(key, str) for key in value)
        and all(torch.is_tensor(item) for item in value.values())
    )


def extract_state_dict(checkpoint, weight_key, candidate_keys, description):
    if weight_key:
        value = checkpoint
        for part in weight_key.split("."):
            if not isinstance(value, dict) or part not in value:
                raise KeyError(
                    f"{description} checkpoint has no key path '{weight_key}'"
                )
            value = value[part]
        if not is_state_dict(value):
            raise TypeError(
                f"'{weight_key}' in {description} checkpoint is not a state dict"
            )
        return value

    if is_state_dict(checkpoint):
        return checkpoint

    if isinstance(checkpoint, dict):
        for key in candidate_keys:
            value = checkpoint.get(key)
            if is_state_dict(value):
                print(
                    f"Using {description} checkpoint key: {key}",
                    flush=True,
                )
                return value

    available = list(checkpoint) if isinstance(checkpoint, dict) else []
    raise KeyError(
        f"Could not find {description} weights. "
        f"Available top-level keys: {available}. "
        f"Use the corresponding --{description}-weight-key argument."
    )


def clean_state_dict(state_dict):
    cleaned = {}
    for key, value in state_dict.items():
        while key.startswith("module."):
            key = key[len("module.") :]
        cleaned[key] = value
    return cleaned


def load_weights(
    model,
    path,
    weight_key,
    candidate_keys,
    description,
    strict,
):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state_dict = extract_state_dict(
        checkpoint,
        weight_key,
        candidate_keys,
        description,
    )
    state_dict = clean_state_dict(state_dict)
    incompatible = model.load_state_dict(state_dict, strict=strict)
    del checkpoint, state_dict

    if not strict:
        missing = list(incompatible.missing_keys)
        unexpected = list(incompatible.unexpected_keys)
        if missing:
            print(f"{description} missing keys: {missing}", flush=True)
        if unexpected:
            print(f"{description} unexpected keys: {unexpected}", flush=True)
    print(f"Loaded {description} weights from {path}", flush=True)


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
    if not 0 <= args.class_id < args.num_classes:
        raise ValueError(
            f"--class-id must be between 0 and {args.num_classes - 1}"
        )
    if args.num_images <= 0 or args.batch_size <= 0:
        raise ValueError("--num-images and --batch-size must be positive")

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    process_group_created = init_single_process_group()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    with open(args.tok_config, "r", encoding="utf-8") as file:
        tok_config = yaml.safe_load(file)

    init_args = tok_config["model"]["init_args"]
    num_tokens = (
        init_args["num_latent_tokens"]
        if args.num_tokens is None
        else args.num_tokens
    )
    codebook_size = init_args["codebook_size"]
    codebook_embed_dim = init_args["codebook_embed_dim"]

    tokenizer = load_model_from_config(args.tok_config)
    load_weights(
        tokenizer,
        args.vq_ckpt,
        args.vq_weight_key,
        ("ema", "model", "state_dict", "module"),
        "vq",
        strict=True,
    )
    tokenizer.to(device).eval().requires_grad_(False)

    precision = {
        "none": torch.float32,
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
    }[args.precision]
    gpt = GPT_models[args.gpt_model](
        vocab_size=codebook_size,
        block_size=num_tokens,
        num_classes=args.num_classes,
        cls_token_num=1,
        model_type="c2i",
        rope=args.rope,
        use_adaLN=args.adaLN,
        use_simple_adaLN=args.simple_adaLN,
        use_qk_norm=args.qk_norm,
        use_flash_attn=args.flash_attn,
    ).to(device=device, dtype=precision)
    load_weights(
        gpt,
        args.gpt_ckpt,
        args.gpt_weight_key,
        ("model", "module", "state_dict", "generator", "gpt", "ema"),
        "gpt",
        strict=False,
    )
    gpt.eval().requires_grad_(False)

    os.makedirs(args.output_dir, exist_ok=True)
    saved_images = []
    generated_count = 0
    cfg_schedule_kwargs = {}
    if args.cfg_schedule == "step":
        cfg_schedule_kwargs = {
            "window_start": args.step_window_start,
        }

    with torch.inference_mode():
        while generated_count < args.num_images:
            current_batch = min(
                args.batch_size,
                args.num_images - generated_count,
            )
            labels = torch.full(
                (current_batch,),
                args.class_id,
                device=device,
                dtype=torch.long,
            )
            token_indices = generate(
                gpt,
                labels,
                num_tokens,
                cfg_scale=args.cfg_scale,
                cfg_interval=args.cfg_interval,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                sample_logits=True,
                cfg_schedule=args.cfg_schedule,
                cfg_schedule_kwargs=cfg_schedule_kwargs,
            )
            qzshape = [
                current_batch,
                codebook_embed_dim,
                1,
                num_tokens,
            ]
            samples = tokenizer.decode_code(token_indices, qzshape)

            if args.image_size_eval != args.image_size:
                samples = F.interpolate(
                    samples,
                    size=(args.image_size_eval, args.image_size_eval),
                    mode="bicubic",
                    align_corners=False,
                )

            arrays = (
                torch.clamp(127.5 * samples + 128.0, 0, 255)
                .permute(0, 2, 3, 1)
                .to("cpu", dtype=torch.uint8)
                .numpy()
            )
            for array in arrays:
                image = Image.fromarray(array, mode="RGB")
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

    if process_group_created and dist.is_initialized():
        dist.destroy_process_group()


def build_parser():
    parser = argparse.ArgumentParser(
        "Generate fixed-class images with GigaTok"
    )
    parser.add_argument("--gpt-ckpt", required=True)
    parser.add_argument("--vq-ckpt", required=True)
    parser.add_argument("--tok-config", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--gpt-model",
        choices=list(GPT_models.keys()),
        default="GPT-B",
    )
    parser.add_argument("--gpt-weight-key", default=None)
    parser.add_argument("--vq-weight-key", default=None)
    parser.add_argument("--class-id", type=int, required=True)
    parser.add_argument("--num-classes", type=int, default=1000)
    parser.add_argument("--num-images", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grid-columns", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--image-size-eval", type=int, default=256)
    parser.add_argument("--num-tokens", type=int, default=None)
    parser.add_argument("--precision", choices=("none", "bf16", "fp16"), default="bf16")
    parser.add_argument("--cfg-scale", type=float, default=2.0)
    parser.add_argument(
        "--cfg-schedule",
        choices=(
            "constant",
            "linear",
            "linear_re",
            "step",
            "rectangular",
            "triangular",
            "cosine",
        ),
        default="constant",
    )
    parser.add_argument("--cfg-interval", type=float, default=-1)
    parser.add_argument("--step-window-start", type=float, default=0.18)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--rope", action="store_true")
    parser.add_argument("--adaLN", action="store_true")
    parser.add_argument("--simple-adaLN", action="store_true")
    parser.add_argument("--qk-norm", action="store_true")
    parser.add_argument("--flash-attn", action="store_true")
    return parser


if __name__ == "__main__":
    main(build_parser().parse_args())