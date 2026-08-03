"""Distributed 50k sampling for official or FD-post-trained TiTok checkpoints."""

import argparse
import math
import os

from omegaconf import OmegaConf
from PIL import Image
import torch
import torch.distributed as dist

from frechet_distance.posttrain import clean_state_dict, extract_model_state
from modeling.maskgit import ImageBert, UViTBert
from modeling.titok import TiTok


def main(args):
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    dist.init_process_group(
        backend="nccl",
        device_id=device,
    )

    rank = dist.get_rank()
    world_size = dist.get_world_size()
    torch.manual_seed(args.seed + rank)
    config = OmegaConf.load(args.config)

    tokenizer = TiTok(config).to(device)
    tokenizer.load_state_dict(
        clean_state_dict(extract_model_state(torch.load(args.tokenizer_ckpt, map_location="cpu"))),
        strict=True,
    )
    if config.model.generator.model_type == "ViT":
        generator_cls = ImageBert
    elif config.model.generator.model_type == "UViT":
        generator_cls = UViTBert
    else:
        raise ValueError(f"Unsupported TiTok generator: {config.model.generator.model_type}")
    generator = generator_cls(config).to(device)
    generator.load_state_dict(
        clean_state_dict(extract_model_state(torch.load(args.generator_ckpt, map_location="cpu"))),
        strict=True,
    )
    tokenizer.eval().requires_grad_(False)
    generator.eval().requires_grad_(False)

    if rank == 0:
        os.makedirs(args.output_dir, exist_ok=True)
    dist.barrier(device_ids=[local_rank])
    existing = [name for name in os.listdir(args.output_dir) if name.endswith(".png")]
    if existing and not args.resume_existing:
        raise FileExistsError(
            f"{args.output_dir} already contains PNGs. Use a new directory or "
            "pass --resume-existing to fill missing files."
        )

    global_batch = args.per_proc_batch_size * world_size
    iterations = math.ceil(args.num_samples / global_batch)

    guidance_scale = float(config.model.generator.guidance_scale)
    guidance_decay = str(config.model.generator.get("guidance_decay", "constant"))
    guidance_scale_pow = float(config.model.generator.get("guidance_scale_pow", 3.0))
    randomize_temperature = float(config.model.generator.randomize_temperature)
    num_steps = int(config.model.generator.num_steps)

    with torch.inference_mode():
        for iteration in range(iterations):
            start = iteration * global_batch + rank * args.per_proc_batch_size
            indices = torch.arange(
                start,
                start + args.per_proc_batch_size,
                device=device,
                dtype=torch.long,
            )
            labels = indices.remainder(1000)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.bf16):
                tokens = generator.generate(
                    condition=labels,
                    guidance_scale=guidance_scale,
                    guidance_decay=guidance_decay,
                    guidance_scale_pow=guidance_scale_pow,
                    randomize_temperature=randomize_temperature,
                    softmax_temperature_annealing=args.softmax_temperature_annealing,
                    num_sample_steps=num_steps,
                )
                images = tokenizer.decode_tokens(tokens).clamp(0.0, 1.0)
            images = (images * 255.0).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
            for offset, image in enumerate(images):
                index = start + offset
                if index >= args.num_samples:
                    continue
                path = os.path.join(args.output_dir, f"{index:06d}.png")
                if args.resume_existing and os.path.exists(path):
                    continue
                Image.fromarray(image).save(path)
            if rank == 0 and (iteration % 20 == 0 or iteration + 1 == iterations):
                sampled = min((iteration + 1) * global_batch, args.num_samples)
                print(f"sampled {sampled}/{args.num_samples}", flush=True)

    dist.barrier(device_ids=[local_rank])
    if rank == 0:
        missing = [
            index
            for index in range(args.num_samples)
            if not os.path.exists(os.path.join(args.output_dir, f"{index:06d}.png"))
        ]
        if missing:
            raise RuntimeError(
                f"Sampling finished with {len(missing)} missing PNGs; first={missing[:10]}"
            )
        print(f"Saved {args.num_samples} PNGs to {args.output_dir}", flush=True)
    dist.destroy_process_group()


def build_parser():
    parser = argparse.ArgumentParser("Sample TiTok for FD/FDr evaluation")
    parser.add_argument("--config", required=True)
    parser.add_argument("--generator-ckpt", required=True)
    parser.add_argument("--tokenizer-ckpt", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--num-samples", type=int, default=50000)
    parser.add_argument("--per-proc-batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--resume-existing", action="store_true")
    parser.add_argument(
        "--softmax-temperature-annealing",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser


if __name__ == "__main__":
    main(build_parser().parse_args())
