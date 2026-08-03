"""Generate a flat PNG folder from released or FD-post-trained LlamaGen weights."""

from __future__ import annotations

import argparse
import math
import os

from PIL import Image
import torch
import torch.distributed as dist
from tqdm import tqdm

from autoregressive.models.generate import generate
from autoregressive.models.gpt import GPT_models
from tokenizer.tokenizer_image.vq_model import VQ_models


def _extract_state(checkpoint):
    if not isinstance(checkpoint, dict):
        return checkpoint
    for key in ("model", "module", "state_dict"):
        if key in checkpoint:
            return checkpoint[key]
    return checkpoint


def _clean_state(state):
    cleaned = {}
    for key, value in state.items():
        for prefix in ("module.", "_orig_mod."):
            if key.startswith(prefix):
                key = key[len(prefix) :]
        cleaned[key] = value
    return cleaned


@torch.inference_mode()
def main(args):
    if "RANK" not in os.environ:
        raise RuntimeError(
            "Launch with torchrun, including for one GPU: "
            "torchrun --standalone --nproc_per_node=1 ..."
        )

    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    torch.manual_seed(args.seed * world_size + rank)

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    precision = {
        "none": torch.float32,
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
    }[args.precision]

    vq = VQ_models[args.vq_model](
        codebook_size=args.codebook_size,
        codebook_embed_dim=args.codebook_embed_dim,
    ).to(device)
    vq_state = _clean_state(
        _extract_state(torch.load(args.vq_ckpt, map_location="cpu"))
    )
    vq.load_state_dict(vq_state, strict=True)
    vq.eval().requires_grad_(False)

    latent_size = args.image_size // args.downsample_size
    gpt = GPT_models[args.gpt_model](
        vocab_size=args.codebook_size,
        block_size=latent_size**2,
        num_classes=args.num_classes,
        cls_token_num=1,
        model_type="c2i",
    ).to(device=device, dtype=precision)
    gpt_state = _clean_state(
        _extract_state(torch.load(args.gpt_ckpt, map_location="cpu"))
    )
    missing, unexpected = gpt.load_state_dict(gpt_state, strict=False)
    allowed_missing = {"freqs_cis"}
    actual_missing = [key for key in missing if key not in allowed_missing]
    if actual_missing or unexpected:
        raise RuntimeError(
            f"LlamaGen checkpoint mismatch: missing={actual_missing}, "
            f"unexpected={unexpected}"
        )
    gpt.eval().requires_grad_(False)

    if rank == 0:
        os.makedirs(args.output_dir, exist_ok=True)
    dist.barrier()
    if not args.resume_existing:
        existing = [
            name for name in os.listdir(args.output_dir) if name.endswith(".png")
        ]
        if existing:
            raise FileExistsError(
                f"{args.output_dir} already contains PNGs; use a new directory "
                "or pass --resume-existing"
            )

    local_batch = args.per_proc_batch_size
    global_batch = local_batch * world_size
    iterations = math.ceil(args.num_samples / global_batch)
    iterator = tqdm(range(iterations), desc="Sampling", disable=rank != 0)

    for iteration in iterator:
        labels = torch.randint(
            0, args.num_classes, (local_batch,), device=device
        )
        tokens = generate(
            gpt,
            labels,
            latent_size**2,
            cfg_scale=args.cfg_scale,
            cfg_interval=-1,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            sample_logits=True,
        )
        qzshape = [local_batch, args.codebook_embed_dim, latent_size, latent_size]
        with torch.autocast(
            "cuda", enabled=args.precision != "none", dtype=precision
        ):
            images = vq.decode_code(tokens, qzshape)
        images = (
            torch.clamp(127.5 * images + 128.0, 0, 255)
            .permute(0, 2, 3, 1)
            .cpu()
            .to(torch.uint8)
            .numpy()
        )

        for local_index, image in enumerate(images):
            index = iteration * global_batch + local_index * world_size + rank
            if index >= args.num_samples:
                continue
            path = os.path.join(args.output_dir, f"{index:06d}.png")
            if args.resume_existing and os.path.exists(path):
                continue
            Image.fromarray(image).save(path)

    dist.barrier()
    if rank == 0:
        missing_files = [
            index
            for index in range(args.num_samples)
            if not os.path.exists(
                os.path.join(args.output_dir, f"{index:06d}.png")
            )
        ]
        if missing_files:
            raise RuntimeError(
                f"Sampling ended with {len(missing_files)} missing images; "
                f"first={missing_files[:10]}"
            )
        print(f"Saved {args.num_samples} PNGs to {args.output_dir}", flush=True)
    dist.barrier()
    dist.destroy_process_group()


def build_parser():
    parser = argparse.ArgumentParser("Sample LlamaGen for FD/FDr evaluation")
    parser.add_argument("--gpt-ckpt", required=True)
    parser.add_argument("--vq-ckpt", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--gpt-model", choices=list(GPT_models.keys()), default="GPT-B"
    )
    parser.add_argument("--vq-model", choices=list(VQ_models.keys()), default="VQ-16")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--downsample-size", type=int, default=16)
    parser.add_argument("--codebook-size", type=int, default=16384)
    parser.add_argument("--codebook-embed-dim", type=int, default=8)
    parser.add_argument("--num-classes", type=int, default=1000)
    parser.add_argument("--num-samples", type=int, default=50000)
    parser.add_argument("--per-proc-batch-size", type=int, default=8)
    parser.add_argument("--cfg-scale", type=float, default=2.0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--precision", choices=["none", "bf16", "fp16"], default="bf16")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume-existing", action="store_true")
    return parser


if __name__ == "__main__":
    main(build_parser().parse_args())
