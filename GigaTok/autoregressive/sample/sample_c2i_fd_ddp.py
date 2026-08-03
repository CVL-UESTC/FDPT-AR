"""Generate flat PNG folders from released or FD-post-trained GigaTok GPTs."""

from __future__ import annotations

import argparse
import math
import os

import numpy as np
from PIL import Image
import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml
from tqdm import tqdm

from autoregressive.models.generate import generate
from autoregressive.models.gpt_1d import GPT_models
from utils.fd_checkpoint import (
    extract_gpt_state,
    extract_tokenizer_state,
    load_state_strict,
    trusted_torch_load,
)
from utils.model_init import load_model_from_config


def _schedule_kwargs(args: argparse.Namespace) -> dict[str, float]:
    if args.cfg_schedule == "step":
        return {"window_start": args.step_start_ratio}
    if args.cfg_schedule == "rectangular":
        return {
            "window_start": args.rectangular_start,
            "window_end": args.rectangular_end,
        }
    if args.cfg_schedule == "triangular":
        return {"peak": args.triangular_peak}
    return {}


def _load_config(args: argparse.Namespace) -> tuple[dict, int, int, int]:
    with open(args.tok_config, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    init_args = config["model"]["init_args"]
    return (
        config,
        int(init_args["num_latent_tokens"]),
        int(init_args["codebook_size"]),
        int(init_args["codebook_embed_dim"]),
    )


def _make_npz(image_dir: str, output_path: str, count: int) -> None:
    first = np.asarray(Image.open(os.path.join(image_dir, "000000.png")).convert("RGB"))
    array = np.empty((count, *first.shape), dtype=np.uint8)
    for index in tqdm(range(count), desc="Building NPZ"):
        path = os.path.join(image_dir, f"{index:06d}.png")
        with Image.open(path) as image:
            array[index] = np.asarray(image.convert("RGB"), dtype=np.uint8)
    np.savez(output_path, arr_0=array)


@torch.inference_mode()
def main(args: argparse.Namespace) -> None:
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

    torch.manual_seed(args.global_seed * world_size + rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    _, num_tokens, codebook_size, codebook_embed_dim = _load_config(args)
    precision = {
        "none": torch.float32,
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
    }[args.precision]

    tokenizer = load_model_from_config(args.tok_config)
    tokenizer_checkpoint = trusted_torch_load(args.vq_ckpt)
    tokenizer_state = extract_tokenizer_state(
        tokenizer_checkpoint, args.vq_weight_key
    )
    load_state_strict(tokenizer, tokenizer_state, "Tokenizer")
    del tokenizer_checkpoint, tokenizer_state
    tokenizer.to(device).eval().requires_grad_(False)

    model = GPT_models[args.gpt_model](
        vocab_size=codebook_size,
        block_size=num_tokens,
        num_classes=args.num_classes,
        cls_token_num=1,
        model_type="c2i",
        rope=args.rope,
        use_adaLN=args.adaLN,
        use_simple_adaLN=args.simple_adaLN,
        use_qk_norm=args.qk_norm,
        use_flash_attn=False,
    ).to(device=device, dtype=precision)
    checkpoint = trusted_torch_load(args.gpt_ckpt)
    state = extract_gpt_state(checkpoint, args.gpt_weight_key)
    load_state_strict(model, state, "GPT")
    del checkpoint, state
    model.eval()

    if rank == 0:
        os.makedirs(args.output_dir, exist_ok=True)
    dist.barrier()
    existing = [name for name in os.listdir(args.output_dir) if name.endswith(".png")]
    if existing and not args.resume_existing:
        raise FileExistsError(
            f"{args.output_dir} already contains PNGs. Use a new directory or "
            "pass --resume-existing to deterministically fill missing files."
        )

    local_batch = args.per_proc_batch_size
    global_batch = local_batch * world_size
    iterations = math.ceil(args.num_samples / global_batch)
    iterator = tqdm(range(iterations), desc="Sampling", disable=rank != 0)

    for iteration in iterator:
        labels = torch.randint(0, args.num_classes, (local_batch,), device=device)
        tokens = generate(
            model,
            labels,
            max_new_tokens=num_tokens,
            cfg_scale=args.cfg_scale,
            cfg_interval=-1,
            cfg_schedule=args.cfg_schedule,
            cfg_schedule_kwargs=_schedule_kwargs(args),
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            sample_logits=True,
        )
        qzshape = [local_batch, codebook_embed_dim, 1, num_tokens]
        with torch.autocast(
            "cuda", enabled=args.precision != "none", dtype=precision
        ):
            images = tokenizer.decode_code(tokens, qzshape)
            if images.shape[-1] != args.image_size_eval:
                images = F.interpolate(
                    images,
                    size=(args.image_size_eval, args.image_size_eval),
                    mode="bicubic",
                    align_corners=False,
                )
        images = (
            torch.clamp(127.5 * images + 128.0, 0, 255)
            .permute(0, 2, 3, 1)
            .cpu()
            .to(torch.uint8)
            .numpy()
        )

        for local_index, image in enumerate(images):
            global_index = iteration * global_batch + local_index * world_size + rank
            if global_index >= args.num_samples:
                continue
            path = os.path.join(args.output_dir, f"{global_index:06d}.png")
            if args.resume_existing and os.path.exists(path):
                continue
            Image.fromarray(image).save(path)

    dist.barrier()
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
        if args.save_npz:
            output_path = args.npz_path or f"{args.output_dir}.npz"
            _make_npz(args.output_dir, output_path, args.num_samples)
            print(f"Saved {output_path}", flush=True)
    dist.barrier()
    dist.destroy_process_group()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("Sample GigaTok checkpoints for FD/FDr evaluation")
    parser.add_argument("--gpt-ckpt", required=True)
    parser.add_argument("--vq-ckpt", required=True)
    parser.add_argument("--tok-config", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--gpt-model", choices=list(GPT_models.keys()), default="GPT-B")
    parser.add_argument("--gpt-weight-key", default="auto")
    parser.add_argument("--vq-weight-key", default="auto")
    parser.add_argument("--rope", action="store_true")
    parser.add_argument("--adaLN", action="store_true")
    parser.add_argument("--simple-adaLN", action="store_true")
    parser.add_argument("--qk-norm", action="store_true")
    parser.add_argument("--num-classes", type=int, default=1000)
    parser.add_argument("--num-samples", type=int, default=50000)
    parser.add_argument("--per-proc-batch-size", type=int, default=8)
    parser.add_argument("--image-size-eval", type=int, default=256)
    parser.add_argument("--precision", choices=["none", "bf16", "fp16"], default="bf16")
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
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--global-seed", type=int, default=0)
    parser.add_argument("--resume-existing", action="store_true")
    parser.add_argument("--save-npz", action="store_true")
    parser.add_argument("--npz-path", default="")
    return parser


if __name__ == "__main__":
    main(build_parser().parse_args())
