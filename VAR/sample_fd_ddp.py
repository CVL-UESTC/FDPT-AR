"""Distributed 50k sampling for official or FD-post-trained VAR checkpoints."""

import argparse
import math
import os

from PIL import Image
import torch
import torch.distributed as dist

from frechet_distance.posttrain import clean_state_dict, extract_model_state
from models import build_vae_var
from models.fd_replay import sample_hard_multiscale


def main(args):
    dist.init_process_group("nccl")
    rank, world_size = dist.get_rank(), dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    torch.manual_seed(args.seed + rank)
    rng = torch.Generator(device=device).manual_seed(args.seed + rank)

    patch_nums = tuple(int(x) for x in args.patch_nums.replace("-", "_").split("_"))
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
    vae.load_state_dict(
        clean_state_dict(extract_model_state(torch.load(args.vae_ckpt, map_location="cpu"))),
        strict=True,
    )
    var.load_state_dict(
        clean_state_dict(extract_model_state(torch.load(args.var_ckpt, map_location="cpu"))),
        strict=True,
    )
    vae.eval().requires_grad_(False)
    var.eval().requires_grad_(False)

    if rank == 0:
        os.makedirs(args.output_dir, exist_ok=True)
    dist.barrier()

    existing = [name for name in os.listdir(args.output_dir) if name.endswith(".png")]
    if existing and not args.resume_existing:
        raise FileExistsError(
            f"{args.output_dir} already contains PNGs. Use a new directory or "
            "pass --resume-existing to fill missing files."
        )

    global_batch = args.per_proc_batch_size * world_size
    iterations = math.ceil(args.num_samples / global_batch)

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
                scales = sample_hard_multiscale(
                    var,
                    labels,
                    cfg=args.cfg_scale,
                    top_k=args.top_k,
                    top_p=args.top_p,
                    rng=rng,
                )
                images = vae.idxBl_to_img(scales, same_shape=True, last_one=True)
                images = ((images + 1.0) * 0.5).clamp(0.0, 1.0)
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
    dist.destroy_process_group()


def build_parser():
    parser = argparse.ArgumentParser("Sample VAR for FD/FDr evaluation")
    parser.add_argument("--var-ckpt", required=True)
    parser.add_argument("--vae-ckpt", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--depth", type=int, default=16)
    parser.add_argument("--patch-nums", default="1_2_3_4_5_6_8_10_13_16")
    parser.add_argument("--shared-aln", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--fuse", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--cfg-scale", type=float, default=1.5)
    parser.add_argument("--top-k", type=int, default=900)
    parser.add_argument("--top-p", type=float, default=0.96)
    parser.add_argument("--num-samples", type=int, default=50000)
    parser.add_argument("--per-proc-batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--resume-existing", action="store_true")
    return parser


if __name__ == "__main__":
    main(build_parser().parse_args())
