"""FD-Loss post-training for class-conditional VAR.

This is a separate post-training entrypoint.  It starts from the released VAR
and VQVAE checkpoints, keeps the original hard next-scale rollout unchanged,
freezes the VQVAE and representation models, and updates only VAR parameters
through teacher-forced straight-through replay.
"""

import argparse
import os
import random
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from frechet_distance.posttrain import (
    add_fd_arguments,
    build_judges,
    clean_state_dict,
    compute_fd_step,
    distributed_info,
    extract_model_state,
    print_initial_fds,
    rank0_print,
    restore_queue_states,
    save_checkpoint,
    set_learning_rate,
    unwrap_model,
    update_fd_queues,
    warm_start_fd_queues,
)
from models import build_vae_var
from models.fd_replay import (
    replay_cfg_logits,
    sample_hard_multiscale,
    straight_through_decode,
)


def build_models(args, device):
    patch_nums = tuple(int(x) for x in args.patch_nums.replace("-", "_").split("_"))
    vae, var = build_vae_var(
        V=args.codebook_size,
        Cvae=args.codebook_embed_dim,
        ch=args.vae_channels,
        share_quant_resi=args.share_quant_resi,
        device=device,
        patch_nums=patch_nums,
        num_classes=args.num_classes,
        depth=args.depth,
        shared_aln=args.shared_aln,
        attn_l2_norm=args.attn_l2_norm,
        flash_if_available=args.fuse,
        fused_if_available=args.fuse,
        init_adaln=0.5,
        init_adaln_gamma=1e-5,
        init_head=0.02,
        init_std=-1,
    )
    vae_state = torch.load(args.vae_ckpt, map_location="cpu")
    vae.load_state_dict(clean_state_dict(extract_model_state(vae_state)), strict=True)
    vae.eval().requires_grad_(False)
    return vae, var


def main(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for FD-Loss post-training")
    rank, world_size, local_rank, device = distributed_info()
    seed = args.global_seed * world_size + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    args.autocast_dtype = {
        "none": torch.float32,
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
    }[args.mixed_precision]

    vae, model = build_models(args, device)
    source_path = args.resume if args.resume else args.var_ckpt
    source = torch.load(source_path, map_location="cpu")
    state = clean_state_dict(extract_model_state(source))
    model.load_state_dict(state, strict=True)
    model.cond_drop_rate = 0.0
    model.eval()
    rank0_print(rank, f"Loaded VAR from {source_path}")

    if world_size > 1:
        model = DDP(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            broadcast_buffers=False,
        )
    model.eval()

    judges = build_judges(args, device, rank)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0
    )
    scaler = torch.cuda.amp.GradScaler(enabled=args.mixed_precision == "fp16")
    sampling_rng = torch.Generator(device=device)
    sampling_rng.manual_seed(seed + 12345)

    start_step = 0
    queues_restored = False
    if args.resume:
        if "optimizer" in source:
            optimizer.load_state_dict(source["optimizer"])
        queues_restored = restore_queue_states(source, judges)
        start_step = int(source.get("step", 0))
        if "sampling_rng_state" in source:
            sampling_rng.set_state(source["sampling_rng_state"].cpu())
        rank0_print(rank, f"Resuming at step {start_step}")

    if not queues_restored:
        if not args.fd_init_image_dir:
            raise ValueError("--fd-init-image-dir is required for a fresh run")
        warm_start_fd_queues(args, judges, device, rank, world_size)
    elif world_size > 1:
        dist.barrier()
    print_initial_fds(judges, rank)
    del source

    os.makedirs(args.results_dir, exist_ok=True)
    start_time = time.time()
    for step in range(start_step, args.max_steps):
        lr = set_learning_rate(optimizer, step, args)
        labels = torch.randint(
            0, args.num_classes, (args.per_proc_batch_size,), device=device
        )

        with torch.autocast(
            "cuda",
            enabled=args.mixed_precision != "none",
            dtype=args.autocast_dtype,
        ):
            sampled_scales = sample_hard_multiscale(
                model,
                labels,
                cfg=args.cfg_scale,
                top_k=args.sample_top_k,
                top_p=args.sample_top_p,
                rng=sampling_rng,
            )

        model.eval()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            "cuda",
            enabled=args.mixed_precision != "none",
            dtype=args.autocast_dtype,
        ):
            logits = replay_cfg_logits(model, sampled_scales, labels, cfg=args.cfg_scale)
            generated = straight_through_decode(
                logits,
                sampled_scales,
                vae,
                surrogate_topk=args.st_topk,
                tau=args.st_tau,
            )
            generated_01 = generated * 0.5 + 0.5

        loss, combined, raw_fds, all_features = compute_fd_step(
            generated_01, judges, args, world_size
        )
        scaler.scale(loss).backward()
        if args.mixed_precision == "fp16":
            scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), args.max_grad_norm
        )

        finite = torch.tensor(
            [int(torch.isfinite(grad_norm).item())], device=device, dtype=torch.int32
        )
        if world_size > 1:
            dist.all_reduce(finite, op=dist.ReduceOp.MIN)
        if finite.item() == 1:
            scaler.step(optimizer)
            scaler.update()
            update_fd_queues(judges, all_features)
        else:
            optimizer.zero_grad(set_to_none=True)
            scaler.update()
            rank0_print(rank, f"Step {step + 1}: non-finite gradient; update skipped")

        if step == start_step:
            grad = unwrap_model(model).head.weight.grad
            if grad is None or not torch.isfinite(grad).all() or grad.abs().sum() == 0:
                raise RuntimeError("FD gradient did not reach VAR head.weight")
            with torch.no_grad(), torch.autocast(
                "cuda",
                enabled=args.mixed_precision != "none",
                dtype=args.autocast_dtype,
            ):
                hard = vae.idxBl_to_img(
                    sampled_scales, same_shape=True, last_one=True
                )
                max_error = (hard - generated.detach()).abs().max()
            if world_size > 1:
                dist.all_reduce(max_error, op=dist.ReduceOp.MAX)
            rank0_print(rank, f"ST vs hard VAR decode max error: {max_error.item():.3e}")
            if max_error.item() > 2e-5:
                raise RuntimeError("ST forward is not identical to hard VAR VQVAE decode")
            if any(parameter.grad is not None for parameter in vae.parameters()):
                raise RuntimeError("Frozen VAR VQVAE unexpectedly received gradients")
            for judge in judges:
                if any(parameter.grad is not None for parameter in judge["model"].parameters()):
                    raise RuntimeError(f"Frozen judge {judge['name']} received gradients")

        current_step = step + 1
        if current_step % args.log_every == 0 or current_step == start_step + 1:
            fd_text = " ".join(
                f"fd/{judge['name']}={value.item():.6f}"
                for judge, value in zip(judges, raw_fds)
            )
            seconds = (time.time() - start_time) / (current_step - start_step)
            rank0_print(
                rank,
                f"step={current_step:07d} {fd_text} norm_sum={combined.item():.6f} "
                f"grad={float(grad_norm):.4f} lr={lr:.3e} sec/step={seconds:.2f}",
            )

        if current_step % args.ckpt_every == 0 or current_step == args.max_steps:
            if rank == 0:
                save_checkpoint(
                    os.path.join(args.results_dir, f"{current_step:07d}.pt"),
                    model,
                    optimizer,
                    judges,
                    current_step,
                    args,
                    extra={
                        "generator": "VAR",
                        "sampling_rng_state": sampling_rng.get_state().cpu(),
                    },
                )
            if world_size > 1:
                dist.barrier()

    if world_size > 1:
        dist.destroy_process_group()


def build_parser():
    parser = argparse.ArgumentParser("VAR FD-Loss post-training")
    parser.add_argument("--var-ckpt", required=True)
    parser.add_argument("--vae-ckpt", required=True)
    parser.add_argument("--resume", default="")
    parser.add_argument("--depth", type=int, default=16)
    parser.add_argument("--patch-nums", default="1_2_3_4_5_6_8_10_13_16")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--num-classes", type=int, default=1000)
    parser.add_argument("--codebook-size", type=int, default=4096)
    parser.add_argument("--codebook-embed-dim", type=int, default=32)
    parser.add_argument("--vae-channels", type=int, default=160)
    parser.add_argument("--share-quant-resi", type=int, default=4)
    parser.add_argument("--shared-aln", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--attn-l2-norm", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fuse", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--cfg-scale", type=float, default=1.5)
    parser.add_argument("--sample-top-k", type=int, default=900)
    parser.add_argument("--sample-top-p", type=float, default=0.96)
    add_fd_arguments(parser)
    return parser


if __name__ == "__main__":
    main(build_parser().parse_args())
