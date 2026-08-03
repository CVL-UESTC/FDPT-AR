"""FD-Loss post-training for TiTok's released masked-token generator.

The tokenizer and all representation networks are frozen.  The official hard
iterative MaskGIT rollout is recorded, replayed with the original CFG schedule,
and connected to the frozen TiTok decoder by a straight-through VQ estimator.
Only generator parameters are updated.
"""

import argparse
import os
import random
import time

import numpy as np
from omegaconf import OmegaConf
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
from modeling.fd_replay import (
    choose_replay_steps,
    replay_maskgit_logits,
    sample_hard_maskgit,
    straight_through_titok_decode,
)
from modeling.maskgit import ImageBert, UViTBert
from modeling.titok import TiTok


def build_models(config, args, device):
    tokenizer = TiTok(config)
    tokenizer_state = torch.load(args.tokenizer_ckpt, map_location="cpu")
    tokenizer.load_state_dict(
        clean_state_dict(extract_model_state(tokenizer_state)), strict=True
    )
    if tokenizer.quantize_mode != "vq":
        raise ValueError("FD straight-through post-training requires a discrete TiTok VQ tokenizer")
    tokenizer.to(device).eval().requires_grad_(False)

    model_type = config.model.generator.model_type
    generator_cls = ImageBert if model_type == "ViT" else UViTBert if model_type == "UViT" else None
    if generator_cls is None:
        raise ValueError(f"Unsupported TiTok generator type: {model_type}")
    generator = generator_cls(config).to(device)
    return tokenizer, generator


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

    config = OmegaConf.load(args.config)
    args.image_size = int(config.dataset.preprocessing.crop_size)
    args.guidance_scale = (
        float(config.model.generator.guidance_scale)
        if args.guidance_scale is None
        else args.guidance_scale
    )
    args.guidance_decay = args.guidance_decay or str(
        config.model.generator.get("guidance_decay", "constant")
    )
    args.guidance_scale_pow = (
        float(config.model.generator.get("guidance_scale_pow", 3.0))
        if args.guidance_scale_pow is None
        else args.guidance_scale_pow
    )
    args.randomize_temperature = (
        float(config.model.generator.randomize_temperature)
        if args.randomize_temperature is None
        else args.randomize_temperature
    )
    args.num_sample_steps = (
        int(config.model.generator.num_steps)
        if args.num_sample_steps <= 0
        else args.num_sample_steps
    )

    global_batch = args.per_proc_batch_size * world_size
    if not 0.0 <= args.fd_ema_beta <= 1.0:
        raise ValueError("--fd-ema-beta must be in [0, 1]")
    rank0_print(
        rank,
        f"[FD EMA] beta={args.fd_ema_beta:.12f} global_batch={global_batch}",
    )

    tokenizer, model = build_models(config, args, device)
    source_path = args.resume if args.resume else args.generator_ckpt
    source = torch.load(source_path, map_location="cpu")
    model.load_state_dict(
        clean_state_dict(extract_model_state(source)), strict=True
    )
    model.eval()
    torch.cuda.synchronize(device)
    rank0_print(rank, "[DEBUG] generator loading passed")

    if world_size > 1:
        rank0_print(rank, "[DEBUG] entering DDP construction")

        model = DDP(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            broadcast_buffers=False,
            init_sync=False,
            bucket_cap_mb=1,
            gradient_as_bucket_view=True,
        )

        torch.cuda.synchronize(device)
        rank0_print(rank, "[DEBUG] DDP construction passed")

    model.eval()

    rank0_print(rank, "[DEBUG] entering build_judges")
    judges = build_judges(args, device, rank)
    torch.cuda.synchronize(device)
    rank0_print(rank, "[DEBUG] build_judges passed")
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0
    )
    scaler = torch.cuda.amp.GradScaler(enabled=args.mixed_precision == "fp16")
    sampling_rng = torch.Generator(device=device).manual_seed(seed + 23456)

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
    num_classes = int(config.model.generator.condition_num_classes)
    for step in range(start_step, args.max_steps):
        lr = set_learning_rate(optimizer, step, args)
        if args.balanced_label_stream:
            global_start = step * global_batch + rank * args.per_proc_batch_size
            labels = (
                torch.arange(args.per_proc_batch_size, device=device) + global_start
            ) % num_classes
        else:
            labels = torch.randint(
                0,
                num_classes,
                (args.per_proc_batch_size,),
                device=device,
            )

        with torch.autocast(
            "cuda", enabled=args.mixed_precision != "none", dtype=args.autocast_dtype
        ):
            final_tokens, states, accepted_masks = sample_hard_maskgit(
                model,
                labels,
                guidance_scale=args.guidance_scale,
                guidance_decay=args.guidance_decay,
                guidance_scale_pow=args.guidance_scale_pow,
                randomize_temperature=args.randomize_temperature,
                softmax_temperature_annealing=args.softmax_temperature_annealing,
                num_sample_steps=args.num_sample_steps,
                rng=sampling_rng,
            )

        replay_steps = choose_replay_steps(
            args.num_sample_steps, args.replay_max_steps, step
        )
        optimizer.zero_grad(set_to_none=True)
        model.eval()
        with torch.autocast(
            "cuda", enabled=args.mixed_precision != "none", dtype=args.autocast_dtype
        ):
            replay_logits = replay_maskgit_logits(
                model,
                states,
                labels,
                replay_steps,
                guidance_scale=args.guidance_scale,
                guidance_decay=args.guidance_decay,
                guidance_scale_pow=args.guidance_scale_pow,
                softmax_temperature_annealing=args.softmax_temperature_annealing,
            )
            generated = straight_through_titok_decode(
                replay_logits,
                final_tokens,
                accepted_masks,
                replay_steps,
                tokenizer,
                surrogate_topk=args.st_topk,
                tau=args.st_tau,
            )
            generated_01 = generated.clamp(0.0, 1.0)
            if args.match_png_quantization:
                generated_8bit = (
                    (generated_01 * 255.0).round().clamp(0.0, 255.0) / 255.0
                )
                generated_01 = generated_01 + (
                    generated_8bit - generated_01
                ).detach()

        loss, combined, raw_fds, all_features = compute_fd_step(
            generated_01, judges, args, world_size
        )
        scaler.scale(loss).backward()
        if args.mixed_precision == "fp16":
            scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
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
            raw = unwrap_model(model)
            head = raw.model.lm_head if hasattr(raw, "model") else raw.lm_head
            grad = head.weight.grad
            if grad is None or not torch.isfinite(grad).all() or grad.abs().sum() == 0:
                raise RuntimeError("FD gradient did not reach the TiTok generator LM head")
            with torch.no_grad(), torch.autocast(
                "cuda", enabled=args.mixed_precision != "none", dtype=args.autocast_dtype
            ):
                hard = tokenizer.decode_tokens(final_tokens)
                max_error = (hard - generated.detach()).abs().max()
            if world_size > 1:
                dist.all_reduce(max_error, op=dist.ReduceOp.MAX)
            rank0_print(rank, f"ST vs hard TiTok decode max error: {max_error.item():.3e}")
            if max_error.item() > 2e-5:
                raise RuntimeError("ST forward is not identical to hard TiTok decode")
            if any(parameter.grad is not None for parameter in tokenizer.parameters()):
                raise RuntimeError("Frozen TiTok tokenizer unexpectedly received gradients")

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
                f"replay={len(replay_steps)}/{args.num_sample_steps} "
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
                        "generator": "TiTok-MaskGIT",
                        "config_path": args.config,
                        "sampling_rng_state": sampling_rng.get_state().cpu(),
                    },
                )
            if world_size > 1:
                dist.barrier()

    if world_size > 1:
        dist.destroy_process_group()


def build_parser():
    parser = argparse.ArgumentParser("TiTok MaskGIT FD-Loss post-training")
    parser.add_argument("--config", required=True)
    parser.add_argument("--generator-ckpt", required=True)
    parser.add_argument("--tokenizer-ckpt", required=True)
    parser.add_argument("--resume", default="")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--guidance-scale", type=float, default=None)
    parser.add_argument(
        "--guidance-decay", choices=["constant", "linear", "power-cosine"], default=None
    )
    parser.add_argument("--guidance-scale-pow", type=float, default=None)
    parser.add_argument("--randomize-temperature", type=float, default=None)
    parser.add_argument("--num-sample-steps", type=int, default=0)
    parser.add_argument(
        "--softmax-temperature-annealing",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--replay-max-steps",
        type=int,
        default=0,
        help="0 replays every mask step; use 8/16 only for long 64-step TiTok-S-128",
    )
    parser.add_argument(
        "--balanced-label-stream",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Cycle through ImageNet classes to reduce class-mixture noise at small batch sizes",
    )
    parser.add_argument(
        "--match-png-quantization",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use an STE whose forward matches 8-bit PNG warm-start/evaluation images",
    )
    add_fd_arguments(parser)
    return parser


if __name__ == "__main__":
    main(build_parser().parse_args())
