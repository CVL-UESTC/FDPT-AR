#!/usr/bin/env python3
"""Check that the downloaded weights and FD reference statistics are present."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


MODEL_FILES = {
    "llamagen": [
        "checkpoints/llamagen/vq_ds16_c2i.pt",
        "checkpoints/llamagen/c2i_B_256.pt",
        "checkpoints/llamagen/c2i_L_256.pt",
    ],
    "titok": [
        "checkpoints/titok/tokenizer_titok_l32.bin",
        "checkpoints/titok/generator_titok_l32.bin",
        "checkpoints/titok/tokenizer_titok_b64.bin",
        "checkpoints/titok/generator_titok_b64.bin",
    ],
    "var": [
        "checkpoints/var/vae_ch160v4096z32.pth",
        "checkpoints/var/var_d16.pth",
        "checkpoints/var/var_d20.pth",
        "checkpoints/var/var_d24.pth",
    ],
    "gigatok": [
        "checkpoints/gigatok/VQ_BL256_e200.pt",
        "checkpoints/gigatok/GPT_B256_e300_VQ_BL.pt",
    ],
}

STATS_FILES = [
    "data/fid_stats/guided_diffusion_stats.npz",
    "data/fid_stats/convnext_in256_t224_stats.npz",
    "data/fid_stats/vit_large_patch14_dinov2_lvd142m_in256_t256_stats.npz",
    "data/fid_stats/vit_large_patch16_224_mae_in256_t224_stats.npz",
    "data/fid_stats/vit_so400m_patch16_siglip_256_v2_webli_in256_t224_stats.npz",
    "data/fid_stats/vit_large_patch14_clip_224_openai_in256_t256_stats.npz",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        choices=["all", *MODEL_FILES],
        default="all",
        help="Model family whose checkpoints should be checked",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    args = parser.parse_args()

    selected = MODEL_FILES if args.model == "all" else {args.model: MODEL_FILES[args.model]}
    required = [path for paths in selected.values() for path in paths] + STATS_FILES
    missing = [path for path in required if not (args.root / path).is_file()]

    if missing:
        print("Missing assets:")
        for path in missing:
            print(f"  - {path}")
        missing_models = any(path.startswith("checkpoints/") for path in missing)
        missing_stats = any(path.startswith("data/fid_stats/") for path in missing)
        print("\nSuggested command(s):")
        if missing_models:
            print(f"  bash scripts/download_assets.sh {args.model}")
        if missing_stats:
            print("  bash scripts/download_assets.sh stats")
        sys.exit(1)

    print(f"Asset check passed for {args.model}: {len(required)} files found.")


if __name__ == "__main__":
    main()
