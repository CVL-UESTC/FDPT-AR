# Reference statistics

Run `bash scripts/download_assets.sh stats` from the repository root. It
downloads the released FD-Loss statistics bundle and extracts the `.npz` files
required for FD-SIM training and FDr6 evaluation into this directory.

The training recipes require:

- `guided_diffusion_stats.npz`
- `vit_large_patch16_224_mae_in256_t224_stats.npz`
- `vit_so400m_patch16_siglip_256_v2_webli_in256_t224_stats.npz`

The evaluator additionally uses ConvNeXt, DINOv2, and CLIP statistics.

