#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VARIANT="${1:-B}"
VARIANT="${VARIANT^^}"
case "${VARIANT}" in
  B) GPT_MODEL="GPT-B"; GPT_FILE="c2i_B_256.pt"; TAG="b" ;;
  L) GPT_MODEL="GPT-L"; GPT_FILE="c2i_L_256.pt"; TAG="l" ;;
  *) echo "Usage: $0 {B|L}" >&2; exit 2 ;;
esac

NGPU="${NGPU:-2}"
BATCH_PER_GPU="${BATCH_PER_GPU:-8}"
CKPT_DIR="${CKPT_DIR:-${ROOT_DIR}/checkpoints/llamagen}"
INIT_DIR="${INIT_DIR:-${ROOT_DIR}/outputs/init/llamagen_${TAG}}"
RESULTS_DIR="${RESULTS_DIR:-${ROOT_DIR}/outputs/train/llamagen_${TAG}}"
RESUME_ARGS=()
INIT_ARGS=()
if [[ -n "${RESUME:-}" ]]; then
  RESUME_ARGS=(--resume "${RESUME}")
else
  [[ -d "${INIT_DIR}" ]] || { echo "Missing INIT_DIR: ${INIT_DIR}" >&2; exit 1; }
  INIT_ARGS=(--fd-init-image-dir "${INIT_DIR}")
fi
cd "${ROOT_DIR}/LlamaGen"
torchrun --standalone --nproc_per_node="${NGPU}" \
  autoregressive/train/train_c2i_fd.py \
  --gpt-model "${GPT_MODEL}" \
  --gpt-ckpt "${CKPT_DIR}/${GPT_FILE}" \
  --vq-model VQ-16 \
  --vq-ckpt "${CKPT_DIR}/vq_ds16_c2i.pt" \
  --image-size 256 --downsample-size 16 \
  --codebook-size 16384 --codebook-embed-dim 8 \
  --cfg-scale 2.0 --temperature 1.0 --sample-top-k 0 --top-p 1.0 \
  --fd-stats-path "${ROOT_DIR}/data/fid_stats/guided_diffusion_stats.npz" \
  --fd-repr-preset fd-sim \
  --fd-repr-stats-paths \
    "${ROOT_DIR}/data/fid_stats/vit_so400m_patch16_siglip_256_v2_webli_in256_t224_stats.npz" \
    "${ROOT_DIR}/data/fid_stats/vit_large_patch16_224_mae_in256_t224_stats.npz" \
    "${ROOT_DIR}/data/fid_stats/guided_diffusion_stats.npz" \
  --fd-ema-beta 0.999 --fd-norm-eps 0.01 --fd-weight 1.0 \
  --fd-init-samples "${FD_INIT_SAMPLES:-50000}" \
  --fd-init-batch-size "${FD_INIT_BATCH_SIZE:-32}" \
  --st-topk 16384 --st-tau 1.0 \
  --per-proc-batch-size "${BATCH_PER_GPU}" \
  --lr "${LR:-1e-6}" --min-lr "${MIN_LR:-1e-7}" \
  --warmup-steps "${WARMUP_STEPS:-1000}" \
  --max-steps "${MAX_STEPS:-100000}" \
  --lr-horizon-steps "${LR_HORIZON_STEPS:-1000000}" \
  --ckpt-every "${CKPT_EVERY:-10000}" \
  --mixed-precision "${PRECISION:-bf16}" \
  --results-dir "${RESULTS_DIR}" \
  "${INIT_ARGS[@]}" "${RESUME_ARGS[@]}"
