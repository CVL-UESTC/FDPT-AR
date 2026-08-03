#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VARIANT="${1:-L32}"
VARIANT="${VARIANT^^}"
case "${VARIANT}" in
  L32)
    CONFIG="configs/infer/TiTok/titok_l32.yaml"
    TOKENIZER="tokenizer_titok_l32.bin"
    GENERATOR="generator_titok_l32.bin"
    TAG="l32"
    ;;
  B64)
    CONFIG="configs/infer/TiTok/titok_b64.yaml"
    TOKENIZER="tokenizer_titok_b64.bin"
    GENERATOR="generator_titok_b64.bin"
    TAG="b64"
    ;;
  *) echo "Usage: $0 {L32|B64}" >&2; exit 2 ;;
esac

NGPU="${NGPU:-2}"
BATCH_PER_GPU="${BATCH_PER_GPU:-8}"
CKPT_DIR="${CKPT_DIR:-${ROOT_DIR}/checkpoints/titok}"
INIT_DIR="${INIT_DIR:-${ROOT_DIR}/outputs/init/titok_${TAG}}"
RESULTS_DIR="${RESULTS_DIR:-${ROOT_DIR}/outputs/train/titok_${TAG}}"
RESUME_ARGS=()
INIT_ARGS=()
if [[ -n "${RESUME:-}" ]]; then
  RESUME_ARGS=(--resume "${RESUME}")
else
  [[ -d "${INIT_DIR}" ]] || { echo "Missing INIT_DIR: ${INIT_DIR}" >&2; exit 1; }
  INIT_ARGS=(--fd-init-image-dir "${INIT_DIR}")
fi
cd "${ROOT_DIR}/TiTok"
torchrun --standalone --nproc_per_node="${NGPU}" scripts/train_titok_fd.py \
  --config "${CONFIG}" \
  --generator-ckpt "${CKPT_DIR}/${GENERATOR}" \
  --tokenizer-ckpt "${CKPT_DIR}/${TOKENIZER}" \
  --fd-stats-path "${ROOT_DIR}/data/fid_stats/guided_diffusion_stats.npz" \
  --fd-repr-preset fd-sim \
  --fd-repr-stats-paths \
    "${ROOT_DIR}/data/fid_stats/vit_so400m_patch16_siglip_256_v2_webli_in256_t224_stats.npz" \
    "${ROOT_DIR}/data/fid_stats/vit_large_patch16_224_mae_in256_t224_stats.npz" \
    "${ROOT_DIR}/data/fid_stats/guided_diffusion_stats.npz" \
  --fd-ema-beta 0.999 --fd-norm-eps 0.01 --fd-weight 1.0 \
  --fd-init-samples "${FD_INIT_SAMPLES:-50000}" \
  --fd-init-batch-size "${FD_INIT_BATCH_SIZE:-32}" \
  --st-topk 4096 --st-tau 1.0 \
  --per-proc-batch-size "${BATCH_PER_GPU}" \
  --lr "${LR:-1e-6}" --min-lr "${MIN_LR:-1e-7}" \
  --warmup-steps "${WARMUP_STEPS:-1000}" \
  --max-steps "${MAX_STEPS:-100000}" \
  --lr-horizon-steps "${LR_HORIZON_STEPS:-1000000}" \
  --ckpt-every "${CKPT_EVERY:-10000}" \
  --mixed-precision "${PRECISION:-bf16}" \
  --fd-judge-precision "${FD_JUDGE_PRECISION:-bf16}" \
  --results-dir "${RESULTS_DIR}" \
  "${INIT_ARGS[@]}" "${RESUME_ARGS[@]}"
