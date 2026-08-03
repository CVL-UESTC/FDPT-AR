#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

usage() {
  cat <<'EOF'
Usage:
  bash scripts/train.sh --model MODEL --ckpt-dir DIR --bs BATCH_SIZE

Example:
  bash scripts/train.sh \
    --model llamagen-b --ckpt-dir checkpoints/llamagen --bs 8
EOF
}

parse_run_args "$@"
require_model_checkpoints
require_training_stats

INIT_DIR="${ROOT_DIR}/outputs/init/${MODEL}"
RESULTS_DIR="${ROOT_DIR}/outputs/train/${MODEL}"
png_count="$(count_pngs "${INIT_DIR}")"

if (( png_count > NUM_SAMPLES )); then
  die "${INIT_DIR} contains ${png_count} PNGs; expected at most ${NUM_SAMPLES}."
fi
if (( png_count < NUM_SAMPLES )); then
  run_sampler "${CKPT_DIR}/${GENERATOR_FILE}" "${INIT_DIR}"
fi

png_count="$(count_pngs "${INIT_DIR}")"
(( png_count == NUM_SAMPLES )) || die \
  "Warm-start sampling produced ${png_count} PNGs; expected ${NUM_SAMPLES}."

mkdir -p "${RESULTS_DIR}"
export CKPT_DIR
export NGPU="${NPROC}"
export BATCH_PER_GPU="${BS}"
export INIT_DIR
export RESULTS_DIR
export FD_INIT_SAMPLES="${NUM_SAMPLES}"

echo "Training ${MODEL} on ${NPROC} GPU(s); checkpoints will be saved to ${RESULTS_DIR}"
case "${FAMILY}" in
  llamagen) bash "${ROOT_DIR}/recipes/train_llamagen.sh" "${TRAIN_VARIANT}" ;;
  titok) bash "${ROOT_DIR}/recipes/train_titok.sh" "${TRAIN_VARIANT}" ;;
  var) bash "${ROOT_DIR}/recipes/train_var.sh" "${TRAIN_VARIANT}" ;;
  gigatok) bash "${ROOT_DIR}/recipes/train_gigatok.sh" ;;
esac
