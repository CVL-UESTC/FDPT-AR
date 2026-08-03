#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

usage() {
  cat <<'EOF'
Usage:
  bash scripts/sample.sh --model MODEL --ckpt-dir DIR --bs BATCH_SIZE

Example:
  bash scripts/sample.sh \
    --model llamagen-b --ckpt-dir checkpoints/llamagen --bs 8
EOF
}

parse_run_args "$@"
require_tokenizer_checkpoint

TRAIN_DIR="${ROOT_DIR}/outputs/train/${MODEL}"
TRAINED_CKPT="${TRAIN_DIR}/0100000.pt"
if [[ ! -f "${TRAINED_CKPT}" ]]; then
  latest=""
  shopt -s nullglob
  for candidate in "${TRAIN_DIR}"/[0-9][0-9][0-9][0-9][0-9][0-9][0-9].pt; do
    if [[ -z "${latest}" || "${candidate}" > "${latest}" ]]; then
      latest="${candidate}"
    fi
  done
  shopt -u nullglob
  [[ -n "${latest}" ]] || die \
    "No post-trained checkpoint found in ${TRAIN_DIR}. Run scripts/train.sh first."
  TRAINED_CKPT="${latest}"
fi

SAMPLE_DIR="${ROOT_DIR}/outputs/samples/${MODEL}"
png_count="$(count_pngs "${SAMPLE_DIR}")"
if (( png_count > NUM_SAMPLES )); then
  die "${SAMPLE_DIR} contains ${png_count} PNGs; expected at most ${NUM_SAMPLES}."
fi
if (( png_count < NUM_SAMPLES )); then
  run_sampler "${TRAINED_CKPT}" "${SAMPLE_DIR}"
fi

png_count="$(count_pngs "${SAMPLE_DIR}")"
(( png_count == NUM_SAMPLES )) || die \
  "Sampling produced ${png_count} PNGs; expected ${NUM_SAMPLES}."
echo "Samples are ready in ${SAMPLE_DIR}"
