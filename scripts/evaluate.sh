#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

usage() {
  cat <<'EOF'
Usage:
  bash scripts/evaluate.sh --model MODEL --bs BATCH_SIZE

Example:
  bash scripts/evaluate.sh --model llamagen-b --bs 16
EOF
}

parse_eval_args "$@"
require_eval_stats

SAMPLE_DIR="${ROOT_DIR}/outputs/samples/${MODEL}"
[[ -d "${SAMPLE_DIR}" ]] || die \
  "Sample directory not found: ${SAMPLE_DIR}. Run scripts/sample.sh first."
png_count="$(count_pngs "${SAMPLE_DIR}")"
(( png_count >= NUM_SAMPLES )) || die \
  "${SAMPLE_DIR} contains ${png_count} PNGs; expected ${NUM_SAMPLES}."

OUTPUT_DIR="${ROOT_DIR}/outputs/eval"
OUTPUT_JSON="${OUTPUT_DIR}/${MODEL}.json"
mkdir -p "${OUTPUT_DIR}"

echo "Evaluating ${MODEL} on ${NPROC} GPU(s)..."
(
  cd "${ROOT_DIR}/${FAMILY_DIR}"
  torchrun --standalone --nproc_per_node="${NPROC}" evaluate_fdr6_folder.py \
    --image-folder "${SAMPLE_DIR}" \
    --inception-stats-path "${ROOT_DIR}/data/fid_stats/guided_diffusion_stats.npz" \
    --stats-dir "${ROOT_DIR}/data/fid_stats" \
    --num-images "${NUM_SAMPLES}" \
    --batch-size "${BS}" \
    --output-json "${OUTPUT_JSON}"
)

echo "Metrics saved to ${OUTPUT_JSON}"
