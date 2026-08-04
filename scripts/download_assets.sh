#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET="${1:-all}"

if ! command -v hf >/dev/null 2>&1; then
  echo "Missing the 'hf' command. Install with: pip install -U huggingface-hub" >&2
  exit 1
fi

download_llamagen() {
  mkdir -p "${ROOT_DIR}/checkpoints/llamagen"
  hf download FoundationVision/LlamaGen \
    vq_ds16_c2i.pt c2i_B_256.pt c2i_L_256.pt \
    --local-dir "${ROOT_DIR}/checkpoints/llamagen"
}

download_titok() {
  mkdir -p "${ROOT_DIR}/checkpoints/titok"
  hf download fun-research/TiTok \
    tokenizer_titok_l32.bin generator_titok_l32.bin \
    tokenizer_titok_b64.bin generator_titok_b64.bin \
    --local-dir "${ROOT_DIR}/checkpoints/titok"
}

download_var() {
  mkdir -p "${ROOT_DIR}/checkpoints/var"
  hf download FoundationVision/var \
    vae_ch160v4096z32.pth var_d16.pth var_d20.pth var_d24.pth \
    --local-dir "${ROOT_DIR}/checkpoints/var"
}

download_gigatok() {
  mkdir -p "${ROOT_DIR}/checkpoints/gigatok"
  hf download YuuTennYi/GigaTok \
    VQ_SS256_e100.pt GPT_B256_e300_VQ_SS.pt \
    --local-dir "${ROOT_DIR}/checkpoints/gigatok"
}

download_stats() {
  mkdir -p "${ROOT_DIR}/data/fid_stats"
  hf download jjiaweiyang/FD-Loss \
    --include "data/fid_stats/paper_ref_stats.pkl" \
    --local-dir "${ROOT_DIR}"
  (
    cd "${ROOT_DIR}"
    python scripts/extract_reference_stats.py
  )
}

download_released() {
  mkdir -p "${ROOT_DIR}/checkpoints/fdpt-ar"
  hf download CVLUESTC/FDPT-AR \
    --include "*.pt" \
    --local-dir "${ROOT_DIR}/checkpoints/fdpt-ar"
}

case "${TARGET,,}" in
  all)
    download_llamagen
    download_titok
    download_var
    download_gigatok
    download_stats
    ;;
  llamagen) download_llamagen ;;
  titok) download_titok ;;
  var) download_var ;;
  gigatok) download_gigatok ;;
  stats) download_stats ;;
  released) download_released ;;
  *)
    echo "Usage: $0 {all|llamagen|titok|var|gigatok|stats|released}" >&2
    exit 2
    ;;
esac

echo "Finished downloading ${TARGET}."
