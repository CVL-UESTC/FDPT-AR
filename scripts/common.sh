#!/usr/bin/env bash

# Shared helpers for the short public launch commands.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

die() {
  echo "Error: $*" >&2
  exit 1
}

is_positive_integer() {
  [[ "$1" =~ ^[1-9][0-9]*$ ]]
}

detect_nproc() {
  local visible gpu_count
  visible="${CUDA_VISIBLE_DEVICES:-}"
  visible="${visible//[[:space:]]/}"

  if [[ -n "${visible}" ]]; then
    [[ "${visible}" != "-1" ]] || die "CUDA_VISIBLE_DEVICES disables all GPUs."
    IFS=',' read -r -a _visible_gpus <<< "${visible}"
    gpu_count="${#_visible_gpus[@]}"
  elif command -v nvidia-smi >/dev/null 2>&1; then
    gpu_count="$(nvidia-smi -L 2>/dev/null | awk 'END {print NR}' || true)"
    gpu_count="${gpu_count//[[:space:]]/}"
  else
    gpu_count=0
  fi

  is_positive_integer "${gpu_count}" || die \
    "No NVIDIA GPU found. Set CUDA_VISIBLE_DEVICES, for example CUDA_VISIBLE_DEVICES=0,1."
  NPROC="${gpu_count}"
}

configure_model() {
  MODEL="${MODEL,,}"
  MODEL="${MODEL//_/-}"

  case "${MODEL}" in
    llamagen-b)
      FAMILY="llamagen"
      FAMILY_DIR="LlamaGen"
      TRAIN_VARIANT="B"
      ARCH="GPT-B"
      GENERATOR_FILE="c2i_B_256.pt"
      TOKENIZER_FILE="vq_ds16_c2i.pt"
      ;;
    llamagen-l)
      FAMILY="llamagen"
      FAMILY_DIR="LlamaGen"
      TRAIN_VARIANT="L"
      ARCH="GPT-L"
      GENERATOR_FILE="c2i_L_256.pt"
      TOKENIZER_FILE="vq_ds16_c2i.pt"
      ;;
    titok-l32)
      FAMILY="titok"
      FAMILY_DIR="TiTok"
      TRAIN_VARIANT="L32"
      GENERATOR_FILE="generator_titok_l32.bin"
      TOKENIZER_FILE="tokenizer_titok_l32.bin"
      CONFIG_FILE="configs/infer/TiTok/titok_l32.yaml"
      ;;
    titok-b64)
      FAMILY="titok"
      FAMILY_DIR="TiTok"
      TRAIN_VARIANT="B64"
      GENERATOR_FILE="generator_titok_b64.bin"
      TOKENIZER_FILE="tokenizer_titok_b64.bin"
      CONFIG_FILE="configs/infer/TiTok/titok_b64.yaml"
      ;;
    var-d16|var-d20|var-d24)
      FAMILY="var"
      FAMILY_DIR="VAR"
      DEPTH="${MODEL#var-d}"
      TRAIN_VARIANT="${DEPTH}"
      GENERATOR_FILE="var_d${DEPTH}.pth"
      TOKENIZER_FILE="vae_ch160v4096z32.pth"
      ;;
    gigatok-ss)
      FAMILY="gigatok"
      FAMILY_DIR="GigaTok"
      TRAIN_VARIANT=""
      ARCH="GPT-B"
      GENERATOR_FILE="GPT_B256_e300_VQ_SS.pt"
      TOKENIZER_FILE="VQ_SS256_e100.pt"
      CONFIG_FILE="configs/vq/VQ_SS256.yaml"
      ;;
    *)
      die "Unknown model '${MODEL}'. Choose llamagen-b, llamagen-l, titok-l32, titok-b64, var-d16, var-d20, var-d24, or gigatok-ss."
      ;;
  esac
}

configure_pythonpath() {
  local family_root="${ROOT_DIR}/${FAMILY_DIR}"
  case ":${PYTHONPATH:-}:" in
    *":${family_root}:"*) ;;
    *) export PYTHONPATH="${family_root}${PYTHONPATH:+:${PYTHONPATH}}" ;;
  esac
}

parse_run_args() {
  MODEL=""
  CKPT_DIR=""
  BS=""

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --model)
        [[ $# -ge 2 ]] || die "--model requires a value."
        MODEL="$2"
        shift 2
        ;;
      --ckpt-dir)
        [[ $# -ge 2 ]] || die "--ckpt-dir requires a value."
        CKPT_DIR="$2"
        shift 2
        ;;
      --bs|--batch-size)
        [[ $# -ge 2 ]] || die "$1 requires a value."
        BS="$2"
        shift 2
        ;;
      -h|--help)
        usage
        exit 0
        ;;
      *)
        die "Unknown option: $1"
        ;;
    esac
  done

  [[ -n "${MODEL}" ]] || die "Missing --model."
  [[ -n "${CKPT_DIR}" ]] || die "Missing --ckpt-dir."
  is_positive_integer "${BS}" || die "--bs must be a positive integer."
  [[ -d "${CKPT_DIR}" ]] || die "Checkpoint directory not found: ${CKPT_DIR}"

  CKPT_DIR="$(cd "${CKPT_DIR}" && pwd)"
  configure_model
  configure_pythonpath
  detect_nproc
  NUM_SAMPLES="${NUM_SAMPLES:-50000}"
  is_positive_integer "${NUM_SAMPLES}" || die "NUM_SAMPLES must be a positive integer."
}

parse_eval_args() {
  MODEL=""
  BS=""

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --model)
        [[ $# -ge 2 ]] || die "--model requires a value."
        MODEL="$2"
        shift 2
        ;;
      --bs|--batch-size)
        [[ $# -ge 2 ]] || die "$1 requires a value."
        BS="$2"
        shift 2
        ;;
      -h|--help)
        usage
        exit 0
        ;;
      *)
        die "Unknown option: $1"
        ;;
    esac
  done

  [[ -n "${MODEL}" ]] || die "Missing --model."
  is_positive_integer "${BS}" || die "--bs must be a positive integer."
  configure_model
  configure_pythonpath
  detect_nproc
  NUM_SAMPLES="${NUM_SAMPLES:-50000}"
  is_positive_integer "${NUM_SAMPLES}" || die "NUM_SAMPLES must be a positive integer."
}

require_file() {
  [[ -f "$1" ]] || die "Required file not found: $1"
}

require_model_checkpoints() {
  require_file "${CKPT_DIR}/${GENERATOR_FILE}"
  require_file "${CKPT_DIR}/${TOKENIZER_FILE}"
}

require_tokenizer_checkpoint() {
  require_file "${CKPT_DIR}/${TOKENIZER_FILE}"
}

require_training_stats() {
  require_file "${ROOT_DIR}/data/fid_stats/guided_diffusion_stats.npz"
  require_file "${ROOT_DIR}/data/fid_stats/vit_so400m_patch16_siglip_256_v2_webli_in256_t224_stats.npz"
  require_file "${ROOT_DIR}/data/fid_stats/vit_large_patch16_224_mae_in256_t224_stats.npz"
}

require_eval_stats() {
  local stats=(
    guided_diffusion_stats.npz
    convnext_in256_t224_stats.npz
    vit_large_patch14_dinov2_lvd142m_in256_t256_stats.npz
    vit_large_patch16_224_mae_in256_t224_stats.npz
    vit_so400m_patch16_siglip_256_v2_webli_in256_t224_stats.npz
    vit_large_patch14_clip_224_openai_in256_t256_stats.npz
  )
  local name
  for name in "${stats[@]}"; do
    require_file "${ROOT_DIR}/data/fid_stats/${name}"
  done
}

count_pngs() {
  local directory="$1"
  if [[ ! -d "${directory}" ]]; then
    echo 0
    return
  fi
  find "${directory}" -maxdepth 1 -type f -name '*.png' | wc -l | tr -d '[:space:]'
}

run_sampler() {
  local generator_ckpt="$1"
  local output_dir="$2"
  local existing resume_args=()

  mkdir -p "${output_dir}"
  existing="$(count_pngs "${output_dir}")"
  if (( existing > 0 )); then
    resume_args=(--resume-existing)
  fi

  echo "Sampling ${NUM_SAMPLES} images with ${MODEL} on ${NPROC} GPU(s)..."
  case "${FAMILY}" in
    llamagen)
      (
        cd "${ROOT_DIR}/LlamaGen"
        torchrun --standalone --nproc_per_node="${NPROC}" \
          autoregressive/sample/sample_c2i_fd_ddp.py \
          --gpt-model "${ARCH}" \
          --gpt-ckpt "${generator_ckpt}" \
          --vq-ckpt "${CKPT_DIR}/${TOKENIZER_FILE}" \
          --output-dir "${output_dir}" \
          --num-samples "${NUM_SAMPLES}" \
          --per-proc-batch-size "${BS}" \
          --cfg-scale 2.0 --top-k 0 --top-p 1.0 --temperature 1.0 \
          "${resume_args[@]}"
      )
      ;;
    titok)
      (
        cd "${ROOT_DIR}/TiTok"
        torchrun --standalone --nproc_per_node="${NPROC}" sample_titok_fd_ddp.py \
          --config "${CONFIG_FILE}" \
          --generator-ckpt "${generator_ckpt}" \
          --tokenizer-ckpt "${CKPT_DIR}/${TOKENIZER_FILE}" \
          --output-dir "${output_dir}" \
          --num-samples "${NUM_SAMPLES}" \
          --per-proc-batch-size "${BS}" --bf16 \
          "${resume_args[@]}"
      )
      ;;
    var)
      (
        cd "${ROOT_DIR}/VAR"
        torchrun --standalone --nproc_per_node="${NPROC}" sample_fd_ddp.py \
          --depth "${DEPTH}" \
          --var-ckpt "${generator_ckpt}" \
          --vae-ckpt "${CKPT_DIR}/${TOKENIZER_FILE}" \
          --output-dir "${output_dir}" \
          --num-samples "${NUM_SAMPLES}" \
          --per-proc-batch-size "${BS}" \
          --cfg-scale 1.5 --top-k 900 --top-p 0.96 \
          "${resume_args[@]}"
      )
      ;;
    gigatok)
      (
        cd "${ROOT_DIR}/GigaTok"
        torchrun --standalone --nproc_per_node="${NPROC}" \
          autoregressive/sample/sample_c2i_fd_ddp.py \
          --gpt-model "${ARCH}" \
          --gpt-ckpt "${generator_ckpt}" \
          --vq-ckpt "${CKPT_DIR}/${TOKENIZER_FILE}" \
          --tok-config "${CONFIG_FILE}" \
          --output-dir "${output_dir}" \
          --num-samples "${NUM_SAMPLES}" \
          --per-proc-batch-size "${BS}" \
          --cfg-scale 2.0 --cfg-schedule constant \
          --top-k 0 --top-p 1.0 --temperature 1.0 \
          "${resume_args[@]}"
      )
      ;;
  esac
}
