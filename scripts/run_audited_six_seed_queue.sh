#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 4 ]]; then
  echo "usage: $0 MODEL_LABEL MODEL_PATH GPU_ID SEED [SEED ...]" >&2
  exit 2
fi

MODEL_LABEL=$1
MODEL_PATH=$2
GPU_ID=$3
shift 3

PROJECT_ROOT=/home/czhu/workplace/entropy-replay-code
OUTPUT_ROOT="${PROJECT_ROOT}/outputs/evaluations/audited_six_5seeds_original/${MODEL_LABEL}"
LM_EVAL=/home/czhu/miniconda3/envs/grpo/bin/lm_eval
TASKS=audited_aime24,audited_minerva,audited_math500,audited_gsm8k,audited_amc,audited_olympiad

mkdir -p "${OUTPUT_ROOT}"
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export VLLM_USE_V1=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export TOKENIZERS_PARALLELISM=false
export HF_DATASETS_CACHE="${PROJECT_ROOT}/.cache/huggingface/datasets"

for SEED in "$@"; do
  SEED_DIR="${OUTPUT_ROOT}/seed_${SEED}"
  mkdir -p "${SEED_DIR}"
  if [[ -f "${SEED_DIR}/.complete" ]]; then
    echo "[skip] ${MODEL_LABEL} seed=${SEED} already complete"
    continue
  fi
  echo "[start] model=${MODEL_LABEL} gpu=${GPU_ID} seed=${SEED} $(date --iso-8601=seconds)"
  "${LM_EVAL}" \
    --model vllm \
    --model_args "pretrained=${MODEL_PATH},tensor_parallel_size=1,dtype=bfloat16,gpu_memory_utilization=0.85,max_model_len=40960,seed=${SEED}" \
    --tasks "${TASKS}" \
    --batch_size auto \
    --output_path "${SEED_DIR}" \
    --include_path "${PROJECT_ROOT}/eval_configs/audited_six_seed" \
    --seed "${SEED}" \
    --log_samples \
    --apply_chat_template \
    2>&1 | tee "${SEED_DIR}/run.log"
  touch "${SEED_DIR}/.complete"
  echo "[done] model=${MODEL_LABEL} gpu=${GPU_ID} seed=${SEED} $(date --iso-8601=seconds)"
done
