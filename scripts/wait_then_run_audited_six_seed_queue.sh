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
SEEDS=("$@")

PROJECT_ROOT=/home/czhu/workplace/entropy-replay-code
MATH_ROOT="${PROJECT_ROOT}/outputs/evaluations/minerva_algebra_5seeds_original/${MODEL_LABEL}"

for SEED in "${SEEDS[@]}"; do
  MARKER="${MATH_ROOT}/seed_${SEED}/.complete"
  while [[ ! -f "${MARKER}" ]]; do
    echo "[wait] ${MODEL_LABEL} seed=${SEED}: waiting for MATH-Algebra $(date --iso-8601=seconds)"
    sleep 30
  done
done

exec "${PROJECT_ROOT}/scripts/run_audited_six_seed_queue.sh" \
  "${MODEL_LABEL}" "${MODEL_PATH}" "${GPU_ID}" "${SEEDS[@]}"
