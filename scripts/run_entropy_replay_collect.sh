#!/usr/bin/env bash
# 【采样入口】转发到离线rollout脚本；模型、数据和输出由命令行指定。
# 【本轮修改】仅补充中文检查说明，不改变原有执行语句；详细改动见CODE_GUIDE_ZH.md。
set -euo pipefail
PROJECT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$PROJECT"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PROJECT:$PROJECT/verl${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
exec python -u scripts/pre_rollout_diagnostics.py \
    --num-questions 2048 --samples-per-question 8 --batch-size 16 \
    --prompt-length 1024 --response-length 8192 \
    --gpus 0,1,2,3 --tensor-parallel-size 4 --gpu-memory-utilization 0.6 \
    --seed 20261007 --temperature 1 --top-p 1 --top-k -1 "$@"
