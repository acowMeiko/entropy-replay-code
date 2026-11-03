#!/usr/bin/env bash
# 【阶段二入口】单组参数直接转发；--all-modes交给三组调度器，共用阶段一HF模型起点。
# 【本轮修改】仅补充中文检查说明，不改变原有执行语句；详细改动见CODE_GUIDE_ZH.md。
set -euo pipefail
PROJECT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$PROJECT"
all_modes=false
forward=()
for argument in "$@"; do
    if [[ "$argument" == --all-modes ]]; then
        all_modes=true
    else
        forward+=("$argument")
    fi
done
if [[ "$all_modes" == true ]]; then
    export PYTHONDONTWRITEBYTECODE=1
    export PYTHONPATH="$PROJECT:$PROJECT/verl${PYTHONPATH:+:$PYTHONPATH}"
    exec python -u "$PROJECT/scripts/run_entropy_replay_stage2_suite.py" "${forward[@]}"
fi
exec bash "$PROJECT/scripts/run_entropy_train.sh" --stage stage2 "$@"
