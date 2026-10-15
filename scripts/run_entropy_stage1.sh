#!/usr/bin/env bash
# 【阶段一入口】默认400步；将其余参数传给统一启动器，训练奖励与优化逻辑仍由原verl实现。
# 【本轮修改】仅补充中文检查说明，不改变原有执行语句；详细改动见CODE_GUIDE_ZH.md。
set -euo pipefail
PROJECT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$PROJECT"
exec bash "$PROJECT/scripts/run_entropy_train.sh" --stage stage1 --steps 400 "$@"
