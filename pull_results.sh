#!/usr/bin/env bash
# 【本轮新增】结果下载到独立快照，不写入源码目录；权重须显式选择。
set -euo pipefail
PROJECT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
export PYTHONDONTWRITEBYTECODE=1
exec python3 "$PROJECT/scripts/sync_project.py" pull "$@"
