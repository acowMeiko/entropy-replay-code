#!/usr/bin/env bash
# 【本轮新增】仅上传新版本源码；默认预览，不删除远端文件。
set -euo pipefail
PROJECT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
export PYTHONDONTWRITEBYTECODE=1
exec python3 "$PROJECT/scripts/sync_project.py" push "$@"
