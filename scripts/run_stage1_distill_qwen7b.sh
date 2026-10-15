#!/usr/bin/env bash
# 【新增7B入口】仅装配参数；不修改原stage1奖励、优势、训练循环或verl。
# 输入：师兄机器上已有的完整HF模型、DeepScaleR训练parquet、验证parquet与新run目录。
# 输出：原训练器的checkpoint、W&B指标与本地记录；不下载模型，不自动启动stage2。
# 默认：400步；每50步保存、每50步验证。其他科学参数沿用原stage1配置。
set -euo pipefail
PROJECT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$PROJECT"

usage() {
    printf '%s\n' \
      'Usage: bash scripts/run_stage1_distill_qwen7b.sh --model-path /existing/HF/model [stage1 arguments]' \
      '模型：deepseek-ai/DeepSeek-R1-Distill-Qwen-7B（论文中R1-Distill-Qwen2.5-7B）' \
      '必须使用已有完整HF权重目录；本脚本不联网下载。' \
      '默认：--steps 400 --save-freq 50 --test-freq 50；可显式覆盖。' \
      '必须填写：--train-file、--val-file、--run-dir；run-dir必须在当前项目outputs/entropy_replay下。' \
      '四卡：物理0,1,2,3；A6000用--hardware-profile a6000，H100用--hardware-profile h100-four。' \
      '--preflight：沿用原只读预检，需要已有模型和四卡环境，不开始训练。' \
      '--help：只显示本帮助；--train-help：显示原训练器参数。' \
      '7B尚未实际GPU验收；新配置须用新run目录，不能续接1.5B checkpoint。'
}
fail() { printf 'ERROR: %s\n' "$*" >&2; exit 2; }

# 【参数检查】模型路径显式传入，不绑定自己的服务器，也不把HF仓库名当下载入口。
model_path=""
forward=()
while (($#)); do
    case "$1" in
        --help|-h) usage; exit 0 ;;
        --train-help)
            exec bash "$PROJECT/scripts/run_entropy_train.sh" --stage stage1 --train-help ;;
        --model-path)
            (($# >= 2)) || fail 'Missing value for --model-path'
            [[ -z "$model_path" ]] || fail 'Specify --model-path only once'
            model_path="$2"; shift 2 ;;
        --model-path=*)
            [[ -z "$model_path" ]] || fail 'Specify --model-path only once'
            model_path="${1#*=}"; shift ;;
        --stage|--stage=*|--phase|--phase=*|--mode|--mode=*|--stage1-model|--stage1-model=*)
            fail '本入口仅用于stage1压缩；不能指定stage2/回放模式' ;;
        *) forward+=("$1"); shift ;;
    esac
done
[[ -n "$model_path" ]] || fail '请用--model-path指定师兄机器上已有的7B HF目录'
[[ -d "$model_path" && -f "$model_path/config.json" ]] || fail '模型必须是本机已有目录，且包含config.json；不会自动下载'
[[ -f "$PROJECT/scripts/run_entropy_stage1.sh" ]] || fail '请把此脚本放进完整entropy-replay-code项目的scripts目录'

# 【只读架构检查】仅读取config，不导入torch/vLLM，不加载或创建权重。
# 架构匹配不能证明权重是Distill来源；模型来源须由交接方确认，原入口仍会记录文件哈希。
python - "$model_path" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1]).expanduser().resolve(strict=True)
cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
expected = {
    "model_type": "qwen2",
    "hidden_size": 3584,
    "num_hidden_layers": 28,
    "num_attention_heads": 28,
    "num_key_value_heads": 4,
    "vocab_size": 152064,
}
wrong = {key: {"expected": value, "actual": cfg.get(key)}
         for key, value in expected.items() if cfg.get(key) != value}
if wrong or "Qwen2ForCausalLM" not in cfg.get("architectures", []):
    raise SystemExit("不是本入口声明的Distill-Qwen-7B架构：" + json.dumps(wrong, ensure_ascii=False))
if cfg.get("quantization_config"):
    raise SystemExit("本入口用于原始全参数训练，不接受GPTQ/AWQ等量化checkpoint")
print("7B架构检查通过；权重完整性、数据、GPU与运行身份继续由原入口检查。", flush=True)
PY

# 【禁止自动下载】只对本入口的子进程生效，不修改用户环境文件。
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

# 【沿用原入口】命令行后置参数可覆盖默认步数/保存间隔；最终配置照常写入运行清单。
# 原launcher继续等待0～3空闲，持项目GPU锁，再调用原verl.trainer.l2s.run_ppo。
exec bash "$PROJECT/scripts/run_entropy_stage1.sh" \
    --model-path "$model_path" \
    --steps 400 --save-freq 50 --test-freq 50 \
    "${forward[@]}"
