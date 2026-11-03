#!/usr/bin/env bash
# 【启动器】读取阶段与GPU参数→等待指定卡空闲→设置本目录PYTHONPATH→启动entropy_replay.train；不是训练循环。
# 【2026-10-11修改】固定物理前四卡；Python入口额外持有项目GPU任务锁。见ENTROPY_STAGE2_PIPELINE_GUIDE.md。
# 项目锁不能预约整台服务器，不阻止其他用户启动任务。
set -euo pipefail
PROJECT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$PROJECT"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PROJECT:$PROJECT/verl${PYTHONPATH:+:$PYTHONPATH}"

stage=""
gpus="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
threshold="${GPU_MEMORY_THRESHOLD_MIB:-1500}"
interval="${GPU_POLL_SECONDS:-100}"
wait_enabled=true
read_only=false
forward=()
usage() {
    printf '%s\n' \
      'Usage: bash scripts/run_entropy_train.sh --stage stage1|stage2 --gpus 0,1,2,3 [training arguments]' \
      '  --gpus LIST                  本实验仅允许物理GPU 0,1,2,3' \
      '  --gpu-memory-threshold MIB    Require each selected GPU memory.used < MIB (default 1500)' \
      '  --gpu-poll-seconds SECONDS    Poll interval (default 100)' \
      '  --no-wait                    Skip idle waiting; still verify selected GPU identities' \
      '  --preflight                  Skip waiting/query, run original read-only preflight' \
      '  --help                       This help; no GPU query or wait' \
      '  --train-help                 Original Python training help; no GPU query or wait' \
      'GPU可用性仍须本次两步训练验收；CPU测试不能替代GPU验收。' \
      'This is not a scheduler: another job can acquire a GPU after the idle check.'
}
fail() { printf 'ERROR: %s\n' "$*" >&2; exit 2; }
while (($#)); do
    case "$1" in
        --stage|--gpus|--gpu-memory-threshold|--gpu-poll-seconds)
            (($# >= 2)) || fail "Missing value for $1"
            case "$1" in
                --stage) [[ -z "$stage" ]] || fail 'Specify --stage only once'; stage="$2" ;;
                --gpus) gpus="$2" ;;
                --gpu-memory-threshold) threshold="$2" ;;
                --gpu-poll-seconds) interval="$2" ;;
            esac
            shift 2 ;;
        --gpus=*) gpus="${1#*=}"; shift ;;
        --no-wait) wait_enabled=false; shift ;;
        --preflight) read_only=true; forward+=("$1"); shift ;;
        --help|-h) usage; exit 0 ;;
        --train-help) exec python -u -m entropy_replay.train --help ;;
        --phase|--phase=*|--num-gpus|--num-gpus=*) fail 'Use launcher --stage and --gpus; do not override --phase/--num-gpus' ;;
        *) forward+=("$1"); shift ;;
    esac
done
[[ "$stage" == stage1 || "$stage" == stage2 ]] || fail 'Choose --stage stage1 or stage2'
[[ "$gpus" =~ ^[0-9]+(,[0-9]+)*$ ]] || fail '--gpus must be comma-separated physical integer indices'
[[ "$gpus" == "0,1,2,3" ]] || fail '本实验仅允许物理GPU 0,1,2,3；不访问卡4～7'
export GPU_MEMORY_THRESHOLD_MIB="$threshold"
export GPU_POLL_SECONDS="$interval"
[[ "$threshold" =~ ^[1-9][0-9]*$ && "$interval" =~ ^[1-9][0-9]*$ ]] || fail 'Threshold and poll interval must be positive integers'
IFS=',' read -r -a GPU_IDS <<< "$gpus"
count=${#GPU_IDS[@]}
[[ "$count" == 1 || "$count" == 2 || "$count" == 4 ]] || fail 'This topology permits 1, 2, or 4 GPUs, not arbitrary/eight-GPU layouts'
declare -A selected=()
for id in "${GPU_IDS[@]}"; do
    [[ "$id" == 0 || "$id" =~ ^[1-9][0-9]*$ ]] || fail 'Use canonical GPU indices without leading zeros'
    [[ -z "${selected[$id]+x}" ]] || fail "Duplicate GPU index $id"
    selected[$id]=1
done
# 【进入Python】本launcher只负责启动与选卡，真正训练由train.py调用verl。
command_args=(python -u -m entropy_replay.train --phase "$stage" --num-gpus "$count")
if [[ "$stage" == stage1 ]]; then command_args+=(--mode none); fi
if [[ "$count" != 4 ]]; then
    printf 'WARNING: %s-GPU layout is parameterized but not GPU-validated; run two-step acceptance first.\n' "$count" >&2
fi
if [[ "$read_only" == true ]]; then
    export CUDA_DEVICE_ORDER=PCI_BUS_ID
    export CUDA_VISIBLE_DEVICES="$gpus"
    exec "${command_args[@]}" "${forward[@]}"
fi
command -v nvidia-smi >/dev/null || fail 'nvidia-smi not found'
trap 'printf "GPU wait interrupted; training was not started.\n" >&2; exit 130' INT
trap 'printf "GPU wait terminated; training was not started.\n" >&2; exit 143' TERM
printf 'Selected GPUs: %s; threshold: %s MiB; poll interval: %s seconds\n' "$gpus" "$threshold" "$interval"
# 【安全检查】这是空闲监控，不是GPU预约；其他任务仍可能同时抢占显卡。
while true; do
    if ! snapshot=$(nvidia-smi --id="$gpus" --query-gpu=index,uuid,memory.used --format=csv,noheader,nounits); then
        fail 'GPU query failed; refusing to infer idle GPUs'
    fi
    declare -A memories=() uuids=()
    while IFS=',' read -r id uuid used extra; do
        id="${id//[[:space:]]/}"; uuid="${uuid//[[:space:]]/}"; used="${used//[[:space:]]/}"
        [[ "$id" =~ ^[0-9]+$ && "$uuid" =~ ^GPU-[A-Za-z0-9-]+$ && "$used" =~ ^[0-9]+$ && -z "$extra" ]] || fail 'Malformed GPU query result'
        [[ -n "${selected[$id]+x}" && -z "${memories[$id]+x}" ]] || fail 'Unexpected or duplicate GPU query index'
        memories[$id]="$used"; uuids[$id]="$uuid"
    done <<< "$snapshot"
    all_idle=true
    visibility=""
    status=""
    for id in "${GPU_IDS[@]}"; do
        [[ -n "${memories[$id]+x}" ]] || fail "GPU $id missing from query"
        used="${memories[$id]}"
        if ((10#$used >= threshold)); then all_idle=false; fi
        visibility+="${visibility:+,}${uuids[$id]}"
        status+="${status:+; }GPU $id: $used MiB"
    done
    if [[ "$wait_enabled" == false || "$all_idle" == true ]]; then
        # 【vLLM 0.8.5兼容修正】CUDA列表使用数字；UUID仅保留身份信息。
        export CUDA_VISIBLE_DEVICES="$gpus"
        export ENTROPY_GPU_UUIDS="$visibility"
        export CUDA_DEVICE_ORDER=PCI_BUS_ID
        printf '%s; starting %s on %s GPU(s).\n' "$status" "$stage" "$count"
        trap - INT TERM
        exec "${command_args[@]}" "${forward[@]}"
    fi
    printf '%s; waiting for every selected GPU to be below %s MiB.\n' "$status" "$threshold"
    sleep "$interval"
done
