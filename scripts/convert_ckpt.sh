local_dir="${1:-ckpts/DAPO/DAPO-deepseek-Qwen1.5B-stage2/global_step_600/actor}"
# 【沿用原接口】将FSDP actor检查点合并为HF模型；必须显式传入实际actor目录，不依赖旧默认路径。
# 【本轮修改】仅补充中文检查说明，不改变原有执行语句；详细改动见CODE_GUIDE_ZH.md。
target_dir="${local_dir%/actor}/actor_hf"

echo $target_dir
python -m verl.model_merger merge \
    --backend fsdp \
    --local_dir $local_dir \
    --target_dir $target_dir
