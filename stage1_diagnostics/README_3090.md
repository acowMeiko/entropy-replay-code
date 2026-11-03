# 物理5、6、7三张3090检测

原`check_model.py`四卡入口未改变。新增入口是`check_model_3090.py`。
本模式**不等价于原Actor/SP4前向对比**，不能据此宣布整个训练/推理链路正常。

## 直接执行

在服务器已有tmux会话执行下面整段。CPU样本扫描与原命令一致，可先独立运行；如已有报告不用重复扫。

```bash
(
  set -euo pipefail
  source /home/czhu/miniconda3/etc/profile.d/conda.sh
  conda activate grpo
  cd /home/czhu/workplace/entropy-replay-code
  export PYTHONDONTWRITEBYTECODE=1

  CHECK_VERSION=v1
  python -u stage1_diagnostics/check_model_3090.py \
    --project-root "$PWD" \
    --stage1-run "$PWD/outputs/entropy_replay/stage1_full_deepscaler_400step_v1" \
    --step 400 \
    --hf-model "$PWD/outputs/entropy_replay/stage2_four_gpu_seed20261007_v2/models/stage1_400" \
    --samples "$PWD/checkpoint_eval_50/results/checkpoints/step0400" \
    --gpus 5,6,7 \
    --output-dir "$PWD/outputs/stage1_diagnostics/model400_3090_${CHECK_VERSION}"
)
```

重复检查请改`v2`，不删除旧输出。加`--preflight`只核对来源/路径，不占卡、不创建结果；
加`--weights-only`只运行CPU权重检查，不查询或占用GPU。两者不能同时使用。

## 依次检查什么

1. CPU读取原四个FSDP分片；检查339个参数集合、形状、分片维度和rank布局。
2. 不调用原合并器，不导出新模型。对每个HF参数的对应切片，检查是否**精确等于原FP32权重转BF16**。
   转换前的舍入差异另外记录。其他精度、NaN/Inf、漏参数、重复参数等直接报错。
3. 权重通过后，等物理5、6、7显存均低于1500MiB，每100秒检查；项目逐卡锁避免互相占用。
4. 三卡各自加载一份1.5B模型、轮流分配12道题，**不是TP3**。不生成新回答、不训练、不写W&B。
5. 在保存的相同token前缀上，记录目标token概率、熵、top1及数值正常性；重算原奖励并核对EOS/padding。

## 看哪些结果

- `weights_cpu.log`：CPU参数核对进度。至少需要20GiB可用**主机内存**，不是显存。
- `weights_check.json`：逐参数核对；若不一致，保留报告并停止，不启动GPU。
- `hf3090.log`：三卡加载与前向进度；进程结束前主终端可能安静。
- `comparison.json`：HF概率、熵、每卡峰值显存；不是Actor/HF分布差异。
- `reward_mask_check.json`：原判分器重评分和优势重建，不是历史训练张量。
- `RESULT.md`：最终范围说明；始终标明**原Actor/SP4未检查，vLLM未检查**。

当前仅适配Distill-Qwen-1.5B、原四卡FSDP1/DTensor维0分片及BF16 safetensors导出。
最多保留256个回答token用于诊断，不静默截断题目，总上下文超过4352会停止。
来源校验继续复用旧工具；三卡入口仍需原配置中的本地Base路径存在（可用`--base-model`指定已有副本），不下载。
