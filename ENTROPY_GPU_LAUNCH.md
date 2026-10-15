# 统一训练入口与GPU空闲等待

唯一维护目录：`/home/czhu/workplace/entropy-replay-code/`。原`verl-train-main`冻结保留，已有数据可用绝对路径只读使用。

新增统一入口 `scripts/run_entropy_train.sh`；旧stage1/stage2脚本都转调它，原调用方式兼容。

## 卡号与卡数

用物理卡号列表选择卡，卡数由列表长度决定：

```bash
--gpus 0,1,2,3   # 四卡
--gpus 4,5,6,7   # 另一组四卡；GPU型号必须符合hardware-profile
--gpus 0,1       # 两卡，尚未GPU验收
--gpus 0         # 单卡，尚未GPU验收
```

只参数化单节点1、2、4卡。TP=SP=FSDP=N、DP=1，保持全局题目batch64、每题在线回答4条、mini-batch16、学习率1e-6不变。卡数增加不自动增加训练样本数，卡数减少也不自动减小全局batch。1/2卡必须先做两步训练、回放、保存/恢复验收，显存或速度没有保证。8卡或多DP布局尚不支持，不能只改列表。

外部Python入口新增 `--num-gpus`，正常使用统一shell入口时自动传入，不要重复指定。h100-four作为兼容名称保留，表示H100型号检查，实际数量取所选卡数。

## 四卡stage1示例

```bash
conda activate grpo
cd /home/czhu/workplace/entropy-replay-code

bash scripts/run_entropy_train.sh \
  --stage stage1 --gpus 0,1,2,3 \
  --gpu-memory-threshold 1500 --gpu-poll-seconds 100 \
  --model-path /home/share/hcz/DeepSeek-R1-Distill-Qwen-1.5B \
  --train-file /home/czhu/workplace/verl-train-main/data/deepscaler/train.parquet \
  --val-file /home/czhu/workplace/verl-train-main/data/entropy_replay/eval_seed20261008/math500_smoke.parquet \
  --val-file /home/czhu/workplace/verl-train-main/data/entropy_replay/eval_seed20261008/amc_smoke.parquet \
  --val-file /home/czhu/workplace/verl-train-main/data/entropy_replay/eval_seed20261008/gsm8k_smoke.parquet \
  --run-dir outputs/entropy_replay/stage1_gpuwait_400step_v1 \
  --steps 400 --save-freq 20 --test-freq 50 \
  --wandb-project entropy-replay --terminal-progress off
```

完整DeepScaleR直接参与训练，不需要训练集划分。这里每题4条是当前资源配置，不是论文每题8条的完全一致复现。第一次用新入口/新布局先将steps改2并选新验收目录；正式实验再从基础模型、新目录开始。

## stage2示例

```bash
bash scripts/run_entropy_train.sh \
  --stage stage2 --gpus 0,1,2,3 \
  --stage1-model /实际路径/stage1_actor_hf \
  --train-file /实际路径/train.parquet \
  --val-file /实际路径/math500_smoke.parquet \
  --mode short_correct --pool-dir /实际路径/verified_pool \
  --run-dir outputs/entropy_replay/stage2_short_gpuwait_v1 \
  --steps 400 --wandb-project entropy-replay --terminal-progress off
```

随机回放用mode random_correct；原方法用mode none并去掉pool-dir。必须用实际已合并stage1模型和通过校验的固定池，不能复制示例假路径直接启动。原构池入口对完整训练数据的冲突标签拒绝仍是已知限制，本轮没有修改池构建或训练奖励。

## 等待逻辑

- 默认阈值1500MiB、间隔100秒，只有选中卡全部显存占用严格小于阈值才启动。
- 每轮一次nvidia-smi查询，缺卡、查询失败或N/A等异常直接停止，不视为空闲。
- 查询后按GPU UUID设置CUDA可见性，避免nvidia-smi索引与CUDA枚举顺序差异误选其他卡。
- 只检查已选卡，不要求服务器其他卡也空闲；不终止别人的进程，不清空显存。
- 可用 `--no-wait` 跳过空闲条件，但仍查询并验证显卡身份。
- `--help`只显示启动器帮助；`--train-help`显示原Python参数；`--preflight`跳过等待/查询，执行只读模型与配置预检查，不启动训练。
- `--preflight`使用数字CUDA索引，不查询物理卡UUID；若CUDA与nvidia-smi排序不同，预检查的物理卡可能与正式启动不同。正式启动按UUID选择请求的物理卡，不受此差异影响。
- 等待阶段没有W&B run；实际训练启动后仍按原代码整步记录，不新增训练步内实时心跳。
- 这不是资源调度器，不会预留GPU。检查后仍可能被其他任务占用，需遵守服务器使用约定。

阈值与间隔也可通过GPU_MEMORY_THRESHOLD_MIB、GPU_POLL_SECONDS设置；命令行覆盖环境值。未传gpus时沿用数字格式CUDA_VISIBLE_DEVICES，否则默认0,1,2,3。UUID格式环境值需显式传数字卡号列表。

## 修改位置与边界

- scripts/run_entropy_train.sh：新统一入口和等待逻辑。
- scripts/run_entropy_stage1.sh、run_entropy_replay_stage2.sh：兼容包装。
- entropy_replay/config.py：卡数映射到TP/SP/FSDP和GPU资源数量。
- entropy_replay/train.py：数量、GPU型号与attention-head整除预检查，stage2资源池参数化。
- entropy_replay/worker.py：回放只允许SP=N、DP=1布局。
- entropy_replay/actor.py：只更新布局注释，回放损失与梯度累积不改变。
- scripts/test_entropy_gpu_launch.py：主副本的模拟验收测试，不放入精简运行目录。

未修改verl源码/YAML、奖励、优化器、GRPO训练循环；未安装环境或启动真实训练。1/2卡实际GPU未验收，不得报告已跑通。

本轮实际CPU验收：新入口12项模拟测试全部通过；原回放30项、监控20项、采样19项全部通过；进度22项与评测18项在Windows执行有3项Linux专用跳过，已在WSL补验这些检查通过。原verl完整784个非缓存文件哈希与本轮之前的记录一致，无变化。模拟程序没有调用真实GPU、W&B或训练。

## 更新与恢复安全

不要在服务器正在运行的训练中上传覆盖源码。新的外部源码指纹与旧运行不同，旧checkpoint恢复可能被拒绝；不要放宽校验。要续旧运行应保留原版本，用原入口和原配置恢复。新版本用于新目录、先验收再正式训练。

在新目录用 `bash sync_server.sh --dry-run` 检查，再 `--apply`；新脚本只同步服务器同名新目录。原目录不再修改，详细安全边界见CODE_GUIDE_ZH.md。
