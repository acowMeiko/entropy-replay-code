# Distill-Qwen-7B压缩阶段交接

## 1. 这次支持的具体模型

论文图中的`R1-Distill-Qwen2.5-7B`对应官方模型：
`deepseek-ai/DeepSeek-R1-Distill-Qwen-7B`，基于Qwen2.5-Math-7B。

官方来源：

- https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B
- https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B/raw/main/config.json

不等同于普通Qwen2.5-7B、普通Qwen2.5-Math-7B或R1-Distill-Llama-8B。模型由师兄在其机器上预先准备，本轮未下载任何模型权重。

## 2. 当前stage1到底适配了什么

| 模型 | 当前状态 |
|---|---|
| DeepSeek-R1-Distill-Qwen-1.5B | 现有已完成stage1实验使用的模型；原入口保留 |
| DeepSeek-R1-Distill-Qwen-7B | 本轮增加专用入口和本地架构检查；四卡布局在配置层面兼容，尚未实际加载权重或完成GPU验收 |
| 其他HF模型 | 原入口通过AutoModelForCausalLM加载，没有严格的模型名白名单；这不等于其他模型已适配/已验证 |

原训练入口`entropy_replay/train.py`只检查注意力头是否能被GPU数整除；原verl还会检查SP与KV头的兼容性。官方7B配置为Qwen2ForCausalLM、28层、28个注意力头、4个KV头、hidden3584，和当前TP4/SP4/FSDP4配置在这些条件上兼容。这不能保证特定显卡的显存足够或训练必定成功。

## 3. 只新增入口，不修改原实验

新增文件：`scripts/run_stage1_distill_qwen7b.sh`。调用链：

```text
run_stage1_distill_qwen7b.sh
  → run_entropy_stage1.sh
  → run_entropy_train.sh（等卡、选卡）
  → entropy_replay.train（配置、预检、身份和GPU锁）
  → verl.trainer.l2s.run_ppo（原压缩阶段训练）
```

- 只从已有完整HF目录读取，不下载；量化checkpoint不进入此入口。
- 仅用stage1，不启动stage2、建池或回放。
- 原压缩奖励与直接奖励作优势的逻辑不变，不改写成标准组内中心化GRPO。
- 既有`run_entropy_stage1.sh`、`run_entropy_train.sh`、`entropy_replay/`及完整`verl/`不修改。
- 7B入口默认每50个**训练step**保存一次，并非“每50个checkpoint保存一次”。400步正常完成时预期有50、100、150、200、250、300、350、400步的保存点；是否完整以实际目录和状态为准。
- 只给新7B入口设置50步默认值；旧通用入口与stage2的20步默认值不变。
- 新文件名不匹配现有`experiment_sources()`收集的`*entropy*.sh`规则，因此不会仅因新增这个参数包装器改变旧运行源码指纹；没有放宽任何恢复校验。模型、保存间隔等实际配置仍由原入口记入运行清单，1.5B与7B必须使用不同run目录。
- config匹配只是架构检查，不能区分同架构的普通Qwen权重和Distill权重；必须核对模型来源。

## 4. 本入口默认参数

| 参数 | 默认值/说明 |
|---|---|
| 总训练步数 | 400 |
| 保存间隔 | 50；原完整训练checkpoint，用于恢复，不是自动导出的HF模型 |
| 验证间隔 | 50，与保存独立 |
| 训练题目 | 完整DeepScaleR训练parquet，不另划分 |
| 每步题数/每题回答 | 64 / 4 |
| 学习率 | 1e-6，沿用原配置，未为7B调优 |
| prompt / response上限 | 1024 / 8192，stage1协议不变 |
| actor动态token预算 | 9216 |
| 采样 | temperature1、top-p1、top-k关闭 |
| 并行 | 物理GPU0,1,2,3；TP/SP/FSDP均4；不开放8卡或多节点 |
| vLLM显存比例 | 0.7 |
| 模型训练方式 | 原全参数FSDP、梯度检查点、参数/优化器offload；不是LoRA |

7B比1.5B更占训练、采样和checkpoint资源；没有在本轮证明4×A6000能承受此预算。建议在4×H100上先做验收，硬件名称检查也不替代实际显存验收。若OOM，应另行确定资源参数，不自动缩减科学预算。

## 5. 给师兄的完整正式启动命令

先在师兄机器准备完整项目、依赖环境和完整7B HF目录。GitHub版本已包含训练/验证parquet及现有测试集，参见`data/README_ZH.md`。**下方项目目录和7B模型的`/实际路径/`必须改成师兄机器上的真实路径**；项目不要求位于你原来的绝对目录。

```bash
conda activate grpo
cd /实际路径/entropy-replay-code

# 短临时路径，避免Ray的AF_UNIX socket路径超过107字节。
mkdir -p /tmp/"$USER"-er
export TMPDIR=/tmp/"$USER"-er
export TEMP="$TMPDIR"
export TMP="$TMPDIR"
export RAY_TMPDIR="$TMPDIR"

bash scripts/run_stage1_distill_qwen7b.sh \
  --model-path /实际路径/DeepSeek-R1-Distill-Qwen-7B \
  --train-file "$PWD/data/deepscaler/train.parquet" \
  --val-file "$PWD/data/deepscaler/aime24.parquet" \
  --run-dir "$PWD/outputs/entropy_replay/stage1_distill_qwen7b_400step_seed20261007_v1" \
  --hardware-profile h100-four \
  --gpus 0,1,2,3 \
  --steps 400 \
  --save-freq 50 \
  --test-freq 50 \
  --seed 20261007 \
  --wandb-mode online \
  --wandb-project entropy-replay \
  --wandb-group stage1-distill-qwen7b-seed20261007 \
  --terminal-progress auto
```

A6000机器将`--hardware-profile h100-four`改成`a6000`，但不承诺7B长回答预算能在该硬件跑通。其他型号不在现有硬件profile中，不能直接冒用H100或A6000。

W&B需师兄账号已配置，联网失败不会自动降级；若要离线，显式改为`--wandb-mode offline`，以后另行同步。不要传递或打包你自己的API密钥。师兄在服务器上执行`wandb login`，交互输入他自己的Key；若写入你的团队项目，还需账号具有写入权限并填写正确的`--wandb-entity`。不传entity时沿用登录账号的默认位置，不能保证你能看到他的私有run。

## 6. 尚未完成的GPU验收与模型交付

本轮没有启动任何训练或下载模型。正式400步前，师兄应使用单独新目录、`--steps 2 --save-freq 1 --test-freq 1`做实际7B验收；不能把help/语法检查当作跑通。

每50步保存的是训练checkpoint，包含分布式恢复状态，不能只改目录名当HF模型使用。最终HF合并命令（GPU任务不与训练并行）：

```bash
export PYTHONPATH="$PWD:$PWD/verl${PYTHONPATH:+:$PYTHONPATH}"
python -B -m verl.model_merger merge \
  --backend fsdp \
  --local_dir "$PWD/outputs/entropy_replay/stage1_distill_qwen7b_400step_seed20261007_v1/global_step_400/actor" \
  --target_dir "$PWD/outputs/entropy_replay/stage1_distill_qwen7b_400step_seed20261007_v1/actor_hf"
```

保留原checkpoint以便续训；请返回运行清单、resolved_config、training_metrics.jsonl、driver.log、W&B链接和完整导出的HF模型清单。模型文件无需在本机下载，转移另行安排。
