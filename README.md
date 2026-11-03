# Stage1 / G1 / G2 实验代码

本目录现在使用一份配置、一个入口和相互隔离的实验分支：

- **Stage1**：保持原 Stage1 奖励定义，不使用回放。
- **G1**：保持原 Stage2 的正确性奖励和标准 GRPO 目标，使用更高温度和 8 路采样。
- **G2**：Prefix-Guided Recovery；阶段5代码已完成，正式训练由GPU验收凭证保护。
- **Test**：独立运行六个正式数学数据集的统一评测。

当前推荐入口只有 [`main.py`](main.py)，当前唯一需要手工修改的实验参数文件是
[`config.py`](config.py)。历史回放代码仍原位保留，供以后实现 G2 时参考，但不会被新入口调用。

## 代码结构

```text
entropy-replay-code/
├── config.py                       # 唯一用户配置文件
├── main.py                         # 唯一推荐入口
├── entropy_replay/
│   ├── common/
│   │   ├── config_schema.py        # 配置加载与科学约束校验
│   │   ├── verl_adapter.py         # 根配置转为 Verl/Hydra override
│   │   ├── runtime.py              # 只读预检、GPU租约、训练装配
│   │   ├── observations.py         # G1/G2统一观测协议
│   │   └── export.py               # checkpoint合并为HF模型
│   ├── stage1/
│   │   ├── runner.py               # Stage1入口（命令不变）
│   │   ├── task_runner.py          # 原训练器的外部装配
│   │   └── observations.py         # Stage1只读指标和逐回答记录
│   ├── stage2/
│   │   ├── common.py               # G1/G2共享科学约束
│   │   ├── g1.py                   # 高探索标准GRPO
│   │   ├── g2.py                   # G2远端训练装配
│   │   ├── g2_actor.py             # 三Loss同优化器更新
│   │   ├── g2_core.py              # 显式正确性与K分组
│   │   ├── g2_online.py            # 历史匹配、选择和引导指标
│   │   ├── g2_trainer.py           # 阶段3在线调度
│   │   └── g2_worker.py            # 按剩余长度分桶生成
│   └── test/runner.py              # 六数据集评测分支
├── tests/                          # 新入口CPU测试
├── entropy_replay/*.py             # 原有实现及历史回放算法源码
├── scripts/                        # 原有辅助和历史实验脚本
└── verl/                           # 随仓库保留的Verl副本，不修改
```

分支采用延迟导入。Stage1 不加载 Stage2；G1 不加载 G2 或旧回放模块；Test 不加载训练引擎。

## 第一步：修改配置

打开根目录 `config.py`，按编号修改：

1. `PATHS`：模型、数据、训练输出、HF导出和评测路径。
2. `RUNTIME`：GPU、随机种子、Ray、W&B、终端和导出行为。
3. `STAGE1`：Stage1 的全部生成、优化、批量和并行参数。
4. `STAGE2_SHARED`：G1 与未来 G2 共同固定的公平比较参数。
5. `G1`：标准 GRPO 且明确禁用 replay。
6. `G2`：Prefix-Guided Recovery参数与阶段5 GPU验收门。
7. `TEST`：六数据集和全部推理参数。

不要在 `main.py` 或 runner 中改实验数值。旧 `entropy_replay/config.py` 只是历史导入兼容层，
不保存第二套活动参数。

## 统一命令

先执行只读预检。预检不初始化 CUDA/Ray，不创建输出目录：

```bash
cd /home/czhu/workplace/entropy-replay-code

python main.py --task stage1 --preflight
python main.py --task stage2 --group G1 --preflight
python main.py --task test --target stage1 --preflight
```

正式启动与恢复：

```bash
# Stage1
python main.py --task stage1
python main.py --task stage1 --resume

# Stage2：G1
python main.py --task stage2 --group G1
python main.py --task stage2 --group G1 --resume

# 独立评测
python main.py --task test --target stage1
python main.py --task test --target G1
python main.py --task test --target G2
python main.py --task test --target all
```

命令行只选择任务；温度、采样数、长度、批量和学习率统一在 `config.py` 修改。

## Stage1 启动即采集的数据

`python main.py --task stage1` 不需要增加参数。Stage1 会继续调用原 L2S 奖励和原
`RayPPOTrainer`，但在其外部读取已经产生的奖励、旧策略熵和优化指标。观察器不会修改奖励张量、
优势、采样结果、梯度或优化器。

正式配置要求 `RUNTIME["wandb_mode"] = "online"`。W&B 登录、连接或初始化失败时停止，
不会静默改成本地模式。每个训练 step 实时记录：

- 回答长度的 mean、median、p10、p90，正确/错误回答长度及 EOS、触顶比例；
- raw accuracy、格式有效率、raw score；
- Stage1 shaped reward、逐回答优势和 reward 统计；
- `correct_0_of_4` 至 `correct_4_of_4`、全错/混合/全对及组内奖励方差；
- token/response 熵和 1–16、17–32、33–64、65+ 位置熵；
- 原 Verl 的 PG loss、梯度、clip、学习率、step/rollout/update 时间、吞吐和显存。

`actor/clip_fraction`、`actor/learning_rate`、`timing_s/rollout` 和
`timing_s/policy_update` 是原 Verl 指标的清晰别名。`stage1/reward_*` 明确表示 shaped reward；
KL 关闭只保存在配置与 manifest 中，不制造 KL 曲线。某一步没有正确或错误子集时，对应条件均值
留空而不是填零。

同一份最终标量先写入 `<run_dir>/training_metrics.jsonl`，再交给 W&B，因此两处数值同源。
`online_rollouts/<step>.jsonl` 每步保存题目标识、组号、样本号、正确性、格式、原始分数、
shaped reward、长度、EOS/截断、response 熵和 16/32-token 前缀哈希。完整文本与 token 只在
第1步、checkpoint 步和最终步保存；策略由 `STAGE1["observation"]` 控制。

默认 Stage1 每步必须得到 `64 × 4 = 256` 行。行数、组大小、必需优化指标或任一 JSONL 写入
不完整时，训练会明确失败，不能把缺失观测的运行标记为完成。

## G1 定义

G1 是高探索标准 GRPO，不是旧回放算法，也不是对 Verl 原配置的逐参数复现。

| 参数 | G1 |
|---|---:|
| 每题 rollout | 8 |
| temperature | 1.2 |
| prompt上限 | 1536 |
| response上限 | 8192 |
| 总步数 | 400 |
| train batch | 64 |
| PPO mini batch | 16 |
| PPO micro batch | 4 |
| learning rate | 1e-6 |
| top-p / top-k | 1.0 / -1 |
| replay | 关闭 |
| KL loss / KL reward | 关闭 / 关闭 |
| entropy bonus | 0 |

每个完整训练步应有 `64 × 8 = 512` 条在线轨迹，每题固定 8 条回答，正确数量范围为 0–8。
运行清单会保存以下相对原 Verl Stage2 的主动差异：

| 参数 | 原 Stage2 | G1 |
|---|---:|---:|
| rollout | 4 | 8 |
| temperature | 1.0 | 1.2 |
| prompt | 1024 | 1536 |
| response | 4096 | 8192 |
| steps | 800 | 400 |
| PPO micro batch | 4 | 4 |

奖励函数、`adv_estimator=grpo`、`adv_isreward=False` 和无 KL/熵奖励约束保持不变。

## G1/G2 统一观测

G1 已使用未来 G2 也必须遵守的基础观测协议：

```text
rollout
  → question_group_id / step
  → response / correctness / reward
  → token长度 / EOS / 截断状态
  → 在线熵和组内正确数量统计
  → training_metrics.jsonl、online_rollouts、run_manifest.json
```

组大小和每步行数从配置读取，不再写死为 4 和 256。未来 G2 可以增加自己的字段，但不能改变
这些公共字段，也不能把 G2 专属指标写回 G1。

## G2 Prefix-Guided Recovery 当前边界

G2的离线Base正确P4−历史库构建器已经独立实现：

```bash
# 只读检查数据、模型和tokenizer，不创建输出目录
python scripts/build_g2_prefix_history.py --phase preflight

# 2→4→8累计生成；只给尚未达到2条正确轨迹的问题继续采样
python scripts/build_g2_prefix_history.py --phase generate

# Base与Stage2初始模型分别进行teacher-forced步骤评分，构造正支持下降P4−
python scripts/build_g2_prefix_history.py --phase score-p4 --resume

# 固定选择support_delta最大、再选较短前缀、最后按response哈希打破平局
python scripts/build_g2_prefix_history.py --phase finalize --resume
```

也可以用 `--phase all` 连续执行。输出位于 `PATHS["g2_history_pool_dir"]`，包括完整正确
Base轨迹、全部有效P4−、每题固定选择结果、模型/数据/tokenizer身份和签名manifest。

阶段3已接通在线数据流：显式K=0筛选、签名历史库匹配、确定性最多8题选择、P4−条件
后缀生成、完整答案复判、独立引导组Advantage和仅Suffix有效的策略mask。原始与引导
rollout都在参数更新前完成，并记录同一policy version。按256-token剩余预算向下分桶，
保证`prefix + suffix <= 8192`。

阶段4已经把两类辅助信号接入同一个Actor和同一个优化器：Suffix GRPO只覆盖当前模型生成
的后缀token；Prefix NLL使用原始题目Prompt，只监督Base P4−前缀。两者先按题目归一化，
再固定除以`B_guide=8`，不会因本步只有一道成功题而放大。辅助数据只在首个PPO optimizer
边界消费一次，不随mini-batch或PPO epoch重复；随后与该mini-batch的标准GRPO梯度一起裁剪、
执行同一个`optimizer.step()`。λ、β同时设为0时完全跳过历史库和引导生成，保持标准GRPO路径。

阶段5提供与正式训练相同的四卡`SP=FSDP=4`拓扑验收。验收只把训练步数缩短为2，
每一步保存checkpoint，关闭耗时的训练内验证；采样数、温度、Batch、三项Loss和模型均不改。
先执行：

```bash
python main.py --task stage2 --group G2 --acceptance --preflight
python main.py --task stage2 --group G2 --acceptance
```

程序会自动检查：两步指标完整、最终Actor与dataloader checkpoint存在、W&B身份一致、
标准GRPO/Suffix GRPO/Prefix NLL三条分支均产生非零梯度、辅助Loss只按一次optimizer注入语义
消费。全部通过后才生成签名凭证：

```text
outputs/entropy_replay/experiments/g2_phase5_acceptance.json
```

验收中断后可以从最后一个完整checkpoint继续；G2专属指标会自动截断到同一恢复边界：

```bash
python main.py --task stage2 --group G2 --acceptance --resume
```

只读查看凭证或重新审核已完成目录：

```bash
python scripts/verify_g2_phase5.py --phase status
python scripts/verify_g2_phase5.py --phase audit
```

凭证会绑定当前源码、`config.py`、Stage1模型、训练数据和Base前缀历史池；任一项改变后旧凭证
自动失效。正式训练命令只有在凭证有效时才会连接W&B、等待GPU或创建正式运行：

```bash
python main.py --task stage2 --group G2 --preflight
python main.py --task stage2 --group G2
```

原计划中的“两题单卡”没有沿用，因为当前正式训练固定为四卡序列并行；单卡验收不能证明
四卡FSDP/SP梯度与checkpoint链路正确。若验收两步内没有自然出现有效Prefix或Suffix信号，
审核会明确失败而不会伪造通过；此时应换新的验收输出目录并增加`G2.acceptance.steps`，不能
关闭必需梯度检查来放行正式训练。

当前方法名为 Prefix-Guided Recovery。EDCR、EDRC、Selective Token Replay 等历史名称都不代表当前G2。

旧算法源码不移动、不删除，主要参考位置包括：

- `entropy_replay/actor.py`
- `entropy_replay/buffer.py`
- `entropy_replay/worker.py`
- `entropy_replay/losses.py`
- `entropy_replay/replay_signal.py`
- `entropy_replay/edcr_protocol.py`
- `scripts/run_entropy_replay_*.py`
- `scripts/run_entropy_edcr_suite.py`

这些文件只作为历史源码参考，不会被当前G2入口或历史库构建器导入。

## Test 六数据集

默认正式清单为：AIME24、Minerva、MATH500、GSM8K、AMC、Olympiad。`TEST.subset` 可取：

- `full`：正式评测。
- `smoke`：只验证执行链路，不可作为论文结果。

`PATHS["test_models"]` 必须为目标填写有效 HF 模型目录。`--target all` 如果任意目标为空或不存在，
会一次性列出缺失项并终止，不会静默跳过。每个目标输出：

```text
outputs/evaluations/<target>/<subset>/
├── evaluation_suite_manifest.json
├── benchmark_results.json
├── benchmark_results.csv
└── <benchmark>/                 # 逐题轨迹和子运行清单
```

本阶段不自动生成 Excel、PNG、SVG 或论文 source-data。

## 训练输出和 HF 导出

训练输出目录在 `PATHS` 中设置，主要文件包括：

```text
<run_dir>/
├── run_manifest.json            # 模型、tokenizer、数据、源码、配置和W&B run ID
├── resolved_config.json         # 实际Verl配置
├── driver.log
├── training_metrics.jsonl
├── online_rollouts/             # Stage1每步只读轨迹；指定步含完整文本/token
├── latest_checkpointed_iteration.txt
└── global_step_<N>/actor/       # 分布式训练checkpoint
```

`RUNTIME["export_hf_after_training"] = True` 时，完整训练成功后调用仓库内 Verl merger，导出到
对应的 `stage1_export_dir` 或 `g1_export_dir`。默认是 `False`，避免误覆盖已有模型。

## 不可修改边界

- `/home/czhu/workplace/verl-train-main`：只读参考和数据来源，不修改。
- 本仓库 `verl/`：保留的运行依赖，不修改核心代码。
- Stage1 奖励、Stage2 正确性奖励和 GRPO 目标：本轮不改变。
- 已有 `outputs/`：不移动、不重写；新运行必须使用新的空目录，恢复时显式加 `--resume`。

## 验证

CPU 测试：

```bash
python -m unittest discover -s tests -v
python -m compileall -q main.py config.py entropy_replay tests
```

在正式 400 步训练前，应把 `total_steps/save_freq/test_freq` 临时改成 `2/1/1`，使用单独新输出目录
完成真实 GPU 冒烟；验收后再恢复正式配置。不要把 CPU 预检当作 GPU 训练已经跑通。

## 独立前缀恢复小实验

该实验不是 G2 训练，不修改权重，也不导入 `entropy_replay/stage2/g2.py`。所有参数位于
`config.py` 的 `PREFIX_PROBE`，结果只写入 `outputs/prefix_probe/<run_name>/`。

```bash
# 只读数据和tokenizer；不创建输出、不启动GPU
python scripts/probe_prefix_recovery.py --phase preflight

# 使用 Step150 n=8 全错 + Base存在正确轨迹的标准筛选40题
python scripts/probe_prefix_recovery.py --phase screen

# 创建 P1/P2/P3/P4 前缀和待审核边界表
python scripts/probe_prefix_recovery.py --phase prepare
```

首次 `prepare` 会在 `prefix_review.csv` 中将每题标为 `pending`。只允许调整
`approved_p1_step` / `approved_p2_step` / `approved_p3_step` 的边界编号，确认后把
`review_status` 改为 `approved`，然后继续：

```bash
python scripts/probe_prefix_recovery.py --phase prepare --resume
python scripts/probe_prefix_recovery.py --phase probe-dev --resume
python scripts/probe_prefix_recovery.py --phase probe-confirm --resume
python scripts/probe_prefix_recovery.py --phase analyze --resume
```

`--phase all` 在首次运行时也会停在人工边界审核处，不会绕过审核直接续写。
推理使用 GPU `0,1,2,3,5,6,7` 的七个独立 TP1 副本；GPU4不使用，3090 不会成为
前四张卡的同步屏障。

## 历史文档

`EDCR_RUN_GUIDE_ZH.md`、`ENTROPY_STAGE2_PIPELINE_GUIDE.md`、`ENTROPY_STAGE2_THREE_RUNS.md`、
`POOL_RECOVERY_GUIDE_ZH.md` 等描述历史回放实验。它们可以用于理解旧代码，但其中命令不是当前推荐入口。
