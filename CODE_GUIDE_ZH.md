# 新版本代码检查导读

> 2026-10-11新增串行全链路、完整数据收集和自动报告，按运行顺序请先读
> [ENTROPY_STAGE2_PIPELINE_GUIDE.md](ENTROPY_STAGE2_PIPELINE_GUIDE.md)。
> 本文保留2026-10-10的结构说明；旧三套测试/先随机回放描述不再是最新运行协议。

本机维护目录：`/home/czhu/workplace/entropy-replay-code/`。服务器目标同名。旧`verl-train-main`冻结保留，不再作为本轮修改或同步目标。

## 1. 顺着启动链检查

```text
run_entropy_stage1.sh ───────────────────────────────┐
run_entropy_replay_stage2.sh（单组）─────────────────┤
run_entropy_replay_stage2.sh --all-modes             │
  → run_entropy_replay_stage2_suite.py（三组预检/顺序）┤
                                                   ↓
scripts/run_entropy_train.sh（launcher：选卡、等待、启动）
  → python -m entropy_replay.train
  → 预检 / config.py参数覆盖 / Ray初始化
      stage1 → verl.trainer.l2s.run_ppo
      stage2 → ExternalStageTwoTaskRunner
                 → 原L2SRewardManager / 原RayPPOTrainer
                 → init_workers() → fit()
```

launcher是“启动器”，不是强化学习训练循环；Ray是分布式任务与Worker的组织层，vLLM负责在线生成回答。

逐项检查位置（项目根目录下）：

| 内容 | 文件 / 函数 | 你要检查什么 |
|---|---|---|
| GPU启动器 | `scripts/run_entropy_train.sh` | 物理GPU编号、1500MiB阈值、100秒轮询；通过UUID选卡，不保证独占 |
| 两阶段入口 | `scripts/run_entropy_stage1.sh` / `run_entropy_replay_stage2.sh` | 默认400步；stage2的--all-modes调度三组 |
| 三组调度 | `scripts/run_entropy_replay_stage2_suite.py` | 先三组预检，再顺序训练；同一stage1 HF起点，失败立即停止 |
| Python入口 | `entropy_replay/train.py: main/input_preflight` | 模型/数据/设备/来源检查、输出锁、W&B身份、日志、阶段分支 |
| 公共参数 | `entropy_replay/config.py: profile_overrides` | Hydra覆盖项，修改这里而非verl YAML |
| 默认参数解析 | `entropy_replay/train.py: parser` | steps/seed/alpha/pool/日志选项的默认值 |
| 原配置 | `verl/verl/trainer/config/ppo_trainer.yaml` | 只读；Hydra还读取其defaults引用的配置 |
| 进入原训练 | `entropy_replay/train.py: ExternalStageTwoTaskRunner.run` | none用原Worker，回放组用外部Worker；原奖励与fit保持 |
| 原循环 | `verl/verl/trainer/ppo/ray_trainer.py: RayPPOTrainer.fit` | 在线rollout、奖励、优势、更新、指标、验证、保存 |
| 回放装配 | `entropy_replay/worker.py` / `actor.py` / `losses.py` | 固定池身份、监督NLL、共享原优化器；不是把离线轨迹当在线GRPO数据 |
| 回放池 | `scripts/build_entropy_replay_pool.py` / `entropy_replay/buffer.py` | 正确性筛选、模型来源、随机正确和题内短正确选择 |
| 监控 | `entropy_replay/tracking.py` | W&B参数、Ray环境、终端开关与driver.log；不保存API key |
| 测试 | `scripts/eval_entropy_replay_suite.py` / `eval_entropy_replay.py` | 独立collect与compare，原始轨迹落盘，不更新模型 |

## 2. 参数与实验边界

| 参数 | 当前值 / 修改位置 |
|---|---|
| 总步数 | 两阶段默认400，命令行--steps覆盖；三组各400，共1200 |
| 训练题目batch | 64，config.py |
| 每题在线回答 | 4，config.py的rollout.n；每step通常256条回答 |
| prompt/response上限 | 1024 / 8192 token，config.py |
| 学习率 | 1e-6，warmup10、weight_decay0.1，config.py |
| mini-batch / 更新轮数 | 16 / ppo_epochs=1；mini-batch经原代码归一化，不直接等于16条回答 |
| 动态micro-batch | 开启，actor token预算默认9216；不是单靠固定micro-batch8决定实际批次 |
| TP/SP/FSDP | 所选GPU数N；支持参数化1/2/4，只有4卡已验收 |
| vLLM显存比例 | 0.7，config.py |
| 保存/验证 | 默认每20步保存checkpoint、每50步训练内验证；--save-freq/--test-freq分别覆盖 |
| 回放 | alpha0.05、replay-count8、short-fraction0.25 |
| W&B | 默认online、project entropy-replay；命令行覆盖，entity也可读WANDB_ENTITY |

epoch是训练数据遍历次数。400是总step限制，不是一个epoch的定义。stage1和stage2都在线重新生成回答；回放只给stage2增加辅助约束。

stage1调用本版本原长度奖励路径，奖励均值不是准确率。当前stage2采用正确1/错误0且关闭KL奖励，可用`critic/rewards/mean`观察在线正确率；`response_length/mean`是平均回答token数。独立测试集结果必须另评checkpoint。训练指标每个完整step结束才上传，不承诺rollout内部实时token进度。

本版本原stage2源码里长度惩罚未启用，因此“none基线”表示本源码版本原方法，不宣称逐项完全等同论文。固定前缀熵、论文全套图表/Excel和W&B云端历史导出不是本轮新增功能。

## 3. 新版本同步：先预览再执行

在本机WSL运行：

```bash
cd /home/czhu/workplace/entropy-replay-code
bash sync_server.sh --dry-run
# 确认输出只指向新目录，且没有运行产物后，再执行：
bash sync_server.sh --apply

# 换成你的真实运行相对路径；默认只读预览：
bash pull_results.sh entropy_replay/stage2_three_400_v1/none --dry-run
bash pull_results.sh entropy_replay/stage2_three_400_v1/none --apply
# 需要checkpoint和HF权重时显式选择：
bash pull_results.sh entropy_replay/stage2_three_400_v1/none --apply --include-models
```

同步实现位于`scripts/sync_project.py`，顶部集中定义本机路径、服务器目标、备份目录、结果快照目录及既有SSH命令。复用当前Windows SSH身份文件，不修改SSH配置；该脚本在本机WSL运行，服务器只需已有python3和rsync。

源码上传默认dry-run、无删除参数，覆盖前远端备份。服务器独有源码或目录类型冲突会停止。第一次apply才创建目标。`VERL_FULL_SHA256.json`保存784文件完整清单，上传前核对本机、上传后核对远端；清单不是动态自动更新的允许列表。

结果默认不包含global_step目录、checkpoint或权重，下载到`/home/czhu/workplace/entropy-replay-results/node237/`的全新快照。回传时仍在训练可能产生不一致，会保留快照并提示重新下载；不是原子备份。指标仅回传本机已有日志/结果，不自动从W&B网页导出历史。

排除规则先排除Git/Python缓存，再显式放行完整verl，避免其docs/tests/examples被误排除；项目级数据、模型、运行产物、常见凭据不会上传。请勿把密钥放入源码或verl；过滤规则不能识别任意命名的秘密文件。

新项目不自带数据/权重。显式指定既有绝对路径，例如训练数据`/home/czhu/workplace/verl-train-main/data/deepscaler/train.parquet`，验证数据同理。stage2必须给阶段一HF模型及匹配池路径，不使用base模型替代。新实验--run-dir放在新项目`outputs/entropy_replay/`内。

## 4. 服务器只读核验

登录服务器、激活已有grpo环境后执行：

```bash
cd /home/czhu/workplace/entropy-replay-code
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD:$PWD/verl" python - <<'PY'
from pathlib import Path
import importlib.util
p=Path(importlib.util.find_spec('verl').origin).resolve()
print('实际verl入口:', p)
assert p == Path.cwd()/'verl/verl/__init__.py'
print('新目录verl路径检查通过')
PY
```

无需重新pip安装verl：launcher给主进程和Ray明确设置新目录PYTHONPATH。用绝对数据路径做--preflight，再在全新输出目录做两步GPU验收；CPU检查不能证明GPU训练成功。

## 5. 改动如何辨认

- 【本轮新增】：sync_server.sh、pull_results.sh、sync_project.py、test_sync_project.py、过滤文件、完整verl清单、本导读与检查记录。
- 【本轮注释】：外部scripts与entropy_replay添加中文职责和关键功能段说明；不改执行语句、参数默认值或奖励。
- 【已有实验扩展】：三组stage2调度、回放Worker/Actor/池、W&B模块和独立评测，不是本轮重写。
- 【沿用原接口】：全部verl源码/YAML、原阶段一接口、原阶段二奖励/训练循环/优化器/checkpoint保存。

外部源码注释也会改变experiment_sources身份：旧实验请在旧目录与旧代码恢复，新目录用于新实验。不放宽清单校验，不在运行中覆盖代码。README与三组教程中的维护路径以新目录为准。
