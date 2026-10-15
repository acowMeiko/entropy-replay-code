# Entropy Replay 必要代码副本

> **2026-10-15：新增Distill-Qwen-7B压缩入口。** 给师兄先跑stage1请优先阅读[7B压缩交接说明](STAGE1_DISTILL_QWEN7B_ZH.md)，使用`scripts/run_stage1_distill_qwen7b.sh`。该入口读取已有7B HF目录，默认400步、每50步保存，不下载模型、不自动启动stage2，尚未做7B GPU验收。原1.5B入口和stage2行为不变。
>
> 此GitHub副本的内容范围见[GITHUB_PUBLICATION_ZH.md](GITHUB_PUBLICATION_ZH.md)。下方保留历史代码说明，不要把旧三组队列当作本次7B压缩命令。

2026-10-13：新训练默认每20个训练step保存checkpoint；训练内验证仍默认每50步。可分别用 --save-freq 和 --test-freq 覆盖。两步验收保持每步保存和验证。详见 VERIFICATION_CHECKPOINT20.md。

> 2026-10-11全链路入口与命令见[前四卡运行教程](ENTROPY_STAGE2_PIPELINE_GUIDE.md)。
> scripts/run_entropy_replay_pipeline.py默认仅展示计划，显式--execute才执行。
> 三组none → short_correct → random_correct各400步，六套评测和自动报告。
> 以下保留历史背景，本轮行为以新教程及VERIFICATION_20261011.md为准。

本机目录：`/home/czhu/workplace/entropy-replay-code/`。

来源：`/home/czhu/workplace/verl-train-main/`。从2026-10-10起，本目录是后续唯一维护版本；旧目录冻结保留，旧实验继续用旧代码。完整verl原样保留。本轮新增独立同步与中文注释，不自动补齐论文统计。

先读`CODE_GUIDE_ZH.md`：其中标明launcher、参数config、进入verl训练的位置、改动清单、同步命令与安全边界。真实检查记录见`VERIFICATION_20261010.md`。

## 保留的链路

| 内容 | 入口/模块 |
|---|---|
| 阶段一训练 | scripts/run_entropy_stage1.sh → entropy_replay.train → 原verl stage1 |
| 阶段二none/random_correct/short_correct | scripts/run_entropy_replay_stage2.sh；加--all-modes按顺序启动三组，调用run_entropy_replay_stage2_suite.py |
| 回放池采样 | scripts/run_entropy_replay_collect.sh → scripts/pre_rollout_diagnostics.py |
| 原始采样、进度及W&B | scripts/pre_rollout_diagnostics.py、scripts/rollout_progress.py、entropy_replay/tracking.py |
| 固定正确池构建 | scripts/build_entropy_replay_pool.py |
| MATH-500/AMC/GSM8K数据准备 | scripts/prepare_entropy_replay_eval.py、entropy_replay/benchmarks.py |
| 三套统一测试 | scripts/eval_entropy_replay_suite.py → scripts/eval_entropy_replay.py |
| 固定分组机制比较 | scripts/eval_entropy_replay.py compare、entropy_replay/evaluation.py |
| checkpoint合并HF | scripts/convert_ckpt.sh、verl/verl/model_merger/ |
| 模型身份与来源清单 | scripts/entropy_replay_artifact.py |
| 配置与源码身份检查 | entropy_replay/config.py、fingerprint.py、verl_source_sha256.json |
| 数学奖励与判分 | deepscaler/rewards/ |

外部scripts仅保留实验运行所需文件，包括包初始化、run_entropy_train.sh统一入口和stage2三组批量入口。不复制旧实验启动/评测脚本、测试脚本、等待/删除工具和训练集划分脚本。按当前约定直接使用完整DeepScaleR，不运行划分工具。三组启动与监控详见ENTROPY_STAGE2_THREE_RUNS.md。

`verl/`完整复制主副本目录，不再选择性裁剪：运行包、YAML、setup.py、pyproject.toml、requirements.txt、examples、tests、docs、scripts、docker及隐藏配置均保留。仅不复制Git历史和Python缓存。2026-10-10核对784个非缓存文件，文件集合和SHA-256全部一致；原verl文件内容不变。

## 数据与环境

2026-10-15：按用户要求，本GitHub仓库已加入完整40315条DeepScaleR训练数据及六套现有测试数据，详见[data/README_ZH.md](data/README_ZH.md)和[data/DATA_MANIFEST.json](data/DATA_MANIFEST.json)。smoke仅用于工程检查，不是正式测试结果。其余数据仍默认排除。

不包含模型权重、outputs、checkpoint、W&B日志、API密钥、conda环境、缓存或原项目Git历史。环境需单独准备，不能只凭本副本视为环境已经验收。

从本仓库根目录执行时，可使用随仓库提供的数据，例如：

```bash
--train-file "$PWD/data/deepscaler/train.parquet"
--val-file "$PWD/data/entropy_replay/eval_seed20261008/math500_smoke.parquet"
```

评测入口同样需显式指定数据或suite目录。师兄克隆此仓库后无需重新下载这些数据；需填写其机器上的项目、模型和输出路径。

## 使用边界与已知限制

- 本目录是后续唯一源码维护版本；原项目冻结保留，不在两边同时开发。
- 不从本目录继续原目录正在运行的训练。配置路径和外部源码文件清单发生变化，旧运行恢复身份可能不匹配。
- 新sync_server.sh/pull_results.sh调用scripts/sync_project.py，只同步服务器新目录；旧脚本保持不动。默认dry-run，回传到独立结果快照，不做源码双向同步。
- 训练仍是每完整step记录指标；尚未增加训练步内心跳和阶段实时监控。
- 新统一入口支持选择1/2/4个物理GPU编号，并等待所选卡空闲；1/2卡仅完成配置与CPU检查，未通过GPU验收。详见ENTROPY_GPU_LAUNCH.md。
- stage1和stage2默认400步、每题4回答。stage2的--all-modes顺序运行none/random_correct/short_correct，各400步；三组共1200步。每题回答数与论文协议仍需分别核对，不因复制自动更改。
- 完整DeepScaleR中的冲突标签仍会导致当前build_entropy_replay_pool.py拒绝构池。这是原版本已知限制，尚未新增保留全量训练但排除池中冲突题的改造。
- ACC、LEN由独立评测保存；LAC、固定前缀熵、固定轨迹NLL等缺失统计未因复制而实现。
- convert_ckpt.sh需要显式传实际actor checkpoint目录。模型身份脚本只保存/校验清单，不负责合并权重。

本轮新增独立同步工具和中文注释，验证完整verl哈希、原项目冻结、语法、帮助及CPU测试；不自动安装环境、正式上传或启动训练。详见VERIFICATION_20261010.md。
