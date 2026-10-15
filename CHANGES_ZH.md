# 本轮改动清单（2026-10-10）

## 2026-10-13：每20步保存checkpoint

- config.py新增统一的DEFAULT_SAVE_FREQ=20，训练参数解析和配置回退都使用它。
- Stage 1、Stage 2单次训练以及三组调度默认每20步保存；显式 --save-freq 仍可覆盖。
- 全链路pipeline和EDCR队列正式训练每20步保存；两步验收仍每步保存。
- EDCR正式协议检查使用相同的20步保存要求，没有放宽旧运行身份校验。
- 训练内test_freq默认仍为50；本次没有增加六数据集评测、W&B曲线或三卡评测功能。
- 更新启动示例，避免显式50步覆盖新默认；已完成实验的清单和checkpoint未修改。
- 本机CPU核查结果见VERIFICATION_CHECKPOINT20.md；没有上传服务器或启动训练。

## 2026-10-11追加

- 新pipeline入口：基线先跑、严格恢复、逐组报告、历史评测、固定前缀熵。
- resources.py：仅物理0～3、项目锁、空闲检查，不终止其他进程。
- config/train/observations/actor：原轨迹接口、本地完整步骤、组内诊断、回放step；原奖励/优化器/verl不变。
- benchmarks及评测入口：完整六套、多参考、4096/32768预算、拒绝prompt截断、原子发布。
- export_checkpoint入口：分片/来源校验、沿用原合并接口、HF原子发布。
- entropy_probe及入口：128题相同前缀、回答位置全词表熵。
- reporting及入口：Excel ACC/LEN/LAC及来源、PNG/SVG、未测不填造。
- 新CPU测试与requirements-report.txt；未安装、同步或启动训练。

位置、参数、命令详见ENTROPY_STAGE2_PIPELINE_GUIDE.md；真实检查见VERIFICATION_20261011.md。

所有改动仅在`/home/czhu/workplace/entropy-replay-code/`。原目录不修改，verl不修改。调用链与检查方法见CODE_GUIDE_ZH.md。

## 新增：独立同步与检查资料

| 新增文件 | 为什么增加 |
|---|---|
| sync_server.sh | 本机源码单向上传入口，默认只读预览 |
| pull_results.sh | 指定运行结果回传入口，默认排除权重，独立快照 |
| scripts/sync_project.py | 用户/目录/源码冲突检查、备份、完整verl核验、回传校验 |
| scripts/test_sync_project.py | 14项本机临时目录模拟测试，不联系真实服务器 |
| .rsyncignore | rsync过滤规则，先完整放行verl，排除运行产物及常见凭据 |
| VERL_FULL_SHA256.json | 固定784个非缓存文件的完整verl版本清单 |
| CODE_GUIDE_ZH.md | 中文启动、参数、训练、回放、监控和同步导读 |
| CHANGES_ZH.md / VERIFICATION_20261010.md | 区分本轮改动与已有实验扩展，保留真实验证记录 |

## 仅增加中文注释：25个已有外部文件

scripts：

- __init__.py、run_entropy_train.sh、run_entropy_stage1.sh、run_entropy_replay_stage2.sh、run_entropy_replay_stage2_suite.py
- run_entropy_replay_collect.sh、pre_rollout_diagnostics.py、rollout_progress.py、build_entropy_replay_pool.py
- prepare_entropy_replay_eval.py、eval_entropy_replay.py、eval_entropy_replay_suite.py、entropy_replay_artifact.py、convert_ckpt.sh

entropy_replay：

- __init__.py、train.py、config.py、worker.py、actor.py、losses.py、buffer.py
- tracking.py、fingerprint.py、evaluation.py、benchmarks.py

注释说明各模块职责；config.py、train.py和统一launcher另外标注关键功能段。已逐文件验证：Python执行AST（忽略模块文档字符串）与Shell非注释执行行未改变。

README.md、ENTROPY_GPU_LAUNCH.md、ENTROPY_STAGE2_THREE_RUNS.md更新新目录维护约定和启动路径；数据采用旧目录绝对路径只读引用，输出仍在新目录。

## 不是本轮新增的算法

none/random_correct/short_correct三组、固定正确轨迹池、外部Worker/Actor/NLL、W&B配置、独立测试collect/compare均已存在，本轮未改算法、参数、奖励或指标。

全部verl源码/YAML原样保留。注释会改变外部源码指纹，旧实验必须保留旧代码恢复；本轮没有放宽校验，也没有正式上传或启动训练。
