# 前四卡stage2复现、回放对照与自动报告

> 2026-10-11选卡兼容修正：CUDA_VISIBLE_DEVICES只使用数字0,1,2,3；
> UUID仅作为身份观测，避免vLLM 0.8.5的int(UUID)异常。
> 如果已跑过修正前的v1，下面所有总run目录请改为stage2_four_gpu_seed20261007_v2，
> 首次执行v2不加--resume；保留v1失败记录。stage1路径不变。
> 服务器根分区曾只剩约4.2GB，重跑前必须检查磁盘；本轮不删除任何文件。

## 0. 边界和目标

复用已完成stage1第400步。stage2按none → short_correct → random_correct各400步；三组都从同一个stage1 HF起点开始，不串接权重。此次没有熵增干预，先观察熵及性能，不能提前宣称回放提高熵或防止坍缩。

唯一维护目录为本机/服务器`/home/czhu/workplace/entropy-replay-code/`。旧项目和整个`verl/`不修改、不裁剪。旧stage1有400步在线熵记录，但没有完整在线轨迹，不能补造。本轮不安装、不上传、不启动训练；GPU可用性仍需两步和32k预算smoke验收。外部源码变化后旧运行可能拒绝恢复，不能关闭身份校验。

## 1. 按运行顺序读代码

| 次序 | 外部位置 | 职责 |
|---|---|---|
| 1 | scripts/run_entropy_replay_pipeline.py | 总入口：队列、来源清单、严格恢复、逐组报告 |
| 2 | scripts/export_entropy_replay_checkpoint.py | 四份模型分片校验，调用原verl合并器，原子发布HF |
| 3 | scripts/prepare_entropy_replay_eval.py、entropy_replay/benchmarks.py | 六套完整测试集和多参考答案 |
| 4 | scripts/run_entropy_train.sh | Shell launcher：PYTHONPATH、等待GPU、启动Python |
| 5 | entropy_replay/train.py | 预检、运行清单、Ray、阶段分支 |
| 6 | entropy_replay/config.py的profile_overrides() | 我们的Hydra参数，不修改原YAML |
| 7 | entropy_replay/observations.py | 原奖励不变的观测包装，逐步轨迹诊断、本地日志提取 |
| 8 | entropy_replay/actor.py、buffer.py、losses.py | 仅回放组的固定正确池、回答NLL；none用原Worker |
| 9 | scripts/pre_rollout_diagnostics.py、build_entropy_replay_pool.py | stage1 HF采样2048题×8，筛选固定正确池 |
| 10 | scripts/eval_entropy_replay_suite.py、eval_entropy_replay.py | 六套最终评测，历史checkpoint只测MATH-500 |
| 11 | entropy_replay/entropy_probe.py、scripts/entropy_replay_probe.py | 固定128题前缀，全词表熵，四卡HF副本 |
| 12 | entropy_replay/reporting.py、scripts/report_entropy_replay.py | 本地记录生成Excel、PNG和SVG |
| 13 | entropy_replay/resources.py | 全部实际GPU入口共用前四卡锁 |

原代码只读查看：

- `verl/verl/trainer/config/ppo_trainer.yaml`和引用配置：默认值，外部参数覆盖。
- `verl/verl/trainer/l2s.py`：stage1沿用原`run_ppo()`，本轮不重训。
- `verl/verl/trainer/ppo/ray_trainer.py`的`RayPPOTrainer.fit()`：在线rollout、奖励、优势、更新、验证、保存。
- `verl/verl/trainer/ppo/metric_utils.py`：原指标计算，具体键以实际日志为准。

stage2的ExternalStageTwoTaskRunner使用原stage2奖励、原训练器init_workers()/fit()；none使用原Worker，回放组才使用外部Worker。stage2每步仍重新在线生成回答。回放是旧正确回答的监督NLL，不把旧样本当on-policy GRPO回答算优势，不替换原优化器或训练循环。

## 2. 参数清单

| 参数 | 当前设置 |
|---|---|
| 完整训练集 | 40315题DeepScaleR，不划分 |
| 题目batch / 在线回答n | data.train_batch_size=64；actor_rollout_ref.rollout.n=4 |
| mini-batch | actor.ppo_mini_batch_size=16；源码按n和并行布局归一化，不等于只用16条回答 |
| micro-batch | 动态；actor.ppo_max_token_len_per_gpu=9216 |
| 学习率 | actor.optim.lr=1e-6 |
| prompt / response | data.max_prompt_length=1024；max_response_length=8192 |
| 并行 | TP4 / SP4 / FSDP4 |
| 训练vLLM比例 / 温度 | 0.7 / 1 |
| 熵奖励系数 | actor.entropy_coeff=0，无提高熵干预 |
| 保存 / 验证 | trainer.save_freq=20；test_freq=50；两步验收均改为1 |
| 每组步数 / 配对种子 | --steps400；--seed20261007 |
| 回放 | --alpha0.05；--replay-count8每次优化器更新；--short-fraction0.25 |
| 固定回放来源 | 同一stage1 HF，2048训练题×8；不含测试题，不滚动更新 |
| 正式评测 | TP4、batch16、seed20261008、n1、T1、top-p1、prompt4096、response32768、mem0.6 |
| W&B | online；project entropy-replay；entity从WANDB_ENTITY或参数读取 |

设置位置为config.py；第一轮三组不分别调学习率、batch或生成预算。400步是25600次题目访问、102400条在线回答，不是完整40315题一轮，也不等于优化器只更新400次。题目顺序和重复访问以数据加载器为准。

stage1带长度衰减、stage2正确奖励，不能把二者奖励均值当同一个准确率。这里保持现有仓库8k训练预算和奖励版本，“复现”指固定实现基线，不保证与原文每项环境/超参数/结果逐字一致。

## 3. 服务器操作

进入新项目，先确认stage1模型分片确实存在。仅有config/tokenizer不能导出完整HF；本机没有权重时去服务器预检。数据可只读使用旧目录。后续一直使用同一组参数：

```bash
cd /home/czhu/workplace/entropy-replay-code
export PYTHONPATH="$PWD:$PWD/verl"
export PYTHONDONTWRITEBYTECODE=1
COMMON=(
  --stage1-run "$PWD/outputs/entropy_replay/stage1_full_deepscaler_400step_v1"
  --base-model /home/share/hcz/DeepSeek-R1-Distill-Qwen-1.5B
  --data-dir /home/czhu/workplace/verl-train-main/data/deepscaler
  --gsm8k-file /home/czhu/workplace/verl-train-main/data/raw/gsm8k/test.jsonl
  --run-dir "$PWD/outputs/entropy_replay/stage2_four_gpu_seed20261007_v1"
  --seed 20261007
  --wandb-mode online
  --wandb-project entropy-replay
)
python scripts/run_entropy_replay_pipeline.py "${COMMON[@]}"
python scripts/run_entropy_replay_pipeline.py "${COMMON[@]}" --preflight
```

默认只展示计划；--preflight只读结构、完整数据检查，不加载权重、不创建输出、不启动Ray/W&B。实际GPU验收：

```bash
python scripts/run_entropy_replay_pipeline.py "${COMMON[@]}" --execute --stop-after eval_smoke
```

会导出stage1、准备六套数据、独立none两步训练、每套8题32768预算smoke。检查网页、driver.log、两条完整步骤及对应轨迹/分片。smoke不是论文结果。验收后优先只完成基线400步：

```bash
python scripts/run_entropy_replay_pipeline.py "${COMMON[@]}" --execute --resume --stop-after train_none
```

继续剩下完整队列：

```bash
python scripts/run_entropy_replay_pipeline.py "${COMMON[@]}" --execute --resume
```

顺序：none400 → stage1回放池采样/筛选 → none六套评测/报告 → short400及评测/报告 → random400及评测/报告 → Base/stage1评测 → 历史checkpoint MATH-500 → 固定前缀熵 → 完整报告。none不等待回放池；两步验收不续训为正式none。

报告依赖在requirements-report.txt；脚本不安装。确认环境缺包后才手动：

```bash
python -m pip install -r requirements-report.txt
```

所有GPU任务仅物理0～3，每卡<1500MiB，每100秒检查，项目锁防本项目任务重叠；不终止别人进程，也不能阻止别人抢卡。固定熵用四个HF独立副本，生成评测用vLLM TP4，后端不同但都占前四卡。禁止单卡3090、0～7、训练期间并行评测。

失败停止后续，保留文件；同参数--resume可继续。评测可复制默认计划里的对应命令加--resume单独重试，再恢复总队列。已完成产物按内容/来源哈希验证，不重复训练。代码、配置、模型、数据改变会拒绝恢复；checkpoint之前缺少完整观测也拒绝，不补造记录。W&B身份不能恢复模型。

## 4. 哪些数据必须在训练时收集

训练子目录实际名称以默认计划为准：

- driver.log：原console/Ray详细日志，安静模式不刷终端仍捕获。
- training_metrics.jsonl：完整global_step的原标量及外部诊断，恢复去重；最后日志收齐才标完成。
- online_rollouts/：所有400步，每步256回答的题目、回答、奖励、组ID、准确token长度、EOS/触顶观测；只是保存已生成内容，不重新生成、不存全词表logits。
- replay_metrics.jsonl：回放NLL、条数、token数、平均长度、耗时、所属训练step。
- 原checkpoint、运行清单、状态：严格恢复依据。

必看：在线平均token熵、正确率诊断、奖励、回答长度/触顶比例、策略损失、grad_norm、阶段耗时、吞吐。还记录组内奖励方差、全对/全错、零方差和回答重复情况。timing_s/dump_rollout_generations用于实测落盘开销。EOS和触顶按mask/EOS/长度上限判断；不确定情况保留标记，不能统称正常结束。

在线熵来自更新前在线前缀，checkpoint是更新后权重；在线熵不能替代相同前缀实验。熵下降不自动等于错或坍缩。stage1历史已有400步在线熵，首约0.734、末约0.178，但中途非单调，不能凭两点下结论。

W&B仍由原训练器唯一写指标，采样/评测是独立run；完整一步结束后网页更新，不承诺长rollout内部实时token进度。不需要等400步，也无需手工网页导出。没指标先查第一步是否结束和driver.log。在线初始化失败明确停止，不静默切offline、不改网络；离线须显式设置并使用一致签名协议。

验证样例上传数0，关闭W&B console捕获/自动代码上传，不上传题目、完整思维链、轨迹、权重。凭据仅现有登录/环境变量，不写源码和清单。旧stage1.wandb只读提取到新目录，不新建run。

## 5. 训练后哪些任务不能省

完整六套：AIME24=30、Minerva=272、MATH-500=500、GSM8K=1319、AMC=83、OlympiadBench=675。保留多参考答案。预先检查所有prompt，超4096报错，不悄悄截断或减少预算。逐题保留token IDs、判分异常、触顶和长度。

每组最终评测后报告位于总run的reports/report_none/、report_short/、report_random/；全部补齐后reports/report_final/。独立报告版本避免恢复证据被后续覆盖。

results.xlsx：五模型×六基准分组表头、配色、最优值加粗、Sources来源。ACC百分比，LEN完整回答含思维链。LAC=ACC×sqrt(1−LEN/LEN_Base)，使用同协议实测Base；未测Base不填，超过Base长度“不适用”，Base自身“-”。Excel保留可重算公式/缓存。未测明确“未测”，不拿smoke/论文分数/旧不同预算代填。

Python PNG/SVG：

1. main_table：主表图。
2. accuracy_length：MATH-500，ACC实线圆点/LEN虚线方点。Base0，stage1的100/200/300/400，stage2三组各500/600/700/800；边界400。缺失留空，不用训练batch准确率代替测试。random不是原文OE。
3. online_entropy：每步原始值和注明的20步尾随平均，单位nats。
4. fixed_prefix_entropy：固定128道MATH-500、每题≤512回答位置，同tokenizer、同前缀、T1，全词表熵；排除题目/padding，保存逐题逐位置和token加权均值。

首份报告Base未测时LAC/部分曲线空缺是正常的。历史曲线需要实际导出并推理每个checkpoint。固定前缀来源于stage1完整MATH-500评测，统一种子抽题，不再按正确或短答案筛选，避免偏差；所有模型前缀指纹一致。report_sources.json记录来源及SHA。

只重画已有数据（CPU）：

```bash
python scripts/report_entropy_replay.py \
  --spec outputs/entropy_replay/stage2_four_gpu_seed20261007_v1/report_spec.json \
  --output-dir outputs/entropy_replay/stage2_four_gpu_seed20261007_v1/reports/manual_revision_v1
```

## 6. 同步与验收

新项目sync_server.sh --dry-run预览，确认后--apply；本轮不自动上传。服务器只读验证：

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD:$PWD/verl" python -c 'import verl; print(verl.__file__)'
```

必须指向新目录verl/verl/__init__.py，不能是旧版本安装。

正式验收：每组400完整步骤、256在线回答/步；原奖励张量一致；六套完整逐题结果；统一前缀身份；报告可追溯。GPU两步/32k验收、长训稳定性和落盘速度损失仍须真实运行，不能用CPU测试代替。检查记录见VERIFICATION_20261011.md。
