# EDCR运行与检查教程

## 边界与当前验收状态

只使用 `/home/czhu/workplace/entropy-replay-code` 外部代码，原项目和全部verl不改。
旧三组默认队列仍是 none/short_correct/random_correct；新实验用独立入口，不自动加入旧队列。
源码更新会改变外部指纹：旧运行不能拿新代码强行恢复。服务器旧任务运行期间不要同步新代码。
本机旧外部版本保存在 `/home/czhu/workplace/entropy-replay-external-versions/edcr-before-20261013/`。
本轮CPU检查不等于四卡验收，没有启动训练或上传。真实检查记录见 VERIFICATION_EDCR.md。

## 按调用顺序看代码

1. `scripts/run_entropy_edcr_suite.py`：新实验队列，默认dry-run，显式 `--execute` 才训练。
2. `scripts/run_entropy_train.sh`：原launcher，等待物理0～3卡<1500MiB，每100秒检查。
3. `entropy_replay/train.py`：参数、预检、身份清单、Ray、原奖励及训练器装配。
4. `entropy_replay/config.py`：Hydra运行时参数覆盖，不编辑YAML；G3显式覆盖熵系数。
5. `entropy_replay/worker.py`：仅回放组外部Actor，仍共享原FSDP模型、优化器和checkpoint。
6. `entropy_replay/actor.py`：在原optimizer_step前累加辅助梯度；full沿用旧NLL路径。
7. `entropy_replay/replay_signal.py`：仅辅助前向暂时换实例回调，SP gather/unpad及回答预测移位。
8. `entropy_replay/entropy_direction.py`：FP32分块H/B/目标log-prob、D、门控、原长度归一化。
9. `entropy_replay/observations.py`：原返回张量不改，追加熵口径、0～4正确组比例与本地记录。
10. `scripts/evaluate_entropy_edcr.py`：串行导出、开发或正式评测、机制实验和报告。
11. `entropy_replay/edcr_reporting.py`：配对区间、覆盖/成本、动机与机制图；主表沿用reporting.py。

verl实际训练仍是 `verl/verl/trainer/ppo/ray_trainer.py:RayPPOTrainer.fit()`。
原配置是 `verl/verl/trainer/config/ppo_trainer.yaml`。**你不需要修改其中任何一行。**

## 全部科学参数

| 参数 | 固定值与修改位置 |
|---|---|
| 起点 | 同一stage1第400步完整HF模型；`--stage1-model`，不能接上一组 |
| 数据 | 完整40315题DeepScaleR；`--train-file`，没有训练划分 |
| steps/seed | 队列 `--steps 2/100/400`，`--seed 20261007`，不同预算新目录 |
| 训练题/在线回答 | config.py：64题/step，每题4回答，400步=25600题目访问 |
| mini/micro | mini=16，原Worker还按回答数和并行布局归一化；动态token预算9216 |
| 优化 | lr1e-6、warmup10、weight decay0.1、ppo_epochs1、grad_clip1 |
| 裁剪 | low0.2/high0.28/clip_c10；KL奖励和KL loss均关闭 |
| 长度 | prompt1024/response8192；不新增长度奖励或惩罚 |
| 采样 | T1、top-p1、top-k=-1；EOS生效 |
| 并行/显存 | TP=SP=FSDP4，DP1，单节点；vLLM0.7；原offload开启 |
| 保存/验证 | 50步；两步验收用1；val_before_train=true，样例上传0 |
| 回放池 | 同stage1，2048训练题×8回答，完整正确去重，短正确25% |
| 辅助回放 | α0.05，每次原optimizer更新8条，不是每个训练步只8条 |
| token策略 | full / entropy_direction / random_matched / strength_matched；默认full |
| D阈值 | `--replay-direction-eps 1e-6`，不以测试集调参 |
| 熵项 | 主组0；G3固定0.001，沿用verl既有熵损失 |
| 方向前向 | 非fused、remove-padding、SP4、entropy checkpointing关闭；FP32每块64位置 |
| 主表推理 | TP4，batch16，T1/top-p1，n1，seed20261008，4096/32768，显存0.6 |
| 机制推理 | 同128道MATH题，每题8回答；与主表n1分开 |
| 固定前缀H | Base固定128道MATH题×最多512回答位置，T1，全词表，排除题目/padding |

G0=GRPO-only；G1=普通短正确回放；G2=EDCR；G4=随机等量token；G5=全token按入选比例缩放；
G3=GRPO+全局熵项0.001。新队列顺序 G0→G1→G2→G4→G5→G3，各组同起点。

## 0. 路径设置（服务器手动执行）

下面路径是例子；先用 `ls` 确認完整模型权重和池清单，缺失时不要猜。

```bash
conda activate grpo
cd /home/czhu/workplace/entropy-replay-code
export PYTHONPATH="$PWD:$PWD/verl"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p /home/czhu/tmp
export TMPDIR=/home/czhu/tmp
export RAY_TMPDIR=/home/czhu/tmp

STAGE1="$PWD/outputs/entropy_replay/stage2_four_gpu_seed20261007_v2/models/stage1_400"
POOL="$PWD/outputs/entropy_replay/stage2_four_gpu_seed20261007_v2/pool"
TRAIN=/home/czhu/workplace/verl-train-main/data/deepscaler/train.parquet
VAL=/home/czhu/workplace/verl-train-main/data/deepscaler/aime24.parquet
EVAL="$PWD/outputs/entropy_replay/stage2_four_gpu_seed20261007_v2/eval_suite"
PROBES="$PWD/data/entropy_replay/edcr_probes_seed20261008"
PILOT="$PWD/outputs/entropy_replay/edcr_pilot100_v1"
FORMAL="$PWD/outputs/entropy_replay/edcr_formal400_v1"
BASE=/home/share/hcz/DeepSeek-R1-Distill-Qwen-1.5B
ls "$STAGE1" "$POOL/manifest.json" "$EVAL/suite_manifest.json"
python -c 'import verl; print(verl.__file__)'
```

`verl.__file__`必须来自新项目的 `verl/verl/__init__.py`。
若固定池尚未完成，沿用原采样/构池入口，额外采样不是本次自动执行内容：

```bash
python scripts/pre_rollout_diagnostics.py --model-path "$STAGE1" \
  --data-path "$TRAIN" --output-dir "$PWD/outputs/entropy_replay/edcr_pool_rollout_v1" \
  --num-questions 2048 --samples-per-question 8 --batch-size 16 \
  --prompt-length 1024 --response-length 8192 --temperature 1 --top-p 1 --top-k -1 \
  --gpus 0,1,2,3 --tensor-parallel-size 4 --wandb-mode online
python scripts/build_entropy_replay_pool.py \
  --rollout-dir "$PWD/outputs/entropy_replay/edcr_pool_rollout_v1" \
  --stage1-model "$STAGE1" --train-file "$TRAIN" \
  --output-dir "$PWD/outputs/entropy_replay/edcr_pool_v1" --short-fraction 0.25
```

完成后将POOL变量指向新池；不得用Base生成的轨迹冒充stage1池。

## 1. 实验A与固定诊断题

```bash
python scripts/diagnose_entropy_replay.py --model-path "$STAGE1" --pool-dir "$POOL" \
  --output-dir "$PWD/outputs/entropy_replay/edcr_diagnostic_stage1_v1" --preflight
# 检查后移除--preflight，才会加载模型；不创建W&B run，不更新参数。

python scripts/prepare_entropy_edcr_probes.py --train-file "$TRAIN" \
  --math500-file "$EVAL/math500_full.parquet" --pool-dir "$POOL" --output-dir "$PROBES"
```

前者128题×最多4条正确回答，记录每条最多128个均匀位置但前向保留完整上下文。
summary覆盖比例来自全部回答位置，不只抽样记录。几乎无正方向信号应停下来讨论。
后者256训练内题排除全部2048池问题，仍保留在完整训练集中；128MATH用于参数冻结后机制评测；
`manual_audit50.jsonl`需你人工填写，初始null不是“核查通过”。

## 2. 两步四卡验收

```bash
python scripts/run_entropy_edcr_suite.py --stage1-model "$STAGE1" \
  --train-file "$TRAIN" --val-file "$VAL" --pool-dir "$POOL" \
  --run-dir "$PWD/outputs/entropy_replay/edcr_accept2_v1" --groups G2 --steps 2 --preflight
# 预检通过后，将--preflight改为--execute；仍是独立两步目录。
```

检查2个完整training_metrics步骤、online_rollouts/1.jsonl及2.jsonl、checkpoint、replay_metrics，
W&B的replay/selected_ratio、aux_grad_norm_before_clip、online两个熵均值。
必须确认4rank方向相同、没有移位错误、loss有限、保存恢复可用。
CPU模拟SP不等于这项验收。非full为度量辅助梯度暂存本rank原累积梯度，额外显存和全词表统计时间需实测。

## 3. 100步排队，不先碰最终测试选参数

```bash
python scripts/run_entropy_edcr_suite.py --stage1-model "$STAGE1" \
  --train-file "$TRAIN" --val-file "$VAL" --pool-dir "$POOL" \
  --run-dir "$PILOT" --groups G0 G1 G2 --steps 100 --wandb-mode online --execute
```

不加execute只打印命令，不建目录。后续G4/G5、最后G3用新的独立队列目录。
失败即停止，不删除任何目录。不完整初始化没有checkpoint时保留/改名失败子目录再人工重试。
恢复同一队列命令加 `--resume`；源码、模型、数据、池变化会拒绝恢复。

```bash
python scripts/evaluate_entropy_edcr.py --run-dir "$PILOT" --suite-dir "$EVAL" \
  --probes-dir "$PROBES" --groups G1 G2 --development-only --execute
python scripts/review_entropy_edcr_pilot.py --g1-run "$PILOT/G1" --g2-run "$PILOT/G2" \
  --g1-development "$PILOT/development/G1_100" --g2-development "$PILOT/development/G2_100" \
  --probes-dir "$PROBES" --notes "填写你对稳定性、覆盖与训练内诊断的真实判断" \
  --output "$PILOT/pilot_review.json"
```

默认批准为false。检查末20步覆盖≥5%、训练稳定且没有持续明显退化后，
新输出文件重做review并显式加 `--allow-formal`。不覆盖已有review。
批准校验绑定G1/G2的真实第100步导出receipt以及同模型/数据/池/种子；不能批准另一个实验。

## 4. 400步正式训练与报告

```bash
python scripts/run_entropy_edcr_suite.py --stage1-model "$STAGE1" \
  --train-file "$TRAIN" --val-file "$VAL" --pool-dir "$POOL" \
  --run-dir "$FORMAL" --groups G0 G1 G2 --steps 400 \
  --pilot-review "$PILOT/pilot_review_approved.json" --wandb-mode online --execute
```

400步是新实验，重新从stage1开始，不能在100步清单中改steps强行续跑。
同样预算下才比较方法；如要正式声称优于G3/G4/G5也应跑400步。

```bash
python scripts/evaluate_entropy_edcr.py --run-dir "$FORMAL" --suite-dir "$EVAL" \
  --probes-dir "$PROBES" --base-model "$BASE" --groups G0 G1 G2 \
  --checkpoint-steps 100 200 300 400 --mechanism \
  --diagnostic "stage1=$PWD/outputs/entropy_replay/edcr_diagnostic_stage1_v1" --execute
```

参数冻结后才用正式测试/机制结果。GPU任务串行、只访问0～3，无3090并行评测。
G0先完成时可 `--groups G0 --checkpoint-steps 400` 先生成首份报告，之后补其他组/历史点。
新report spec合并已有点和动机输入，不丢先前结果。
若要报告其余三套，可沿用原 `eval_entropy_replay_suite.py --benchmarks aime24 minerva olympiad`，
使用另一个评测目录，随后在新report spec中合并完整来源，不能更改已有suite身份。

## W&B和落盘指标

凭据使用服务器既有登录或WANDB_API_KEY，不写入命令清单/源码/同步内容。每训练组一个run，
project=entropy-replay，同队列按种子分group；网页关闭终端正常进度，driver.log仍保留详细输出。
一步完整结束才上传训练指标，不承诺长rollout内部token级训练进度。

新增：`replay/selected_tokens`（G5是权重总和）、selected_ratio、active_trajectories、
direction_positive/negative_ratio、direction_mean、trajectory_mean_direction_q10/q50/q90、
selected/unselected_probability/entropy_mean（空集合须结合count看）、aux_grad_norm_before_clip、seconds。
分位数明确是各回答分位数的均值。方向比例按回答平均；每次回放的selected_ratio按该批回答token加权，
W&B完整训练步再对原mini-batch更新次数取平均。入选/未入选概率与熵均值按相应token数加权。
online/entropy_token_mean和entropy_response_mean；online/correct_0～4_of_4_group_ratio。
原actor/pg_loss、grad_norm、critic/rewards/mean、response_length/mean、timing_s/step等不变。
本地training_metrics.jsonl和轨迹足够生成报告，不必从网页手动导出。

图表在队列 `edcr_report/`：results.xlsx、accuracy_length、online_entropy、fixed_prefix_entropy、
edcr_motivation、edcr_coverage、edcr_ablation_cost的PNG/SVG，以及配对区间和成本JSONL。
没跑的项目标为未测；空图不是实验结果。Step GPU hours=4×完整step耗时，不含初始化等全部作业成本。
训练另保留task_cost.jsonl及恢复片段，记录租卡后任务开始/结束与allocated GPU hours，
包含初始化、验证和IO，不是kernel忙碌时间。诊断/固定前缀也留任务成本；
采样/评测原W&B心跳及本地进度记录需一并汇总，不能把step口径冒充整条链路总成本。

## G1 每20步六数据集补充评测（GPU 5、6、7 / 三路 TP1）

这条入口是独立 sweep，不改旧 `edcr_eval`，也不重新推理 Stage1。这里的“sweep”就是按固定步长把一组
checkpoint 逐个扫过去评测。Stage1 旧结果会先验证模型身份、六套规模、suite 指纹和采样预算，再作为
`stage2_step=0/global_step=400` 的锚点写入新图表。Stage1 若为 TP4、G1 为 TP1，清单、图和 W&B 都会保留
这项拓扑差异，不能把它描述成完全相同推理拓扑下的数值复现。

DeepSeek-R1-Distill-Qwen-1.5B 有12个 attention heads、2个 KV heads，不能用 TP3。KV head 是保存注意力
键和值的并行分组。这里改成三个独立 TP1 worker：GPU5负责20、80、140……，GPU6负责40、100、160……，
GPU7负责60、120、180……；每张卡内部串行，三张卡之间并行。每个 checkpoint 的六套数据仍由同一个
worker 依次完成，因此目录、恢复和逐套核验结构不变。

先用 G1-step20 同时启动三路 smoke；每张卡分到两套数据、每套8题，并核验实际 CUDA、GPU UUID、
Torch 和 Ray 的可见资源：

```bash
G1_SWEEP="$PWD/outputs/entropy_replay/G1_checkpoint_sweep_GPU567_TP1x3_v1"
G1_SMOKE="$PWD/outputs/entropy_replay/G1_checkpoint_sweep_GPU567_TP1x3_smoke_v1"
STAGE1_EVAL="$FORMAL/edcr_eval/stage1_six_bench"   # 改成真实已有六数据集目录，不能猜

python scripts/smoke_stage2_checkpoint_workers.py \
  --run-dir "$FORMAL" --suite-dir "$EVAL" --output-dir "$G1_SMOKE" \
  --group G1 --gpus 5,6,7 --wandb-mode online --wandb-project entropy-replay --preflight
# 预检通过后将 --preflight 改为 --execute；中断后改为 --resume，不要删除部分结果。
```

smoke 验收后执行正式预检：

```bash
python scripts/evaluate_stage2_checkpoint_sweep.py \
  --run-dir "$FORMAL" --suite-dir "$EVAL" --stage1-eval-dir "$STAGE1_EVAL" \
  --output-dir "$G1_SWEEP" --group G1 \
  --checkpoint-start 20 --checkpoint-stop 400 --checkpoint-interval 20 \
  --gpus 5,6,7 --wandb-mode online --wandb-project entropy-replay --preflight
# 确认20个四分片checkpoint、Stage1引用和suite均通过后，将 --preflight 改为 --execute。
# 中断后使用同一组参数，并将 --execute 改为 --resume；任何清单或GPU分配差异都会拒绝恢复。
```

目标输出是20个checkpoint×6套=120个子任务、57,580条新轨迹；`aggregate/` 保留
Stage1+G1共21个时间点，`report/` 生成准确率/长度六宫格和 Stage1 对 G1-400 主表。旧 Stage1、旧导出、
旧报告始终只读。W&B 子任务名称会同时标出 checkpoint、实际 GPU、TP1 和整个 GPU567 sweep；summary
固定标为 `TP1x3-GPU567`，不会把三路模型副本写成 TP3。

## 最后检查和学习

```bash
python scripts/test_entropy_edcr.py
python scripts/test_entropy_replay_core.py
python scripts/test_entropy_replay_pipeline.py
python scripts/test_stage2_checkpoint_sweep.py
```

本机首次Windows临时目录权限测试失败，随后在获准的运行方式下重跑；真实记录不隐去失败。
先沿代码导读看公式→回放前向→优化器边界，再看队列→清单→评测→报告。
不要为了继续运行关闭身份校验，不要把高熵、Pass@8或单种子结果提前写成因果结论。
