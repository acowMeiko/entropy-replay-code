# stage2三组对照入口

三组是同一份stage1模型的三个训练结果，不是三个不同规模的基础模型。只训练一份stage1，再依次启动none、random_correct、short_correct；每组默认400步，共1200个stage2外层step。三组共享训练数据、验证文件、种子、学习率、在线采样、并行布局和回放超参数；随机与短组只改变同题答案选择。

## 启动

在服务器项目根目录，先填写实际stage1 HF模型路径和已验证的回放池。模型必须经过checkpoint合并；不要将基础模型误作为stage1输出。

```bash
conda activate grpo
cd /home/czhu/workplace/entropy-replay-code

STAGE1_MODEL="/实际路径/stage1_actor_hf"
POOL_DIR="/实际路径/verified_pool"

bash scripts/run_entropy_replay_stage2.sh --all-modes \
  --gpus 0,1,2,3 \
  --stage1-model "$STAGE1_MODEL" \
  --train-file /home/czhu/workplace/verl-train-main/data/deepscaler/train.parquet \
  --val-file /home/czhu/workplace/verl-train-main/data/entropy_replay/eval_seed20261008/math500_smoke.parquet \
  --val-file /home/czhu/workplace/verl-train-main/data/entropy_replay/eval_seed20261008/amc_smoke.parquet \
  --val-file /home/czhu/workplace/verl-train-main/data/entropy_replay/eval_seed20261008/gsm8k_smoke.parquet \
  --pool-dir "$POOL_DIR" \
  --run-dir outputs/entropy_replay/stage2_three_400_v1 \
  --steps 400 --seed 20261007 \
  --alpha 0.05 --replay-count 8 --short-fraction 0.25 \
  --save-freq 20 --test-freq 50 \
  --wandb-project entropy-replay --terminal-progress off
```

先在末尾加`--preflight`做三组只读检查；首次GPU验收用`--steps 2`和新的验收目录。H100用`--hardware-profile h100-four`并暴露已验证的四卡布局。1/2卡仍未GPU验收。

脚本依次完成三组preflight后，才开始训练。默认等待选中显卡全部占用低于1500MiB，每100秒检查；每组调用同一显卡等待入口。任何检查或训练失败都停止，不自动重试或启动后续组。等待不是GPU预留，请遵守服务器资源约定。

## 原方法仍保留

不加`--all-modes`时，旧单组调用方式不变；用`--mode none`运行当前源码原stage2，不加载池、不加入回放损失，仍使用原奖励、Worker、Trainer和优化器。

三组目录分别为：

```text
outputs/entropy_replay/stage2_three_400_v1/
  none/
  random_correct/
  short_correct/
```

每组独立run_manifest、resolved_config、tracking、driver.log、execution_status和checkpoint；两回放组另外有replay_metrics.jsonl。三组优化器分别从各自运行初始化，不从前一组的最终模型继续训练。

## 观察准确率与长度

三组W&B各一个run，名称为none/random_correct/short_correct；默认同一group为`stage2-stage2_three_400_v1-seed20261007`，可通过`--wandb-group`统一覆盖。

- 横轴：training/global_step（也可使用W&B Step）。
- 在线训练正确率：critic/rewards/mean，0到1；当前stage2奖励正确1、错误/格式错误0，KL奖励关闭。
- 在线训练平均长度：response_length/mean，单位tokens。
- 验证：val-core/<data_source>/reward/mean@1；当前stage2二值奖励对应原判分的正确率。这里使用smoke题集，只是运行监控，不能作为论文全量测试结果。
- 训练稳定性：actor/entropy、actor/pg_loss、actor/grad_norm、response_length/clip_ratio、perf/time_per_step。
- 回放：replay/nll、count、tokens、length_mean、seconds；成本应从本地逐mini-batch记录求和，不能把W&B均值当成总量。

原stage1奖励是长度衰减奖励，不适用上述正确率解释。线上训练batch每step不同；要做固定题集的阶段转换ACC/LEN图，应对保存的checkpoint合并后单独评测。该入口不自动合并模型、不自动执行独立评测、不生成论文图或Excel，也没有新增本地训练标量JSONL；W&B数据仍需完整导出。

## 运行保护与恢复

批量入口只接受新的空目录，不覆盖、不自动跳过已有实验，不支持`--resume`。某组中断后，用原单组入口、该组原目录、原协议和相同W&B group显式恢复；已完成的none不必重跑，其余未启动组分别启动。不要为了恢复改变steps、种子、源码、池或模型，也不要放宽清单校验。

不要在服务器有训练正在运行时上传覆盖代码。外部源码及中文注释进入源码指纹；旧运行须用旧版本恢复。后续仅维护entropy-replay-code，原目录冻结，不修改verl。原stage2长度惩罚在当前源码为注释状态，因此none是当前源码基线，不冒称与论文描述逐项一致。

在新目录上传先运行`bash sync_server.sh --dry-run`，检查后再`--apply`；独立同步详见CODE_GUIDE_ZH.md。本次开发不自动上传或启动训练。
