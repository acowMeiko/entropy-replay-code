# stage1独立故障检测（不改训练）

新增物理5、6、7三张3090模式：见`README_3090.md`及`check_model_3090.py`。
原四卡入口不变。三卡模式核对原分片→HF权重和HF前向，**不验证原Actor/SP4**。

目的：判断无关开头是否存在、何时集中、是否混入正确回答，以及原checkpoint和HF加载是否一致。
本文件夹可以整体复制到服务器项目根目录。工具不下载模型、不安装依赖、不训练、不上传W&B。

## 第一步：扫描已有样本，不占GPU

在服务器已有`grpo`环境、项目根目录执行：

```bash
python stage1_diagnostics/audit_samples.py \
  --eval-root "$PWD/checkpoint_eval_50" \
  --stage1-run "$PWD/outputs/entropy_replay/stage1_full_deepscaler_400step_v1" \
  --output-dir "$PWD/outputs/stage1_diagnostics/samples_v1"
```

自动寻找各round和G1/G2目录，不合并不同round，不读模型缓存。输出：

- `README_results.md`：按checkpoint排列的准确率、长度、已知异常片段比例。
- `summary.json`：六套数据的完整性、格式错误、触顶、判分异常、跨题重复前13个token、原训练奖励配置。
- `examples.jsonl`：每个checkpoint/测试集一条已知异常示例，优先选择最终答案正确的。
- `manual_review.jsonl`：每个checkpoint/测试集随机两条，人工标注开头是否无关、推理是否有明显错误。

**关键词只能识别已知异常。** 未命中不代表干净；“Let's think”等跨题固定开头也不自动算错。
人工判断必须对照题目，不以语言混用或输出长度单独定罪。可先看50/150/400步和stage2最终模型。
如已有导出的stage1指标，可加`--training-metrics /已有/stage1_metrics.jsonl`，汇总每50步的在线熵、
长度和训练正确率；运行目录自带`training_metrics.jsonl`时自动读取，否则明确标记未检查，不编造日志。

## 第二步：原Actor与HF概率一致性，用物理0～3四张A6000

下例先检查异常最明显的第400步，使用此前的HF导出路径；路径和来源不符会直接报错。
不重新导出，不需要暂停其他训练：若卡被占用，入口会持项目锁等待，
每100秒检查一次，每卡显存低于1500MiB才开始。不会终止其他任务。

```bash
python stage1_diagnostics/check_model.py \
  --project-root "$PWD" \
  --stage1-run "$PWD/outputs/entropy_replay/stage1_full_deepscaler_400step_v1" \
  --step 400 \
  --hf-model "$PWD/outputs/entropy_replay/stage2_four_gpu_seed20261007_v2/models/stage1_400" \
  --samples "$PWD/checkpoint_eval_50/results/checkpoints/step0400" \
  --output-dir "$PWD/outputs/stage1_diagnostics/model400_v1"
```

如Base旧路径失效，增加`--base-model /实际已有Base路径`，不得指向待检HF目录。
如只想先核对路径，增加`--preflight`，不会占卡或创建目录。检查第150步时改为`--step 150`、
`--hf-model "$PWD/outputs/entropy_replay/models/stage1_step150"`、`--samples .../step0150`、新输出`model150_v1`。
不要把150模型填成400；如果目录已移动，填写**同一步实际已有**的HF目录。

默认12道题、各测试集轮流抽取；题目token原样使用，回答只保留前256token作为诊断前缀，明确记录截取。
不自由采样。每题检查开头、中间、前缀末尾多个位置的**全词表分布**、目标token概率和熵。

执行顺序：

1. 核对原源码身份、四个分片、模型配置和tokenizer。缺少或不符就停止。
2. 原Worker只建Actor（FSDP4/SP4），从原分片加载模型；不建vLLM、不恢复优化器。
3. 退出后，独立HF进程在四张卡上分题，加载待检HF权重；避免复用Actor的模型补丁。
4. 比较相同输入，并校验SP位置与原Actor返回log-prob的移位对齐。
5. 调用原stage1奖励管理器，重算所选样本奖励；检查EOS/padding以及直接奖励优势是否覆盖无关开头。

看`RESULT.md`、`comparison.json`和`reward_mask_check.json`。中断/失败只留日志，不出“通过”结论。
`actor_probe*.pt`仅是少量所选位置的概率参考（非权重），用于复核，不保存全部位置logits。

**结论边界：** 通过仅支持所测前缀一致；不能证明所有上下文无误，也没有检查vLLM后端。
概率差异也可能来自SP/注意力内核/数值精度，应调查，不能直接宣布合并错误。
默认TV距离阈值0.02、目标token对数概率差0.1是诊断容差，不是理论保证；原始数值全部保存。
奖励重算是当前原判分器对存储文本的检查，不冒充历史训练张量，不能单独证明长度奖励导致异常。

## 安全和结果判读

- 输出必须是新目录；重复检查改为`v2`，不覆盖旧结果。源代码和checkpoint不写入、不删除。
- 四卡检查需要已有torch、transformers、flash-attn、OmegaConf及项目训练依赖；不自动安装。
- 当前GPU适配范围：Qwen2、FSDP1/SP4、remove-padding、无fused/LoRA，温度1。
- 先确认“真有异常”及“导出一致”，再讨论训练原因。不要只凭熵下降认定故障。
- 成因仍需对照实验；本工具不修改奖励、温度、训练步数或回放池。

可选CPU自测：`python -m unittest discover -s stage1_diagnostics -p 'test_*.py' -v`。
