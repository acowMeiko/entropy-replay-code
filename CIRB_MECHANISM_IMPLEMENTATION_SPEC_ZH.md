# CIRB 机制实验与代码修改说明

> 文档用途：一方面解释论文要证明什么；另一方面作为后续 Agent 修改代码的实施规格。
>
> 唯一代码基线：`/home/czhu/workplace/entropy-replay-code`。不要读取或修改 `verl-train-main`，它不是当前正确版本。
>
> 本轮结论：**主训练方法不需要重写。Stage1 不改，Stage2 的 G1/G2 不改；主要新增工作是离线打分、逐题关联、前缀干预和统一报告。**

---

## 1. 这次修改最终要实现什么

论文从“正确性与长度存在目标冲突”出发：若在同一阶段同时追求更短和更正确，长度压力可能过早削弱必要推理；因此采用先压缩、再恢复的两阶段训练。Stage1 负责把回答压短，Stage2 取消长度奖励，只恢复正确性。

论文需要进一步解释一个新的现象：**Stage1 压缩后，模型不一定完全失去求解能力，但原先能答对的推理路径可能变得更难由有限次 rollout 采到。** 当某题的正确路径概率降低时，大小为 `G` 的采样组更容易全部答错；全错组内部奖励相同，普通 GRPO 无法得到区分正确与错误方向的组内优势，因此恢复能力受限。

这条证据链必须按下面顺序闭合：

1. **路径层面：** 压缩后，固定历史正确轨迹在新模型下的平均 token 对数概率下降，尤其是开头若干 token 的概率下降。
2. **采样层面：** 路径下降更严重的题，在相同有限采样预算下更容易形成全错组，而不是混合组。
3. **能力层面：** 若只给少量正确开头，答对率明显回升，则说明至少一部分能力仍可被条件化激活，主要瓶颈是正确路线难以进入，而不能简单归因于知识被完全删除。
4. **训练层面：** G1/G2 将固定正确轨迹重新引入训练，用作干预探针，检查恢复正确证据是否能缓解上述问题。G1/G2 的最终精度对比仍属于方法效果，不能代替前三项机制证据。

白话概括：**模型可能“会做，但自己开局时走不到那条会做的路”；走不到，就采不到正确样本；采不到，GRPO 就缺少恢复这道题的有效信号。**

---

## 2. 哪些属于 Stage1、Stage2，哪些不是训练修改

| 编号 | 工作 | 所属环节 | 是否修改模型训练 | 当前状态 | 优先级 |
|---|---|---|---:|---|---:|
| A | 保留 Base、Stage1 中间点和 Stage1 最终 checkpoint | Stage1 | 否 | 已有训练流程，核对路径即可 | P0 |
| B | 建立 Base 历史正确轨迹库 | 离线数据准备 | 否 | 需要新增 | P0 |
| C | 各 checkpoint 对固定正确轨迹做 teacher-forcing 打分 | 离线机制分析 | 否 | 需要新增 | P0 |
| D | 固定题集多次 rollout，统计全错/混合/全对组 | 离线机制分析或读取现有训练日志 | 否 | 基础统计已有，逐题关联需新增 | P0 |
| E | 将路径概率下降与同题全错组频率关联 | 离线机制分析 | 否 | 需要新增 | P0 |
| F | 固定前缀熵比较 | 离线机制分析 | 否 | 已实现，应复用 | P0 |
| G | 正确前缀救援与等长无关前缀对照 | 推理干预 | 否 | 需要新增 | P0 |
| H | G1 全轨迹回放 | Stage2 | 是，但现有方法不改 | 已实现 | P0 |
| I | G2 方向门控回放 | Stage2 | 是，但现有方法不改 | 已实现 | P0 |
| J | G4 随机等量、G5 强度匹配消融 | Stage2 | 是，但功能已实现 | 视现有结果补汇总/运行 | P1 |
| K | 生成单张多面板机制图和统计表 | 报告 | 否 | 需要扩展 | P0 |
| L | correctness-only 或打乱长度奖励对照 | Stage1 额外因果对照 | 是 | 未实现，非最小闭环 | P2 |

### 2.1 Stage1 的处理原则

最小方案中 **Stage1 不修改奖励、不重训、不增加在线计算负担**。只使用已有 checkpoint 和离线评测证明“完成压缩后发生了什么”。

Stage1 在论文方法部分只需说明正确且较短的回答得到更高奖励。例如可抽象写为：

\[
R_{\mathrm{cmp}}(x,y)
=\mathbf 1[\mathrm{correct}(x,y)]\,g(|y|),
\qquad g'(L)<0,
\]

其中 `g(L)` 必须按当前真实实现填写，不能为了论文表达另造一个与代码不一致的公式。这个公式只负责说明压缩目标，不承担机制证明。

需要注意：仅比较 Base 与 Stage1 checkpoint，严格来说证明的是“压缩阶段之后”出现变化，尚不能完全排除一般训练漂移。如果论文必须使用强因果词 **compression-induced**，P2 至少要加入一个同预算 Stage1 对照；如果不补 P2，正文应使用更稳妥的“after compression”或“associated with the compression stage”。

### 2.2 Stage2 的处理原则

G0、G1、G2 必须从同一个 Stage1 最终 checkpoint 独立开始，不能串接训练：

- G0：普通 GRPO，不使用回放。
- G1：普通 GRPO + 固定正确轨迹的全响应 NLL。
- G2：普通 GRPO + 固定正确轨迹中由现有方向规则选中的 token NLL。

G1/G2 的目的有两层：

1. 作为方法，比较最终准确率—长度权衡；
2. 作为干预探针，观察重新提供正确证据后，历史正确路径概率、全错组比例或逐题恢复是否变化。

**不要把 G1/G2 写成证明机制的唯一证据。** 训练方法包含优化强度、数据重复等混杂因素；真正直接的机制证据来自 B–G 的固定题、固定轨迹和推理干预。

---

## 3. 数学定义与最少指标

论文正文尽量不发明缩写。代码字段可以有稳定名称，但论文只使用直观表述。

### 3.1 历史正确轨迹的归一化对数概率

给定问题 `x` 和由压缩前模型实际生成且判定正确的历史轨迹
`y+=(y1,...,yT)`，对 checkpoint `theta` 做 teacher forcing：

\[
s_\theta(x,y^+)
=\frac{1}{T}\sum_{t=1}^{T}
\log p_\theta(y_t^+\mid x,y^+_{<t}).
\]

它表示模型沿着这条已知正确路线继续写下去的平均难度。数值越高（越接近 0），路线越容易；数值越低，路线越难进入或维持。

为了判断问题是否主要出在开局，再统计前 `K` 个回答 token：

\[
s^{\mathrm{entry}}_{\theta,K}(x,y^+)
=\frac{1}{\min(K,T)}
\sum_{t=1}^{\min(K,T)}
\log p_\theta(y_t^+\mid x,y^+_{<t}),
\]

默认 `K=32`，同时保留 `K=16` 供稳健性检查。论文主文只画一个 `K`，另一个可放附录。

相对 Base 的变化定义为：

\[
\Delta s_\theta=s_\theta-s_{\mathrm{Base}}.
\]

`Delta s < 0` 表示历史正确路径在当前 checkpoint 下更难。论文不需要给它另起 PSS 一类的新名字。

### 3.2 有限组采样状态

对同一道题采样 `G=4` 条回答，正确数记为：

\[
K_x=\sum_{i=1}^{G}\mathbf 1[y_i\text{ correct}].
\]

只保留三个直观状态：

- `Kx=0`：全错组；
- `0<Kx<G`：混合组，能够形成正确—错误之间的组内比较；
- `Kx=G`：全对组。

若单次采到正确回答的概率为 `p`，独立近似下：

\[
P(\mathrm{all\ wrong})=(1-p)^G,
\]

\[
P(\mathrm{mixed})=1-(1-p)^G-p^G.
\]

这两个式子解释“有限 rollout 为什么会把较小的路径概率变化放大成训练信号变化”。它们是机制推导，不应包装成新的理论算法。

对于二值奖励，组内奖励完全相同会使标准化优势退化。能力恢复阶段最关键的是全错组：它既没有正确样本，也没有指向正确方向的组内比较。

### 3.3 熵的正确用法

熵定义为：

\[
H_\theta(\cdot\mid x,y_{<t})
=-\sum_v p_\theta(v\mid x,y_{<t})\log p_\theta(v\mid x,y_{<t}).
\]

熵图只证明分布变宽或变窄，不能单独证明正确探索变好。论文应该组合表述：

> Stage1 后总体或局部熵上升，但固定历史正确路径的概率下降，并且全错组增多。这说明“更多不确定性”不等于“更多任务有效探索”；概率质量可能扩散到大量错误续写。

现有 `fixed_prefix_entropy` 使用完全相同的 prompt 和 token 前缀比较不同模型，口径正确，应直接复用。

### 3.4 正确前缀救援

对同一题设置三种生成条件：

1. `free`：不给回答前缀，自由生成；
2. `correct_prefix_K`：提供历史正确轨迹最前面的 `K` 个 token，再让模型续写；
3. `irrelevant_prefix_K`：提供来自另一道题的等长推理前缀，再让模型续写。

若 `correct_prefix_K` 的准确率显著高于 `free` 和 `irrelevant_prefix_K`，则支持：模型仍保留条件化求解能力，但自主进入正确路线的能力不足。无关前缀对照用来排除“任意多给几个 token 都会改善生成”的解释。

前缀必须只取早期推理，不得包含最终答案、`\\boxed{}`、答案附近 token 或评分器可直接识别的答案泄露。

---

## 4. 当前已有功能：后续 Agent 不要重复开发

以下均以当前 `entropy-replay-code` 为准。

### 4.1 已有 Stage2 训练与消融

- `G0`：GRPO-only。
- `G1`：`short_correct + full`，全响应正确轨迹回放。
- `G2`：`short_correct + entropy_direction`，方向门控回放。
- `G4`：`random_matched`，每条轨迹随机选择与 G2 数量相同的 token。
- `G5`：`strength_matched`，匹配 G2 的平均辅助损失强度。
- `G3`：全局 entropy bonus 对照。

后续 Agent 不得重新定义这些组，也不得改变其训练含义。

### 4.2 已有 Stage2 指标

已有训练记录应直接读取，不重新计算：

- `online/correct_0_of_4_group_ratio` 至 `online/correct_4_of_4_group_ratio`；
- `online/all_wrong_group_ratio`、`online/all_correct_group_ratio`；
- `online/accuracy`、`online/group_reward_variance_mean`；
- `online/entropy_token_mean`、`online/entropy_response_mean`；
- `online/response_length_mean`、`online/at_response_limit_ratio`；
- `replay/selected_tokens`、`replay/selected_ratio`；
- `replay/direction_positive_ratio`、`replay/direction_negative_ratio`；
- 选中与未选中 token 的概率/熵均值和计数；
- `replay/aux_grad_norm_before_clip`、`replay/nll`、`replay/seconds`；
- 原始 actor/pg_loss、grad_norm、reward、step time 等。

已有原始文件主要为：

- `online_rollouts/{step}.jsonl`；
- `training_metrics.jsonl`；
- `replay_metrics.jsonl` 或对应运行配置指定的回放记录；
- 各 checkpoint 的标准评测目录。

### 4.3 已有离线分析与报告

- `entropy_replay/entropy_probe.py`：固定 token 前缀下的逐位置全词表熵；
- `entropy_replay/edcr_diagnostics.py`：固定正确池上的局部方向、概率与熵；
- `entropy_replay/edcr_reporting.py`：主结果、机制指标、成本和现有图表；
- `scripts/prepare_entropy_edcr_probes.py`：冻结 128 道 MATH 机制题；
- 现有报告可产生 `results.xlsx`、PNG、SVG 和若干 JSONL。

这些功能可以扩展，但不要复制出第二套不兼容的评测协议。

---

## 5. 必须新增的功能

## 5.1 功能 B：建立“历史正确轨迹库”

### 目的

固定一批压缩前能够答对的真实轨迹，之后所有模型都对同一批 token 打分。这样比较的是“同一条正确路线在不同 checkpoint 下是否变难”，而不是不同模型各自生成了什么。

### 所属阶段

离线数据准备；**不是 Stage1 修改，也不是 Stage2 修改。**

### 数据来源

- 模型：Base，即 Stage1 开始前模型。
- 题集：优先复用已冻结的 `math128.parquet`。
- 每题采样：`n=8`，温度和 top-p 与机制 rollout 协议一致。
- 只保留经当前统一数学判分器判定正确的回答。

现有 Stage1 回放池不能作为唯一历史轨迹库。它只包含经过压缩后仍能被 Stage1 采到的正确轨迹，会产生“幸存者偏差”，无法证明压缩前路径被压制。

### 轨迹选择规则

为了让每题权重相等，建议每题固定保留至多 1 条：按 `sample_id` 升序选择第一条正确轨迹。不要选“最短正确轨迹”，否则会把长度偏好人为带入机制样本。

Base 的 8 条回答全部错误时，该题标为 `no_base_correct`，不进入路径打分主样本，但仍可留在自由 rollout 的整体统计中。

### 建议新增文件

- `scripts/build_historical_correct_bank.py`
- 可复用现有 evaluation、判分、fingerprint 和原子写文件函数。

### 输出

目录：

```text
outputs/entropy_replay/cirb_mechanism_v1/historical_correct_bank/
├── manifest.json
├── trajectories.jsonl
├── excluded_questions.jsonl
└── summary.json
```

`trajectories.jsonl` 每行字段：

```json
{
  "question_key": "稳定题目标识",
  "sample_id": 0,
  "prompt_token_ids": [1, 2],
  "response_token_ids": [3, 4],
  "response_text": "完整回答",
  "response_length": 2,
  "is_correct": true,
  "ground_truth_hash": "...",
  "response_hash": "...",
  "format_valid": true,
  "source_model_key": "base"
}
```

`manifest.json` 至少记录：模型身份、tokenizer 哈希、题集哈希、生成协议、随机种子、评分器源码哈希、轨迹文件哈希、入选/排除题数。

### 验收条件

- 每个 `question_key` 最多一行；
- 所有轨迹重新判分均为正确；
- prompt/response 均非空且未被 prompt 截断；
- 不存在 padding token 参与有效 response 长度；
- 再运行时若输入身份相同则结果可复现，身份不同则拒绝覆盖。

---

## 5.2 功能 C：历史正确轨迹跨 checkpoint 打分

### 目的

直接测量历史正确路径在 Base、Stage1 和 Stage2 各模型下的可访问程度。

### 所属阶段

离线机制分析；**不修改任何训练。**

### 模型列表

通过配置文件传入，不在脚本内写死路径。最小列表：

- `base`；
- `stage1_mid`：一个压缩中间 checkpoint；
- `stage1_final`；
- `G0_final`；
- `G1_final`；
- `G2_final`。

若已有更多 Stage1/Stage2 checkpoint，可加入曲线，但主图不宜超过 6–8 个点。

### 计算口径

- teacher forcing，温度固定为 1；
- 使用完整词表 softmax，不使用 top-p/top-k；
- 仅统计有效 response token；
- 按真实 next-token shift 对齐；
- 记录完整回答、前 16 token、前 32 token和剩余 token 的平均 log-prob；
- 同时记录 NLL，方便代码检查；论文只展示一种方向一致的指标，建议展示平均 log-prob。

### 建议新增文件

- `entropy_replay/path_access.py`
- `scripts/score_historical_correct_paths.py`

### 输出

```text
path_scores/
├── base/
│   ├── manifest.json
│   ├── per_trajectory.jsonl
│   └── summary.json
├── stage1_mid/...
├── stage1_final/...
├── G0_final/...
├── G1_final/...
└── G2_final/...
```

`per_trajectory.jsonl` 每行字段：

```json
{
  "model_key": "stage1_final",
  "question_key": "...",
  "response_hash": "...",
  "token_count": 312,
  "mean_logprob": -1.47,
  "mean_nll": 1.47,
  "entry_16_mean_logprob": -1.92,
  "entry_32_mean_logprob": -1.81,
  "tail_mean_logprob": -1.42,
  "sum_logprob": -458.64
}
```

`summary.json` 至少包含等题权平均值、bootstrap 95% CI、中位数、题数、token 数和相对 Base 的均值变化。

### 验收条件

- 各模型使用完全相同的 `question_key + response_hash` 集合；
- tokenizer 身份必须一致，否则直接报错；
- `mean_nll == -mean_logprob`，允许浮点误差；
- Base 自身相对 Base 的变化严格为 0；
- 每个数值均有限，无 NaN/Inf；
- 至少人工抽查 3 条 next-token shift 与 Hugging Face 标准 loss 对齐。

---

## 5.3 功能 D/E：固定题 rollout 与逐题关联

### 目的

证明路径概率下降不是一个孤立的离线数值，而是与有限 rollout 中“采不到正确回答”发生在同一批题上。

### 所属阶段

离线机制分析。可以复用已生成的固定 128 题 × 8 回答；缺失模型才补推理，**不修改 Stage2 训练**。

### 固定分组规则

每题 `n=8` 时，按稳定 `sample_id` 分成两个 `G=4` 组：

- group 0：sample 0–3；
- group 1：sample 4–7。

不得在看到正确性之后重新组合，否则会改变全错组概率。

### 每题统计

- `correct_count_8`；
- `accuracy_8`；
- `has_any_correct`；
- 两个组各自的 `correct_count_4`；
- `all_wrong_groups`、`mixed_groups`、`all_correct_groups`，取值 0–2；
- 平均回答长度、达到长度上限比例；
- 可选：前 16/32 token 的文本重复或 token 前缀重复比例。

### 逐题连接

以 `question_key` 内连接路径打分和 rollout 统计。计算：

1. `Delta mean_logprob` 与 `accuracy_8` 的 Spearman 相关；
2. `Delta entry_32_mean_logprob` 与 `all_wrong_groups / 2` 的 Spearman 相关；
3. 按 `Delta entry_32_mean_logprob` 从下降轻到下降重分四分位，统计每个四分位的全错/混合/全对组比例；
4. 可选 logistic 回归：因变量为组是否全错，自变量为路径下降，并控制 Base 题目难度和历史轨迹长度。

主文优先使用第 3 项，因为最直观；相关系数和回归放表格或附录。

### 建议新增文件

- `entropy_replay/mechanism_linkage.py`
- 可由现有报告脚本调用，不必另写一套绘图库。

### 输出

```text
linkage/
├── per_question.jsonl
├── per_group.jsonl
├── quartile_summary.csv
├── correlations.json
└── manifest.json
```

`per_question.jsonl` 每行至少包括：

```json
{
  "model_key": "stage1_final",
  "question_key": "...",
  "delta_entry_32_mean_logprob": -0.62,
  "delta_mean_logprob": -0.41,
  "accuracy_8": 0.125,
  "correct_count_8": 1,
  "all_wrong_group_ratio": 0.5,
  "mixed_group_ratio": 0.5,
  "all_correct_group_ratio": 0.0,
  "historical_response_length": 312
}
```

### 验收条件

- 路径分数和 rollout 只能通过 `question_key` 连接；
- 报告内同时列出进入分析和被排除的题数；
- 三种组比例对每个模型求和为 1；
- 四分位边界只由路径下降决定，不能由结果手调；
- bootstrap 按题重采样，不能把 8 条回答当 8 道独立题。

---

## 5.4 功能 G：正确前缀救援

### 目的

区分两种解释：

- 能力删除：即使给出正确开头也不会恢复；
- 路径进入困难：给少量正确开头后，正确率明显恢复。

### 所属阶段

纯推理干预；**不是 Stage1 或 Stage2 训练修改。**

### 实验对象

主实验至少对 `stage1_final` 做；若算力允许，再对 `G0_final` 和 `G2_final` 做。优先选择同时满足以下条件的题：

- 历史正确轨迹库中存在正确轨迹；
- `stage1_final` 自由采样为全错或低正确率；
- 正确前 32 token 不包含答案泄露。

筛题条件必须在 manifest 中声明，并同时报告全部可用题和困难子集，避免只展示成功案例。

### 三个条件

- `free`：原 prompt；
- `correct_prefix_32`：原 prompt + 历史正确回答前 32 token；
- `irrelevant_prefix_32`：原 prompt + 另一题历史正确回答前 32 token。

无关前缀用固定置换匹配：将按 `question_key` 排序后的前缀循环右移一位，确保不来自当前题，且 token 数严格相同。不要每次随机换无关前缀。

每条件每题默认采样 8 次。生成预算指“新增 continuation token 上限”；最终长度统计中分别记录 prefix token 和 continuation token。

### 防止答案泄露

构建前缀时必须检查：

- 前缀不包含最终 ground truth 的规范化字符串；
- 前缀不包含 `\\boxed` 或答案提取器已经能解析出的最终答案；
- 若 32 token 不满足，回退 16 token；仍不满足则排除该题并记录原因。

### 建议新增文件

- `scripts/run_prefix_rescue.py`
- 推理、判分、模型身份和输出原子性必须复用现有 evaluation 设施。

### 输出

```text
prefix_rescue/
├── manifest.json
├── samples.jsonl
├── per_question.jsonl
├── summary.csv
└── exclusions.jsonl
```

`samples.jsonl` 每行字段：

```json
{
  "model_key": "stage1_final",
  "question_key": "...",
  "condition": "correct_prefix_32",
  "sample_id": 0,
  "prefix_source_question_key": "...",
  "prefix_token_count": 32,
  "continuation_token_count": 417,
  "is_correct": true,
  "at_limit": false,
  "response_hash": "..."
}
```

`summary.csv` 至少包含：

```text
model_key,condition,questions,samples,accuracy,pass_at_8,mean_continuation_length,paired_delta_vs_free,ci95_low,ci95_high
```

### 验收条件

- 三个条件使用同一题集、相同每题采样数和生成配置；
- correct/irrelevant prefix 的 token 数逐题匹配；
- 不把被强制提供的前缀当模型自主生成 token；
- 评分时使用“前缀 + continuation”的完整回答；
- 置信区间按题配对 bootstrap；
- `exclusions.jsonl` 明确记录所有排除原因。

---

## 5.5 固定无关开头与位置熵：建议扩展，但不扩大主故事

### 目的

解释观察到的固定无关开头：模型可能在最初若干位置集中进入少数模板化入口，之后又在错误区域产生较高熵的发散。这样会出现“总体熵不低甚至升高，但正确路线仍难发现”。

### 所属阶段

离线机制分析；不修改训练。

### 最小实现

不要增加新的论文指标名，只统计：

- 前 16 token 完全相同的回答比例；
- 前 32 token 完全相同的回答比例；
- 每题最常见前缀占比；
- 位置区间 `1–16`、`17–32`、`33–64`、`65+` 的平均 token 熵；
- 正确与错误回答分别统计上述位置熵（样本足够时）。

现有固定前缀熵代码已经保存逐位置熵，优先在报告端分桶；只有缺少自由生成时的逐位置 logit 才新增评测输出。不要把所有位置 token 全量塞进训练日志，以免增加训练 I/O。

### 输出

```text
prefix_patterns/
├── per_question.jsonl
├── position_entropy.csv
└── summary.json
```

这部分作为熵图的解释性补充。如果时间紧，只保留现有熵图和路径打分，不应阻塞 P0 主证据链。

---

## 6. G1/G2 如何作为干预探针

G1 和 G2 不需要新增训练逻辑，只需要用新增的路径打分与固定 rollout 工具评测其 checkpoint。

### 6.1 G1 回答的问题

G1 给完整正确轨迹做辅助监督。它测试：

> 只要把压缩后难以在线采到的正确证据重新放回训练，历史正确路径概率是否回升，部分全错题是否重新出现正确 rollout？

### 6.2 G2 回答的问题

G2 只训练现有方向规则选择出的 token。它测试：

> 在更小的辅助 token 预算下，有针对性地巩固正确轨迹中的关键位置，能否得到与全轨迹回放相当或更好的恢复？

### 6.3 结果如何解释

| 观察 | 可以支持的结论 | 不能直接声称的结论 |
|---|---|---|
| G1/G2 提高历史正确路径 log-prob，同时降低同题全错率 | 重新注入正确证据能缓解路径进入困难 | 不能仅凭此证明 Stage1 的唯一作用机制 |
| G2 与 G1 效果接近，但选择 token 更少 | 门控提高了辅助监督的 token 效率 | 不能说选择到的是唯一“因果关键 token” |
| G2 优于随机等量 G4 | 改善不只来自使用同样数量的随机 token | 仍需避免宣称适用于所有模型/任务 |
| G2 优于强度匹配 G5 | 改善不只来自整体损失尺度变化 | 不代表所有超参数下都成立 |
| G1/G2 只提高离线路径概率，最终精度不升 | 恢复梯度入口本身不足以保证最终能力恢复 | 不能包装成性能改进方法 |

若已有对比表显示 G2 达到最好或有竞争力的准确率—长度权衡，表格继续作为方法效果；机制图只解释为什么普通 GRPO 恢复受限以及 G2 在何处介入。

---

## 7. 统计文件与最终展示格式

所有新实验统一放到独立目录，不污染已有训练目录：

```text
outputs/entropy_replay/cirb_mechanism_v1/
├── experiment_manifest.json
├── historical_correct_bank/
│   ├── manifest.json
│   ├── trajectories.jsonl
│   ├── excluded_questions.jsonl
│   └── summary.json
├── path_scores/
│   └── <model_key>/
│       ├── manifest.json
│       ├── per_trajectory.jsonl
│       └── summary.json
├── group_probe/
│   └── <model_key>/
│       ├── manifest.json
│       ├── samples.jsonl
│       └── per_question.jsonl
├── linkage/
│   ├── per_question.jsonl
│   ├── per_group.jsonl
│   ├── quartile_summary.csv
│   └── correlations.json
├── fixed_prefix_entropy/
│   └── <复用现有输出或只读引用>
├── prefix_rescue/
│   ├── manifest.json
│   ├── samples.jsonl
│   ├── per_question.jsonl
│   ├── summary.csv
│   └── exclusions.jsonl
└── report/
    ├── mechanism_results.xlsx
    ├── figure2_mechanism.png
    ├── figure2_mechanism.svg
    ├── figure2_source_data.csv
    ├── statistical_tests.json
    └── sources.jsonl
```

### 7.1 为什么同时保留 JSONL、CSV、XLSX

- `JSONL`：逐样本、逐题的原始结果，便于审计和后续重算；
- `CSV`：最终画图数据，审稿或复现时最容易读取；
- `XLSX`：人工查看和论文表格汇总；
- `PNG`：快速预览；
- `SVG`：论文排版；
- `manifest/sources`：记录模型、数据、配置与哈希，防止混用实验。

不得只保存图片或只保存均值。每个图中出现的点必须能在 `figure2_source_data.csv` 找到。

### 7.2 `mechanism_results.xlsx` 工作表

建议包含：

1. `Path accessibility`：各 checkpoint 的完整/前32 token 平均 log-prob、CI、题数；
2. `Group states`：全错、混合、全对比例；
3. `Question linkage`：四分位统计和相关系数；
4. `Prefix rescue`：三个条件的准确率、Pass@8 和配对差值；
5. `Entropy`：现有固定前缀熵及位置分桶；
6. `Sources`：所有源文件绝对路径、SHA256 和实验指纹。

---

## 8. 一张图表示多个机制实验

最终建议只新增一张 `2 × 2` 机制图，保持现有论文的颜色、字体、线型和图例风格：

### Figure 2(a)：历史正确路径变难

- x 轴：Base → Stage1 中间点 → Stage1 final → G0/G1/G2；
- y 轴：固定历史正确轨迹的平均 token log-prob；
- 两条线：完整轨迹、前 32 token；
- 误差：按题 bootstrap 95% CI；
- Stage1/Stage2 边界用竖虚线标出。

它直接回答“正确路径是否在压缩后更难”。

### Figure 2(b)：路径下降对应有限组覆盖下降

- x 轴：按前 32 token log-prob 下降量划分的四分位；
- y 轴：组比例；
- 堆叠柱：全错 / 混合 / 全对。

它直接回答“路径变难是否落到 GRPO 的有效信号上”。

### Figure 2(c)：熵升高不等于正确探索增加

- 优先复用现有熵图数据；
- 展示 Base、Stage1、G0/G2 的固定前缀位置熵或早/中/后位置分桶；
- 图注同时指出历史正确路径概率在 (a) 中下降。

它用于反驳“熵更高就说明探索已经充分”的替代解释。

### Figure 2(d)：正确前缀可以救回部分能力

- x 轴：free / irrelevant prefix / correct prefix；
- y 轴：准确率或 Pass@8；
- 误差：按题配对 bootstrap 95% CI。

它区分“能力完全丢失”和“路径入口难以发现”。

### 图表复用原则

- 可以并且建议保持原文已有图的颜色、字体、尺寸和 checkpoint 横轴风格；
- 现有熵图若口径一致，直接读取原始数据嵌入新面板，不需要重画另一套独立图；
- 不要截图拼接；统一由报告脚本从统计文件生成；
- 对比表格继续保留，不必硬塞进机制图。

---

## 9. 哪些结果必须画图，哪些用文字或表格即可

### 必须进入图表

1. 历史正确路径 log-prob 随 checkpoint 的变化；
2. 路径下降四分位对应的全错/混合/全对比例；
3. 熵图；
4. 正确前缀救援三条件结果；
5. 主方法准确率—长度对比表（使用现有结果）。

### 适合放表格或附录

- Spearman 相关系数、p 值、bootstrap CI；
- G4/G5 随机等量与强度匹配消融；
- G2 选中 token 比例、辅助梯度范数和训练成本；
- 不同 `K=16/32` 的稳健性；
- 各模型的题数、样本数和排除数量。

### 可以只用文字报告

- tokenizer 和 checkpoint 身份检查全部通过；
- prompt 无截断、答案前缀无泄露；
- 固定题数、每题采样数和分组规则；
- G2 平均只选择多少比例 token，可在正文一句话给数值，详细分布放附录；
- 轻微但不影响主结论的格式错误率或到达长度上限比例。

---

## 10. 后续 Agent 的实施顺序

后续修改代码时按以下顺序执行，前一步验收通过后再做下一步。

### Step 0：锁定输入，不训练

1. 选择唯一正式运行目录；
2. 配置 Base、Stage1 中间/最终、G0/G1/G2 checkpoint；
3. 配置冻结的 `math128.parquet`；
4. 对所有输入生成身份和 SHA256 清单；
5. 只做 preflight，不启动 GPU 推理。

### Step 1：建立历史正确轨迹库

1. 对 Base 的固定 128 题读取已有 `n=8` rollout，存在则复用；
2. 不存在时按统一协议生成；
3. 重新判分；
4. 每题按固定规则选择一条正确轨迹；
5. 写 JSONL、summary 和 manifest。

### Step 2：跨 checkpoint 路径打分

1. 对所有模型加载同一轨迹库；
2. 检查 tokenizer；
3. teacher forcing 计算完整、前16、前32和 tail log-prob；
4. 写逐轨迹与汇总文件；
5. 运行数值和 shift 单元测试。

### Step 3：固定 rollout 与逐题连接

1. 优先读取已有 128×8 机制 rollout；
2. 按 sample_id 固定切成两个四样本组；
3. 输出逐题和逐组状态；
4. 与路径分数按 `question_key` 连接；
5. 输出四分位、相关和置信区间。

### Step 4：正确前缀救援

1. 生成无泄露 correct prefix；
2. 用固定置换生成 irrelevant prefix；
3. 对相同题集运行三条件推理；
4. 统一判分；
5. 输出逐样本、逐题和配对统计。

### Step 5：统一报告

1. 读取现有熵数据；
2. 读取路径、分组和前缀救援统计；
3. 生成 2×2 机制图；
4. 生成 `mechanism_results.xlsx`；
5. 为图生成单独的 source-data CSV；
6. 保存所有来源哈希。

### Step 6：再决定是否补训练消融

只有当现有 G4/G5 结果缺失或审稿主张需要时才运行。Stage1 因果对照属于 P2，不应阻塞 P0 机制包。

---

## 11. 对后续 Agent 的代码修改边界

### 必须遵守

- 只在 `/home/czhu/workplace/entropy-replay-code` 工作；
- 在改代码前先列出准备修改/新增的文件，向用户确认实施范围；
- 优先复用 evaluation、fingerprint、判分、原子写入和报告工具；
- 新实验默认只读已有模型和训练结果；
- 不自动下载模型、数据或依赖；
- 不覆盖已有输出，输入身份不同时必须拒绝 resume；
- 所有随机过程显式记录 seed；
- 原始逐样本数据与聚合结果分开保存；
- 测试通过不等于真实 GPU 实验完成，报告中必须区分。

### 禁止修改

- 不改变 Stage1 现有奖励；
- 不改变 Stage2 的 G0/G1/G2 科学配置；
- 不改变现有 G2 token 方向公式；
- 不把历史正确轨迹混入在线 GRPO 组内奖励；
- 不使用测试标签进行训练；
- 不根据最终结果手工选择题目、checkpoint 或四分位边界；
- 不把缺失结果填成 0；
- 不把 Stage1 回放池冒充 Base 历史正确路径库。

### 建议新增/修改文件清单

新增：

```text
entropy_replay/path_access.py
entropy_replay/mechanism_linkage.py
scripts/build_historical_correct_bank.py
scripts/score_historical_correct_paths.py
scripts/run_prefix_rescue.py
scripts/test_cirb_mechanism.py
```

扩展：

```text
entropy_replay/edcr_reporting.py
scripts/evaluate_entropy_edcr.py   # 仅在需要统一调度时扩展
EDCR_RUN_GUIDE_ZH.md               # 最终补充真实命令
```

不要为了这些离线功能改 `verl/` 内部训练代码。

---

## 12. 单元测试与最终验收清单

### 12.1 CPU 单元测试

- teacher-forcing shift 与手工小 logits 完全一致；
- response mask 不包含 prompt/padding；
- 前 16/32 token 在短回答上正确截断；
- 同一输入重复运行选择相同历史轨迹；
- 8 个 sample 稳定切成 2 个四样本组；
- 全错/混合/全对分类正确且和为 1；
- irrelevant prefix 永远不来自当前题；
- 答案泄露检测能排除 `\\boxed{answer}`；
- 配对 bootstrap 按题而非按回答重采样；
- CSV/XLSX 中数值与 JSONL 重算一致。

### 12.2 GPU smoke test

- 2–4 道题、1–2 个 checkpoint；
- 路径打分无 OOM、NaN、错位；
- prefix rescue 三条件各生成 1 条；
- 所有 manifest 和输出文件能够正常关闭并重读；
- smoke 输出目录与正式目录分离。

### 12.3 正式结果验收

- 至少 Base、Stage1 final、G0/G1/G2 使用同一机制题集；
- 路径打分使用同一历史轨迹集合；
- 逐题关联样本量和排除原因完整；
- 前缀救援没有答案泄露；
- 图、Excel、CSV 和 JSONL 可相互追溯；
- 图中每个均值都有题级置信区间或明确样本量；
- 论文措辞强度与证据一致：无 Stage1 因果对照时不写“唯一由压缩造成”。

---

## 13. 最小完成版本与可选增强

### 最小完成版本（建议先做）

只新增四项：

1. Base 历史正确轨迹库；
2. Base / Stage1 / G0 / G1 / G2 的历史正确路径打分；
3. 路径下降与全错组的逐题关联；
4. Stage1 final 的 free / irrelevant / correct prefix 救援。

然后把现有熵图合并进 2×2 机制图。该版本不改任何训练代码，新增实验量主要是离线前向和少量推理，已经能够形成“路径变难—有限组采不到—给入口可救援”的机制闭环。

### 可选增强 P1

- G4/G5 消融汇总；
- G0/G2 也做 prefix rescue；
- 位置熵分桶和固定开头重复率；
- 多个 Stage1 中间 checkpoint 曲线；
- 控制历史轨迹长度/Base 难度的回归。

### 可选增强 P2

新增 Stage1 同预算对照，例如 correctness-only 或打乱长度奖励与题目的对应关系。它能加强 “compression-induced” 的因果表述，但会增加重新训练成本。没有它时，最小机制闭环仍可成立，只需降低因果措辞强度。

---

## 14. 最终论文中各证据的位置

### 方法部分

- 目标冲突与两阶段设计；
- Stage1 压缩奖励的真实公式；
- Stage2 普通 GRPO 与有限组采样推导；
- G1/G2 辅助损失和 G2 门控规则；
- 历史正确轨迹打分、分组状态、前缀干预的实验定义。

方法部分只定义“怎么算”和“怎么训练”，不在这里宣称机制已经被证明。

### 实验部分

- 主对比表：最终准确率、长度和现有综合指标；
- 机制图 (a)：历史正确路径概率变化；
- 机制图 (b)：逐题路径下降与组覆盖；
- 机制图 (c)：熵变化及其与正确探索的区别；
- 机制图 (d)：正确前缀救援；
- 消融表：G0/G1/G2/G4/G5；
- 文字：选中 token 比例、成本、数据规模、排除数量和统计检验。

论文最核心的结论应限制为：

> 长度驱动的第一阶段完成压缩后，部分历史正确推理路径在策略下变得更难访问。这种下降与有限 rollout 中全错组增加逐题对应，使普通 GRPO 缺少恢复这些问题所需的正确对比信号。正确前缀能够救回部分题目，说明该现象至少部分来自正确路线的探索不足，而非能力被完全删除；正确轨迹回放及其门控版本则用于干预这一瓶颈。

这段结论分别由路径打分、组状态、前缀救援和 G1/G2 支撑，四项证据不能互相替代。
