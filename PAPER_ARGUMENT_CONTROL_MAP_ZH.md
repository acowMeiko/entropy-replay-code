# 论文论证控制图：节点卡片、章节落点与证明链

> 文档用途：指导作者亲自维护思维导图，并作为论文修改时的论证控制面板。
>
> 这不是论文正文，也不是代码实施规格。实验脚本、数据文件和统计字段仍以
> `CIRB_MECHANISM_IMPLEMENTATION_SPEC_ZH.md` 为准；本文档只管理“论文要主张什么、
> 凭什么主张、可能受到什么质疑、最多能写到什么程度，以及应当写在论文哪里”。

---

## 1. 使用方法

### 1.1 导图的固定结构

中心只放一个研究问题：

> 为什么移除长度压力后，普通 GRPO 仍不能在固定训练预算内充分恢复能力？

围绕中心建立六个一级分支：

1. 问题起点：为什么采用先压缩、后恢复；
2. 反常现象：为什么已有解释还不够；
3. 竞争解释：能力删除还是路线入口困难；
4. 核心机制：轨迹支持、有限采样、训练信号和恢复；
5. 针对性干预：方法为什么应补充正确证据；
6. 创新与边界：论文最终能声称到什么程度。

只有“核心机制”分支必须按时间和依赖顺序排列。其他分支围绕中心问题展开，
不要按论文目录排列。

### 1.2 每个节点固定保留六格

每个节点在思维导图中使用同样的六个子节点：

1. **主张**：这个节点究竟要表达什么；
2. **依赖**：它建立在哪些前置节点上；
3. **证据与趋势**：什么数据方向能够支持它；
4. **异议与处理**：最强反驳是什么，当前怎样回答；
5. **允许措辞**：论文最多能写到什么强度；
6. **论文落点**：在哪里定义、预告、验证或讨论。

异议必须挂到它攻击的具体节点或箭头下，不能统一堆进“局限性”。实验也必须挂到
它支撑的节点或箭头下，不能建立一个与主张分离的“实验列表”。

### 1.3 状态颜色

| 颜色 | 含义 | 使用规则 |
|---|---|---|
| 灰色 | 已有工作或训练背景 | 不列为本文创新 |
| 蓝色 | 已有观察 | 已有图、表或日志，但尚未形成完整机制 |
| 橙色 | 数学可直接推出 | 不再要求实验“证明”公式本身 |
| 绿色 | 证据已经闭合 | 主张、数据和限制一致 |
| 黄色 | 证据不完整 | 可以写成预期、关联或初步结果 |
| 红色 | 关键缺口 | 缺失会切断核心证明链 |

论文中不使用代码分组名称作为方法名称。统一写作：

- `standard Stage 2 GRPO`；
- `targeted recovery intervention`；
- 或描述性的 `evidence-guided recovery`。

---

## 2. 中心节点

### 0. 为什么移除长度压力后，普通 GRPO 仍不能充分恢复能力？

- **状态**：蓝色；中心问题已确定，机制仍需闭环。
- **主张**：两阶段训练虽然解除了准确率目标与压缩目标的同步干扰，但压缩后的模型
  未必能在固定 Stage 2 预算内被普通 GRPO 充分恢复。
- **依赖**：A2 两阶段训练；B1 熵与能力恢复脱钩。
- **证据与趋势**：
  - Stage 1 显著缩短输出；
  - Stage 2 中策略熵回升；
  - 准确率没有同比恢复至压缩前水平；
  - 输出仍保留明显的压缩效果。
- **异议与处理**：
  - 异议：可能只是 Stage 2 训练时间不够。
  - 处理：把结论限定为“固定训练预算下的恢复困难”，并进一步检验哪些问题恢复慢，
    以及这种差异是否由正确证据覆盖预测。
- **允许措辞**：
  > Why does standard GRPO fail to fully recover accuracy after the length pressure is removed?
- **论文落点**：Abstract 提出问题；Introduction 第 3 段正式转入；Conclusion 回答。

---

## 3. 分支一：问题为什么产生

### A1. 准确率与压缩目标对正确轨迹的排序不同

- **状态**：灰色；已有工作与奖励定义。
- **主张**：准确率奖励接受正确回答，而压缩奖励在正确回答内部进一步偏好较短轨迹。
- **依赖**：无。
- **证据与趋势**：已有目标冲突工作和 Stage 1 奖励公式；不要求新实验。
- **异议与处理**：
  - 异议：长正确轨迹是否真的受到“惩罚”？
  - 处理：所有正确轨迹仍获得正奖励；长轨迹只是相对于短轨迹被降权。
- **允许措辞**：
  > The two objectives do not rank the set of verified trajectories identically.
- **避免措辞**：
  > Long correct trajectories are penalized.
- **论文落点**：Introduction 第 2 段；Related Work 的目标冲突部分；§3.1 奖励定义。

### A2. 为什么采用先压缩、后恢复

- **状态**：灰色与蓝色；设计逻辑已确定，训练结果提供事实背景。
- **主张**：Stage 1 先建立紧凑推理模式，Stage 2 再移除长度压力恢复正确性。
- **依赖**：A1。
- **证据与趋势**：真实训练流程；Stage 1 长度下降；Stage 2 不再使用长度压力。
- **异议与处理**：
  - 异议：阶段分离是否保证能力可以恢复？
  - 处理：明确回答“不保证”。阶段分离只解决同步目标干扰，并由此引出中心问题。
- **允许措辞**：
  > Separating the objectives removes their simultaneous interference, but does not guarantee post-compression recoverability.
- **论文落点**：Introduction 第 2 段结尾；§3.1；Experimental Setup 简述训练阶段。

---

## 4. 分支二：需要解释的反常现象

### B1. 熵回升但能力没有充分恢复

- **状态**：蓝色；已有熵图和总体结果，实际数字在写作时填入。
- **主张**：Stage 2 中策略分布重新变宽，但准确率没有同步、充分恢复。
- **依赖**：A2。
- **证据与趋势**：
  - 在同一训练时间轴上展示熵、准确率和平均长度；
  - Stage 1 长度下降；
  - Stage 2 熵明显回升；
  - 准确率恢复幅度明显小于熵变化；
  - 长度仍明显短于压缩前模型。
- **异议与处理**：
  - 异议：熵与准确率本来就是不同量，因此二者不同步并不意外。
  - 处理：不把“不一致”本身包装成理论贡献，而将其作为研究线索：分布变宽不代表
    有限 rollout 重新进入了有用的正确路线。
- **允许措辞**：
  > Higher aggregate entropy does not imply that finite rollouts revisit useful correct trajectories.
- **论文落点**：Abstract 一句；Introduction 第 3 段；Results 的现象起点；Discussion 解释熵的有限含义。

### B2. 固定、重复或任务无关的开头

- **状态**：黄色；当前作为定性观察，除非补充系统统计。
- **主张**：部分新增概率质量可能集中在通用或任务无关入口，而没有进入题目相关的正确路线。
- **依赖**：B1。
- **证据与趋势**：代表性生成案例；若已有数据，再报告开头模板集中度、重复比例，
  以及它们与入口 token 支持的共同变化。
- **异议与处理**：
  - 异议：少数案例可能是挑选偏差。
  - 处理：没有系统统计时只作为直觉案例，不写成普遍规律或独立贡献。
- **允许措辞**：
  > These generations provide qualitative motivation for examining route entry.
- **论文落点**：Introduction 一句话；Results 案例或 Appendix；不进入贡献清单。

---

## 5. 分支三：竞争性解释

### C1. 条件化求解能力已经被删除

- **状态**：黄色；等待正确前缀实验判别。
- **主张**：自由生成失败可能是因为模型已无法继续原有推理，即使给定正确开头仍无法完成。
- **依赖**：B1、B2。
- **证据与趋势**：给出不泄露最终答案的正确前缀；如果续写正确率仍与自由生成接近，
  则这一解释得到支持。
- **异议与处理**：
  - 异议：前缀长度可能不足以激活后续推理。
  - 处理：固定主实验的前缀长度，并用一个额外长度做稳健性检查；不根据单个长度作绝对结论。
- **允许措辞**：
  > The prefix intervention provides limited evidence of retained conditional competence.
- **论文落点**：§3.2 作为待区分解释；前缀救援结果；Discussion。

### C2. 能力部分保留，但正确路线难以自主进入

- **状态**：红色；这是需要前缀干预建立的关键解释。
- **主张**：模型在获得正确开头后仍可能完成推理，但自由生成时难以自主产生该开头。
- **依赖**：B2、M1。
- **证据与趋势**：

  \[
  \operatorname{Acc}(\text{correct prefix})
  >
  \operatorname{Acc}(\text{irrelevant length-matched prefix})
  \approx
  \operatorname{Acc}(\text{free generation}).
  \]

- **异议与处理**：
  - 异议：正确前缀只是增加了 token、计算量或答案线索。
  - 处理：使用等长无关前缀；正确前缀不能包含最终答案；评估续写产生的答案，
    不把前缀内容本身计入正确性。
- **允许措辞**：
  > The result is consistent with retained conditional competence and impaired autonomous route entry.
- **避免措辞**：
  > The original capability is fully preserved.
- **论文落点**：Introduction 简短预告；§3.2 提出判别逻辑；Results 前缀实验；Discussion 保留边界。

### C3. 普通训练漂移，而非压缩特有变化

- **状态**：黄色；没有同预算因果对照时通过措辞控制处理。
- **主张**：历史轨迹支持变化可能来自一般训练动态，而不一定由压缩目标独立造成。
- **依赖**：M1。
- **证据与趋势**：最强证据是同训练预算下 compression on/off；次强证据是压缩强度 sweep。
- **异议与处理**：
  - 有对照：可以加强因果措辞；
  - 无对照：统一使用 `after Stage 1`、`post-compression` 或 `compression-conditioned`。
- **允许措辞**：
  > We observe lower support after Stage 1.
- **避免措辞**：
  > Compression causes the support reduction.
- **论文落点**：实验控制或附录；Discussion/Limitations；摘要、标题和贡献措辞审计。

---

## 6. 分支四：核心机制链

### M1. 对既有正确路线及其入口的支持变化

- **状态**：红色；需要固定轨迹的跨 checkpoint 离线打分。
- **主张**：Stage 1 后，模型对压缩前已验证正确轨迹的条件支持可能下降，且变化可能集中在入口 token。
- **依赖**：B1、B2。
- **证据与趋势**：
  - 固定压缩前正确轨迹池；
  - Base、Stage 1、Stage 2 checkpoint 对同一 token 序列做 teacher forcing；
  - 比较整条轨迹与前 \(K\) 个回答 token 的平均 log-probability；
  - Stage 1 后支持下降；入口下降更加明显；Stage 2 未完全恢复；多 seed 方向一致。
- **异议与处理**：
  - 长轨迹天然累积更低概率：使用 token 平均 log-probability；
  - checkpoint 测量对象不同：所有 checkpoint 使用同一轨迹和 tokenizer；
  - 一条路线不能代表所有正确解：明确它是 route-specific diagnostic；
  - 可能是普通训练漂移：按 C3 控制或降低措辞。
- **允许措辞**：
  > The post-Stage-1 policy assigns lower conditional support to some previously verified trajectories, particularly at their entry tokens.
- **避免措辞**：
  > The correct reasoning capability has disappeared.
- **论文落点**：Introduction 第一项可检验预期；§3.2 完整定义；Results 第一项机制实验。

### M2. 固定路线支持与实际正确采样的关系

- **状态**：红色；全文最关键的实证桥梁。
- **主张**：固定路线支持只有在与同一道题的实际 rollout 行为对应时，才能连接到有限采样覆盖。
- **依赖**：M1。
- **证据与趋势**：
  - 每题路线支持变化；
  - 相同采样协议下的经验正确率 \(\hat p_x\)；
  - 每题全错组和 reward-diverse 组频率；
  - Spearman 相关、分桶趋势或控制变量回归；
  - 控制 Base 难度、轨迹长度和数据集；
  - 入口支持应当比整条平均支持提供更直接或额外的解释力。
- **异议与处理**：
  - 困难题本来就同时低支持、低正确率：控制 Base 难度，优先使用 checkpoint 内变化量；
  - rollout 数有限：报告置信区间和分桶趋势；
  - 相关不代表因果：使用 `associated with` 或 `predicts`。
- **关键边界**：

  \[
  s_\theta \neq p_x.
  \]

  前者测量一条固定轨迹的 teacher-forced 条件支持；后者是所有正确回答的总生成概率。
- **允许措辞**：
  > Questions with larger reductions in verified-route support are more likely to enter the all-wrong regime.
- **论文落点**：Introduction 机制预告；§3.2–§3.3 接缝；Results 核心逐题关联图。

### M3. 有限 rollout 将低正确率放大为全错组

- **状态**：橙色；公式成立，实际组构成仍需数据报告。
- **主张**：模型不必完全失去正确能力，只要单次正确概率足够低，有限 \(G\) 次 rollout 就可能采不到正确回答。
- **依赖**：公式只依赖 \(p_x\)；M2 负责把路线诊断连接到实际采样。
- **证据与趋势**：

  \[
  \Pr(K_x=0)=(1-p_x)^G,
  \]

  \[
  \Pr(0<K_x<G)=1-(1-p_x)^G-p_x^G.
  \]

  \(p_x\) 下降必然提高全错概率；对 \(p_x<0.5\) 的问题，进一步下降还会减少 reward-diverse 组。
- **异议与处理**：
  - rollout 未必严格独立：写成固定采样协议下的近似分析，并报告实际组构成；
  - 混合组概率并非全区间单调：只对低正确率问题使用“混合组减少”。
- **允许措辞**：
  > Finite sampling amplifies low correctness probability into frequent all-wrong groups.
- **论文落点**：§3.3 概率推导；Results 报告实际组构成，不把公式包装成新理论。

### M4. 同质奖励组缺少判别性的 GRPO 相对信号

- **状态**：橙色；属于 GRPO 机制后果，不是本文独立理论贡献。
- **主张**：当同组奖励相同时，由奖励差异构造的相对优势为零。
- **依赖**：M3。
- **证据与趋势**：

  \[
  \widehat A_{x,i}
  =
  \frac{r_{x,i}-\bar r_x}{\sigma_x+\epsilon},
  \qquad
  r_{x,1}=\cdots=r_{x,G}
  \Longrightarrow
  \widehat A_{x,i}=0.
  \]

- **异议与处理**：模型仍可能通过 KL、正则项、其他题和共享参数发生更新。因此结论只针对
  当前问题、当前组、reward-derived relative component。
- **允许措辞**：
  > The group provides no question-specific reward-derived relative-advantage signal.
- **避免措辞**：
  > All-wrong groups produce no gradient.
- **论文落点**：Related Work 界定已有研究；§3.4 公式；Results 解释组构成；Discussion 说明跨题泛化。

### M5. 组覆盖不足与问题级恢复变慢

- **状态**：红色；需要早期覆盖预测后续恢复的题目级分析。
- **主张**：在固定 Stage 2 预算下，全错组更频繁、reward-diverse 组更少的问题平均恢复得更慢。
- **依赖**：M3、M4。
- **证据与趋势**：
  - 用 Stage 2 早期窗口统计每题全错/混合组频率；
  - 用后续窗口测量问题级正确率改善；
  - 高全错频率组恢复更少；
  - 越早获得 reward-diverse 组的问题恢复越快；
  - 控制初始正确率、数据集和长度；多 seed 方向一致。
- **异议与处理**：
  - 难题本来就更容易全错且恢复慢：控制 Base 难度；
  - 其他题更新可能间接帮助它：承认跨题泛化；
  - 同时测量造成时间泄漏：使用早期组构成预测后续恢复。
- **允许措辞**：
  > Questions receiving less reward-diverse evidence recover more slowly on average under a fixed Stage 2 budget.
- **避免措辞**：
  > All-wrong questions cannot recover.
- **论文落点**：Introduction 最后一项预期；§3.4 作为经验问题；Results 问题级恢复分析；Conclusion 回收。

---

## 7. 分支五：针对性恢复干预

### D1. 方法应该干预什么

- **状态**：黄色；设计逻辑清楚，依赖 M5 的实证闭环。
- **主张**：如果恢复困难来自正确证据不足，方法应直接补充经过验证的正确证据，而不是单纯提高总体熵。
- **依赖**：M4、M5。
- **证据与趋势**：方法应更明显地帮助低支持、高全错问题，而不是只改善容易题。
- **异议与处理**：
  - 异议：这是否只是普通 replay？
  - 处理：不把轨迹回放本身作为创新；把创新放在机制定位、同题纵向证据链和定向干预检验。
- **允许措辞**：
  > The intervention targets missing verified evidence rather than undirected exploration.
- **论文落点**：Introduction 一句；§3.4 末尾提出设计要求；第 4 章开头从机制引出方法。

### D2. 方法具体做什么

- **状态**：蓝色；方法流程与总体对比已有，论文复现描述需按最终实现核对。
- **主张**：保留原始 on-policy 组及其 GRPO advantage，同时利用历史上和恢复过程中发现的
  验证正确轨迹，提供独立的辅助方向信号。
- **依赖**：D1。
- **证据与趋势**：
  - 原始 rollout 与 advantage 计算不变；
  - 辅助证据只来自可验证正确轨迹；
  - 辅助目标与在线 GRPO 目标明确分开；
  - 最终仍保留 Stage 1 的长度优势。
- **异议与处理**：
  - 只是增加更多监督 token：使用同预算随机或 shuffle 对照；
  - 改变在线分布：明确辅助证据不混入原始在线组；
  - “恢复了原始 GRPO 梯度”：禁止这样表述。
- **允许措辞**：
  > The method supplements a separate auxiliary signal from verified evidence without altering the original on-policy groups.
- **论文落点**：第 4 章 Method；Algorithm；Experimental Setup 的复现参数。

### D3. 方法如何同时验证机制并改善性能

- **状态**：黄色；总体结果已有，困难子群差异化收益仍需统计闭环。
- **主张**：总体提升说明方法有效；对低支持、高全错问题的差异化提升才对机制形成更强支持。
- **依赖**：D2、M2、M5。
- **证据与趋势**：
  - 总体准确率—长度对比；
  - 与 standard Stage 2 GRPO 的公平比较；
  - 按支持下降或全错频率分层的收益；
  - 有效证据优于同预算随机或打乱对应关系的证据；
  - 最终保持明显压缩收益。
- **异议与处理**：
  - 总体收益只是额外监督：预算匹配；
  - 选择的题本来更容易：报告不同初始难度子群；
  - 总体提升不能证明机制：必须报告机制识别子群的差异化收益。
- **允许措辞**：
  > The targeted benefit supports the proposed evidence-coverage account.
- **避免措辞**：
  > The intervention proves that evidence scarcity is the sole cause.
- **论文落点**：Results 主结果、分层分析与消融；Discussion。

---

## 8. 分支六：创新、结论和边界

### E1. 数学能够直接推出什么

- **状态**：橙色。
- **主张**：\(p_x\) 下降会提高全错概率；在低正确率区域会减少混合组；同质奖励组没有
  reward-derived relative advantage。
- **依赖**：M3、M4。
- **证据与趋势**：概率公式和优势公式。
- **异议与处理**：这些是基础概率和 GRPO 后果，不具有独立创新性；称为
  `analytical consequences`，不用 Theorem/Lemma 包装。
- **允许措辞**：
  > These analytical consequences motivate the empirical mechanism.
- **论文落点**：§3.3–§3.4；不作为独立理论贡献列出。

### E2. 本文真正的新贡献是什么

- **状态**：红色；只有 M1、M2、M5 和 D3 闭环后才能转为绿色。
- **主张**：本文的新意是用同一道题纵向连接：

  \[
  \text{verified-route support}
  \longrightarrow
  \text{finite-rollout group composition}
  \longrightarrow
  \text{question-level recovery},
  \]

  并用针对性证据补充对这一解释进行干预检验。
- **依赖**：M1–M5、D3。
- **证据与趋势**：路线支持结果成立；支持变化与组构成逐题对应；组构成预测恢复；
  干预对子群收益符合机制预测。
- **异议与处理**：每个单独环节可能已有研究；主动承认，并把贡献定位为压缩后同题纵向连接，
  而不是基础概率、zero-advantage 或 replay。
- **允许措辞**：
  > We establish a longitudinal connection between verified-route support, finite-rollout evidence, and subsequent recovery.
- **论文落点**：Abstract；Introduction 贡献段；Results 总结；Conclusion。

### E3. 最终结论的边界

- **状态**：黄色；随实验结果持续更新。
- **主张**：论文研究有限预算下的 post-compression recoverability，不证明能力被永久删除，
  也不声称单一机制解释全部退化。
- **依赖**：全部竞争解释和实证结果。
- **证据与趋势**：报告置信区间、反例和未完全恢复的子群；承认部分全错题可能通过跨题泛化恢复；
  方法若未达到无压缩上限，直接写作 partial recovery。
- **异议与处理**：反例不会削弱论文；它能证明作者区分直接在线信号和间接泛化。
- **允许措辞**：`is associated with`、`is consistent with`、
  `limits direct question-specific recovery signals`、`partially alleviates`。
- **避免措辞**：`permanently destroys`、`proves`、`zero gradient`、`fully restores`，
  以及无因果对照时的 `compression-induced`。
- **论文落点**：全文措辞审计；Discussion；Conclusion。

---

## 9. 完整证明链：每条箭头如何成立

| 编号 | 前件与后件 | 关系类型 | 需要的支撑 | 若不成立会怎样 |
|---|---|---|---|---|
| L1 | A1 目标排序不同 → A2 两阶段顺序 | 已有理论与设计逻辑 | 引文、奖励公式、训练协议 | 只影响两阶段动机，不是本文新贡献 |
| L2 | A2 两阶段训练 → B1 熵回升但恢复不足 | 实验观察 | 长度、熵、准确率曲线 | 没有反常现象，中心问题缺少事实入口 |
| L3 | B1 宏观脱钩 → M1 检查固定正确路线 | 测量选择 | 说明熵只反映分布宽度 | 若仍只分析熵，无法判断正确探索 |
| L4 | M1 路线支持下降 → C2 路线入口困难 | 解释与干预 | 入口支持、正确/无关前缀对照 | 只能说路线分数变化，不能解释能力状态 |
| L5 | M1 路线支持变化 → M2 实际正确采样变化 | 核心实证桥梁 | 同题相关、分桶、难度控制 | 若不成立，路线支持只能作为描述性分析 |
| L6 | 低 \(p_x\) → M3 全错组增加 | 数学后果 | 二项近似和实际组统计 | 公式本身仍成立，但与当前数据脱节 |
| L7 | M3 同质组 → M4 缺少相对信号 | GRPO 解析后果 | 优势公式 | 不能用“零梯度”替代精确结论 |
| L8 | M4 直接信号不足 → M5 恢复变慢 | 必须实证 | 早期覆盖预测后续恢复 | 若不成立，不能称为 recoverability bottleneck |
| L9 | M5 正确证据不足 → D1/D2 定向补充证据 | 方法设计逻辑 | 方法组件与缺口逐一对应 | 方法会显得是通用回放而非机制导出 |
| L10 | D2 干预 → D3 困难子群收益更大 | 干预性证据 | 总体结果、分层收益、预算匹配 | 仅证明方法有用，不能增强机制归因 |

整条链必须按以下顺序讲述：

1. 已有目标冲突只解释为什么分阶段；
2. 熵回升而能力恢复不足提出新的恢复问题；
3. 固定轨迹打分把宏观失败落实到路线层；
4. 前缀干预区分能力删除与自主入口困难；
5. 同题分析连接路线支持与实际正确采样；
6. 有限采样公式解释为什么低正确率会放大为全错组；
7. GRPO 公式解释全错组为何缺少该题的直接比较信号；
8. 题目级纵向分析检验覆盖不足是否对应恢复变慢；
9. 针对性补充正确证据，同时检验机制并改善性能。

不要把所有箭头都写成“therefore”。L1、L6、L7 是理论或公式后果；L2 是观察；
L4 是受干预支持的解释；L5、L8 是经验关系；L10 是干预性支持。

---

## 10. 导图节点与论文章节的映射

### 10.1 Abstract

只写一个微型闭环：

1. 两阶段压缩背景（A1–A2，一句）；
2. 熵回升但能力恢复不足（B1，一句）；
3. 路线支持—组构成—恢复的主要发现（M1、M2、M5）；
4. 针对性干预的实际结果（D3）；
5. 有限预算与部分缓解的结论边界（E3）。

不定义指标，不放公式，不写代码组名。

### 10.2 Introduction

| 段落 | 使用节点 | 本段责任 |
|---|---|---|
| 第 1 段 | 背景 | 长推理有效但昂贵，压缩必须兼顾正确性 |
| 第 2 段 | A1、A2 | 目标排序不同解释两阶段顺序，并承认来自已有工作 |
| 第 3 段 | B1、B2、0 | 熵与能力恢复脱钩，正式提出中心问题 |
| 第 4 段 | M1、M3、M4 | 用路线支持和有限采样给出机制直觉，不报告公式细节 |
| 第 5 段 | M1、M2、M5 | 自然写出连续可检验预期，不编号 H1/H2/H3 |
| 第 6 段 | C2、D1、D3 | 概述验证方法和针对性干预，预览真实结果 |
| 第 7 段 | E2、E3 | 收束贡献与边界，不把基础概率列为理论创新 |

### 10.3 Related Work

建议保留两个小节：

1. **Efficient Reasoning Compression under Competing Objectives**：A1、A2，说明目标冲突和压缩期间探索已有研究；
2. **Exploration, Signal Sparsity, and Capability Recovery in RLVR**：M4、D1、D2，说明同质组、
   replay 和 verified evidence 已有工作。

本节最终只需指出：尚缺少压缩后从固定正确轨迹支持到有限组构成、再到问题级恢复的同题纵向连接。

### 10.4 §3 Problem Formulation: Post-Compression Recoverability

| 小节 | 节点 | 写什么 | 不写什么 |
|---|---|---|---|
| §3.1 | A1、A2 | 压缩奖励和两阶段顺序 | 不写优化器、学习率和结果 |
| §3.2 | M1、C1、C2 | 固定轨迹支持、入口支持和两种能力解释 | 不声称实验已经支持哪一种解释 |
| §3.3 | M2、M3 | 区分 \(s_\theta\) 与 \(p_x\)，给出有限组概率 | 不把二者写成等式 |
| §3.4 | M4、M5、D1 | 优势公式、直接信号边界和待检验恢复预期 | 不展开证据池、门控或辅助损失 |

### 10.5 §4 Evidence-Guided Recovery

本节只负责 D1–D2：

- 正确证据从哪里来；
- 如何验证和筛选；
- 如何形成辅助方向信号；
- 如何与原始 GRPO 目标组合；
- 原始在线组和 advantage 哪些部分保持不变；
- 完整训练流程、算法和复现参数。

方法可以使用描述性标题，不必另外发明缩写。

### 10.6 Experiments

建议压缩为四个结果块：

1. **Overall Performance and Incomplete Recovery**  
   总体准确率—长度对比、Stage 1 压缩结果和现有熵图；回答 B1 与方法是否实用。

2. **Accessibility of Previously Verified Trajectories**  
   整条/入口支持变化和正确前缀对照；回答 M1、C1、C2。

3. **Finite-Rollout Coverage and Question-Level Recovery**  
   支持变化与组构成的同题关系，以及早期全错频率与后续恢复；回答 M2、M5。

4. **Targeted Recovery Analysis**  
   总体收益、困难子群收益、随机或 shuffle 证据和组件消融；回答 D3。

每个实验段落统一使用四句逻辑：提出问题 → 说明比较对象 → 报告结果 → 限定解释。

### 10.7 Discussion

集中处理以下异议，不在每个结果段反复防御：

- C3：压缩与普通训练漂移的归因；
- 固定轨迹只是正确能力的不完整代理；
- 混合组概率只在低正确率区域按所述方向变化；
- 其他题和共享参数可能带来跨题泛化；
- 辅助证据增加训练信号和监督预算；
- 方法可能只能部分恢复，无法达到无压缩上限。

### 10.8 Conclusion

只回答中心问题，不引入新指标、新解释或新实验：

> 压缩后的困难不仅表现为当前准确率下降，还可能表现为后续在线训练难以重新观察到
> 正确证据；针对性补充经过验证的证据可以部分缓解这一限制。

---

## 11. 当前缺口登记表

| 优先级 | 节点/箭头 | 当前状态 | 最小补充 | 对论文的影响 |
|---:|---|---|---|---|
| P0 | M1：固定轨迹与入口支持变化 | 红色 | 跨 checkpoint teacher-forced 打分 | 决定能否提出路线层机制 |
| P0 | M1→M2：支持变化与全错组逐题对应 | 红色 | 同题相关、分桶和难度控制 | 全文最重要的经验桥梁 |
| P0 | M4→M5：早期组覆盖预测后续恢复 | 红色 | 时间分离的问题级恢复分析 | 决定能否称为 recoverability 问题 |
| P0 | C2：正确前缀优于无关前缀 | 红色 | 三条件推理评测 | 区分能力删除和入口困难 |
| P0 | D3：困难子群差异化收益 | 黄色 | 对现有方法结果做分层统计 | 决定方法能否作为机制干预 |
| P1 | 有效证据 vs 随机/shuffle | 黄色 | 同预算对照或已有消融汇总 | 排除额外监督与强度混淆 |
| P2 | C3：压缩因果对照 | 黄色 | on/off 或压缩强度 sweep | 只决定能否使用强因果措辞 |

最小机制闭环需要前五项。P2 不影响使用 `after compression` 或 `compression-conditioned`
完成论文，但缺失时不能使用强因果标题和结论。

---

## 12. 导图修改与论文联动规则

- 修改中心结论：同步 Abstract、Introduction、Discussion、Conclusion。
- 修改指标定义：同步 §3 和 Experimental Setup。
- 修改某条实证箭头：同步 Introduction 中对应的预期、Results 和 Discussion。
- 修改方法组件：同步 §4、算法、复现参数和消融，不自动修改机制结论。
- 删除一条机制连接：删除 Abstract 和 Conclusion 中依赖它的强结论。
- 新增异议：先挂到具体节点或箭头；只有会改变结论强度时才进入 Discussion。
- 新增实验：必须先说明它支撑哪个节点或箭头；无法归属的实验不进入主文。

每次论文修改前，沿 L1–L10 反向检查一次：每条箭头必须至少拥有文献、公式、实验或明确的
措辞降级。四者都没有时，该箭头就是尚未解决的论证缺口。

