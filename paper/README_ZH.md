# Introduction 写作路线：将三个假设自然嵌入机制叙事

## 总体原则

正文不出现 `H1/H2/H3`，也不使用“名称 + 破折号 + 定义”的写法。三个假设改写为一组由机制自然推出的、连续的可检验预期：

> 压缩应当先改变正确轨迹的支持度；这种改变继而影响有限 rollout 中正确证据的出现；正确证据不足最终应表现为普通 GRPO 恢复困难。

论文中使用 “This account yields a sequence of testable predictions” 引出，不单独编号。后续实验也不写 “Validation of H1”，而使用描述性标题。

Introduction 保持七段，约 650–750 词、31–33句。

## 七段写作结构

### 第1段：长推理的收益与代价，4句

1. 长思维链提升复杂推理能力。
2. 但也带来高推理成本、时延和冗余。
3. 现有方法尝试通过长度约束、计算预算或长短推理模式控制输出。
4. 问题收束到：缩短推理必须同时保持正确性。

结尾：

> However, shortening reasoning is not merely a matter of imposing a smaller token budget, because compression and accuracy do not necessarily favor the same reasoning trajectories.

只承担背景作用，不详细罗列相关工作。

---

### 第2段：目标冲突与两阶段顺序，5句

1. 准确率目标接受所有正确轨迹，包括较长轨迹。
2. 压缩目标只偏好正确轨迹中的较短部分。
3. 因而一条长但正确的轨迹会同时受到奖励与压制。
4. 这解释了为什么采用“先压缩、后恢复”：先建立紧凑推理模式，再取消长度压力恢复能力。
5. 指出阶段分离只能解除同步目标冲突，不能保证压缩后的能力容易恢复。

结尾转折：

> Yet separating the two objectives only removes their simultaneous interference; it does not ensure that the compressed policy remains easy to recover.

这一段详细写，是全文从熵冲突原文出发的理论入口。

---

### 第3段：熵回升但能力恢复不足，5句

1. Stage2 中策略熵重新上升。
2. 但准确率或原有题目能力没有同步、充分恢复。
3. 因而熵增加只能说明分布变宽，不能说明探索进入了正确方向。
4. 新增概率质量可能落在错误续写、重复开头或任务无关方向上。
5. 将问题从“如何增加探索”转为“有限采样能否重新发现正确证据”。

核心问题句：

> The relevant question is therefore not whether exploration becomes broader, but whether finite rollouts still expose the correct evidence required for learning.

现有熵增高图在这里出现，作为反常现象的证据，而不是正确探索改善的证据。

---

### 第4段：有限采样机制，5句

1. 压缩可能降低模型对历史正确轨迹的支持度，同时仍保留一定条件化求解能力。
2. 若某题单次正确概率为 \(p_x\)，在 \(G\) 次 rollout 中全部错误的概率为 \((1-p_x)^G\)。
3. 因而轨迹支持度的下降会被有限采样放大为全错组增加。
4. 全错组没有正确样本，组内奖励也完全相同，普通 GRPO 无法获得指向正确方向的相对优势。
5. 得出“压缩后可恢复性瓶颈”：模型未必完全不会做，但训练过程越来越难看到它会做的证据。

结尾：

> Compression may therefore affect not only what the model currently solves, but also what subsequent on-policy training is able to relearn.

这里只保留一个概率公式，完整数学推导放在 Method。

---

### 第5段：用自然语言嵌入三个假设，4句

这一段直接采用以下英文结构，不编号、不列表：

> This account yields a sequence of testable predictions. If compression suppresses access to previously successful reasoning, compressed checkpoints should assign less support to the same verified trajectories, particularly to the early tokens that initiate them. Under a fixed rollout budget, questions exhibiting larger support reductions should then produce all-wrong groups more frequently and reward-diverse groups less often, even when aggregate policy entropy increases. Since standard GRPO cannot derive a discriminative relative advantage from an all-wrong group, these questions should recover more slowly during the second stage, whereas supplying verified correct evidence should benefit them more directly.

四句话依次承担：

1. 引出可检验机制；
2. 轨迹层预期；
3. 采样层预期；
4. 恢复与干预层预期。

这样三个假设读起来是一条因果链，而不是三个彼此独立的任务。

---

### 第6段：验证方式与 G2，5句

开头承接：

> We test this chain longitudinally rather than treating its endpoints in isolation.

随后写：

1. 固定一批压缩前已验证正确轨迹，在 Base、Stage1 和 Stage2 checkpoint 上重新打分。
2. 将同一道题的轨迹支持度变化与全错组、混合组及后续恢复结果对应起来。
3. 通过正确前缀救援和等长无关前缀对照，区分“能力被删除”和“难以自主进入正确路线”。
4. 引出 G2：不修改在线 GRPO 组及其 advantage，而是利用历史证据和自然混合组中新发现的正确轨迹提供方向门控的辅助学习信号。
5. 用一句包含真实数字的结果预览，依次报告轨迹支持变化、普通 GRPO 恢复差异和 G2 的实际效果。

G2 只写原理，不在 Intro 解释池大小、token 筛选公式或损失权重。

---

### 第7段：贡献与结论，5句

不再使用僵硬的三条加粗贡献，可以写成一个自然段：

> Taken together, this work reframes two-stage reasoning compression as a recoverability problem rather than only an accuracy–length trade-off. We identify and characterize how compression-conditioned changes in previously correct trajectories affect the learning evidence available to subsequent policy optimization. We establish a longitudinal analysis connecting trajectory support, finite-rollout group composition, and question-level recovery. We further use evidence-guided recovery as a targeted intervention to examine when restoring correct evidence can alleviate the bottleneck and when additional supervision remains insufficient. These findings shift the focus from how short a reasoning model can become to whether it remains learnable after becoming short.

如果投稿格式更偏好 contribution list，再将中间三句转成项目符号；默认使用自然段版本。

## 起承转合

- 第1段“起”：长推理有效但昂贵。
- 第2段“承”：昂贵不是唯一问题，准确率和压缩存在目标冲突。
- 第3段“小转”：分阶段解决旧冲突，却出现“熵升而能力未恢复”的新现象。
- 第4段“大转”：用正确轨迹支持度和有限采样解释新现象。
- 第5段“立论”：机制自然推出三个连续预期。
- 第6段“验证”：说明怎样逐层检验，并引出 G2。
- 第7段“收束”：从具体实验上升到论文贡献和核心结论。

关键连接词固定为：

- 第2段开头：`A central difficulty is that...`
- 第2→3段：`Yet this separation exposes a second problem.`
- 第3→4段：`We trace this discrepancy to finite-sampling dynamics.`
- 第4→5段：`This account yields a sequence of testable predictions.`
- 第5→6段：`We test this chain longitudinally...`
- 第6→7段：`Taken together...`

## 给后文的铺垫

实验章节不要出现“验证 H1/H2/H3”，而采用：

1. `Correct-Path Accessibility after Compression`
2. `From Path Suppression to Finite-Rollout Coverage`
3. `Question-Level Recovery under Standard GRPO`
4. `Evidence-Guided Recovery as a Mechanism Probe`

对应关系为：

- 第2段 → Stage1 压缩目标与阶段顺序；
- 第3段 → 熵变化实验；
- 第4段 → 有限采样数学推导；
- 第5段第二句 → 固定历史正确轨迹打分；
- 第5段第三句 → 全错组与混合组逐题关联；
- 第5段第四句 → 普通 GRPO 恢复分析和 G2；
- 第7段 → Conclusion 按同样顺序回答三个预期是否得到支持。

## 写作边界

- 不使用 H1、H2、H3、PSS、NRR、Boundary-Crossed 等标签。
- “support”必须解释为模型对固定已验证轨迹分配的支持度，不能等同于全部正确解概率。
- 熵图只能引出“广泛探索不等于正确探索”。
- G2写成辅助学习信号，不能称为恢复了原始 GRPO 梯度。
- 没有压缩因果对照时使用 `after compression` 或 `compression-conditioned`，避免直接使用强因果的 `compression-induced`。
- 三个假设虽然不编号，但必须保持严格顺序：轨迹变化先于采样变化，采样变化先于恢复差异。



