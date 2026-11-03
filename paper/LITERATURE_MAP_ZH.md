# 当前领域地图与文献选择

核对日期：2026-10-13。范围：与两阶段推理压缩、恢复、有效探索和成功经验利用直接相关的代表性工作。**不是穷尽式综述，也不把所有预印本视为公认结论。**

条目链接均为作者论文的arXiv主记录/全文；BibTeX记录对应版本。不同论文的模型、预算、奖励不同，不直接横向抄其分数作为本项目基线。

## 1. 发展脉络

这个领域已从“能否少生成token”，发展到“怎样分配推理计算”，再到“训练究竟在强化什么决策、成功经验和解法集合”。这是对下列代表作的归纳，不是严格的单向时间分期；几条路线仍并行发展。

| 路线 | 代表论文 | 对本项目意味着什么 |
|---|---|---|
| 规则可验证RL与组内学习 | DeepSeekMath、DeepSeek-R1、DAPO | 成功奖励不等于每组都有有效优势 |
| 学习紧凑推理/自适应预算 | Concise Self-Training、ThinkPrune、LASER、Thinkless | 不能用强行截断替代能力保持验证 |
| 两阶段与难度差异化 | Entropy-Guided Compression、CEEH | 两阶段/难题多探索已有直接先例 |
| 更新层面管理熵 | Entropy Mechanism、Clip-Low/High、AER | 熵变化受更新机制影响，不只温度 |
| 选择决策与正确集合 | 80/20、ACPO、UCPO | 高熵token筛选和正确路径多样性都已有近邻 |
| 利用旧成功与联合监督 | EFRame、ExGRPO、SRFT | 回放和NLL+RL不是新贡献，选择机制必须单独验证 |
| 从非零梯度到正例有效利用 | DA3PO | 仅提高混合组比例未必足够 |

## 2. 正文选择的四个Related Work领域

1. **Efficient and Adaptive Reasoning**：说明压缩方法的不同杠杆，以及我们的stage1固定边界。
2. **Entropy Dynamics and Selective Decision Updates**：解释为何不应把增熵直接当作成功，并检查token筛选近邻。
3. **Group-Relative Learning Signals and Exploration Coverage**：对应当前15.46%混合组证据及Pass@1/Pass@8的区别。
4. **Successful Experience Replay and Supervised–RL Integration**：直接比较回放来源、选样规则和优化目标。

## 3. 已核对的20篇文献

| BibTeX键 | 论文与版本 | 在本文中的用途 |
|---|---|---|
| deepseekmath | [DeepSeekMath, 2024, v3](https://arxiv.org/abs/2402.03300v3) | GRPO来源 |
| deepseekr1 | [DeepSeek-R1, 2025, v1](https://arxiv.org/abs/2501.12948v1) | 推理RL背景；未借其结果证明本方法 |
| concise | [Self-Training Elicits Concise Reasoning, 2025](https://arxiv.org/abs/2502.20122) | 自生成紧凑示例 |
| thinkprune | [ThinkPrune, 2025, v1](https://arxiv.org/abs/2504.01296v1) | 逐轮收紧生成预算 |
| laser | [Learn to Reason Efficiently with Adaptive Length-based Reward Shaping, 2025, v1](https://arxiv.org/abs/2505.15612v1) | 长度目标与自适应奖励 |
| thinkless | [Thinkless, 2025, v2](https://arxiv.org/abs/2505.13379v2) | 短/长模式选择 |
| egcompression | [Entropy-Guided Reasoning Compression, 2025, v2](https://arxiv.org/html/2511.14258v2) | 直接两阶段参照，不把熵冲突据为己有 |
| ceeh | [Compress the Easy, Explore the Hard, 2026, v2](https://arxiv.org/abs/2602.22642v2) | 压缩/探索差异化的直接近邻 |
| entropymechanism | [The Entropy Mechanism, 2025, v1](https://arxiv.org/html/2505.22617v1) | 更新与熵机制 |
| cliplow | [Clip-Low Increases Entropy and Clip-High Decreases Entropy, 2025, v1](https://arxiv.org/html/2509.26114v1) | clipping的非对称熵影响 |
| aer | [Revisiting Entropy Regularization, 2026修订, v3](https://arxiv.org/html/2510.10959v3) | 动态探索强度；仅作候选控制 |
| forking | [Beyond the 80/20 Rule, 2025, v2](https://arxiv.org/abs/2506.01939v2) | 在线高熵决策token的直接近邻 |
| acpo | [ACPO: Asymmetric Credit Policy Optimization via Mode-Local Entropy Surrogate, 2026, v3](https://arxiv.org/html/2607.03126v3) | 正/负轨迹的非对称token信用 |
| dapo | [DAPO, 2025, v2](https://arxiv.org/html/2503.14476v2) | uniform-reward组已被研究 |
| da3po | [Learning from Hard Prompts, 2026, v1](https://arxiv.org/abs/2608.27982v1) | 动态采样后的稀有正确信号利用 |
| rlcapacity | [Does RL Really Incentivize Reasoning Capacity Beyond the Base Model?, 2025](https://arxiv.org/abs/2504.13837) | Pass@1与大预算覆盖可能不同；不是“RL永不增加能力”的定理 |
| ucpo | [Uniform-Correct Policy Optimization, 2026, v1](https://arxiv.org/html/2605.00365v1) | 正确集合内概率分配 |
| eframe | [EFRame, 2025, v5](https://arxiv.org/html/2506.22200v5) | 额外探索/筛选/回放；作者明确讨论回放可降低熵 |
| exgrpo | [ExGRPO, 2026修订, v2](https://arxiv.org/html/2510.02245v2) | 按rollout正确率与轨迹熵管理经验 |
| srft | [SRFT, 2025, v1](https://arxiv.org/html/2506.19767v1) | 熵相关监督与RL融合 |

AER的v2与v3标题不同，本文采用当前核对的v3。ACPO也已改题为“Asymmetric ... Mode-Local ...”，没有沿用之前聊天中的旧题目。ExGRPO首发2025、引用版本2026，BibTeX明确版本而不混用标题。

## 4. 最接近方法的比较维度

| 工作 | 已经覆盖什么 | 我们不能重复宣称什么 | 若继续，需证明的区别 |
|---|---|---|---|
| 基线两阶段方案 | 压缩与增强分阶段 | 首次分离压缩与探索 | 相同压缩起点，恢复信号利用的额外收益 |
| CEEH | 难度驱动探索与成功长度参照 | 首次难题探索、易题压缩 | 不新增长度目标的恢复机制 |
| EFRame | 探索后筛选并回放 | 首次稀有成功巩固 | 不额外rollout情况下何种成功信号有用 |
| ExGRPO | 经验质量选择及混合策略 | 首次按经验状态选择 | 选择标准、监督目标及压缩恢复场景的证据 |
| SRFT | 监督与RL熵相关融合 | 首次NLL与RL结合 | 辅助信号为何在这个场景非同质 |
| 80/20、ACPO | 在线token级选择/信用 | 首次学习不确定token | 若选择回放token，说明与在线策略梯度的区别 |
| UCPO | 正确集合内分布 | 首次保留正确解多样性 | 是否真的提高成功覆盖，而非文本外观多样 |

“压缩后使用这些机制”是研究场景差异，不自动等于方法创新。本文不声称查尽相关工作后已证明首创，也不承诺会议录用。
