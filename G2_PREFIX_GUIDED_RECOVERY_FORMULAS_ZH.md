# Prefix-Guided Recovery：从目标排序差异到针对性恢复的公式推导库

> 用途：这是一份供论文作者后续筛选的公式库，不是要求全部放入正文的最终版本。
>
> 口径：公式优先服从当前 `entropy-replay-code` 的真实实现。文中明确区分：
> 1. 可以由定义直接推出的数学事实；
> 2. 需要数据支持的经验假设；
> 3. 当前 G2 的实际训练目标；
> 4. 只能作为诊断、不能直接解释为因果的量。

---

## 0. 符号与问题设置

给定数学问题 (x\sim\mathcal D)，模型生成回答

\[
y=(y_1,\ldots,y_T)\sim\pi_\theta(\cdot\mid x),
\]

其中：

- (T=|y|) 是有效回答 token 数；
- (C(x,y)\in\{0,1\}) 是统一数学判分器给出的显式正确性；
- (G) 是每道题的无前缀 rollout 数，当前 Stage2 默认 (G=8)；
- (G') 是 G2 引导续写数，当前默认继承 (G)，即 (G'=8)；
- (	heta_0) 是压缩前 Base 模型；
- (	heta_1) 是 Stage1 压缩后的模型；
- (	heta) 是 Stage2 当前策略；
- (	heta_{\mathrm{old}}) 是当前 PPO 更新使用的旧策略快照；
- (y^+=(y_1^+,\ldots,y_T^+)) 是 Base 生成并经数学判分器验证正确的历史轨迹；
- (z=(z_1,\ldots,z_m)) 是从 (y^+) 截取的 P4− 正确前缀；
- (s=(s_1,\ldots,s_n)) 是当前模型在 (x,z) 条件下新生成的后缀；
- (z\oplus s) 表示用于完整答案判分的“历史前缀 + 当前后缀”。

统一正确集合记为

\[
\mathcal C_x=\{y:C(x,y)=1\},
\]

模型对该题的真实单次正确概率为

\[
p_\theta(x)
=\Pr_{y\sim\pi_\theta(\cdot\mid x)}[C(x,y)=1]
=\sum_{y\in\mathcal C_x}\pi_\theta(y\mid x).
\tag{1}
\]

式 (1) 是“所有正确回答的总概率质量”，它不等于任意一条固定正确轨迹的概率。

---

## 1. 起点：正确性与压缩目标如何产生排序差异

### 1.1 纯正确性目标

若只关心回答是否正确，则目标可写为

\[
J_{\mathrm{acc}}(\theta)
=\mathbb E_{x\sim\mathcal D}
\mathbb E_{y\sim\pi_\theta(\cdot\mid x)}[C(x,y)].
\tag{2}
\]

对于任意两条正确轨迹 (y_a,y_b\in\mathcal C_x)，有

\[
C(x,y_a)=C(x,y_b)=1.
\tag{3}
\]

因此，纯正确性奖励不区分两条正确轨迹的长短。

### 1.2 当前 Stage1 的真实长度奖励

当前代码中，Stage1 的实际奖励是

\[
R_{\mathrm{cmp}}(x,y)
=2\,C(x,y)\exp(-\lambda |y|),
\qquad
\lambda=\frac{-\log 0.01}{8192}
=\frac{\log 100}{8192}.
\tag{4}
\]

错误回答奖励为 0。正确回答的奖励随长度严格下降：

\[
\frac{\partial R_{\mathrm{cmp}}}{\partial |y|}
=-\lambda R_{\mathrm{cmp}}<0.
\tag{5}
\]

对于两条都正确、但长度满足 (|y_s|<|y_l|) 的轨迹：

\[
R_{\mathrm{cmp}}(x,y_s)>R_{\mathrm{cmp}}(x,y_l)>0,
\tag{6}
\]

而纯正确性目标仍满足

\[
R_{\mathrm{acc}}(x,y_s)=R_{\mathrm{acc}}(x,y_l)=1.
\tag{7}
\]

因此，最严格的说法是：

> 正确性目标与压缩目标不以相同方式排序已验证正确轨迹；压缩目标在正确集合内部进一步偏好较短轨迹。

这首先是“排序细化或排序不一致”，不自动等价于零和冲突。若论文使用更强的
`objective conflict`，还应同时提供准确率—长度权衡、梯度夹角或同预算对照。

### 1.3 长度差异带来的奖励比

两条正确轨迹相差 (Delta L) 个 token 时：

\[
\frac{R_{\mathrm{cmp}}(L+\Delta L)}{R_{\mathrm{cmp}}(L)}
=\exp(-\lambda\Delta L)
=100^{-\Delta L/8192}.
\tag{8}
\]

例如：

\[
\begin{aligned}
\Delta L=1024 &: \quad 100^{-1/8}\approx0.5623,\\
\Delta L=2048 &: \quad 100^{-1/4}\approx0.3162,\\
\Delta L=4096 &: \quad 100^{-1/2}=0.1.
\end{aligned}
\tag{9}
\]

当前实现下：

\[
R_{\mathrm{cmp}}(0)=2,
\qquad
R_{\mathrm{cmp}}(8192)=2\times0.01=0.02.
\tag{10}
\]

代码注释中“8192 token 时约为 0.001”与实际公式不一致，论文应使用式 (10) 的真实值。

### 1.4 Stage1 的策略梯度含义

忽略 PPO clipping，用 REINFORCE 形式表示 Stage1 的期望梯度：

\[
\nabla_\theta J_{\mathrm{cmp}}
=\mathbb E\left[
R_{\mathrm{cmp}}(x,y)
\sum_{t=1}^{|y|}\nabla_\theta
\log\pi_\theta(y_t\mid x,y_{<t})
\right].
\tag{11}
\]

在当前实现中 `adv_isreward=True`，回答级奖励会被复制到该回答的全部有效 response token：

\[
A^{(1)}_{t}=R_{\mathrm{cmp}}(x,y)M_t,
\tag{12}
\]

其中 (M_t\in\{0,1\}) 是 response mask。于是，长正确轨迹并非获得负梯度，而是相对于短正确轨迹获得更小的正权重。

### 1.5 梯度冲突应如何严格定义

若分别定义正确性与压缩目标梯度

\[
g_{\mathrm{acc}}=\nabla_\theta J_{\mathrm{acc}},
\qquad
g_{\mathrm{cmp}}=\nabla_\theta J_{\mathrm{cmp}},
\]

可以用梯度余弦衡量局部优化方向：

\[
\cos(g_{\mathrm{acc}},g_{\mathrm{cmp}})
=\frac{g_{\mathrm{acc}}^\top g_{\mathrm{cmp}}}
{\|g_{\mathrm{acc}}\|_2\|g_{\mathrm{cmp}}\|_2}.
\tag{13}
\]

- 若余弦小于 0，才能称为该点上的直接梯度冲突；
- 若余弦大于等于 0，但两个奖励对正确轨迹权重不同，则更稳妥地称为排序差异或优化偏置；
- 当前代码没有在线计算式 (13)，因此正文不要把“梯度冲突”写成已经直接测得的事实。

---

## 2. 为什么使用两阶段训练，但两阶段并不保证可恢复

### 2.1 两阶段优化

Stage1 从 Base 初始化并优化压缩目标：

\[
\theta_1
=\mathcal U_{\mathrm{cmp}}^{T_1}(\theta_0),
\tag{14}
\]

Stage2 从同一个 (	heta_1) 出发，移除长度压力并优化正确性：

\[
\theta_2
=\mathcal U_{\mathrm{GRPO}}^{T_2}(\theta_1).
\tag{15}
\]

阶段分离能够避免同一个 step 同时优化长度奖励和正确性奖励，但不能推出

\[
\theta_2\approx\theta_0
\quad\text{或}\quad
J_{\mathrm{acc}}(\theta_2)\ge J_{\mathrm{acc}}(\theta_0).
\tag{16}
\]

原因是 Stage2 梯度本身依赖 (	heta_1) 产生的 on-policy 样本。若 (	heta_1) 已很难采到某些正确路线，则“移除长度项”不会自动把这些路线重新放回训练数据。

### 2.2 优化顺序通常不可交换

一般而言：

\[
\mathcal U_{\mathrm{acc}}^{T_2}
\bigl(\mathcal U_{\mathrm{cmp}}^{T_1}(\theta_0)\bigr)
\ne
\mathcal U_{\mathrm{cmp}}^{T_1}
\bigl(\mathcal U_{\mathrm{acc}}^{T_2}(\theta_0)\bigr).
\tag{17}
\]

更重要的是，Stage2 使用有限 rollout 的随机梯度估计：

\[
\widehat g_{\mathrm{Stage2}}
=\widehat g(\theta_1;\,y_1,\ldots,y_G),
\qquad y_i\sim\pi_{\theta_1}(\cdot\mid x).
\tag{18}
\]

因此恢复能力不仅取决于目标函数，也取决于 Stage1 后策略是否仍能覆盖正确证据。

---

## 3. 问题发现之一：固定历史正确路径的支持下降

### 3.1 固定轨迹的 teacher-forced 支持

给定 Base 已验证正确轨迹 (y^+)，定义 checkpoint (	heta) 对它的平均 token 对数概率：

\[
s_\theta(x,y^+)
=\frac1T\sum_{t=1}^{T}
\log\pi_\theta(y_t^+\mid x,y_{<t}^+).
\tag{19}
\]

对应的平均 NLL 为

\[
\operatorname{NLL}_\theta(x,y^+)=-s_\theta(x,y^+).
\tag{20}
\]

使用 token 平均而不是概率连乘，是为了避免长轨迹天然得到更小的序列概率。

### 3.2 入口支持与尾部支持

前 (K) 个回答 token 的入口支持为

\[
s^{\mathrm{entry}}_{\theta,K}(x,y^+)
=\frac1{\min(K,T)}
\sum_{t=1}^{\min(K,T)}
\log\pi_\theta(y_t^+\mid x,y_{<t}^+).
\tag{21}
\]

若 (T>K)，尾部支持为

\[
s^{\mathrm{tail}}_{\theta,K}(x,y^+)
=\frac1{T-K}\sum_{t=K+1}^{T}
\log\pi_\theta(y_t^+\mid x,y_{<t}^+).
\tag{22}
\]

相对 Base 的变化定义为

\[
\Delta s_\theta=s_\theta-s_{\theta_0},
\qquad
\Delta s^{\mathrm{entry}}_{\theta,K}
=s^{\mathrm{entry}}_{\theta,K}-s^{\mathrm{entry}}_{\theta_0,K}.
\tag{23}
\]

若 (Delta s<0)，只能说明“这条已验证路线在当前模型下更难”，不能直接推出全部正确能力已经消失。

### 3.3 固定路线支持不等于总正确概率

必须保持以下边界：

\[
s_\theta(x,y^+)\ne p_\theta(x).
\tag{24}
\]

式 (19) 只测量一条固定路线的条件支持；式 (1) 是所有正确回答的总概率质量。固定路线支持是 route-specific diagnostic，而不是准确率的替代指标。

### 3.4 路径支持变化与实际采样的关联模型

可以用逐题逻辑回归检验入口支持下降是否预测全错组：

\[
\operatorname{logit}
\Pr(Z_x=1)
=\alpha
+\beta_1(-\Delta s^{\mathrm{entry}}_x)
+\beta_2 p_{\mathrm{Base},x}
+\beta_3|y_x^+|
+\gamma_{d(x)},
\tag{25}
\]

其中 (Z_x=1) 表示当前采样组全错，(gamma_{d(x)}) 是数据集固定效应。若 (eta_1>0)，可以写成“入口支持下降与全错状态相关”，不能仅凭式 (25) 写成因果。

也可以报告 Spearman 相关：

\[
\rho_s
=\operatorname{Spearman}
\bigl(\Delta s^{\mathrm{entry}}_x,\widehat p_x\bigr).
\tag{26}
\]

---

## 4. 问题发现之二：总体熵升高不等于正确探索增加

### 4.1 token 熵

给定同一上下文 (h_t=(x,y_{<t}))，token 分布熵为

\[
H_\theta(h_t)
=-\sum_{v\in\mathcal V}
\pi_\theta(v\mid h_t)
\log\pi_\theta(v\mid h_t).
\tag{27}
\]

回答级平均熵可以写为

\[
\bar H_\theta(x,y)
=\frac1T\sum_{t=1}^{T}H_\theta(x,y_{<t}).
\tag{28}
\]

### 4.2 正确集合与错误集合的熵分解

将完整回答随机变量 (Y) 按正确性分成事件 (C) 与 (W)，正确概率为 (p=\Pr(C))。则

\[
H(Y)
=h_2(p)
+pH(Y\mid C)
+(1-p)H(Y\mid W),
\tag{29}
\]

其中

\[
h_2(p)=-p\log p-(1-p)\log(1-p)
\tag{30}
\]

是二元熵。式 (29) 表明：即使 (p) 下降，只要错误集合内部的多样性 (H(Y\mid W)) 上升得足够多，总熵仍然可以上升。因此

\[
H\uparrow\ \not\Rightarrow\ p_\theta(x)\uparrow.
\tag{31}
\]

这给出“熵恢复但准确率没有同步恢复”的直接数学解释：概率质量可能扩散到更多错误路线。

### 4.3 提高温度也不是定向恢复

对单个 token 的 logits (ell_v)，温度为 (	au) 的分布为

\[
\pi_\tau(v)
=\frac{\exp(\ell_v/\tau)}{\sum_u\exp(\ell_u/\tau)}.
\tag{32}
\]

其对数概率对温度的导数为

\[
\frac{\partial\log\pi_\tau(v)}{\partial\tau}
=\frac{\mathbb E_{u\sim\pi_\tau}[\ell_u]-\ell_v}{\tau^2}.
\tag{33}
\]

对于某个“有用 token 集合” (mathcal V_C)，其总概率

\[
p_C(\tau)=\sum_{v\in\mathcal V_C}\pi_\tau(v)
\]

满足

\[
\frac{\partial p_C}{\partial\tau}
=\frac{p_C}{\tau^2}
\left(
\mathbb E_{u\sim\pi_\tau}[\ell_u]
-\mathbb E_{v\sim\pi_\tau(\cdot\mid\mathcal V_C)}[\ell_v]
\right).
\tag{34}
\]

式 (34) 的符号不固定。因此，提高温度通常会使分布更平，但不保证正确集合概率增加。G1 的高温度和更多 rollout 是必要的强探索基线，却不是针对缺失正确证据的定向方法。

---

## 5. 问题发现之三：有限 rollout 将低正确率放大为全错组

### 5.1 组内正确数分布

同题采样 (G) 次，定义

\[
K_x=\sum_{i=1}^{G}C(x,y_i).
\tag{35}
\]

在条件独立近似下：

\[
K_x\sim\operatorname{Binomial}(G,p_x),
\tag{36}
\]

\[
\Pr(K_x=k)
=\binom Gk p_x^k(1-p_x)^{G-k}.
\tag{37}
\]

三个关键状态为

\[
\Pr(K_x=0)=(1-p_x)^G,
\tag{38}
\]

\[
\Pr(K_x=G)=p_x^G,
\tag{39}
\]

\[
\Pr(0<K_x<G)
=1-(1-p_x)^G-p_x^G.
\tag{40}
\]

### 5.2 全错概率对正确率的敏感性

\[
\frac{\partial\Pr(K_x=0)}{\partial p_x}
=-G(1-p_x)^{G-1}<0.
\tag{41}
\]

因此，单次正确概率下降必然提高全错概率。对于当前 (G=8)：

\[
\begin{array}{c|c}
p_x & \Pr(K_x=0)=(1-p_x)^8\\\hline
0.05 & 0.6634\\
0.10 & 0.4305\\
0.20 & 0.1678
\end{array}
\tag{42}
\]

模型不需要完全失去能力；即使 (p_x=0.05)，8次采样仍有约66%的概率全部失败。

### 5.3 混合组概率

\[
\frac{\partial\Pr(0<K_x<G)}{\partial p_x}
=G\left[(1-p_x)^{G-1}-p_x^{G-1}\right].
\tag{43}
\]

当 (p_x<0.5) 时，式 (43) 大于 0。因此在低正确率区域，(p_x) 进一步下降不仅增加全错组，也减少能够形成正确—错误对比的混合组。

当 (p_x\ll1) 时：

\[
\Pr(K_x=0)\approx1-Gp_x,
\qquad
\Pr(0<K_x<G)\approx Gp_x.
\tag{44}
\]

### 5.4 等待有效证据的训练步数

若每个训练 step 对该题形成一次大小为 (G) 的独立组，并暂时把 (p_x) 看作常数，则等到第一次混合组的步数 (W_x) 近似服从几何分布：

\[
\mathbb E[W_x]
=\frac1{1-(1-p_x)^G-p_x^G}.
\tag{45}
\]

在低正确率区域，由式 (44)：

\[
\mathbb E[W_x]\approx\frac1{Gp_x}.
\tag{46}
\]

这解释了为什么固定 Stage2 预算下，低覆盖问题可能长期得不到题目特定的正确性比较信号。

### 5.5 观察到 (K=0) 不等于真实 (p=0)

经验正确率为

\[
\widehat p_x=\frac{K_x}{G},
\qquad
\operatorname{Var}(\widehat p_x)=\frac{p_x(1-p_x)}G.
\tag{47}
\]

若观察到 (K_x=0)，单侧 (1-\alpha) 上界满足

\[
(1-p_{\mathrm{upper}})^G=\alpha,
\qquad
p_{\mathrm{upper}}=1-\alpha^{1/G}.
\tag{48}
\]

当 (G=8,alpha=0.05) 时，(p_{\mathrm{upper}}\approx0.312)。所以论文必须写“当前有限采样未发现正确证据”，不能写“该题正确概率为零”。

---

## 6. 标准 GRPO 为什么在全错组上退化

### 6.1 当前 Stage2 的二值训练奖励

当前 Stage2 使用同一数学判分器，原始 (-1) 错误/格式奖励在 Reward Manager 中被截为 0，因此有效训练奖励为

\[
r_{x,i}=C(x,y_i)\in\{0,1\}.
\tag{49}
\]

KL reward、KL loss 和 entropy bonus 均关闭。

### 6.2 组相对优势

对同一道题的 (G) 条回答：

\[
\bar r_x=\frac1G\sum_{i=1}^{G}r_{x,i},
\tag{50}
\]

当前实现使用样本标准差：

\[
s_x
=\sqrt{\frac1{G-1}\sum_{i=1}^{G}(r_{x,i}-\bar r_x)^2},
\tag{51}
\]

优势为

\[
\widehat A_{x,i}
=\frac{r_{x,i}-\bar r_x}{s_x+\epsilon}.
\tag{52}
\]

若 (K_x=k)，则

\[
\bar r_x=\frac{k}{G},
\qquad
s_x=\sqrt{\frac{k(G-k)}{G(G-1)}}.
\tag{53}
\]

对 (0<k<G)，正确与错误回答分别得到

\[
A^+_k
=\sqrt{\frac{(G-1)(G-k)}{Gk}},
\tag{54}
\]

\[
A^-_k
=-\sqrt{\frac{(G-1)k}{G(G-k)}}.
\tag{55}
\]

当 (k=0) 或 (k=G) 时，组内奖励完全相同：

\[
r_{x,1}=\cdots=r_{x,G}
\Longrightarrow
r_{x,i}-\bar r_x=0
\Longrightarrow
\widehat A_{x,i}=0.
\tag{56}
\]

所以全错组和全对组都不提供二值正确性的组内相对优势。G2只处理 (K=0)，因为它关注的是“缺少正确证据的恢复”；全对组没有恢复必要。

### 6.3 必须控制的措辞

式 (56) 只能推出：

> 该题、该组没有 reward-derived question-specific relative-advantage signal。

不能写成“全错题完全没有梯度”或“永远无法恢复”，因为：

- 共享参数仍会被其他题更新；
- 未来 step 可能采到正确回答；
- PPO clipping、优化器状态和跨题泛化仍可能改变该题行为。

### 6.4 标准 PPO/GRPO token 损失

对 response token (t)，重要性比为

\[
\rho_{i,t}(\theta)
=\exp\left[
\log\pi_\theta(y_{i,t}\mid x,y_{i,<t})
-\log\pi_{\theta_{\mathrm{old}}}(y_{i,t}\mid x,y_{i,<t})
\right].
\tag{57}
\]

标准 clipped surrogate 的负损失可写为

\[
\ell_{i,t}^{\mathrm{clip}}
=-\min\left(
\rho_{i,t}\widehat A_i,
\operatorname{clip}(\rho_{i,t},1-\epsilon_l,1+\epsilon_h)\widehat A_i
\right).
\tag{58}
\]

当前实现还对负优势使用 dual-clip 下界 (c>1)。其精确形式为

\[
\ell^{(1)}=-\rho A,
\quad
\ell^{(2)}=-\operatorname{clip}(\rho,1-\epsilon_l,1+\epsilon_h)A,
\tag{59}
\]

\[
\ell^{(12)}=\max(\ell^{(1)},\ell^{(2)}),
\qquad
\ell^{(3)}=-cA,
\tag{60}
\]

\[
\ell^{\mathrm{dual}}
=\begin{cases}
\min(\ell^{(3)},\ell^{(12)}), & A<0,\\
\ell^{(12)}, & A\ge0.
\end{cases}
\tag{61}
\]

标准分支使用有效 response token 的全局 token mean：

\[
L_{\mathrm{GRPO}}
=\frac{\sum_{i,t}M_{i,t}\ell^{\mathrm{dual}}_{i,t}}
{\sum_{i,t}M_{i,t}}.
\tag{62}
\]

---

## 7. 从现象到机制：正确路线入口困难

### 7.1 按固定前缀分解正确概率

固定一个前缀边界，将完整回答写成 (y=z\oplus s)。定义：

\[
q_\theta(x,z)
=\Pr_{s\sim\pi_\theta(\cdot\mid x,z)}
[C(x,z\oplus s)=1].
\tag{63}
\]

若 (mathcal Z_x) 是该边界下所有可能前缀，则

\[
p_\theta(x)
=\sum_{z\in\mathcal Z_x}
\pi_\theta(z\mid x)q_\theta(x,z).
\tag{64}
\]

式 (64) 将“自主进入路线”和“进入后完成路线”分开：

- (pi_\theta(z\mid x))：自主生成该入口的概率；
- (q_\theta(x,z))：给定入口后正确完成的概率。

### 7.2 两种竞争性解释

对于历史正确前缀 (z^+)：

1. **能力删除假设**：

   \[
   q_{\theta_1}(x,z^+)\approx0.
   \tag{65}
   \]

2. **入口困难假设**：

   \[
   \pi_{\theta_1}(z^+\mid x)\ \text{很低},
   \qquad
   q_{\theta_1}(x,z^+)\ \text{仍显著大于0}.
   \tag{66}
   \]

自由生成主要观察式 (64) 的乘积和；正确前缀干预近似隔离并测量式 (63)。因此，如果自由生成失败但正确前缀续写成功，结果更符合式 (66)，但不能推出原始能力“完整保留”。

### 7.3 前缀救援概率

给定前缀 (z) 采样 (M) 条后缀，若单次条件正确率为 (q_x(z))，则

\[
\Pr(\text{Rescue@}M\mid x,z)
=1-(1-q_x(z))^M.
\tag{67}
\]

经验 Rescue@(M) 为

\[
\widehat{\operatorname{Rescue@}M}
=\frac1N\sum_{x=1}^{N}
\mathbf1\left[\sum_{j=1}^{M}C(x,z_x\oplus s_{x,j})>0\right].
\tag{68}
\]

正确后缀比例为

\[
\widehat q(z)
=\frac1{NM}\sum_{x=1}^{N}\sum_{j=1}^{M}
C(x,z_x\oplus s_{x,j}).
\tag{69}
\]

前缀有效长度比例为

\[
\ell_x^{\mathrm{prefix}}
=\frac{|z_x|}{|y^{+,\mathrm{safe}}_x|}.
\tag{70}
\]

只有当短前缀显著提高式 (68) 和式 (69)，且最终答案由新后缀产生时，才支持“短入口能够激活后续推理”。

---

## 8. P4− 前缀的精确定义

### 8.1 完整推理步骤

将 Base 的安全正确推理部分分成 (J) 个完整步骤：

\[
y^{+,\mathrm{safe}}=S_1\oplus\cdots\oplus S_J.
\tag{71}
\]

对每一步 (S_j=[a_j,b_j))，分别计算 Base 与 Stage2 初始模型的平均 teacher-forced log-prob：

\[
\bar\ell_{0,j}
=\frac1{|S_j|}\sum_{t\in S_j}
\log\pi_{\theta_0}(y_t^+\mid x,y_{<t}^+),
\tag{72}
\]

\[
\bar\ell_{1,j}
=\frac1{|S_j|}\sum_{t\in S_j}
\log\pi_{\theta_1}(y_t^+\mid x,y_{<t}^+).
\tag{73}
\]

支持下降定义为

\[
\delta_j=\bar\ell_{0,j}-\bar\ell_{1,j}.
\tag{74}
\]

(delta_j>0) 表示该完整步骤在 Stage1 后得到的概率支持更低。

### 8.2 当前实现的候选约束

有效步骤集合为

\[
\mathcal J_{\mathrm{valid}}
=\left\{
j:
j\ge2,
|S_j|\ge16,
\frac{b_j}{|y^{+,\mathrm{safe}}|}\le0.5
\right\}.
\tag{75}
\]

选择

\[
j^*=\arg\max_{j\in\mathcal J_{\mathrm{valid}}}\delta_j.
\tag{76}
\]

只有

\[
\delta_{j^*}>0
\tag{77}
\]

时，该轨迹才可用于正式历史池。P4− 前缀取下降步骤之前的全部 token：

\[
z^{\mathrm{P4-}}=y^+_{<a_{j^*}}.
\tag{78}
\]

P4+ 则会包含该步骤：

\[
z^{\mathrm{P4+}}=y^+_{<b_{j^*}}.
\tag{79}
\]

当前 G2 固定使用 P4−，不使用 P4+。

### 8.3 多条正确轨迹的确定性选择

若同题有多个合法候选 (h\in\mathcal H_x)，当前规则等价于按以下字典序取最优：

\[
h_x^*
=\arg\min_{h\in\mathcal H_x}
\left(
-\delta_h,
|z_h|,
\operatorname{hash}(y_h^+)
\right).
\tag{80}
\]

即：先选 support drop 最大者；再选较短前缀；最后用回答哈希确定性打破平局。

---

## 9. 为什么高温度、8路采样仍可能不够

将 rollout 数从 (G_1) 增加到 (G_2)，全错概率之比为

\[
\frac{\Pr_{G_2}(K=0)}{\Pr_{G_1}(K=0)}
=(1-p)^{G_2-G_1}.
\tag{81}
\]

从4条增加到8条：

\[
\frac{\Pr_{8}(K=0)}{\Pr_{4}(K=0)}=(1-p)^4.
\tag{82}
\]

更多采样确实降低全错概率，但当 (p) 极低时：

\[
(1-p)^G\approx1-Gp,
\tag{83}
\]

有限增大 (G) 只能线性增加发现概率，同时计算成本近似线性增长：

\[
N_{\mathrm{rollout}}=B\times G.
\tag{84}
\]

因此，G1 的 (	au=1.2,G=8) 是更强的无方向探索基线；G2 的研究问题是：能否用同题历史正确证据更有针对性地恢复入口和后续推理。

---

## 10. G2 在线触发与引导采样

### 10.1 原始无前缀组

对 batch 中每道题：

\[
y_{x,i}\sim\pi_{\theta_{\mathrm{old}}}(\cdot\mid x),
\qquad i=1,\ldots,G,
\tag{85}
\]

\[
K_x=\sum_{i=1}^{G}C(x,y_{x,i}).
\tag{86}
\]

### 10.2 引导资格

定义历史可用指示量

\[
H_x=\mathbf1[\text{存在签名、合法、无泄漏且}\ \delta>0\ \text{的P4-前缀}].
\tag{87}
\]

G2 候选条件为

\[
I_x^{\mathrm{candidate}}
=\mathbf1[K_x=0]H_x.
\tag{88}
\]

每步最多选择 (B_{\mathrm{guide}}=8) 道题。超过上限时使用
`seed + global_step + question_key` 的确定性顺序截取，不缓存旧 rollout。

### 10.3 当前模型的前缀条件续写

对选中的题，所有后缀共享同一 (x,z_x)：

\[
s_{x,j}\sim
\pi_{\theta_{\mathrm{old}}}(\cdot\mid x,z_x),
\qquad j=1,\ldots,G'.
\tag{89}
\]

完整回答正确性为

\[
c'_{x,j}=C(x,z_x\oplus s_{x,j}),
\tag{90}
\]

\[
K'_x=\sum_{j=1}^{G'}c'_{x,j}.
\tag{91}
\]

必须在任何 optimizer update 之前完成式 (85) 和式 (89)，从而保证两类 rollout 来自同一策略版本。

### 10.4 三种引导结果

对二值正确性奖励：

\[
K'_x=0
\Rightarrow
\begin{cases}
\text{Prefix NLL不启用},\\
\text{Suffix GRPO正确性优势为0};
\end{cases}
\tag{92}
\]

\[
0<K'_x<G'
\Rightarrow
\begin{cases}
\text{Prefix NLL启用},\\
\text{Suffix GRPO启用};
\end{cases}
\tag{93}
\]

\[
K'_x=G'
\Rightarrow
\begin{cases}
\text{Prefix NLL启用},\\
\text{Suffix GRPO正确性优势为0}.
\end{cases}
\tag{94}
\]

---

## 11. Suffix GRPO 的推导

### 11.1 引导组独立优势

引导组奖励为

\[
r'_{x,j}=C(x,z_x\oplus s_{x,j}).
\tag{95}
\]

只在同一道题、同一个前缀的 (G') 条后缀内部计算

\[
\bar r'_x=\frac1{G'}\sum_{j=1}^{G'}r'_{x,j},
\tag{96}
\]

\[
A'_{x,j}
=\frac{r'_{x,j}-\bar r'_x}{s'_x+\epsilon}.
\tag{97}
\]

原始组与引导组禁止混合计算均值或标准差。

### 11.2 真实前缀条件下的重要性比

后缀 token (t) 的 ratio 必须是

\[
\rho'_{x,j,t}
=\exp\left[
\log\pi_\theta(s_{x,j,t}\mid x,z_x,s_{x,j,<t})
-\log\pi_{\theta_{\mathrm{old}}}(s_{x,j,t}\mid x,z_x,s_{x,j,<t})
\right].
\tag{98}
\]

若 old log-prob 没有在同一个 (x,z_x) 条件下计算，式 (98) 就不再是对应实际采样分布的 PPO ratio。

### 11.3 只训练后缀

定义策略 mask：

\[
M^{\mathrm{suffix}}_t
=\begin{cases}
0,&t\in x\ \text{或}\ z_x,\\
1,&t\in s_{x,j}\ \text{且非padding}.
\end{cases}
\tag{99}
\]

单条后缀先做 token 平均：

\[
\ell^{\mathrm{suffix}}_{x,j}
=\frac{
\sum_t M^{\mathrm{suffix}}_{x,j,t}
\ell^{\mathrm{dual}}(\rho'_{x,j,t},A'_{x,j})
}{
\sum_t M^{\mathrm{suffix}}_{x,j,t}
}.
\tag{100}
\]

单题引导组损失为

\[
\ell_x^{\mathrm{SuffixGRPO}}
=\frac1{G'}\sum_{j=1}^{G'}
\ell^{\mathrm{suffix}}_{x,j}.
\tag{101}
\]

令

\[
\mathcal M
=\{x:0<K'_x<G'\ \text{且实际优势超过数值阈值}\},
\tag{102}
\]

则固定预算归一化后的后缀损失为

\[
L_{\mathrm{SuffixGRPO}}
=\frac1{B_{\mathrm{guide}}}
\sum_{x\in\mathcal M}
\ell_x^{\mathrm{SuffixGRPO}}.
\tag{103}
\]

---

## 12. Prefix NLL 的推导

### 12.1 监督目标

Prefix NLL 的输入是原始问题 (x)，目标是 Base P4− 前缀 (z_x)：

\[
\ell_x^{\mathrm{PrefixNLL}}
=-\frac1{|z_x|}
\sum_{t=1}^{|z_x|}
\log\pi_\theta(z_{x,t}\mid x,z_{x,<t}).
\tag{104}
\]

mask 必须满足

\[
M_t^{\mathrm{prefix}}
=\begin{cases}
0,&t\in x\ \text{或padding},\\
1,&t\in z_x.
\end{cases}
\tag{105}
\]

式 (104) 直接提高模型从原始问题自主生成正确入口的概率，而不是只训练“已给前缀后继续写”。

### 12.2 成功门控

当前方法只对引导后至少出现一条正确后缀的题启用 Prefix NLL：

\[
\mathcal S=\{x:K'_x>0\}.
\tag{106}
\]

每道题每个 global step 最多监督一次前缀，不随正确后缀数量重复：

\[
L_{\mathrm{PrefixNLL}}
=\frac1{B_{\mathrm{guide}}}
\sum_{x\in\mathcal S}
\ell_x^{\mathrm{PrefixNLL}}.
\tag{107}
\]

成功门控的含义是：只强化已经通过当前模型正确续写验证的入口。它也带来选择性——当前完全无法被该前缀救回的问题不会获得 Prefix NLL，论文应把方法描述为“针对可验证恢复证据的更新”，而不是覆盖所有 K=0 问题。

### 12.3 next-token 对齐

式 (104) 要求模型对 (z_t) 使用只包含 (x,z_{<t}) 的上下文：

\[
\log P(z_t\mid x,z_{<t}),
\tag{108}
\]

而不是错误地使用

\[
\log P(z_t\mid x,z_{\le t}).
\tag{109}
\]

当前实现通过标准 causal shift 的 `_forward_micro_batch()` 读取 response token log-prob，并由 response mask 排除 Prompt 与 Padding。

---

## 13. 为什么必须同时使用 Prefix NLL 与 Suffix GRPO

一条历史路线可以分解为

\[
\pi_\theta(z,s\mid x)
=\pi_\theta(z\mid x)
\pi_\theta(s\mid x,z).
\tag{110}
\]

取对数：

\[
\log\pi_\theta(z,s\mid x)
=\log\pi_\theta(z\mid x)
+\log\pi_\theta(s\mid x,z).
\tag{111}
\]

- Prefix NLL 直接作用于第一项，恢复自主进入正确路线的概率；
- Suffix GRPO 作用于第二项对应的条件策略，但使用正确/错误后缀的相对奖励，而不是把整条 Base 答案做监督学习；
- 标准 GRPO 继续优化完全无前缀的真实部署分布。

只做 Prefix NLL 可能学会开头但不会强化新的后续完成策略；只做 Suffix GRPO 则模型在训练时始终获得前缀条件，未必能自主产生入口。三分支分别对应：

\[
\underbrace{\text{无前缀整体行为}}_{L_{\mathrm{GRPO}}}
+
\underbrace{\text{条件后续推理}}_{L_{\mathrm{SuffixGRPO}}}
+
\underbrace{\text{自主路线入口}}_{L_{\mathrm{PrefixNLL}}}.
\tag{112}
\]

---

## 14. G2 最终联合目标

当前 G2 的联合损失为

\[
L_{\mathrm{G2}}
=L_{\mathrm{GRPO}}
+\lambda_s L_{\mathrm{SuffixGRPO}}
+\beta_p L_{\mathrm{PrefixNLL}},
\tag{113}
\]

当前初始配置为

\[
\lambda_s=0.2,
\qquad
\beta_p=0.01,
\qquad
B_{\mathrm{guide}}=8.
\tag{114}
\]

当前没有额外 KL 或 entropy 项：

\[
\lambda_{\mathrm{KL}}=0,
\qquad
\lambda_{\mathrm{entropy}}=0.
\tag{115}
\]

总梯度为

\[
g_{\mathrm{total}}
=g_0+\lambda_s g_s+\beta_p g_p,
\tag{116}
\]

其范数满足

\[
\begin{aligned}
\|g_{\mathrm{total}}\|_2^2
=&\|g_0\|_2^2
+\lambda_s^2\|g_s\|_2^2
+\beta_p^2\|g_p\|_2^2\\
&+2\lambda_s g_0^\top g_s
+2\beta_p g_0^\top g_p
+2\lambda_s\beta_p g_s^\top g_p.
\end{aligned}
\tag{117}
\]

所以三条梯度范数不能直接相加解释；分支之间可能同向、正交或部分抵消。日志应分别报告各分支梯度及联合梯度。

若全局裁剪阈值为 (c)，示意性的裁剪为

\[
g_{\mathrm{clip}}
=g_{\mathrm{total}}
\min\left(1,\frac c{\|g_{\mathrm{total}}\|_2}\right).
\tag{118}
\]

真实参数更新还取决于 AdamW 和学习率。即使梯度非零，当学习率 (eta_t=0) 时：

\[
\Delta\theta_t=0.
\tag{119}
\]

因此日志应区分“辅助梯度非零”和“发生非零参数更新”。

---

## 15. 固定辅助预算为什么必要

令一个 step 中实际成功题数为 (m=|\mathcal S|\le B_{\mathrm{guide}})。若按成功题数平均：

\[
L_{\mathrm{success\ mean}}
=\frac1m\sum_{x\in\mathcal S}\ell_x,
\tag{120}
\]

当 (m=1) 时，唯一成功题会获得完整辅助 batch 的平均权重。当前方法采用

\[
L_{\mathrm{fixed}}
=\frac1{B_{\mathrm{guide}}}
\sum_{x\in\mathcal S}\ell_x
=\frac m{B_{\mathrm{guide}}}
L_{\mathrm{success\ mean}}.
\tag{121}
\]

因此成功题越少，辅助总强度自然越小，不会因分母缩小而被放大。单题权重恒为

\[
w_x=\frac1{B_{\mathrm{guide}}}.
\tag{122}
\]

同理，Suffix GRPO 使用 (|\mathcal M|) 个有效组时仍除以固定预算，而不除以 (|\mathcal M|)。

---

## 16. 当前流程的关键不变量

### 16.1 同一策略版本

原始与引导 rollout 必须满足

\[
\theta_{\mathrm{original\ rollout}}
=\theta_{\mathrm{guided\ rollout}}
=\theta_{\mathrm{old\ logprob}}.
\tag{123}
\]

两次生成之间不得执行 optimizer update。

### 16.2 完整答案判分、后缀策略训练

Reward 的对象是

\[
C(x,z\oplus s),
\tag{124}
\]

策略损失的对象却只有

\[
s.
\tag{125}
\]

历史前缀作为固定上下文，不能参与 Suffix GRPO 的 action mask。

### 16.3 独立组优势

\[
\operatorname{Advantage}
(\{y_{x,i}\}_{i=1}^{G})
\quad\text{与}\quad
\operatorname{Advantage}
(\{s_{x,j}\mid z_x\}_{j=1}^{G'})
\tag{126}
\]

必须分别计算，禁止跨组混合。

### 16.4 无有效辅助样本时退化

若

\[
\mathcal M=\varnothing,
\qquad
\mathcal S=\varnothing,
\tag{127}
\]

则

\[
L_{\mathrm{G2}}=L_{\mathrm{GRPO}}.
\tag{128}
\]

当 (lambda_s=eta_p=0) 时，G2应直接走标准 Actor 路径，与同配置 G1 等价。

---

## 17. 训练过程指标

### 17.1 原始组构成

对一个 batch 的 (B) 道题：

\[
q_0=\frac1B\sum_x\mathbf1[K_x=0],
\tag{129}
\]

\[
q_{\mathrm{mix}}=\frac1B\sum_x\mathbf1[0<K_x<G],
\tag{130}
\]

\[
q_G=\frac1B\sum_x\mathbf1[K_x=G],
\qquad
q_0+q_{\mathrm{mix}}+q_G=1.
\tag{131}
\]

### 17.2 历史匹配率

\[
\operatorname{MatchRate}
=\frac{#\{x:K_x=0,H_x=1\}}
{\#\{x:K_x=0\}}.
\tag{132}
\]

### 17.3 引导正确率与引导救援率

\[
\operatorname{GuidedAcc}
=\frac{\sum_{x\in\mathcal Q_g}K'_x}
{|\mathcal Q_g|G'},
\tag{133}
\]

\[
\operatorname{GuidedRescue@}G'
=\frac1{|\mathcal Q_g|}
\sum_{x\in\mathcal Q_g}\mathbf1[K'_x>0].
\tag{134}
\]

因为 (mathcal Q_g) 中每题本轮原始组都是 (K=0)，式 (134) 直接度量“同一当前策略在获得 P4− 后有多少题出现正确证据”。但它仍是条件化效果，不等于最终无前缀能力。

### 17.4 额外计算量

原始 rollout 数：

\[
N_{\mathrm{original}}=BG.
\tag{135}
\]

引导 rollout 数：

\[
N_{\mathrm{guided}}=|\mathcal Q_g|G'.
\tag{136}
\]

按 token 更合理的生成开销比为

\[
\operatorname{Overhead}_{\mathrm{gen}}
=\frac{
\sum_{x\in\mathcal Q_g}\sum_{j=1}^{G'}|s_{x,j}|
}{
\sum_{x=1}^{B}\sum_{i=1}^{G}|y_{x,i}|
}.
\tag{137}
\]

---

## 18. 最终效果必须使用无前缀评测

最终模型 (	heta_{\mathrm{G2}}) 必须在不提供历史前缀时评测：

\[
\operatorname{Acc@1}(\theta)
=\frac1N\sum_{x=1}^{N}C(x,y_x),
\qquad
y_x\sim\pi_\theta(\cdot\mid x).
\tag{138}
\]

若每题生成 (n) 条、其中 (c_x) 条正确，经验 Pass@(k) 的无偏估计为

\[
\widehat{\operatorname{Pass@}k}_x
=1-\frac{\binom{n-c_x}{k}}{\binom nk},
\qquad n-c_x\ge k,
\tag{139}
\]

若 (n-c_x<k)，则估计为1。独立同分布近似下也可写成

\[
\operatorname{Pass@}k_x
\approx1-(1-p_x)^k.
\tag{140}
\]

G2 对 G1 的最终无前缀提升为

\[
\Delta\operatorname{Acc}
=\operatorname{Acc}(\theta_{\mathrm{G2}})
-\operatorname{Acc}(\theta_{\mathrm{G1}}).
\tag{141}
\]

同时报告平均有效回答长度：

\[
\overline L(\theta)
=\frac1N\sum_{x=1}^{N}|y_x|.
\tag{142}
\]

方法目标不是只提高条件化续写，而是在保持压缩收益时提高无前缀准确率和 Pass@(k)。

---

## 19. 机制链的可检验假设

### H1：Stage1 后部分历史正确路径支持下降

\[
\mathbb E_x[\Delta s_{\theta_1}(x,y_x^+)]<0.
\tag{143}
\]

更强的入口假设为

\[
\mathbb E_x[\Delta s^{\mathrm{entry}}_{\theta_1,K}]<0.
\tag{144}
\]

### H2：支持下降与全错状态相关

\[
\Pr(K_x=0\mid-\Delta s_x\ \text{大})
>
\Pr(K_x=0\mid-\Delta s_x\ \text{小}).
\tag{145}
\]

### H3：正确前缀具有特异性救援效果

\[
\operatorname{Rescue}(z_x^+)
>
\operatorname{Rescue}(z_x^{\mathrm{irrelevant}})
\approx
\operatorname{Rescue}(\varnothing).
\tag{146}
\]

### H4：G2 直接改变两个概率因子

Prefix NLL 应提高

\[
\log\pi_\theta(z_x^+\mid x),
\tag{147}
\]

Suffix GRPO 应提高

\[
q_\theta(x,z_x^+).
\tag{148}
\]

### H5：最终无前缀行为改善

\[
\operatorname{Acc}_{\mathrm{free}}(\theta_{\mathrm{G2}})
>
\operatorname{Acc}_{\mathrm{free}}(\theta_{\mathrm{G1}}),
\tag{149}
\]

同时

\[
\overline L(\theta_{\mathrm{G2}})
\ \text{仍显著低于压缩前Base或未压缩参考}.
\tag{150}
\]

H1–H4成立但H5不成立，说明诊断可能正确但训练干预不足；H5成立但H1–H4证据不足，只能证明方法有效，不能完整证明所提出机制。

---

## 20. 困难子群与机制一致性

按入口支持下降或早期全错频率把问题分层。定义困难子群

\[
\mathcal D_{\mathrm{hard}}
=\{x:-\Delta s_x^{\mathrm{entry}}>c_s
\ \text{或}\ f_x^{K=0}>c_k\}.
\tag{151}
\]

对子群 (g) 的方法收益：

\[
\Delta_g
=\operatorname{Acc}_{\mathrm{G2},g}
-\operatorname{Acc}_{\mathrm{G1},g}.
\tag{152}
\]

若

\[
\Delta_{\mathrm{hard}}>\Delta_{\mathrm{easy}},
\tag{153}
\]

则比单纯总体提升更符合“针对正确证据缺失”的设计动机。但式 (153) 仍需要控制初始难度、数据集和轨迹长度。

---

## 21. 统计推断建议

### 21.1 以问题为聚类单位

同一道题的多条 rollout 不独立。若指标为 (m_x)，总体估计应先逐题聚合：

\[
\bar m=\frac1N\sum_{x=1}^{N}m_x.
\tag{154}
\]

Bootstrap 时重采样问题，而不是重采样单条回答：

\[
\mathcal D^{*(b)}
=\{x_1^{*(b)},\ldots,x_N^{*(b)}\}.
\tag{155}
\]

### 21.2 配对差异

同题 G1/G2 差异为

\[
d_x=m_x^{\mathrm{G2}}-m_x^{\mathrm{G1}},
\qquad
\bar d=\frac1N\sum_xd_x.
\tag{156}
\]

对准确率可报告配对 bootstrap CI；对单次二值结果可使用 McNemar 检验。

### 21.3 多 seed

若有 (S) 个训练 seed：

\[
\bar m=\frac1S\sum_{s=1}^{S}m_s,
\qquad
\operatorname{SE}(m)=
\sqrt{\frac1{S(S-1)}\sum_s(m_s-\bar m)^2}.
\tag{157}
\]

不能把同一 seed 内的数千条 rollout 当作独立训练重复。

### 21.4 更强因果措辞需要的对照

若增加同预算、仅关闭压缩奖励的 Stage1 对照，可使用差分中的差分：

\[
\operatorname{DiD}
=\bigl(s_{\mathrm{after}}^{\mathrm{compression}}
-s_{\mathrm{before}}^{\mathrm{compression}}\bigr)
-\bigl(s_{\mathrm{after}}^{\mathrm{control}}
-s_{\mathrm{before}}^{\mathrm{control}}\bigr).
\tag{158}
\]

没有该对照时，应写 `after Stage1`、`post-compression` 或 `associated with the compression stage`，不要写成“压缩唯一导致”。

---

## 22. 从问题到方案的最短推导链

论文正文若只保留最核心公式，可压缩为以下链条。

### 第一步：压缩阶段改变正确轨迹的相对权重

\[
R_{\mathrm{cmp}}(x,y)
=2C(x,y)e^{-\lambda|y|}.
\tag{159}
\]

### 第二步：部分历史正确路线在 Stage1 后支持下降

\[
\Delta s_x
=s_{\theta_1}(x,y_x^+)-s_{\theta_0}(x,y_x^+)<0.
\tag{160}
\]

### 第三步：正确率下降被有限采样放大

\[
\Pr(K_x=0)=(1-p_x)^G.
\tag{161}
\]

### 第四步：全错组没有题目特定的正确性相对优势

\[
K_x=0
\Longrightarrow
A_{x,1}=\cdots=A_{x,G}=0.
\tag{162}
\]

### 第五步：正确前缀区分入口困难与能力删除

\[
p_\theta(x)
=\sum_z\pi_\theta(z\mid x)q_\theta(x,z),
\tag{163}
\]

若自由生成失败但 (q_\theta(x,z^+)>0)，说明至少部分瓶颈位于 (pi_\theta(z^+\mid x))。

### 第六步：分别恢复入口和后续推理

\[
L_{\mathrm{G2}}
=L_{\mathrm{GRPO}}
+\lambda_sL_{\mathrm{SuffixGRPO}}
+\beta_pL_{\mathrm{PrefixNLL}}.
\tag{164}
\]

### 第七步：最终必须回到无前缀评测

\[
\Delta\operatorname{Acc}_{\mathrm{free}}
=\operatorname{Acc}_{\mathrm{free}}(\mathrm{G2})
-\operatorname{Acc}_{\mathrm{free}}(\mathrm{G1}).
\tag{165}
\]

---

## 23. 可用于论文的主张强度

### 可以由定义直接写出的内容

1. Stage1 对较短正确回答赋予更高奖励；
2. 有限采样下全错概率为 ((1-p)^G)；
3. 同质二值奖励组的 reward-derived relative advantage 为0；
4. 总熵升高不保证正确集合概率提高；
5. Prefix NLL 与 Suffix GRPO 分别作用于路线入口和条件后续策略。

### 必须由实验支持的内容

1. Stage1 后历史正确轨迹支持确实下降；
2. 支持下降主要集中在入口；
3. 支持下降与同题全错率相关；
4. P4− 显著优于自由生成和等长无关前缀；
5. G2 最终提高无前缀准确率且保留长度收益。

### 当前不应直接写出的强结论

1. “压缩删除了推理能力”；
2. “熵升高意味着探索充分”；
3. “K=0意味着该题正确概率为0”；
4. “全错题没有任何梯度、永远不能恢复”；
5. “前缀条件正确率提高等于无前缀能力恢复”；
6. “没有同预算对照时，支持下降唯一由压缩目标造成”；
7. “辅助梯度非零必然表示本 step 参数发生变化”。

---

## 24. 正文、附录与分析材料的建议分配

### 正文优先保留

- 式 (4)：Stage1 真实压缩奖励；
- 式 (19) 或 (21)：固定正确路线/入口支持；
- 式 (38) 与式 (40)：全错组与混合组概率；
- 式 (52) 与式 (56)：GRPO 相对优势退化；
- 式 (64)：入口概率与条件完成概率分解；
- 式 (78)：P4− 的定义；
- 式 (103)、(107)、(113)：两个辅助损失与联合目标；
- 式 (138)–(142)：最终无前缀评测。

### 附录优先保留

- Stage1 奖励比与具体数值；
- dual-clip 的精确实现；
- P4候选约束和多轨迹打破平局；
- 固定预算归一化推导；
- 聚类 bootstrap、Pass@k 和回归式；
- 完整 mask、old log-prob 与策略版本不变量。

### 仅用于分析或答辩准备

- 温度导数；
- 等待有效混合组的期望步数；
- 梯度范数交叉项；
- 差分中的差分因果对照；
- (K=0) 时单次正确率的置信上界。

---

## 25. 一句话机制总结

可以把完整机制压缩为：

> Stage1 的长度加权改变了已验证正确轨迹的相对训练权重；在 Stage1 之后，部分历史正确路线尤其是其入口可能获得更低的策略支持。有限 rollout 将较低的单次正确概率放大为更频繁的全错组，而二值奖励下的全错组不提供题目特定的组内正确性优势。P4− 干预显示部分问题在获得短正确入口后仍可产生正确后续推理，因此 G2 保留无前缀 GRPO，同时用 Prefix NLL 提高自主进入已验证入口的概率，并用 Suffix GRPO 强化入口条件下的后续完成策略；最终有效性必须由无历史前缀评测证明。

