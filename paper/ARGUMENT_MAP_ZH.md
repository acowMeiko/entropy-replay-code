# 论文导图文档入口

原先的单张导图同时混合了“各章节写什么”和“每条机制怎样证明”，修改论文时容易把结构问题误认为证据问题。现在拆成两张独立导图。

## 1. 章节写作地图

文件：[`PAPER_SECTION_MAP_ZH.md`](PAPER_SECTION_MAP_ZH.md)

用途：按照论文阅读顺序，固定 Abstract、Introduction、Related Work、Section III、Section IV、Experiments 和 Conclusion 各自承担的任务。

它回答：

> 这一内容为什么要写，应该写在哪一章，怎样交给下一章？

## 2. 证明链审计地图

文件：[`PROOF_CHAIN_AUDIT_MAP_ZH.md`](PROOF_CHAIN_AUDIT_MAP_ZH.md)

用途：不按文章目录，而按目标冲突、反常现象、路线支持、有限证据、GRPO 信号、后续恢复和针对性干预的逻辑顺序检查证据。

它回答：

> 这一结论凭什么成立，当前证据是否足够，最多可以写到什么强度？

## 使用规则

1. 发现论证缺口时，先修改证明链审计地图；
2. 确定主张成立后，再在章节写作地图中确定落点；
3. 发现段落位置或章节职责混乱时，只修改章节写作地图；
4. Abstract、Introduction 和 Conclusion 只能使用证明链中已经闭合的结论；
5. 两张图不要重新合并。
