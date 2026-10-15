# EDCR实施与真实检查记录（2026-10-13）

## 修改范围

唯一实施目录：`/home/czhu/workplace/entropy-replay-code/` 外部文件。
为满足本机Windows文件编辑约束，先复制外部文件到临时编辑区，用apply_patch修改，再逐文件写回WSL。
未把临时QA脚本、模拟结果、node_modules、数据或模型复制进项目。
实施前的外部代码快照：`/home/czhu/workplace/entropy-replay-external-versions/edcr-before-20261013/`。
原实验恢复应保留旧源码，不能关闭身份校验。

## 新增文件

- entropy_replay/entropy_direction.py：H/B/D与停止梯度权重，full/EDCR/随机等量/强度匹配。
- entropy_replay/replay_signal.py：实例回调，原SP接口和预测移位，FP32目标概率。
- entropy_replay/edcr_protocol.py：G0～G5、完成记录、配对配置、人工止损和正式批准绑定。
- entropy_replay/edcr_diagnostics.py：固定正确池的无训练诊断。
- entropy_replay/edcr_reporting.py：配对区间、覆盖、成本及可追溯图表。
- entropy_replay/costs.py：租卡后任务墙钟及allocated GPU-hours，恢复片段追加。
- scripts/run_entropy_edcr_suite.py：新显式队列，默认dry-run。
- scripts/diagnose_entropy_replay.py：实验A入口。
- scripts/prepare_entropy_edcr_probes.py：固定256训练内题、128MATH与50条人工核查材料。
- scripts/review_entropy_edcr_pilot.py：绑定真实100步模型的人工批准记录。
- scripts/evaluate_entropy_edcr.py：新串行评测、机制、固定前缀及增量报告。
- scripts/test_entropy_edcr.py：新增CPU契约测试。
- EDCR_RESEARCH_ZH.md、EDCR_RUN_GUIDE_ZH.md、本记录。

## 修改已有外部文件

- actor.py：非full分支筛选辅助NLL，保留原累积梯度和原optimizer_step；追加辅助统计。
- config.py/train.py：显式新参数、清单和运行时熵系数；阶段一拒绝改动。
- observations.py：双口径在线熵与0～4正确组比例；原奖励张量不修改。
- fingerprint.py：新EDCR脚本纳入源码身份。
- reporting.py：方法键/行数扩展、Base熵起点、逐题准确率一致性检查。
- entropy_probe.py：只新增任务成本记录，原固定前缀定义不改。
- scripts/run_entropy_replay_stage2_suite.py：新参数完整传递，旧MODES/默认顺序不变。

## 已实际执行的检查

| 检查 | 真实结果 |
|---|---|
| 新CPU测试，在实际WSL项目、既有llm环境torch2.10.0运行 | 33项，通过；无GPU训练 |
| 原核心测试，在实际项目源码、Windows已有Python环境运行 | 30项，29通过，1项历史划分入口按原标记跳过 |
| 原流水线测试，在实际项目源码、Windows已有Python环境运行 | 45项，43通过，2项Linux锁测试按原平台标记跳过 |
| Python语法 | 45个外部Python文件通过AST解析 |
| 帮助入口 | 新5个脚本及训练parser共6个入口通过；训练help未导入torch/ray/vllm/transformers/wandb |
| Shell | 原训练launcher及stage2包装bash -n通过；未改它们的内容 |
| 新公式 | 二元、多元、近均匀分布解析一阶方向与有限差分一致 |
| 精度 | BF16近均匀logits回归通过，D使用同分布FP32 H/B/目标概率 |
| 梯度 | full loss/梯度与旧NLL一致；模拟EDCR在同一优化器更新前累加，空门控可反传零 |
| SP契约 | CPU模拟gather/unpad/移位通过，不冒充真实SP4/FSDP验收 |
| 恢复/对照 | 默认不改旧MODES，严格身份未放宽，人工批准绑定模型/数据/池/种子和科学配置 |
| 报告 | 仅模拟QA：生成5工作表、7组PNG/SVG；独立核对LAC/缺失值/配对区间；分批report spec合并测试通过 |
| Excel验证 | artifact-tool重算/扫描未发现公式错误；渲染检查5个sheet，表头/格式/最优值加粗可读 |
| 独立代码审查 | 修正FP32概率混用、批准绑定、报告历史丢失及缺失Stage1/Base机制起点；未跑GPU |

模拟数据只用于验证代码与格式，不是EDCR效果结果，不进入本项目outputs。
首次Windows沙盒测试遇到TemporaryDirectory权限错误，随后获得所需权限重新运行通过。
报告重复生成时遇到Windows读取句柄问题；加入显式释放/GC后重新生成通过。
没有安装或改动任何运行环境。

## 不改原项目与verl的证据

本轮前后按“相对路径→SHA256”的完整非缓存文件集合比较，不只比较几个接口。

- 原项目当前非缓存文件923个；聚合SHA256：
  `4d2845cb1bf98dd3f80fec673a41f14a16f5ebe6a4d5470c71d5418a3eb9e69e`，前后相同。
- 新项目完整verl非缓存文件784个；聚合SHA256：
  `84f4803ea46d5253edbf38521d3db0e6037310e7a8745771972fae0be1a2f9e7`，前后相同。
- 排除.git、__pycache__、pyc/pyo和运行产物；这些目录也未被本轮实施写入旧项目。

## 尚未执行，不能声称已通过

- 服务器四卡两步EDCR训练、SP rank实际一致性、FSDP梯度/恢复与W&B接入。
- 全词表统计及梯度快照的真实显存和时间开销。
- 实验A的真实方向分布、人工核查50条、100/400步对照、六套真实模型评测。
- 新方法是否增熵、提高准确率或适合投稿的任何实验结论。

未上传、未启动训练、未下载模型、未删除文件或修改服务器配置。
下一步按EDCR_RUN_GUIDE_ZH.md先做实验A与两步四卡验收，不直接跳到400步。
