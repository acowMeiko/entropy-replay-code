# stage2输入预算1536（2026-10-15）

仅修改外部`entropy_replay/config.py`、`entropy_replay/train.py`，新增命令行参数，不修改verl、stage1、奖励或回放损失。旧默认prompt1024保持不变。

在直接调用`run_entropy_train.sh --stage stage2`的命令中，两组都新增：

```bash
--prompt-length 1536 \
--actor-token-budget 9728 \
```

prompt上限1536，response仍8192，总序列预算9728；原ref/rollout log-prob和vLLM batched-token预算同步到9728。显存开销可能增加，未运行GPU测试，不保证具体速度或显存占用。

已有固定池仍按1024预算采集；回放继续使用当时保存的实际prompt token与response token，不补齐被截断内容，不重新生成，不改写池及其身份。新运行的resolved_config及清单显式记录在线1536与池采集1024的不同预算。这不代表旧池已升级到1536。

使用新输出父目录，例如`outputs/entropy_replay/stage2_short_edcr_400step_prompt1536_v1`；W&B group相应设为`stage2-short-edcr-400step-prompt1536-v1`。不要在旧运行目录添加参数后使用`--resume`；新源码身份也会与旧运行不同。修改前两份文件保存在本机Windows工作区`.prompt1536-20261015/before/`。

两组均从同一个stage1重新开始，short的token策略full，EDCR的策略entropy_direction，其余参数仍相同。此扩展由直接训练入口显式启用；原研究队列仍默认1024，未改变其100步审查流程。

公平性：旧none基线若为prompt1024，不能把它与新1536两组的差异全部归因于回放方法。严格对照需同为1536的none基线，或把1024/1536差异明确列为协议差异；本轮不自动补跑基线。

用户已说明正式任务尚未启动或已停止。本轮遵照要求不运行测试、不启动任务；仅做静态代码审查、文件哈希核对。未自动上传；同步仍由用户执行。
