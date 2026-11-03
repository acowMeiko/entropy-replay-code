# 旧回放采样承接：审计、建池、短回放与熵方向筛选

## 1. 2026-10-15服务器真实检查结果

检查对象为新项目下旧流水线 `outputs/entropy_replay/stage2_four_gpu_seed20261007_v2`，不是本机旧的不完整快照。

| 检查 | 结果 |
|---|---:|
| 完整DeepScaleR训练记录 | 40315 |
| 规范化后不同题目 | 39097 |
| 存在不同原始参考答案的题目组 | 176（涉及579行） |
| 本次已采样题目记录 / 规范化题目 | 2048 / 2043 |
| 完整分片 / 原始回答 | 1024 / 16384 |
| 本次涉及冲突的题目记录 / 题目组 | 28 / 27 |
| 对应原始回答 / 原判正确回答 | 224 / 35 |
| 冲突隔离后的合格候选（尚未过滤未注册token） | 5498条 |
| 额外隔离含未注册token的候选 | 44条 |
| 最终合格且重新判分通过 | 5454条 |
| 去除重复token回答 | 52条 |
| 实际临时建池的不同正确回答 / 题目 | 5402条 / 1384题 |
| 有不同长度候选的题目 | 1086 |

所有16384条回答均完成分片、训练行身份和token解码文本核对，未发现不匹配；最终5454条合格候选全部重新判分通过。不是人工逐步验证16384条思维链的逻辑。

原始单次正确比例约33.80%，原始回答平均1614.30 token。以上是训练题采样，不是独立测试结果。

额外检查发现190条原始回答含模型词表范围内、但tokenizer未注册的ID，其中45条原标正确；1条已经因参考答案冲突被隔离，其余44条从合格候选中隔离。模型词表大小为151936，tokenizer注册ID最大为151664，二者不能混为同一个边界。解码可能静默丢弃此类ID，因此仅比对解码文本不能发现问题。两组回放使用同一清理策略，避免把不可见token作为监督目标；没有改写或删除原始回答。

某些重复题的答案只是写法不同，如`907,200`/`907200`；某些题对应不同数值。代码不擅自判断哪一个对，不把所有答案合并为“均正确”。本轮保守排除所有此类题目的回放资格，完整训练集仍保持40315条且字节不变。排除比例是224/16384原始回答，其中35条原标正确；其余原始轨迹不删除。

同一道规范化题目可能对应多个被抽中的训练行，所以候选数可以超过8（本次有9、12条）；不能把这种情况误判为采样重复出错。

## 2. 本轮实现及边界

- 只修改 `/home/czhu/workplace/entropy-replay-code/` 的外部代码。
- 原项目 `verl-train-main/`、整个 `verl/`、原始训练集、旧采样目录和旧运行清单不修改。
- `pool_audit.py` 全量核对分片、题目、原始行号、参考答案和文件哈希；保存全部冲突及过滤计数。
- `build_entropy_replay_pool.py --conflict-policy exclude` 显式隔离冲突题。默认仍为`error`，避免旧脚本悄悄改变策略。
- 新池附带 `data_audit.json`，其哈希写入池清单。建池前后均核对原采样分片哈希；池不接受已排除题目。
- 池清单同时绑定冲突隔离策略与未注册token隔离策略；超出模型词表范围的ID直接报错，不作为普通过滤处理。
- `continue_entropy_replay.py` 是旧采样承接入口：读取完整的旧 `pool_rollout`，在独立新run中建池，不重新采样、不重训none、不恢复旧三组队列。
- 双组默认是 `G1 short_correct/full` → `G2 short_correct/entropy_direction`，相同stage1、池和轨迹抽样；旧轨迹只提供辅助NLL，不混进在线GRPO组内优势。
- 正常100/400步训练每20步保存checkpoint；两步验收为每步保存，验证间隔正常仍为50步。
- 默认只展示计划，`--preflight`不建输出目录、不启动GPU/W&B。`--execute`先做两步G1/G2验收，再执行所选预算。
- 400步仍需要100步试验的人工批准；不提供绕过身份或批准校验的开关。
- 只有物理0、1、2、3卡。锁在子任务中获取，队列不重复持GPU锁；旧流水线仍运行时拒绝承接，不杀其他进程。
- 失败停止后续训练，保留产物。在线W&B失败不静默转离线。

“熵方向筛选”是局部辅助监督筛选，不是直接奖励高熵，不保证真实模型熵增加或准确率提高。

## 3. 必须先同步完整匹配版本

服务器检查发现其现用外部版本还没有本机的EDCR入口与`DEFAULT_SAVE_FREQ=20`，因此不能只上传本次建池文件。

在本机WSL执行：

```bash
cd /home/czhu/workplace/entropy-replay-code
bash sync_server.sh --dry-run
bash sync_server.sh --apply
```

这是手动上传步骤，本轮检查没有执行正式同步。脚本会备份覆盖文件，不使用删除参数，完整保留verl。若发现服务器独有源码，先处理报告，不绕过安全检查。

已按用户确认，仅把服务器已核实的根目录`checkpoint_eval_50/`加入源码排除表，保留其中结果及W&B链接，不上传或删除它。`checkpoint_eval_50.py`等相似源码名和`verl/`内部内容不受影响。其它未知服务器独有目录仍会拒绝同步，不使用宽泛的`checkpoint*`排除。

更新外部源码会改变源码指纹。不要对旧`run_entropy_replay_pipeline.py`目录追加`--resume`继续；已有完整采样由新入口只读承接，旧运行仍保留。

## 4. 服务器一个入口继续

在服务器既有`grpo`环境、tmux会话中执行：

```bash
cd /home/czhu/workplace/entropy-replay-code
SOURCE_RUN="$PWD/outputs/entropy_replay/stage2_four_gpu_seed20261007_v2"
RECOVERY_RUN="$PWD/outputs/entropy_replay/stage2_short_edcr_seed20261007_v1"

python scripts/continue_entropy_replay.py \
  --source-run "$SOURCE_RUN" \
  --train-file /home/czhu/workplace/verl-train-main/data/deepscaler/train.parquet \
  --val-file /home/czhu/workplace/verl-train-main/data/deepscaler/aime24.parquet \
  --run-dir "$RECOVERY_RUN" \
  --steps 100 \
  --runtime-tmp /home/czhu/tmp \
  --wandb-mode online \
  --wandb-project entropy-replay \
  --execute
```

顺序：

1. 只读检查旧16384条采样及模型/数据身份。
2. 在`RECOVERY_RUN/pool`建审计池，原采样不变。
3. `acceptance2/G1`两步，随后`acceptance2/G2`两步。
4. `pilot100/G1`100步，随后`pilot100/G2`100步。

G1、G2每一次都独立从同一stage1开始，不承接前一组模型。验收和pilot也使用各自目录。两个方法组不等于只有两次进程启动；两步验收不是正式比较结果。

去掉`--execute`只展示计划。想先只建池，在以上命令增加`--stop-after pool`；完成后去掉该选项并加`--resume`可继续。若只做到两步验收，用`--stop-after acceptance`。

旧采样若缺分片，新入口停止并保留数据，不伪造完成、不启动回放训练。本次服务器数据已完整，因此不需要生成补采样任务。

### 中断后恢复

完全相同命令增加`--resume`。已经完成并验证的子任务不重训。有完整checkpoint的训练按原逻辑恢复；无checkpoint的失败初始化不自动删除或重开，需保留该目录后另选新运行目录。不要只因目录存在就强加训练级`--resume`。

短临时目录只设置在子进程环境中，避免Ray的AF_UNIX路径超长，不修改SSH/conda/CUDA/代理或系统环境。

## 5. 100步后再决定400步

当前没有真实G1/G2四卡训练结果，不能宣布EDCR有效。100步后：

1. 用`prepare_entropy_edcr_probes.py`固定256道训练内诊断题（排除池中全部已采样题）。
2. 用`evaluate_entropy_edcr.py --run-dir "$RECOVERY_RUN/pilot100" --development-only`完成两组诊断。
3. 人工检查稳定性、正确比例、长度、G2入选比例和实际成本。用`review_entropy_edcr_pilot.py`保存真实审查结论；只有确认继续时才给`--allow-formal`。
4. 以上入口的完整参数见各自`--help`及`EDCR_RUN_GUIDE_ZH.md`。审核文件必须来自本次同池、同源代码的100步结果。

得到真实批准记录后，复用同一承接目录，使用上述主命令的相同输入，改成：

```text
--steps 400 --pilot-review "$RECOVERY_RUN/pilot_review.json" --resume --execute
```

400步在`formal400/G1`和`formal400/G2`重新从stage1开始，不把100步清单改成400步。每20步保存，最终400步也保存。

每20步会保留更多checkpoint；同时保留验收、pilot和正式结果可能占用较大磁盘。开跑前检查`df -h /home/czhu/tmp /home/czhu/workplace/entropy-replay-code`，不自动清理历史模型。

## 6. 当前实现了多少

| 功能 | 代码/数据状态 |
|---|---|
| stage1与none各400步 | 已完成，保留复用 |
| 固定池生成2048×8 | 服务器已完成 |
| 原始采样全量审计 | 已在真实服务器只读完成 |
| 冲突隔离、审计凭据与池校验 | 本轮实现；CPU与真实数据临时建池验收见验证记录 |
| 普通短回放、EDCR损失与观测 | 已有外部实现，需真实四卡两步验收 |
| 旧采样→新池→仅G1/G2 | 本轮新入口；不重训G0、不排随机轨迹回放 |
| 20步checkpoint | 本机完整版本已设定；服务器需完整同步后生效 |
| W&B与本地逐步记录 | 已有实现；本轮未启动新训练run |
| 独立测试/固定前缀熵/Pass@8/图表 | 已有单独入口，尚未产生新方法结果，不由本入口自动执行 |
| G0旧结果自动并入新报告 | 本轮未新增适配；需按来源核对后纳入 |
| 真实Adam更新前后熵方向校准实验 | 尚未实现，不宣称已完成机制认证 |
| 新方法100/400步效果 | 尚未完成 |

本轮未自动正式同步、未启动GPU训练、未下载模型、未删除旧代码/数据。CPU验证和可执行代码不代表方法有效或论文机制已证实。
