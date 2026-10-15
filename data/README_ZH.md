# 训练集与测试集

这是现有本地实验文件的原样副本，按用户明确要求上传到私有GitHub仓库；未重新下载、清洗、抽样或改写数据。校验清单见`DATA_MANIFEST.json`。

## 训练集

`deepscaler/train.parquet`：40315行，全量可参与训练，不另划分训练集。约6MiB，与新旧项目中的训练文件SHA-256一致。存在已知重复题/参考答案冲突，不代表所有标签均已人工核验；本轮只是上传，不改变训练数据或回放池冲突处理规则。

## 六套现有正式测试数据

| 测试集 | 数量 | 文件（相对于data/） |
|---|---:|---|
| AIME24 | 30 | `deepscaler/aime24.parquet` |
| Minerva | 272 | `deepscaler/minerva.parquet` |
| MATH-500 | 500 | `deepscaler/math.parquet`；已准备版本`entropy_replay/eval_seed20261008/math500_full.parquet` |
| GSM8K test | 1319 | `raw/gsm8k/test.jsonl`；已准备版本`entropy_replay/eval_seed20261008/gsm8k_full.parquet` |
| AMC | 83 | `deepscaler/amc.parquet`；已准备版本`entropy_replay/eval_seed20261008/amc_full.parquet` |
| OlympiadBench | 675 | `deepscaler/olympiad_bench.parquet` |

`deepscaler/aime24_datasource.parquet`是30题AIME24的已有数据源标记副本，不是额外30道测试题。文件名`math.parquet`在本项目指500题，不是完整MATH数据集；这些数量对应当前本地版本，不声明与远端最新数据版本逐行一致。

三套已准备full文件保留原`data_source`和评分协议；Minerva、AIME24、OlympiadBench保留原parquet。现有`suite_manifest.json`只定义MATH-500、AMC、GSM8K三套，不能把它当作六套已统一准备的suite。完整六套的统一准备仍由现有pipeline按其协议执行。

## smoke与数据使用边界

三个`*_smoke.parquet`各8题，仅用于数据/推理链路工程检查，不能报告成正式测试分数。`suite_manifest.json`与full/smoke文件的行数和哈希已核对一致。原始Parquet只读核对footer行数；GSM8K JSONL逐行解码并检查question/answer字段。未在本轮重做答案判分、语义去重或训练/测试污染审计。

数据文件保持原始参考答案格式，不统一覆盖多参考答案。测试文件不混入训练；stage1可按现有协议读取AIME24作验证，但不要根据正式测试结果反复选择方法或超参数。

本轮不上传回放池、rollout、旧模型生成的评测样本、checkpoint或W&B日志。所有文件均为现有本地文件，不在此声明新的授权或官方版本号；公开仓库或进一步分发前应另行核对来源与使用条件。
