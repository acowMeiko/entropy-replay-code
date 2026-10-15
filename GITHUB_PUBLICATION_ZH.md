# GitHub代码快照说明

此目录从唯一维护版本`/home/czhu/workplace/entropy-replay-code/`复制，供创建新的私有GitHub代码仓库，不修改旧项目`verl-train-main`。

## 包含

- 当前stage1、stage2、正确池、短回放、EDCR、评测与报告代码。
- 新增`run_stage1_distill_qwen7b.sh`：现有7B模型路径输入、默认400步、每50步保存；未下载权重、未做7B GPU训练。
- 原样完整`verl/`，包括配置、示例、测试、文档及工具；按`VERL_FULL_SHA256.json`逐文件核对。
- 现有中文说明与7B交接说明。
- 按用户后续明确授权加入的完整DeepScaleR训练文件、六套本地测试数据及三套smoke副本；文件清单和哈希见`data/DATA_MANIFEST.json`，用途见`data/README_ZH.md`。不包含回放池或模型生成的评测结果。

## 不包含

模型权重、未列入白名单的数据、回放池、训练输出、checkpoint、W&B日志、缓存、conda环境、SSH密钥、API密钥、netrc或原项目Git历史。师兄需另行准备环境和已有7B模型；训练/测试文件可直接从本仓库读取，按`STAGE1_DISTILL_QWEN7B_ZH.md`启动。

## 注意

- 这是一份发布快照，不是第二个同时维护的主项目。后续改动继续在唯一维护版本进行，再审核后提交。
- `sync_server.sh`、`pull_results.sh`、`scripts/sync_project.py`保留原项目行为，绑定原机器地址和目录；师兄不要直接运行这三个同步工具。常规训练入口不依赖它们。
- 当前仓库保持私有，不公开未发表研究或机器路径；改成公开仓库应另行确认，并重新核对数据来源与分发条件。
- 本文件不表示远端仓库已创建或推送成功；以实际GitHub页面和推送结果为准。
