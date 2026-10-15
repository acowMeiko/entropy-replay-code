# 每20步保存checkpoint：修改与核查

日期：2026-10-13。修改目录：/home/czhu/workplace/entropy-replay-code。

## 生效行为

- 新训练默认 trainer.save_freq=20，Stage 1、Stage 2相同。
- 单次训练和三组调度允许显式 --save-freq 覆盖默认值。
- 全链路pipeline与EDCR队列的非验收训练使用20；两步验收仍使用1。
- 训练内验证仍默认 trainer.test_freq=50，--test-freq可单独覆盖。
- 原训练器仍会保存最后一个step，即使总步数不是20的倍数。
- 400步完整训练按当前不限制checkpoint保留数量的配置，会有20、40……400共20个周期checkpoint。

## 已执行CPU回归

在本机WSL新项目根目录执行：

    python3 -B -m unittest scripts.test_entropy_replay_pipeline.ConfigTests scripts.test_entropy_replay_pipeline.QueueTests -v

结果：19项测试全部通过，0失败。

另已完成6个修改Python文件的AST语法检查，以及verify_sources列出的15个原verl接口文件的SHA-256核对，全部通过。checkpoint默认保留数量max_actor_ckpt_to_keep为null；本次没有修改保留策略。

新增测试覆盖两阶段默认20步、显式7步覆盖、缺少参数时回退20步、拒绝0步保存间隔、pipeline正式/验收间隔、EDCR全部组及2/100/400步预算、三组调度参数传递。验证频率保持50也有断言。

## 使用与范围

新训练使用新的空运行目录。已经完成或已记录为50步保存的旧实验不会补出20步模型，也不要修改其resolved_config/run_manifest。代码指纹已变化，旧运行恢复需要旧版本，不应绕过身份检查。

本次没有启动GPU训练、上传服务器、修改完整verl源码，或实现六套数据集每20步评测和W&B折线图。更密集的checkpoint保存只是后续按20步评估的前提；现有pipeline历史评测仍选择100/200/300/400步。
