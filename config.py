"""当前实验的唯一可编辑配置文件。

只在这里修改路径、训练超参数和评测超参数。``main.py`` 与各 runner 不保存
另一套实验默认值。修改论文对比参数后应使用 ``--preflight`` 核对解析结果。
"""
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent


# 0. 路径 ---------------------------------------------------------------------
# 这些是机器/文件系统参数，不属于论文方法定义；换机器时通常只需要修改本节。
PATHS = {
    # Stage1 的基础 HF 模型。
    "base_model": "/home/share/hcz/DeepSeek-R1-Distill-Qwen-1.5B",
    # 完整 DeepScaleR 训练集和训练内验证集。统一放在本项目 data/deepscaler/ 下，
    # 迁移项目时无需修改机器相关的绝对路径。
    "train_file": str(PROJECT_ROOT / "data/deepscaler/train.parquet"),
    "validation_files": [
        str(PROJECT_ROOT / "data/deepscaler/aime24.parquet"),
    ],
    # 新 Stage1 的训练 checkpoint 目录及可选 HF 导出目录。
    "stage1_run_dir": str(PROJECT_ROOT / "outputs/entropy_replay/experiments/stage1"),
    "stage1_export_dir": str(PROJECT_ROOT / "outputs/entropy_replay/models/stage1"),
    # Stage2 的输入必须是已经合并的 Stage1 HF 模型；不回退到 base_model。
    "stage2_input_model": str(PROJECT_ROOT / "outputs/entropy_replay/models/stage1_step150"),
    # 新 G1 的训练 checkpoint 目录及可选 HF 导出目录。
    "g1_run_dir": str(PROJECT_ROOT / "outputs/entropy_replay/experiments/stage2_g1"),
    "g1_export_dir": str(PROJECT_ROOT / "outputs/entropy_replay/models/stage2_g1"),
    # G2 的离线 Base 正确前缀历史库；阶段3在线训练只读此目录。
    # 在线 G2 只读取此目录，不在训练进程中加载 Base 模型。
    "g2_history_pool_dir": str(PROJECT_ROOT / "outputs/g2_prefix_history/base_stage1_step150_v1"),
    "g2_run_dir": str(PROJECT_ROOT / "outputs/entropy_replay/experiments/stage2_g2"),
    "g2_export_dir": "",
    # 阶段5只运行2步的独立验收目录；不得与正式G2目录共用。
    "g2_acceptance_run_dir": str(
        PROJECT_ROOT / "outputs/entropy_replay/experiments/stage2_g2_phase5_acceptance"),
    # 验收程序根据checkpoint、W&B身份和三分支梯度自动签发；不要手工创建。
    "g2_acceptance_receipt": str(
        PROJECT_ROOT / "outputs/entropy_replay/experiments/g2_phase5_acceptance.json"),
    # G2最小GPU验证完全独立于正式历史池和正式训练目录。
    "g2_smoke_pilot_dir": str(
        PROJECT_ROOT / "outputs/prefix_probe/stage1_step150_old_n4_k0_1000_v1"),
    "g2_smoke_root": str(PROJECT_ROOT / "outputs/g2_smoke/minimal_v1"),
    "g2_smoke_train_file": str(PROJECT_ROOT / "outputs/g2_smoke/minimal_v1/train.parquet"),
    "g2_smoke_history_pool_dir": str(PROJECT_ROOT / "outputs/g2_smoke/minimal_v1/history"),
    "g2_smoke_run_dir": str(
        PROJECT_ROOT / "outputs/entropy_replay/experiments/stage2_g2_minimal_smoke_v1"),
    # 六数据集的已准备 suite 与评测输出根目录。
    "test_suite_dir": str(PROJECT_ROOT / "data/eval_fresh_audited_20261023_v3"),
    "test_output_root": str(PROJECT_ROOT / "outputs/evaluations/1.5B"),
    # Test 对各目标使用的 HF 模型。空字符串表示尚未准备，--target all 会明确报错。
    "test_models": {
        "stage1": str(PROJECT_ROOT / "outputs/entropy_replay/models/stage1_step150"),
        "G1": "",
        # 1.5B Prefix-Guided Recovery 正式评测模型；由HF仓库的1.5B子目录下载。
        "G2": str(PROJECT_ROOT / "models/hcz_paper/1.5B"),
    },
}


# 1. 公共运行参数 -------------------------------------------------------------
# 本节控制机器、日志和恢复行为，不改变 Stage1/Stage2 的奖励定义。
RUNTIME = {
    "seed": 20261007,
    "hardware_profile": "a6000",       # 可选：a6000 / h100-four
    "gpu_ids": "0,1,2,3",             # 训练固定使用四卡；评测允许1至4卡
    "gpu_memory_threshold_mib": 1500,
    "gpu_poll_seconds": 100,
    "ray_num_cpus": 8,
    "nnodes": 1,
    # Stage1 正式训练要求在线 W&B；登录或连接失败时停止，不自动降级。
    "wandb_mode": "online",            # 可选：disabled / offline / online
    "wandb_project": "entropy-replay",
    "wandb_entity": None,
    "wandb_group": "stage1-g1-g2",
    "terminal_progress": "auto",
    # False 时只保存原始分布式 checkpoint；True 时训练成功后额外合并 HF 模型。
    "export_hf_after_training": False,
}


# 2. Stage1 参数 ---------------------------------------------------------------
# Stage1 保持现有奖励直接作为优势（adv_isreward=True），不启用回放、KL 或熵奖励。
STAGE1 = {
    "data_prompt_key": "prompt",
    "data_truncation": "left",
    "adv_estimator": "grpo",
    "prompt_length": 1024,
    "response_length": 8192,
    "train_batch_size": 64,
    "rollout_n": 4,
    "temperature": 1.0,
    "top_p": 1.0,
    "top_k": -1,
    "total_steps": 400,
    "total_epochs": 10,
    "save_freq": 20,
    "test_freq": 50,
    "ppo_mini_batch_size": 16,
    "ppo_micro_batch_size": 8,
    "ppo_epochs": 1,
    "learning_rate": 1e-6,
    "lr_warmup_steps": 10,
    "weight_decay": 0.1,
    "actor_token_budget": 9216,
    "gpu_memory_utilization": 0.7,
    "entropy_coeff": 0.0,
    "use_kl_loss": False,
    "use_kl_in_reward": False,
    "adv_isreward": True,
    # 以下仍是 Stage1 的训练/并行超参数；集中列出，避免适配器暗藏默认值。
    "lora_rank": 0,
    "use_remove_padding": True,
    "gradient_checkpointing": True,
    "max_position_embeddings": 131072,
    "actor_strategy": "fsdp",
    "kl_loss_coef": 0.0,
    "kl_reward_coef": 0.0,
    "clip_ratio_low": 0.2,
    "clip_ratio_high": 0.28,
    "clip_ratio_c": 10.0,
    "grad_clip": 1.0,
    "loss_agg_mode": "token-mean",
    "use_dynamic_bsz": True,
    "param_offload": True,
    "optimizer_offload": True,
    "rollout_engine": "vllm",
    "rollout_mode": "sync",
    "enable_chunked_prefill": True,
    "enforce_eager": True,
    "free_cache_engine": True,
    "ignore_eos": False,
    "validation_temperature": 1.0,
    "validation_top_p": 0.7,
    "validation_top_k": -1,
    "validation_do_sample": True,
    "validation_n": 1,
    "val_before_train": True,
    "log_val_generations": 0,
    # Stage1 只读数据采集。它不改变奖励、优势、梯度、采样或优化器。
    "observation": {
        "enabled": True,
        # 正式 Stage1 要求 W&B 与本地 JSONL 同时完整；缺失即停止运行。
        "require_online_wandb": True,
        # 每一步都保存统计与哈希；以下三项控制何时额外保存完整文本和 token。
        "full_payload_first_step": True,
        "full_payload_checkpoint_steps": True,
        "full_payload_final_step": True,
        # 位置从 1 开始，None 表示直到有效 response 末尾。
        "entropy_position_bins": [[1, 16], [17, 32], [33, 64], [65, None]],
    },
}


# 3. Stage2 公共参数 -----------------------------------------------------------
# 这是 G1 与未来 G2 的公平比较底座。下列科学参数应在同一组对比实验中保持一致。
STAGE2_SHARED = {
    "data_prompt_key": "prompt",
    "data_truncation": "left",
    "adv_estimator": "grpo",
    "prompt_length": 1536,
    "response_length": 8192,
    "train_batch_size": 64,
    "rollout_n": 8,                      # 论文高探索设置：每题8个回答
    "temperature": 1.2,                  # 相比原 Stage2 的1.0略微提高
    "top_p": 1.0,
    "top_k": -1,
    "total_steps": 400,
    "total_epochs": 10,
    "save_freq": 20,
    "test_freq": 50,
    "ppo_mini_batch_size": 16,
    "ppo_micro_batch_size": 4,           # 长序列、8采样下的显存控制参数
    "ppo_epochs": 1,
    "learning_rate": 1e-6,
    "lr_warmup_steps": 10,
    "weight_decay": 0.1,
    "actor_token_budget": 9728,          # 至少 prompt_length + response_length
    "gpu_memory_utilization": 0.7,
    "entropy_coeff": 0.0,
    "use_kl_loss": False,
    "use_kl_in_reward": False,
    "adv_isreward": False,               # Stage2 使用标准 GRPO 组内相对优势
    # 与 Stage1 同样显式列出训练引擎参数，G1/G2 对比时共同固定。
    "lora_rank": 0,
    "use_remove_padding": True,
    "gradient_checkpointing": True,
    "max_position_embeddings": 131072,
    "actor_strategy": "fsdp",
    "kl_loss_coef": 0.0,
    "kl_reward_coef": 0.0,
    "clip_ratio_low": 0.2,
    "clip_ratio_high": 0.28,
    "clip_ratio_c": 10.0,
    "grad_clip": 1.0,
    "loss_agg_mode": "token-mean",
    "use_dynamic_bsz": True,
    "param_offload": True,
    "optimizer_offload": True,
    "rollout_engine": "vllm",
    "rollout_mode": "sync",
    "enable_chunked_prefill": True,
    "enforce_eager": True,
    "free_cache_engine": True,
    "ignore_eos": False,
    "validation_temperature": 1.0,
    "validation_top_p": 0.7,
    "validation_top_k": -1,
    "validation_do_sample": True,
    "validation_n": 1,
    "val_before_train": True,
    "log_val_generations": 0,
}


# 4. G1：标准 GRPO ------------------------------------------------------------
# G1 只提高探索温度和采样数，不启用 replay、pool 或任何额外训练损失。
G1 = {
    "method": "vanilla_grpo",
    "enabled": True,
    "replay_enabled": False,
}


# 5. G2：Prefix-Guided Recovery ----------------------------------------------
# 标准GRPO仍是主分支；只对当前step显式判定为K=0的问题使用离线Base P4-前缀。
# 阶段5代码已完成；正式训练仍须先通过独立GPU验收并生成签名凭证。
G2 = {
    "method": "prefix_guided_recovery",
    "implemented": True,
    "implementation_phase": 5,

    # ---- 离线Base历史库（阶段2） ----
    "history_rollout_schedule": [2, 4, 8], # 每题累计采样预算，而非三批独立预算
    "history_target_correct": 2,
    "history_max_rollouts": 8,
    "prefix_strategy": "P4-",            # 支持下降最明显步骤之前
    "require_positive_support_drop": True,
    "history_selection": "max_support_drop_then_shorter_then_response_hash",
    # 历史库生成与Stage2使用同一长度/采样协议；属于论文实验参数。
    "history_prompt_length": STAGE2_SHARED["prompt_length"],
    "history_response_length": STAGE2_SHARED["response_length"],
    "history_temperature": STAGE2_SHARED["temperature"],
    "history_top_p": STAGE2_SHARED["top_p"],
    "history_top_k": STAGE2_SHARED["top_k"],
    "history_dtype": "bfloat16",
    # P4沿用已验收Pilot定义；只保留位于安全推理前半段的完整步骤。
    "p4_min_step_tokens": 16,
    "p4_max_reasoning_ratio": 0.50,
    "teacher_force_chunk_tokens": 64,
    # 历史库离线构建使用七个独立TP1副本；GPU4不参与。
    "history_gpu_ids": "0,1,2,3,5,6,7",
    "history_gpu_pools": {
        "fast": {"gpu_ids": [0, 1, 2, 3],
                 "batch_candidates": [256, 192, 128, 96, 64, 48, 32]},
        "3090": {"gpu_ids": [5, 6, 7],
                 "batch_candidates": [64, 48, 32, 24, 16, 8]},
    },
    "history_gpu_memory_utilization": {"fast": 0.85, "3090": 0.88},
    "history_calibration_new_tokens": 16,
    "history_worker_retry_limit": 4,
    "history_worker_exit_grace_seconds": 60.0,

    # ---- 在线引导（阶段3） ----
    # None表示严格继承STAGE2_SHARED.rollout_n，避免形成第二套采样默认值。
    "guided_rollout_n": None,
    "max_guided_questions": 8,
    "selection_seed": RUNTIME["seed"],
    # 剩余不足256时保留全部预算；其余向下分桶，且prefix+suffix不超过8192。
    "guided_length_bucket_size": 256,
    "effective_advantage_epsilon": 1e-12, # 判断引导组是否真的产生策略优势；仅数值容差

    # ---- 联合Loss（阶段4） ----
    "suffix_grpo_weight": 0.2,            # lambda：后缀GRPO的初始候选权重
    "prefix_nll_weight": 0.01,            # beta：前缀Teacher-Forcing NLL权重
    "auxiliary_normalization_budget": 8,  # 固定分母B_guide，不按成功题数放大

    # ---- 阶段5 GPU验收门 ----
    # 验收沿用正式四卡SP=FSDP=4拓扑和全部科学参数，只缩短到2个训练step。
    # 它不会导出HF模型，也不会写入正式G2目录。
    "acceptance": {
        "steps": 2,
        "save_freq": 1,
        "run_validation": False,
        "require_online_wandb": True,
        "require_standard_gradient": True,
        "require_suffix_gradient": True,
        "require_prefix_gradient": True,
    },
    # ---- 独立最小GPU验证；不是论文实验，也不会签发正式训练凭证 ----
    # 35道严格合法的Pilot困难题构成历史池，另加入29道普通对照题，确保标准GRPO
    # 分支也有机会产生梯度。训练仍保持8条rollout、温度1.2和全部三Loss定义。
    "smoke": {
        "minimum_history_questions": 30,
        "maximum_history_questions": 50,
        "control_questions": 29,
        "train_batch_size": 32,
        "steps": 2,
        "save_freq": 1,
        "run_validation": False,
        "wandb_mode": "offline",
    },
}


# 6. Test：六数据集正式评测 ---------------------------------------------------
# Test 独立启动；smoke 只验证链路，不能作为论文正式结果。
TEST = {
    "subset": "full",                    # 可选：smoke / full
    "smoke_questions_per_benchmark": 8,   # smoke 时每个数据集确定性抽取的问题数
    "benchmarks": ["aime24", "minerva", "math500", "gsm8k", "amc", "olympiad"],
    # 1.5B并行正式评测：六个独立TP=1实例按预计生成Token量均衡分工。
    # GPU6当前被其他用户任务占用，不纳入本轮分配。Olympiad三份必须覆盖全集且互不重叠。
    "parallel_workers": [
        {"gpu": "0", "jobs": [
            {"benchmark": "olympiad", "shard_index": 0, "num_shards": 3},
            {"benchmark": "aime24"},
        ]},
        {"gpu": "1", "jobs": [
            {"benchmark": "olympiad", "shard_index": 1, "num_shards": 3},
        ]},
        {"gpu": "2", "jobs": [
            {"benchmark": "olympiad", "shard_index": 2, "num_shards": 3},
        ]},
        {"gpu": "3", "jobs": [{"benchmark": "gsm8k"}]},
        {"gpu": "5", "jobs": [{"benchmark": "math500"}]},
        {"gpu": "7", "jobs": [
            {"benchmark": "minerva"},
            {"benchmark": "amc"},
        ]},
    ],
    "seed": 20261008,
    "samples_per_question": 8,           # 同时统计平均Pass@1、Observed Pass@8及8轮中的最高单轮
    "batch_size": 64,                  # 1.5B单卡TP=1并发；避免128受极长回答拖慢整批
    "prompt_length": 4096,
    "response_length": 32768,
    "temperature": 1.0,
    "top_p": 1.0,
    "top_k": -1,
    "gpu_memory_utilization": 0.6,
    "ray_num_cpus": 8,
    "report_every": 32,                  # 每提交多少个推理调用刷新一次轻量报告
    "refresh_seconds": 1.0,              # 终端状态刷新周期
    "gpu_poll_seconds": 5.0,             # 推理进程只读GPU采样周期
}


# 7. 独立前缀恢复小实验 -----------------------------------------------------
# 本节不属于 G1/G2 训练，不修改模型权重。它只验证 Base 的短正确前缀
# 能否让冻结的 Stage1 Step150 恢复正确续写。科学参数改动后应新建 run_name。
PREFIX_PROBE = {
    # ---- 输入与输出（机器/路径参数） ----
    "run_name": "stage1_step150_old_n4_k0_1000_v1",
    "base_model": PATHS["base_model"],
    "stage1_model": PATHS["stage2_input_model"],
    "train_file": PATHS["train_file"],
    "test_suite_dir": PATHS["test_suite_dir"],
    "output_root": str(PROJECT_ROOT / "outputs/prefix_probe"),
    # 候选题必须曾在旧 Stage2 的某一步出现 n=4 全错；读取该目录全部1--400步。
    # 这只是候选池硬筛选，正式 K=0 仍由冻结 Step150 重新采样8次确定。
    "candidate_source_mode": "old_n4_all_wrong_only",
    "priority_rollout_files": [
        str(PROJECT_ROOT / "outputs/entropy_replay/"
            "train_none_from_stage1_step150_prompt1536_seed20261007_v1/"
            "online_rollouts"),
    ],

    # ---- 筛选与分组（论文实验参数） ----
    "seed": 20261027,
    "target_questions": 40,
    "development_questions": 20,
    "confirmation_questions": 20,
    "max_screen_questions": 1000,
    # 单批完成1000题的Step150采样，再统一切换到Base；避免反复加载模型。
    "screen_chunk_questions": 1000,
    "stage1_screen_samples": 8,
    "base_samples_per_question": 8,
    "probe_samples_per_condition": 4,
    "conditions": ["B0", "B1", "P1", "P2", "P3", "P4-", "P4+"],
    "generic_prefix": "Let's reason through the problem carefully, step by step.\n\n",
    "require_manual_boundary_review": True,

    # ---- 统一生成协议（论文实验参数） ----
    "prompt_length": 1536,
    # 前缀+新续写共用此预算；前缀不是额外免费 token。
    "total_response_length": 8192,
    "temperature": 1.2,
    "top_p": 1.0,
    "top_k": -1,
    "dtype": "bfloat16",
    "gpu_memory_utilization": {"fast": 0.85, "3090": 0.88},

    # ---- 七卡独立 TP1 调度（运行参数） ----
    "gpu_ids": "0,1,2,3,5,6,7",         # GPU4 明确不使用
    "gpu_pools": {
        "fast": {"gpu_ids": [0, 1, 2, 3],
                 "batch_candidates": [256, 192, 128, 96, 64, 48, 32]},
        "3090": {"gpu_ids": [5, 6, 7],
                 "batch_candidates": [64, 48, 32, 24, 16, 8]},
    },
    "calibration_new_tokens": 16,
    "worker_retry_limit": 4,
    # 工作进程结果已完整落盘后，允许 vLLM 释放资源的最长等待时间。
    # 超时后父进程只终止该已完成 worker，并直接复用其完整结果。
    "worker_exit_grace_seconds": 60.0,
    "gpu_memory_threshold_mib": RUNTIME["gpu_memory_threshold_mib"],
    "gpu_poll_seconds": 5.0,               # 小实验快速感知GPU变为空闲

    # ---- 前缀与机制判定（论文实验参数） ----
    "p3_target_ratio": 0.25,
    "p3_valid_ratio_range": [0.15, 0.35],
    "p4_min_step_tokens": 16,
    "p4_max_reasoning_ratio": 0.50,
    "teacher_force_chunk_tokens": 64,
    "substantive_suffix_min_tokens": 64,
    "minimum_development_rescue_gain": 2,
}
