"""Explicit original-profile overrides; no imports from GPU frameworks."""
# 【参数覆盖】本文件集中设置科学参数和并行配置；profile_overrides返回Hydra覆盖项，不修改verl/YAML。
# 【2026-10-11修改】启用原console和逐步轨迹保存；科学参数、奖励与verl YAML不变。
from __future__ import annotations

import math
from pathlib import Path
from .tracking import logger_backends, tracking_options

MODES = ("none", "short_correct", "random_correct")
DEFAULT_SAVE_FREQ = 20


def validate_parallel_layout(world_size, sp_size):
    if world_size not in (1, 2, 4) or sp_size != world_size:
        raise ValueError("Only one-node N=1/2/4, SP=N, DP=1 layouts are parameterized")


def profile_overrides(args, model_path):
    gpu_count = getattr(args, "num_gpus", 4)
    validate_parallel_layout(gpu_count, gpu_count)
    # 【可选新协议】只在命令行显式指定时提高prompt；旧运行/stage1默认仍为1024。
    prompt_length = getattr(args, "prompt_length", 1024)
    sequence_budget = max(9216, prompt_length + 8192)
    validation = args.val_file or str(Path(__file__).resolve().parents[1] / "data/deepscaler/aime24.parquet")
    # 【参数覆盖：数据】64题/step，每题4个在线回答；不是64条回答。
    p = {
        "data.train_files": str(Path(args.train_file).resolve()),
        "data.val_files": ([str(Path(v).resolve()) for v in validation]
                           if isinstance(validation, list) else str(Path(validation).resolve())),
        "data.prompt_key": "prompt", "data.truncation": "left",
        "data.max_prompt_length": prompt_length, "data.max_response_length": 8192,
        "data.train_batch_size": 64, "++data.seed": args.seed,
        # 【阶段区别】stage1直接用奖励作优势；stage2使用组内相对优势。
        "algorithm.adv_estimator": "grpo",
        "++algorithm.adv_isreward": args.phase == "stage1",
        "algorithm.use_kl_in_reward": False, "algorithm.kl_ctrl.kl_coef": 0.0,
        "actor_rollout_ref.model.path": str(model_path),
        "actor_rollout_ref.model.lora_rank": 0,
        "actor_rollout_ref.model.use_remove_padding": True,
        "actor_rollout_ref.model.enable_gradient_checkpointing": True,
        "++actor_rollout_ref.model.override_config.max_position_embeddings": 131072,
        "actor_rollout_ref.actor.strategy": "fsdp",
        "actor_rollout_ref.actor.use_kl_loss": False,
        "actor_rollout_ref.actor.kl_loss_coef": 0.0,
        "actor_rollout_ref.actor.entropy_coeff": getattr(args, "entropy_coeff", 0.0),
        "actor_rollout_ref.actor.clip_ratio_low": 0.2,
        "actor_rollout_ref.actor.clip_ratio_high": 0.28,
        "actor_rollout_ref.actor.clip_ratio_c": 10.0,
        "actor_rollout_ref.actor.grad_clip": 1.0,
        "actor_rollout_ref.actor.loss_agg_mode": "token-mean",
        "actor_rollout_ref.actor.ppo_epochs": 1,
        # 【优化参数】每批在线数据更新1轮；mini-batch还会由原Worker按回答数/并行归一化。
        "actor_rollout_ref.actor.optim.lr": 1e-6,
        "actor_rollout_ref.actor.optim.lr_warmup_steps": 10,
        "actor_rollout_ref.actor.optim.weight_decay": 0.1,
        "actor_rollout_ref.actor.ppo_mini_batch_size": 16,
        "actor_rollout_ref.actor.ppo_micro_batch_size": 8,
        "actor_rollout_ref.actor.use_dynamic_bsz": True,
        "actor_rollout_ref.actor.ppo_max_token_len_per_gpu": args.actor_token_budget,
        "actor_rollout_ref.actor.ulysses_sequence_parallel_size": gpu_count,
        "actor_rollout_ref.actor.fsdp_config.fsdp_size": gpu_count,
        "actor_rollout_ref.actor.fsdp_config.param_offload": True,
        "actor_rollout_ref.actor.fsdp_config.optimizer_offload": True,
        "actor_rollout_ref.ref.fsdp_config.param_offload": True,
        "actor_rollout_ref.ref.ulysses_sequence_parallel_size": gpu_count,
        "actor_rollout_ref.ref.log_prob_use_dynamic_bsz": True,
        "actor_rollout_ref.ref.log_prob_max_token_len_per_gpu": sequence_budget,
        # 【在线生成】两个阶段都重新生成回答；固定回放池不替代在线rollout。
        "actor_rollout_ref.rollout.name": "vllm",
        "actor_rollout_ref.rollout.mode": "sync",
        "actor_rollout_ref.rollout.n": 4,
        "actor_rollout_ref.rollout.temperature": 1.0,
        "actor_rollout_ref.rollout.top_p": 1.0,
        "actor_rollout_ref.rollout.top_k": -1,
        "++actor_rollout_ref.rollout.seed": args.seed,
        "actor_rollout_ref.rollout.tensor_model_parallel_size": gpu_count,
        "actor_rollout_ref.rollout.gpu_memory_utilization": 0.7,
        "actor_rollout_ref.rollout.enable_chunked_prefill": True,
        "actor_rollout_ref.rollout.max_num_batched_tokens": sequence_budget,
        "actor_rollout_ref.rollout.enforce_eager": True,
        "actor_rollout_ref.rollout.free_cache_engine": True,
        "actor_rollout_ref.rollout.ignore_eos": False,
        "actor_rollout_ref.rollout.log_prob_use_dynamic_bsz": True,
        "actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu": sequence_budget,
        "actor_rollout_ref.rollout.val_kwargs.temperature": 1.0,
        "actor_rollout_ref.rollout.val_kwargs.top_p": 0.7,
        "actor_rollout_ref.rollout.val_kwargs.top_k": -1,
        "actor_rollout_ref.rollout.val_kwargs.do_sample": True,
        "actor_rollout_ref.rollout.val_kwargs.n": 1,
        # 【结束条件与监控】默认总步数400；epoch是数据遍历，不是400步的别名。
        "trainer.nnodes": 1, "trainer.n_gpus_per_node": gpu_count,
        "trainer.total_epochs": 10, "trainer.total_training_steps": args.steps,
        "trainer.save_freq": getattr(args, "save_freq", DEFAULT_SAVE_FREQ),
        "trainer.test_freq": getattr(args, "test_freq", 50),
        "trainer.val_before_train": True, "trainer.log_val_generations": 0,
        "trainer.default_local_dir": str(Path(args.run_dir).resolve()),
        "trainer.resume_mode": "auto" if args.resume else "disable",
        # 【新增本地记录】console被driver.log捕获；W&B仍由原训练器唯一写入。
        "trainer.logger": list(dict.fromkeys([*logger_backends(args), "console"])),
        "trainer.rollout_data_dir": str(Path(args.run_dir).resolve() / "online_rollouts"),
        "trainer.project_name": tracking_options(args)["project"],
        "trainer.experiment_name": Path(args.run_dir).name,
        "ray_init.num_cpus": 8,
    }
    import json
    return [f"{name}={json.dumps(value)}" for name, value in p.items()]


def validate_args(args):
    validate_parallel_layout(getattr(args, "num_gpus", 4), getattr(args, "num_gpus", 4))
    prompt_length = getattr(args, "prompt_length", 1024)
    if prompt_length not in (1024, 1536):
        raise ValueError("This profile supports prompt length1024 or1536")
    if args.phase == "stage1" and prompt_length != 1024:
        raise ValueError("Stage1 is frozen; keep its original prompt1024 protocol")
    if prompt_length > 1024 and args.actor_token_budget < prompt_length + 8192:
        raise ValueError("Prompt1536 requires --actor-token-budget 9728 or larger")
    if args.phase == "stage1" and (args.mode != "none" or args.pool_dir):
        raise ValueError("Stage one must use the original method without replay")
    if args.steps < 1 or args.seed < 0 or args.actor_token_budget < 1024:
        raise ValueError("Invalid steps, seed or actor token budget")
    if getattr(args, "save_freq", DEFAULT_SAVE_FREQ) < 1 or getattr(args, "test_freq", 50) < 1:
        raise ValueError("Save and validation intervals must be positive")
    if not math.isfinite(args.alpha) or args.alpha < 0:
        raise ValueError("alpha must be finite and non-negative")
    if args.replay_count < 1 or not 0 < args.short_fraction <= 1:
        raise ValueError("Invalid replay count or short fraction")
    if args.phase == "stage2" and not args.stage1_model:
        raise ValueError("Stage two requires --stage1-model; no base-model fallback")
    if args.phase == "stage1" and not args.model_path:
        raise ValueError("Stage one requires --model-path")
    if args.phase == "stage2" and args.model_path:
        raise ValueError("Use --stage1-model for stage two")
    if args.phase == "stage2" and args.mode != "none" and args.alpha > 0 and not args.pool_dir:
        raise ValueError("Replay requires --pool-dir")
    policy = getattr(args, "replay_token_policy", "full")
    if policy not in ("full", "entropy_direction", "random_matched", "strength_matched"):
        raise ValueError("Invalid replay token policy")
    eps = getattr(args, "replay_direction_eps", 1e-6)
    coeff = getattr(args, "entropy_coeff", 0.)
    if not math.isfinite(eps) or eps < 0 or not math.isfinite(coeff) or coeff < 0:
        raise ValueError("Direction threshold/entropy coefficient must be finite and non-negative")
    if args.phase == "stage1" and (policy != "full" or coeff != 0):
        raise ValueError("Stage1 is frozen; EDCR/entropy changes are stage2 only")
    if policy != "full" and (args.mode != "short_correct" or args.alpha <= 0 or getattr(args, "num_gpus", 4) != 4):
        raise ValueError("EDCR comparisons require short_correct replay, positive alpha and four GPUs")
