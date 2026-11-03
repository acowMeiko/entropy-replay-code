"""把根配置解析后的 Namespace 转成 Verl Hydra 覆盖项。"""
from __future__ import annotations

import json
import math
from pathlib import Path

from entropy_replay.tracking import logger_backends, tracking_options


MODES = ("none", "short_correct", "random_correct")


def validate_parallel_layout(world_size, sp_size):
    if world_size != 4 or sp_size != world_size:
        raise ValueError("当前正式训练固定为单机四卡，SP=FSDP=4，DP=1")


def override_mapping(args, model_path):
    gpu_count = args.num_gpus
    validate_parallel_layout(gpu_count, gpu_count)
    validation = args.val_file
    sequence_budget = args.actor_token_budget
    mapping = {
        "data.train_files": str(Path(args.train_file).resolve()),
        "data.val_files": ([str(Path(value).resolve()) for value in validation]
                           if isinstance(validation, list) else str(Path(validation).resolve())),
        "data.prompt_key": args.data_prompt_key, "data.truncation": args.data_truncation,
        "data.max_prompt_length": args.prompt_length,
        "data.max_response_length": args.response_length,
        "data.train_batch_size": args.train_batch_size, "++data.seed": args.seed,
        "algorithm.adv_estimator": args.adv_estimator, "++algorithm.adv_isreward": args.adv_isreward,
        "algorithm.use_kl_in_reward": args.use_kl_in_reward,
        "algorithm.kl_ctrl.kl_coef": args.kl_reward_coef,
        "actor_rollout_ref.model.path": str(model_path),
        "actor_rollout_ref.model.lora_rank": args.lora_rank,
        "actor_rollout_ref.model.use_remove_padding": args.use_remove_padding,
        "actor_rollout_ref.model.enable_gradient_checkpointing": args.gradient_checkpointing,
        "++actor_rollout_ref.model.override_config.max_position_embeddings": args.max_position_embeddings,
        "actor_rollout_ref.actor.strategy": args.actor_strategy,
        "actor_rollout_ref.actor.use_kl_loss": args.use_kl_loss,
        "actor_rollout_ref.actor.kl_loss_coef": args.kl_loss_coef,
        "actor_rollout_ref.actor.entropy_coeff": args.entropy_coeff,
        "actor_rollout_ref.actor.clip_ratio_low": args.clip_ratio_low,
        "actor_rollout_ref.actor.clip_ratio_high": args.clip_ratio_high,
        "actor_rollout_ref.actor.clip_ratio_c": args.clip_ratio_c,
        "actor_rollout_ref.actor.grad_clip": args.grad_clip,
        "actor_rollout_ref.actor.loss_agg_mode": args.loss_agg_mode,
        "actor_rollout_ref.actor.ppo_epochs": args.ppo_epochs,
        "actor_rollout_ref.actor.optim.lr": args.learning_rate,
        "actor_rollout_ref.actor.optim.lr_warmup_steps": args.lr_warmup_steps,
        "actor_rollout_ref.actor.optim.weight_decay": args.weight_decay,
        "actor_rollout_ref.actor.ppo_mini_batch_size": args.ppo_mini_batch_size,
        "actor_rollout_ref.actor.ppo_micro_batch_size": args.ppo_micro_batch_size,
        "actor_rollout_ref.actor.use_dynamic_bsz": args.use_dynamic_bsz,
        "actor_rollout_ref.actor.ppo_max_token_len_per_gpu": args.actor_token_budget,
        "actor_rollout_ref.actor.ulysses_sequence_parallel_size": gpu_count,
        "actor_rollout_ref.actor.fsdp_config.fsdp_size": gpu_count,
        "actor_rollout_ref.actor.fsdp_config.param_offload": args.param_offload,
        "actor_rollout_ref.actor.fsdp_config.optimizer_offload": args.optimizer_offload,
        "actor_rollout_ref.ref.fsdp_config.param_offload": args.param_offload,
        "actor_rollout_ref.ref.ulysses_sequence_parallel_size": gpu_count,
        "actor_rollout_ref.ref.log_prob_use_dynamic_bsz": args.use_dynamic_bsz,
        "actor_rollout_ref.ref.log_prob_max_token_len_per_gpu": sequence_budget,
        "actor_rollout_ref.rollout.name": args.rollout_engine,
        "actor_rollout_ref.rollout.mode": args.rollout_mode,
        "actor_rollout_ref.rollout.n": args.rollout_n,
        "actor_rollout_ref.rollout.temperature": args.temperature,
        "actor_rollout_ref.rollout.top_p": args.top_p,
        "actor_rollout_ref.rollout.top_k": args.top_k,
        "++actor_rollout_ref.rollout.seed": args.seed,
        "actor_rollout_ref.rollout.tensor_model_parallel_size": gpu_count,
        "actor_rollout_ref.rollout.gpu_memory_utilization": args.gpu_memory_utilization,
        "actor_rollout_ref.rollout.enable_chunked_prefill": args.enable_chunked_prefill,
        "actor_rollout_ref.rollout.max_num_batched_tokens": sequence_budget,
        "actor_rollout_ref.rollout.enforce_eager": args.enforce_eager,
        "actor_rollout_ref.rollout.free_cache_engine": args.free_cache_engine,
        "actor_rollout_ref.rollout.ignore_eos": args.ignore_eos,
        "actor_rollout_ref.rollout.log_prob_use_dynamic_bsz": args.use_dynamic_bsz,
        "actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu": sequence_budget,
        "actor_rollout_ref.rollout.val_kwargs.temperature": args.validation_temperature,
        "actor_rollout_ref.rollout.val_kwargs.top_p": args.validation_top_p,
        "actor_rollout_ref.rollout.val_kwargs.top_k": args.validation_top_k,
        "actor_rollout_ref.rollout.val_kwargs.do_sample": args.validation_do_sample,
        "actor_rollout_ref.rollout.val_kwargs.n": args.validation_n,
        "trainer.nnodes": args.nnodes, "trainer.n_gpus_per_node": gpu_count,
        "trainer.total_epochs": args.total_epochs,
        "trainer.total_training_steps": args.steps,
        "trainer.save_freq": args.save_freq, "trainer.test_freq": args.test_freq,
        "trainer.val_before_train": args.val_before_train,
        "trainer.log_val_generations": args.log_val_generations,
        "trainer.default_local_dir": str(Path(args.run_dir).resolve()),
        "trainer.resume_mode": "auto" if args.resume else "disable",
        "trainer.logger": list(dict.fromkeys([*logger_backends(args), "console"])),
        # Stage1 的专属观察器负责唯一一次原子写入；G1 继续沿用 Verl 原 dump。
        "trainer.rollout_data_dir": (None if args.phase == "stage1" else
                                     str(Path(args.run_dir).resolve() / "online_rollouts")),
        "trainer.project_name": tracking_options(args)["project"],
        "trainer.experiment_name": Path(args.run_dir).name,
        "ray_init.num_cpus": args.ray_num_cpus,
    }
    if args.phase == "stage1":
        # Hydra override 语法不能直接接受带引号键名的 JSON 字典，逐字段增加最稳妥。
        for name, value in args.observation.items():
            mapping[f"++trainer.stage1_observation.{name}"] = value
    return mapping


def profile_overrides(args, model_path):
    return [f"{name}={json.dumps(value)}" for name, value in override_mapping(args, model_path).items()]


def validate_args(args):
    validate_parallel_layout(args.num_gpus, args.num_gpus)
    positive = ("prompt_length", "response_length", "train_batch_size", "rollout_n", "steps",
                "save_freq", "ppo_mini_batch_size", "ppo_micro_batch_size",
                "ppo_epochs", "learning_rate", "actor_token_budget")
    if any(not isinstance(getattr(args, name), (int, float)) or getattr(args, name) <= 0 for name in positive):
        raise ValueError("训练长度、批量、步数和学习率必须为正")
    if not isinstance(args.test_freq, (int, float)) or args.test_freq < 0:
        raise ValueError("test_freq 必须为非负数；0表示关闭训练内验证")
    if args.actor_token_budget < args.prompt_length + args.response_length:
        raise ValueError("actor_token_budget 必须覆盖 prompt_length + response_length")
    if not math.isfinite(args.temperature) or args.temperature < 0 or not 0 < args.top_p <= 1:
        raise ValueError("无效的训练采样参数")
    if args.phase == "stage1" and args.adv_isreward is not True:
        raise ValueError("Stage1 必须保持 adv_isreward=True")
    if args.phase == "stage2" and args.adv_isreward is not False:
        raise ValueError("Stage2 必须保持标准 GRPO：adv_isreward=False")
    if args.mode != "none" or args.pool_dir is not None or args.alpha != 0:
        raise ValueError("新 Stage1/G1 流水线不允许启用旧回放参数")
    if args.use_kl_loss or args.use_kl_in_reward or args.entropy_coeff != 0:
        raise ValueError("不允许改变冻结的 KL/entropy 科学定义")
    if args.phase == "stage1" and not args.model_path:
        raise ValueError("Stage1 缺少 base model")
    if args.phase == "stage1":
        observation = getattr(args, "observation", None)
        if not isinstance(observation, dict) or observation.get("enabled") is not True:
            raise ValueError("Stage1 必须启用只读训练观察")
        if observation.get("require_online_wandb") and args.wandb_mode != "online":
            raise ValueError("Stage1 正式观察要求在线 W&B")
    if args.phase == "stage2" and not args.stage1_model:
        raise ValueError("G1 缺少 Stage1 HF 模型")
