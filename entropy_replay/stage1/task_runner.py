"""Stage1 外部装配器：复用原 Verl 训练器，只挂接只读观察器。"""
from __future__ import annotations

import json
from pathlib import Path


class ExternalStageOneTaskRunner:
    def run(self, config):
        import ray
        from verl.single_controller.ray import RayWorkerGroup
        from verl.trainer.l2s import L2SRewardManager, create_rl_dataset, create_rl_sampler
        from verl.trainer.ppo.l2s_trainer import RayPPOTrainer, ResourcePoolManager, Role
        from verl.utils import hf_processor, hf_tokenizer
        from verl.utils.dataset.rl_dataset import collate_fn
        from verl.utils.fs import copy_to_local
        from verl.workers.fsdp_workers import ActorRolloutRefWorker, CriticWorker
        from deepscaler.rewards.reward_types import RewardConfig

        if (config.actor_rollout_ref.actor.strategy != "fsdp"
                or config.actor_rollout_ref.rollout.mode != "sync"
                or config.reward_model.enable
                or config.reward_model.launch_reward_fn_async
                or config.algorithm.use_kl_in_reward
                or config.actor_rollout_ref.actor.use_kl_loss
                or config.algorithm.adv_isreward is not True):
            raise ValueError("Stage1 观察器只支持已声明的同步 FSDP 原始奖励配置")
        raw_reward = RewardConfig()
        if (raw_reward.correct_reward != 1
                or raw_reward.incorrect_reward != -1
                or raw_reward.format_error_reward != -1
                or raw_reward.unk_error_reward != -1):
            raise ValueError("Stage1 raw_score 观察要求当前原始 DeepScaleR ±1 判分协议")

        local_path = copy_to_local(
            config.actor_rollout_ref.model.path,
            use_shm=config.actor_rollout_ref.model.get("use_shm", False),
        )
        trust_remote_code = config.data.get("trust_remote_code", False)
        tokenizer = hf_tokenizer(local_path, trust_remote_code=trust_remote_code)
        processor = hf_processor(
            local_path, trust_remote_code=trust_remote_code, use_fast=True)
        gpu_count = int(config.trainer.n_gpus_per_node)
        resource = ResourcePoolManager(
            resource_pool_spec={"global_pool": [gpu_count] * int(config.trainer.nnodes)},
            mapping={Role.ActorRollout: "global_pool", Role.Critic: "global_pool"},
        )
        workers = {
            Role.ActorRollout: ray.remote(ActorRolloutRefWorker),
            Role.Critic: ray.remote(CriticWorker),
        }
        train_dataset = create_rl_dataset(
            config.data.train_files, config.data, tokenizer, processor)
        val_dataset = create_rl_dataset(
            config.data.val_files, config.data, tokenizer, processor)

        run_dir = Path(config.trainer.default_local_dir)
        latest = run_dir / "latest_checkpointed_iteration.txt"
        resume = config.trainer.resume_mode == "auto"
        first_step = int(latest.read_text(encoding="utf-8").strip()) + 1 if resume else 1
        generation_path = Path(local_path) / "generation_config.json"
        generation = json.loads(generation_path.read_text(encoding="utf-8")) if generation_path.exists() else {}
        eos = generation.get("eos_token_id", tokenizer.eos_token_id)
        eos_ids = eos if isinstance(eos, list) else [eos]

        from .observations import (
            Stage1ObservationStore, Stage1ObservedReward, attach_stage1_observer,
            observed_tracking_class,
        )
        observation_config = dict(config.trainer.stage1_observation)
        store = Stage1ObservationStore(
            run_dir=run_dir,
            observation_config=observation_config,
            group_size=int(config.actor_rollout_ref.rollout.n),
            rows_per_step=(int(config.data.train_batch_size)
                           * int(config.actor_rollout_ref.rollout.n)),
            total_steps=int(config.trainer.total_training_steps),
            resume=resume,
        )
        original_reward = L2SRewardManager(tokenizer)
        observed_reward = Stage1ObservedReward(
            original_reward, tokenizer, eos_ids, first_step,
            int(config.trainer.total_training_steps), int(config.trainer.save_freq),
            observation_config, store,
        )
        trainer = RayPPOTrainer(
            config=config,
            tokenizer=tokenizer,
            processor=processor,
            role_worker_mapping=workers,
            resource_pool_manager=resource,
            ray_worker_group_cls=RayWorkerGroup,
            reward_fn=observed_reward,
            # 验证仍使用原奖励管理器，不把训练观察字段带入验证聚合。
            val_reward_fn=L2SRewardManager(tokenizer),
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            collate_fn=collate_fn,
            train_sampler=create_rl_sampler(config.data, train_dataset),
            device_name=config.trainer.device,
        )
        trainer.init_workers()
        attach_stage1_observer(trainer.actor_rollout_wg, store)

        # fit 在函数内部延迟导入 Tracking；这里只对当前 Ray TaskRunner 进程临时替换。
        import verl.utils.tracking as tracking_module
        original_tracking = tracking_module.Tracking
        tracking_module.Tracking = observed_tracking_class(original_tracking, store)
        try:
            trainer.fit()
            store.verify_complete()
        finally:
            tracking_module.Tracking = original_tracking
