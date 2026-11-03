"""G2活动入口：Prefix-Guided Recovery。

旧EDCR/回放基础模块仍保留在项目中供后续提取，但本入口不导入它们。
"""
from __future__ import annotations

from copy import deepcopy
import json
import os

from entropy_replay.common.config_schema import ExperimentConfig, PROJECT_ROOT


def _build_args(config: ExperimentConfig, resume: bool, acceptance: bool = False,
                smoke: bool = False):
    from entropy_replay.common.runtime import training_args
    args = training_args(config, "stage2", "G2", resume)
    args.g2_acceptance_mode = bool(acceptance)
    args.g2_smoke_mode = bool(smoke)
    if acceptance:
        settings = config.g2["acceptance"]
        args.run_dir = config.paths["g2_acceptance_run_dir"]
        args.steps = int(settings["steps"])
        args.save_freq = int(settings["save_freq"])
        args.val_before_train = bool(settings["run_validation"])
        args.test_freq = (config.stage2_shared["test_freq"]
                          if settings["run_validation"] else 0)
    elif smoke:
        settings = config.g2["smoke"]
        args.run_dir = config.paths["g2_smoke_run_dir"]
        args.train_file = config.paths["g2_smoke_train_file"]
        args.train_batch_size = int(settings["train_batch_size"])
        args.steps = int(settings["steps"])
        args.save_freq = int(settings["save_freq"])
        args.val_before_train = bool(settings["run_validation"])
        args.test_freq = (config.stage2_shared["test_freq"]
                          if settings["run_validation"] else 0)
        args.wandb_mode = str(settings["wandb_mode"])
    else:
        args.run_dir = config.paths["g2_run_dir"]
    return args


def _validate_g2_args(args) -> None:
    from entropy_replay.common.verl_adapter import validate_args
    validate_args(args)
    if args.phase != "stage2" or args.experiment_group != "G2":
        raise ValueError("G2 validator收到了非G2运行")
    if args.mode != "none" or args.pool_dir is not None or args.alpha != 0:
        raise ValueError("Prefix-Guided Recovery不得接入旧replay配置")


def _preflight(config: ExperimentConfig, args, resume: bool, acceptance: bool,
               smoke: bool = False) -> dict:
    from entropy_replay.common.runtime import _validate_paths
    from entropy_replay.common.verl_adapter import override_mapping
    _validate_g2_args(args)
    _validate_paths(args)
    guided_n = config.g2["guided_rollout_n"] or config.stage2_shared["rollout_n"]
    from entropy_replay.stage2.g2_acceptance import acceptance_identity, receipt_status
    prerequisite = {"passed": True}
    if acceptance:
        try:
            acceptance_identity(config)
        except (FileNotFoundError, ValueError, json.JSONDecodeError) as error:
            prerequisite = {"passed": False, "reason": str(error)}
    if smoke:
        try:
            from entropy_replay.fingerprint import file_sha256, model_identity
            from entropy_replay.stage2.g2_online import PrefixHistoryIndex
            PrefixHistoryIndex(
                config.paths["g2_smoke_history_pool_dir"],
                expected_stage_model=model_identity(config.paths["stage2_input_model"]),
                expected_train_sha256=file_sha256(args.train_file))
        except (FileNotFoundError, ValueError, json.JSONDecodeError) as error:
            prerequisite = {"passed": False, "reason": str(error)}
    gate = receipt_status(config) if not (acceptance or smoke) else {
        "passed": False, "receipt": config.paths["g2_acceptance_receipt"],
        "reason": ("smoke run never issues a formal receipt" if smoke else
                   "acceptance run will issue this receipt only after all checks pass"),
    }
    history_pool = (config.paths["g2_smoke_history_pool_dir"] if smoke
                    else config.paths["g2_history_pool_dir"])
    return {
        "preflight": "passed", "task": "stage2", "group": "G2",
        "method": config.g2["method"], "implemented": config.g2["implemented"],
        "implementation_phase": config.g2["implementation_phase"],
        "acceptance_mode": acceptance,
        "smoke_mode": smoke,
        "training_ready": bool(prerequisite["passed"] and (acceptance or smoke or gate["passed"])),
        "model": str(args.stage1_model), "run_dir": str(args.run_dir), "resume": resume,
        "history_pool": history_pool or None,
        "guided_rollout_n": guided_n,
        "method_config": deepcopy(config.g2),
        "verl_overrides": override_mapping(args, args.stage1_model),
        "acceptance_gate": gate,
        "acceptance_prerequisites": prerequisite,
        "safety_status": (("minimal_smoke_ready" if prerequisite["passed"]
                           else "minimal_smoke_blocked_by_prerequisite") if smoke else
                          (("phase5_acceptance_run_ready" if prerequisite["passed"]
                           else "phase5_acceptance_blocked_by_prerequisite") if acceptance else
                          ("phase5_gpu_accepted" if gate["passed"] else
                           "phase5_code_complete_waiting_for_gpu_acceptance"))),
    }


class G2TaskRunner:
    """阶段3装配：显式接收根配置，避免把方法参数误当成Hydra字段。"""

    def __init__(self, method_config, history_pool_dir, expected_stage_model,
                 expected_train_sha256):
        self.method_config = dict(method_config)
        self.history_pool_dir = str(history_pool_dir)
        self.expected_stage_model = expected_stage_model
        self.expected_train_sha256 = str(expected_train_sha256)

    def run(self, config):
        import random
        import numpy as np
        import ray
        import torch
        from verl.single_controller.ray import RayWorkerGroup
        from verl.trainer.l2s_stage2 import L2SRewardManager, create_rl_dataset, create_rl_sampler
        from verl.trainer.ppo.ray_trainer import ResourcePoolManager, Role
        from verl.utils import hf_processor, hf_tokenizer
        from verl.utils.dataset.rl_dataset import collate_fn
        from verl.utils.fs import copy_to_local
        from verl.workers.fsdp_workers import ActorRolloutRefWorker, CriticWorker
        from omegaconf import open_dict
        from entropy_replay.fingerprint import verify_sources
        from entropy_replay.stage2.g2_core import G2ExplicitCorrectnessReward
        from entropy_replay.stage2.g2_trainer import prefix_guided_trainer_class
        from entropy_replay.stage2.g2_worker import PrefixGuidedActorRolloutRefWorker
        from entropy_replay.train import ExternalStageTwoTaskRunner

        seed = int(config.data.seed)
        random.seed(seed)
        np.random.seed(seed % (2**32))
        torch.manual_seed(seed)
        verify_sources()
        local_path = copy_to_local(config.actor_rollout_ref.model.path,
                                   use_shm=config.actor_rollout_ref.model.get("use_shm", False))
        tokenizer = hf_tokenizer(local_path, trust_remote_code=False)
        processor = hf_processor(local_path, trust_remote_code=False, use_fast=True)
        train_dataset = create_rl_dataset(config.data.train_files, config.data, tokenizer, processor)
        val_dataset = create_rl_dataset(config.data.val_files, config.data, tokenizer, processor)
        mapping = {Role.ActorRollout: "global_pool", Role.Critic: "global_pool"}
        gpu_count = int(config.trainer.n_gpus_per_node)
        original_reward = L2SRewardManager(tokenizer)
        disabled = (float(self.method_config["suffix_grpo_weight"]) == 0.0
                    and float(self.method_config["prefix_nll_weight"]) == 0.0)
        explicit_reward = (original_reward if disabled else
                           G2ExplicitCorrectnessReward(original_reward, tokenizer))
        observed_reward = ExternalStageTwoTaskRunner.observed_reward(
            explicit_reward, local_path, tokenizer, config)
        Trainer = prefix_guided_trainer_class()
        actor_cls = (ActorRolloutRefWorker if disabled else
                     PrefixGuidedActorRolloutRefWorker)
        if not disabled:
            with open_dict(config.actor_rollout_ref.actor):
                config.actor_rollout_ref.actor.g2 = self.method_config
        trainer = Trainer(
            config=config, tokenizer=tokenizer, processor=processor,
            role_worker_mapping={Role.ActorRollout: ray.remote(actor_cls),
                                 Role.Critic: ray.remote(CriticWorker)},
            resource_pool_manager=ResourcePoolManager({"global_pool": [gpu_count]}, mapping),
            ray_worker_group_cls=RayWorkerGroup, reward_fn=observed_reward,
            val_reward_fn=L2SRewardManager(tokenizer), train_dataset=train_dataset,
            val_dataset=val_dataset, collate_fn=collate_fn,
            train_sampler=create_rl_sampler(config.data, train_dataset),
            device_name=config.trainer.device, g2_config=self.method_config,
            history_pool_dir=self.history_pool_dir,
            expected_stage_model=self.expected_stage_model,
            expected_train_sha256=self.expected_train_sha256)
        trainer.init_workers()
        trainer.fit()


def run(config: ExperimentConfig, preflight: bool = False, resume: bool = False,
        acceptance: bool = False, smoke: bool = False) -> int:
    from .common import validate_shared
    validate_shared(config)
    if acceptance and smoke:
        raise ValueError("G2 --acceptance与--smoke不能同时启用")
    args = _build_args(config, resume, acceptance, smoke)
    if preflight:
        print(json.dumps(_preflight(config, args, resume, acceptance, smoke), ensure_ascii=False, indent=2,
                         sort_keys=True))
        return 0
    _validate_g2_args(args)
    if not config.g2["implemented"]:
        raise NotImplementedError(
            "G2 Prefix-Guided Recovery代码尚未完成，未创建任何训练运行。")
    if acceptance and config.g2["acceptance"]["require_online_wandb"]:
        if args.wandb_mode != "online":
            raise ValueError("G2阶段5验收要求RUNTIME.wandb_mode='online'")
    if acceptance:
        # 在连接W&B、等待GPU和创建运行目录前核验模型、数据与签名历史池。
        from entropy_replay.stage2.g2_acceptance import acceptance_identity
        acceptance_identity(config)
    elif smoke:
        # 在W&B、GPU和Ray初始化之前完成最小池的签名、模型和训练数据身份核验。
        from entropy_replay.fingerprint import file_sha256, model_identity
        from entropy_replay.stage2.g2_online import PrefixHistoryIndex
        PrefixHistoryIndex(
            config.paths["g2_smoke_history_pool_dir"],
            expected_stage_model=model_identity(config.paths["stage2_input_model"]),
            expected_train_sha256=file_sha256(args.train_file))
    elif not smoke:
        from entropy_replay.stage2.g2_acceptance import verify_acceptance_receipt
        verify_acceptance_receipt(config)
    from entropy_replay.tracking import require_tracking_runtime
    require_tracking_runtime(args, probe=True)
    args.tracking_probe_complete = True
    os.environ["GPU_MEMORY_THRESHOLD_MIB"] = str(config.runtime["gpu_memory_threshold_mib"])
    os.environ["GPU_POLL_SECONDS"] = str(config.runtime["gpu_poll_seconds"])
    from entropy_replay.resources import gpu_lease
    from entropy_replay.train import run_main
    args.g2_method_config = deepcopy(config.g2)
    history_pool = (config.paths["g2_smoke_history_pool_dir"] if smoke
                    else config.paths["g2_history_pool_dir"])
    args.g2_history_pool_dir = history_pool
    with gpu_lease(config.runtime["gpu_ids"]):
        from entropy_replay.fingerprint import file_sha256, model_identity
        run_main(
            args, stage2_runner_cls=G2TaskRunner,
            stage2_runner_kwargs={
                "method_config": deepcopy(config.g2),
                "history_pool_dir": history_pool,
                "expected_stage_model": model_identity(config.paths["stage2_input_model"]),
                "expected_train_sha256": file_sha256(args.train_file),
            },
            args_validator=_validate_g2_args)
        if (not acceptance and not smoke and config.runtime["export_hf_after_training"]
                and config.paths["g2_export_dir"]):
            from entropy_replay.common.export import export_hf
            export_hf(PROJECT_ROOT, args.run_dir, args.steps, config.paths["g2_export_dir"])
    if acceptance:
        from entropy_replay.stage2.g2_acceptance import issue_acceptance_receipt
        receipt = issue_acceptance_receipt(config)
        print(json.dumps({
            "g2_phase5_acceptance": "passed",
            "receipt": config.paths["g2_acceptance_receipt"],
            "fingerprint": receipt["fingerprint"],
            "resume_observed": receipt["audit"]["resume_observed"],
        }, ensure_ascii=False, indent=2, sort_keys=True))
    elif smoke:
        print(json.dumps({
            "g2_minimal_smoke": "completed",
            "run_dir": config.paths["g2_smoke_run_dir"],
            "formal_acceptance_receipt_issued": False,
        }, ensure_ascii=False, indent=2, sort_keys=True))
    return 0
