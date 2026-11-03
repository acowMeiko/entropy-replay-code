"""加载并校验根目录唯一用户配置；不导入任何 GPU 框架。"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import importlib.util
import math
from pathlib import Path
from types import ModuleType
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SECTIONS = ("PATHS", "RUNTIME", "STAGE1", "STAGE2_SHARED", "G1", "G2", "TEST")
SIX_BENCHMARKS = ("aime24", "minerva", "math500", "gsm8k", "amc", "olympiad")


@dataclass(frozen=True)
class ExperimentConfig:
    paths: dict[str, Any]
    runtime: dict[str, Any]
    stage1: dict[str, Any]
    stage2_shared: dict[str, Any]
    g1: dict[str, Any]
    g2: dict[str, Any]
    test: dict[str, Any]

    def resolved(self) -> dict[str, Any]:
        return {
            "PATHS": deepcopy(self.paths), "RUNTIME": deepcopy(self.runtime),
            "STAGE1": deepcopy(self.stage1), "STAGE2_SHARED": deepcopy(self.stage2_shared),
            "G1": deepcopy(self.g1), "G2": deepcopy(self.g2), "TEST": deepcopy(self.test),
        }


def _load_module() -> ModuleType:
    path = PROJECT_ROOT / "config.py"
    spec = importlib.util.spec_from_file_location("_entropy_replay_user_config", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载用户配置：{path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _positive(section: dict[str, Any], *names: str) -> None:
    for name in names:
        value = section.get(name)
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"配置 {name} 必须为有限正数")


def _validate_training(name: str, values: dict[str, Any]) -> None:
    required = {
        "prompt_length", "response_length", "train_batch_size", "rollout_n", "temperature",
        "top_p", "top_k", "total_steps", "total_epochs", "save_freq", "test_freq",
        "ppo_mini_batch_size", "ppo_micro_batch_size", "ppo_epochs", "learning_rate",
        "lr_warmup_steps", "weight_decay", "actor_token_budget", "gpu_memory_utilization",
        "entropy_coeff", "use_kl_loss", "use_kl_in_reward", "adv_isreward",
        "data_prompt_key", "data_truncation", "adv_estimator", "lora_rank",
        "use_remove_padding", "gradient_checkpointing", "max_position_embeddings",
        "actor_strategy", "kl_loss_coef", "kl_reward_coef", "clip_ratio_low",
        "clip_ratio_high", "clip_ratio_c", "grad_clip", "loss_agg_mode",
        "use_dynamic_bsz", "param_offload", "optimizer_offload", "rollout_engine",
        "rollout_mode", "enable_chunked_prefill", "enforce_eager", "free_cache_engine",
        "ignore_eos", "validation_temperature", "validation_top_p", "validation_top_k",
        "validation_do_sample", "validation_n", "val_before_train", "log_val_generations",
    }
    missing = required - values.keys()
    if missing:
        raise ValueError(f"{name} 缺少配置：{sorted(missing)}")
    _positive(values, "prompt_length", "response_length", "train_batch_size", "rollout_n",
              "total_steps", "total_epochs", "save_freq", "test_freq", "ppo_mini_batch_size",
              "ppo_micro_batch_size", "ppo_epochs", "learning_rate", "actor_token_budget",
              "gpu_memory_utilization")
    if values["actor_token_budget"] < values["prompt_length"] + values["response_length"]:
        raise ValueError(f"{name}.actor_token_budget 小于 prompt+response 长度")
    if values["temperature"] < 0 or not 0 < values["top_p"] <= 1:
        raise ValueError(f"{name} 的 temperature/top_p 无效")
    if values["top_k"] != -1 and values["top_k"] < 1:
        raise ValueError(f"{name}.top_k 必须为 -1 或正整数")
    if not 0 < values["gpu_memory_utilization"] < 1:
        raise ValueError(f"{name}.gpu_memory_utilization 必须位于 (0,1)")


def validate(config: ExperimentConfig) -> None:
    paths, runtime = config.paths, config.runtime
    required_paths = {
        "base_model", "train_file", "validation_files", "stage1_run_dir", "stage1_export_dir",
        "stage2_input_model", "g1_run_dir", "g1_export_dir", "g2_history_pool_dir",
        "g2_run_dir", "g2_export_dir", "g2_acceptance_run_dir", "g2_acceptance_receipt",
        "g2_smoke_pilot_dir", "g2_smoke_root", "g2_smoke_train_file",
        "g2_smoke_history_pool_dir", "g2_smoke_run_dir",
        "test_suite_dir", "test_output_root", "test_models",
    }
    if required_paths - paths.keys():
        raise ValueError(f"PATHS 缺少配置：{sorted(required_paths - paths.keys())}")
    if not isinstance(paths["validation_files"], list) or not paths["validation_files"]:
        raise ValueError("PATHS.validation_files 必须是非空列表")
    gpu_ids = str(runtime.get("gpu_ids", "")).split(",")
    if len(gpu_ids) != 4 or len(set(gpu_ids)) != 4 or any(not item.isdigit() for item in gpu_ids):
        raise ValueError("训练配置固定需要四个互不重复的 GPU 编号")
    if runtime.get("hardware_profile") not in ("a6000", "h100-four"):
        raise ValueError("RUNTIME.hardware_profile 只能是 a6000 或 h100-four")
    if runtime.get("wandb_mode") not in ("disabled", "offline", "online"):
        raise ValueError("RUNTIME.wandb_mode 无效")
    _positive(runtime, "gpu_memory_threshold_mib", "gpu_poll_seconds", "ray_num_cpus", "nnodes")
    _validate_training("STAGE1", config.stage1)
    _validate_training("STAGE2_SHARED", config.stage2_shared)
    observation = config.stage1.get("observation")
    required_observation = {
        "enabled", "require_online_wandb", "full_payload_first_step",
        "full_payload_checkpoint_steps", "full_payload_final_step",
        "entropy_position_bins",
    }
    if not isinstance(observation, dict) or required_observation - observation.keys():
        missing = required_observation - set(observation or {})
        raise ValueError(f"STAGE1.observation 缺少配置：{sorted(missing)}")
    boolean_observation = required_observation - {"entropy_position_bins"}
    if any(not isinstance(observation[name], bool) for name in boolean_observation):
        raise ValueError("STAGE1.observation 开关必须为 bool")
    if observation["enabled"] and observation["require_online_wandb"] and runtime.get("wandb_mode") != "online":
        raise ValueError("Stage1 正式观察要求 RUNTIME.wandb_mode='online'")
    bins = observation["entropy_position_bins"]
    if (bins != [[1, 16], [17, 32], [33, 64], [65, None]]):
        raise ValueError("Stage1 熵位置分桶必须保持 1-16/17-32/33-64/65+")
    if config.stage1["adv_isreward"] is not True:
        raise ValueError("Stage1 的 adv_isreward 必须保持 True")
    if config.stage2_shared["adv_isreward"] is not False:
        raise ValueError("Stage2 的 adv_isreward 必须保持 False（标准 GRPO）")
    if config.stage1["adv_estimator"] != "grpo" or config.stage2_shared["adv_estimator"] != "grpo":
        raise ValueError("两个阶段的 adv_estimator 必须保持 grpo")
    for values, name in ((config.stage1, "Stage1"), (config.stage2_shared, "Stage2")):
        if values["use_kl_loss"] or values["use_kl_in_reward"] or values["entropy_coeff"] != 0:
            raise ValueError(f"{name} 不允许改变已冻结的 KL/entropy 科学定义")
    if config.g1 != {"method": "vanilla_grpo", "enabled": True, "replay_enabled": False}:
        raise ValueError("G1 必须是启用且无回放的 vanilla_grpo")
    required_g2 = {
        "method", "implemented", "implementation_phase", "history_rollout_schedule",
        "history_target_correct", "history_max_rollouts", "prefix_strategy",
        "require_positive_support_drop", "history_selection", "guided_rollout_n",
        "max_guided_questions", "selection_seed", "suffix_grpo_weight",
        "guided_length_bucket_size", "effective_advantage_epsilon",
        "prefix_nll_weight", "auxiliary_normalization_budget",
        "history_prompt_length", "history_response_length", "history_temperature",
        "history_top_p", "history_top_k", "history_dtype", "p4_min_step_tokens",
        "p4_max_reasoning_ratio", "teacher_force_chunk_tokens", "history_gpu_ids",
        "history_gpu_pools", "history_gpu_memory_utilization",
        "history_calibration_new_tokens", "history_worker_retry_limit",
        "history_worker_exit_grace_seconds",
        "acceptance",
        "smoke",
    }
    missing_g2 = required_g2 - config.g2.keys()
    if missing_g2:
        raise ValueError(f"G2 缺少配置：{sorted(missing_g2)}")
    if config.g2["method"] != "prefix_guided_recovery":
        raise ValueError("G2.method 必须是 prefix_guided_recovery")
    if config.g2["prefix_strategy"] != "P4-" or config.g2["require_positive_support_drop"] is not True:
        raise ValueError("G2 必须使用具有正支持下降的 P4- 前缀")
    schedule = config.g2["history_rollout_schedule"]
    if (not isinstance(schedule, list) or not schedule
            or any(not isinstance(value, int) or isinstance(value, bool) or value <= 0
                   for value in schedule)
            or schedule != sorted(set(schedule))
            or config.g2["history_max_rollouts"] != schedule[-1]):
        raise ValueError("G2 Base历史采样预算必须是严格递增累计序列，末项等于最大Rollout")
    if not 0 < config.g2["history_target_correct"] <= config.g2["history_max_rollouts"]:
        raise ValueError("G2历史目标正确数必须位于有效采样预算内")
    if config.g2["guided_rollout_n"] is not None and config.g2["guided_rollout_n"] != config.stage2_shared["rollout_n"]:
        raise ValueError("G2 guided_rollout_n 只能为None或与Stage2 rollout_n相同")
    _positive(config.g2, "max_guided_questions", "guided_length_bucket_size",
              "auxiliary_normalization_budget")
    if config.g2["guided_length_bucket_size"] > config.stage2_shared["response_length"]:
        raise ValueError("G2引导长度分桶不能大于Stage2响应长度")
    for name in ("suffix_grpo_weight", "prefix_nll_weight"):
        value = config.g2[name]
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value < 0:
            raise ValueError(f"G2.{name} 必须为有限非负数")
    epsilon = config.g2["effective_advantage_epsilon"]
    if (not isinstance(epsilon, (int, float)) or isinstance(epsilon, bool)
            or not math.isfinite(epsilon) or epsilon < 0):
        raise ValueError("G2.effective_advantage_epsilon 必须为有限非负数")
    if config.g2["auxiliary_normalization_budget"] != config.g2["max_guided_questions"]:
        raise ValueError("G2固定归一化预算必须等于每step最大引导题数")
    if config.g2["history_selection"] != "max_support_drop_then_shorter_then_response_hash":
        raise ValueError("G2多轨迹选择规则与已确认方案不一致")
    for name in ("history_prompt_length", "history_response_length", "p4_min_step_tokens",
                 "teacher_force_chunk_tokens", "history_calibration_new_tokens",
                 "history_worker_retry_limit", "history_worker_exit_grace_seconds"):
        _positive(config.g2, name)
    if (config.g2["history_prompt_length"] != config.stage2_shared["prompt_length"]
            or config.g2["history_response_length"] != config.stage2_shared["response_length"]):
        raise ValueError("G2历史库与Stage2的Prompt/Response长度必须一致")
    if (config.g2["history_temperature"] != config.stage2_shared["temperature"]
            or config.g2["history_top_p"] != config.stage2_shared["top_p"]
            or config.g2["history_top_k"] != config.stage2_shared["top_k"]):
        raise ValueError("G2历史库与Stage2的采样参数必须一致")
    if config.g2["history_dtype"] != "bfloat16":
        raise ValueError("G2历史库固定使用bfloat16")
    if not 0 < config.g2["p4_max_reasoning_ratio"] <= 0.5:
        raise ValueError("G2 P4截断必须位于安全推理前半段")
    if config.g2["history_gpu_ids"] != "0,1,2,3,5,6,7":
        raise ValueError("G2历史库固定使用GPU 0,1,2,3,5,6,7")
    declared = []
    for pool_name in ("fast", "3090"):
        pool = config.g2["history_gpu_pools"].get(pool_name, {})
        declared.extend(str(value) for value in pool.get("gpu_ids", ()))
        if not pool.get("batch_candidates") or any(
                not isinstance(value, int) or isinstance(value, bool) or value <= 0
                for value in pool["batch_candidates"]):
            raise ValueError(f"G2历史GPU池{pool_name}配置无效")
        utilization = config.g2["history_gpu_memory_utilization"].get(pool_name)
        if not isinstance(utilization, (int, float)) or not 0 < utilization < 1:
            raise ValueError(f"G2历史GPU池{pool_name}显存比例无效")
    if ",".join(declared) != config.g2["history_gpu_ids"]:
        raise ValueError("G2历史GPU池成员与history_gpu_ids不一致")
    if not isinstance(config.g2["implemented"], bool) or not isinstance(config.g2["implementation_phase"], int):
        raise ValueError("G2实施状态字段类型无效")
    acceptance = config.g2["acceptance"]
    required_acceptance = {
        "steps", "save_freq", "run_validation", "require_online_wandb",
        "require_standard_gradient", "require_suffix_gradient", "require_prefix_gradient",
    }
    if not isinstance(acceptance, dict) or required_acceptance - acceptance.keys():
        missing = required_acceptance - set(acceptance or {})
        raise ValueError(f"G2.acceptance 缺少配置：{sorted(missing)}")
    _positive(acceptance, "steps", "save_freq")
    if acceptance["steps"] < 2 or acceptance["save_freq"] != 1:
        raise ValueError("G2阶段5验收至少运行2步，并且每步保存checkpoint")
    for name in required_acceptance - {"steps", "save_freq"}:
        if not isinstance(acceptance[name], bool):
            raise ValueError(f"G2.acceptance.{name} 必须为bool")
    smoke = config.g2["smoke"]
    required_smoke = {
        "minimum_history_questions", "maximum_history_questions", "control_questions",
        "train_batch_size", "steps", "save_freq", "run_validation", "wandb_mode",
    }
    if not isinstance(smoke, dict) or required_smoke - smoke.keys():
        raise ValueError(f"G2.smoke 缺少配置：{sorted(required_smoke - set(smoke or {}))}")
    _positive(smoke, "minimum_history_questions", "maximum_history_questions",
              "control_questions", "train_batch_size", "steps", "save_freq")
    if not 30 <= smoke["minimum_history_questions"] <= smoke["maximum_history_questions"] <= 50:
        raise ValueError("G2最小验证历史题数必须位于30至50之间")
    if smoke["steps"] != 2 or smoke["save_freq"] != 1:
        raise ValueError("G2最小验证固定运行2步并逐步保存checkpoint")
    if not isinstance(smoke["run_validation"], bool):
        raise ValueError("G2.smoke.run_validation 必须为bool")
    if smoke["wandb_mode"] not in ("disabled", "offline", "online"):
        raise ValueError("G2.smoke.wandb_mode 无效")
    if config.g2["implemented"] is not True or config.g2["implementation_phase"] != 5:
        raise ValueError("当前G2代码状态必须标记为已完成阶段5")
    if tuple(config.test.get("benchmarks", ())) != SIX_BENCHMARKS:
        raise ValueError("TEST.benchmarks 必须按固定顺序包含六个正式数据集")
    if config.test.get("subset") not in ("smoke", "full"):
        raise ValueError("TEST.subset 只能是 smoke 或 full")
    _positive(config.test, "smoke_questions_per_benchmark", "samples_per_question", "batch_size", "prompt_length",
              "response_length", "gpu_memory_utilization", "ray_num_cpus", "report_every",
              "refresh_seconds", "gpu_poll_seconds")
    if config.test["temperature"] < 0 or not 0 < config.test["top_p"] <= 1:
        raise ValueError("TEST 的 temperature/top_p 无效")
    if not 0 < config.test["gpu_memory_utilization"] < 1:
        raise ValueError("TEST.gpu_memory_utilization 必须位于 (0,1)")


def load_config() -> ExperimentConfig:
    module = _load_module()
    missing = [name for name in SECTIONS if not isinstance(getattr(module, name, None), dict)]
    if missing:
        raise ValueError(f"根 config.py 缺少字典配置：{missing}")
    config = ExperimentConfig(
        paths=deepcopy(module.PATHS), runtime=deepcopy(module.RUNTIME),
        stage1=deepcopy(module.STAGE1), stage2_shared=deepcopy(module.STAGE2_SHARED),
        g1=deepcopy(module.G1), g2=deepcopy(module.G2), test=deepcopy(module.TEST),
    )
    validate(config)
    return config
