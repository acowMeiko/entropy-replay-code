"""新入口的只读预检与训练运行装配。"""
from __future__ import annotations

from argparse import Namespace
import json
import os
from pathlib import Path

from .config_schema import ExperimentConfig, PROJECT_ROOT
from .observations import ObservationContract
from .verl_adapter import override_mapping, validate_args


REFERENCE_STAGE2_DIFFERENCES = {
    "rollout_n": {"verl_original": 4, "G1": 8},
    "temperature": {"verl_original": 1.0, "G1": 1.2},
    "prompt_length": {"verl_original": 1024, "G1": 1536},
    "response_length": {"verl_original": 4096, "G1": 8192},
    "total_steps": {"verl_original": 800, "G1": 400},
    "ppo_micro_batch_size": {"verl_original": 4, "G1": 4},
}


def training_args(config: ExperimentConfig, phase: str, group: str | None, resume: bool) -> Namespace:
    values = config.stage1 if phase == "stage1" else config.stage2_shared
    runtime, paths = config.runtime, config.paths
    gpu_ids = runtime["gpu_ids"].split(",")
    model = paths["base_model"] if phase == "stage1" else paths["stage2_input_model"]
    run_dir = paths["stage1_run_dir"] if phase == "stage1" else paths["g1_run_dir"]
    fields = dict(values)
    fields.update({
        "phase": phase, "mode": "none", "experiment_group": group or "stage1",
        "hardware_profile": runtime["hardware_profile"], "num_gpus": len(gpu_ids),
        "model_path": model if phase == "stage1" else None,
        "stage1_model": model if phase == "stage2" else None,
        "train_file": paths["train_file"], "val_file": list(paths["validation_files"]),
        "pool_dir": None, "run_dir": run_dir, "seed": runtime["seed"],
        "steps": values["total_steps"], "alpha": 0.0, "replay_count": 1,
        "short_fraction": 0.25, "replay_token_policy": "full",
        "replay_direction_eps": 0.0, "resume": resume, "preflight": False,
        "verify_existing": False, "ray_num_cpus": runtime["ray_num_cpus"],
        "nnodes": runtime["nnodes"],
        "wandb_mode": runtime["wandb_mode"], "wandb_project": runtime["wandb_project"],
        "wandb_entity": runtime["wandb_entity"], "wandb_group": runtime["wandb_group"],
        "terminal_progress": runtime["terminal_progress"],
    })
    return Namespace(**fields)


def _validate_paths(args: Namespace) -> None:
    model = Path(args.model_path or args.stage1_model).expanduser().resolve()
    if not model.is_dir() or not (model / "config.json").is_file():
        raise FileNotFoundError(f"缺少有效 HF 模型目录：{model}")
    train = Path(args.train_file).expanduser().resolve()
    validations = [Path(value).expanduser().resolve() for value in args.val_file]
    if not train.is_file() or train.suffix != ".parquet":
        raise FileNotFoundError(f"缺少训练 parquet：{train}")
    if any(not path.is_file() or path.suffix != ".parquet" for path in validations):
        raise FileNotFoundError(f"缺少验证 parquet：{validations}")
    run = Path(args.run_dir).expanduser().resolve()
    for protected in (PROJECT_ROOT / "verl", Path("/home/czhu/workplace/verl-train-main")):
        protected = protected.resolve()
        if run == protected or run.is_relative_to(protected):
            raise ValueError(f"输出目录不能位于只读 Verl 目录内：{run}")


def training_plan(config: ExperimentConfig, args: Namespace) -> dict:
    validate_args(args)
    _validate_paths(args)
    model = args.model_path or args.stage1_model
    contract = ObservationContract(args.train_batch_size, args.rollout_n)
    result = {
        "preflight": "passed", "task": args.phase,
        "group": args.experiment_group, "model": str(Path(model).resolve()),
        "run_dir": str(Path(args.run_dir).resolve()), "resume": args.resume,
        "observation_contract": contract.resolved(),
        "verl_overrides": override_mapping(args, model),
    }
    if args.phase == "stage1":
        result["stage1_training_observation"] = {
            "enabled": args.observation["enabled"],
            "wandb_mode": args.wandb_mode,
            "rows_per_step": contract.rows_per_step,
            "group_size": args.rollout_n,
            "local_metrics": str(Path(args.run_dir).resolve() / "training_metrics.jsonl"),
            "local_rollouts": str(Path(args.run_dir).resolve() / "online_rollouts"),
            "full_payload_policy": "first_step+checkpoint_steps+final_step",
            "entropy_position_bins": args.observation["entropy_position_bins"],
        }
    if args.experiment_group == "G1":
        result["reference_differences"] = REFERENCE_STAGE2_DIFFERENCES
        result["scientific_invariants"] = {
            "method": "vanilla_grpo", "replay_enabled": False,
            "adv_isreward": False, "use_kl_loss": False,
            "use_kl_in_reward": False, "entropy_coeff": 0.0,
        }
    return result


def run_training(config: ExperimentConfig, phase: str, group: str | None,
                 preflight: bool, resume: bool) -> int:
    args = training_args(config, phase, group, resume)
    plan = training_plan(config, args)
    if preflight:
        print(json.dumps(plan, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    # 在线 W&B 在等待/占用 GPU 前检查；失败时不创建运行目录，也不启动 Ray。
    from entropy_replay.tracking import require_tracking_runtime
    require_tracking_runtime(args, probe=True)
    args.tracking_probe_complete = True
    os.environ["GPU_MEMORY_THRESHOLD_MIB"] = str(config.runtime["gpu_memory_threshold_mib"])
    os.environ["GPU_POLL_SECONDS"] = str(config.runtime["gpu_poll_seconds"])
    from entropy_replay.resources import gpu_lease
    from entropy_replay.train import run_main
    with gpu_lease(config.runtime["gpu_ids"]):
        run_main(args)
        if config.runtime["export_hf_after_training"]:
            from .export import export_hf
            target = (config.paths["stage1_export_dir"] if phase == "stage1"
                      else config.paths["g1_export_dir"])
            export_hf(PROJECT_ROOT, args.run_dir, args.steps, target)
    return 0
