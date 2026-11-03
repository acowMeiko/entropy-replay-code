"""Original-stage or replay-stage entry point. --help never imports GPU packages."""
# 【训练入口】参数解析→只读预检→Hydra配置→运行身份→Ray→阶段一原接口或阶段二原训练器；回放组才替换外部Worker。
# 【2026-10-11修改】前四卡锁、严格恢复、完整步骤本地记录、奖励观测；保留原训练循环。见ENTROPY_STAGE2_PIPELINE_GUIDE.md。
from __future__ import annotations

import argparse
import copy
import importlib.metadata
import json
import os
import random
import sys
import traceback
from pathlib import Path

from .config import DEFAULT_SAVE_FREQ, MODES, profile_overrides, validate_args
from .fingerprint import PROJECT_ROOT, digest, experiment_sources, file_sha256, model_identity, read_signed, signed, verify_sources, write_json_new
from .tracking import (add_tracking_arguments, driver_log, ray_logging_environment,
                       configure_environment,
                       require_tracking_runtime, tracking_banner, tracking_options,
                       tracking_record, terminal_enabled)


def parser():
    p = argparse.ArgumentParser(description="External replay training; never edit verl files")
    p.add_argument("--phase", choices=("stage1", "stage2"), default="stage2")
    p.add_argument("--mode", choices=MODES, default="none")
    p.add_argument("--hardware-profile", choices=("a6000", "h100-four"), default="a6000",
                   help="Required GPU family; h100-four kept as a compatible profile name")
    p.add_argument("--num-gpus", type=int, choices=(1, 2, 4), default=4,
                   help="TP=SP=FSDP=N, DP=1; only N=4 is GPU-validated")
    p.add_argument("--model-path", help="Existing base HF model for stage1 only")
    p.add_argument("--stage1-model", help="Existing merged stage-one HF model for stage2")
    p.add_argument("--train-file", required=True)
    p.add_argument("--val-file", action="append", help="Repeat for multiple prepared benchmark parquet files")
    p.add_argument("--pool-dir")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--seed", type=int, default=20261007)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--save-freq", type=int, default=DEFAULT_SAVE_FREQ,
                   help="Save a checkpoint every N training steps (default: 20)")
    p.add_argument("--test-freq", type=int, default=50)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--replay-count", type=int, default=8)
    p.add_argument("--short-fraction", type=float, default=0.25)
    p.add_argument("--replay-token-policy", choices=("full", "entropy_direction", "random_matched", "strength_matched"),
                   default="full", help="外部监督回放token策略；默认保持旧行为")
    p.add_argument("--replay-direction-eps", type=float, default=1e-6)
    p.add_argument("--entropy-coeff", type=float, default=0., help="G3简单熵对照，主方法保持0")
    p.add_argument("--actor-token-budget", type=int, default=9216)
    p.add_argument("--prompt-length", type=int, choices=(1024, 1536), default=1024,
                   help="阶段二可显式提高到1536；配合--actor-token-budget 9728，新目录启动")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--preflight", action="store_true", help="Read-only; does not start Ray or create a run")
    p.add_argument("--verify-existing", action="store_true", help="与--preflight合用，校验已完成运行身份")
    add_tracking_arguments(p)
    return p


def resolved_config(args, model_path, replay):
    # 【参数覆盖】读本目录verl的ppo_trainer配置，再叠加config.py覆盖项。
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf, open_dict

    with initialize_config_dir(version_base=None,
                               config_dir=str(PROJECT_ROOT / "verl/verl/trainer/config")):
        cfg = compose(config_name="ppo_trainer", overrides=profile_overrides(args, model_path))
    if replay:
        with open_dict(cfg.actor_rollout_ref.actor):
            cfg.actor_rollout_ref.actor.replay = replay
    OmegaConf.resolve(cfg)
    return cfg


def input_preflight(args, *, args_validator=None, replay_extra=None):
    (args_validator or validate_args)(args)
    tracking_options(args)
    require_tracking_runtime(args, probe=False)
    source_hashes = verify_sources()
    model = Path(args.model_path if args.phase == "stage1" else args.stage1_model).expanduser().resolve(strict=True)
    train = Path(args.train_file).expanduser().resolve(strict=True)
    val_names = args.val_file or [str(PROJECT_ROOT / "data/deepscaler/aime24.parquet")]
    if isinstance(val_names, str):
        val_names = [val_names]
    vals = [Path(v).expanduser().resolve(strict=True) for v in val_names]
    if train.suffix != ".parquet" or any(v.suffix != ".parquet" for v in vals):
        raise ValueError("Training and validation must be local parquet files")
    if len(set(vals)) != len(vals):
        raise ValueError("Duplicate validation file")
    if len(vals) > 1:
        import pyarrow.parquet as pq
        sources = set()
        for val in vals:
            tags = set(pq.read_table(val, columns=["data_source"])["data_source"].to_pylist())
            if len(tags) != 1 or not next(iter(tags)) or sources & tags:
                raise ValueError("Multiple validation sets require distinct non-empty data_source labels; "
                                 "use prepare_entropy_replay_eval.py")
            sources.update(tags)
    args.train_file = str(train)
    args.val_file = str(vals[0]) if len(vals) == 1 else [str(v) for v in vals]
    run = Path(args.run_dir).expanduser().resolve()
    outputs = (PROJECT_ROOT / "outputs/entropy_replay").resolve()
    if not run.is_relative_to(outputs) or run == outputs:
        raise ValueError("Choose a fresh run directory below outputs/entropy_replay")
    identity = model_identity(model)
    train_sha = file_sha256(train)
    replay = None
    if args.phase == "stage2" and args.mode != "none" and args.alpha > 0:
        # 历史回放模块只在旧回放命令真正请求时加载；新 G1 永远不会走到这里。
        from .buffer import ReplayBuffer
        pool = ReplayBuffer(args.pool_dir, identity, train_sha)
        if pool.manifest.get("labels_reverified") is not True:
            raise ValueError("Use the CLI builder to reverify labels with the original grader")
        if pool.manifest["rollout_parameters"]["prompt_length"] != 1024:
            raise ValueError("Require the original fixed-pool collection protocol: prompt1024")
        if pool.manifest["rollout_parameters"]["response_length"] != 8192:
            raise ValueError("Pool must use the declared 8192-token protocol")
        if pool.manifest["short_fraction"] != args.short_fraction:
            raise ValueError("Pool and run short fraction differ")
        replay = {
            "mode": args.mode, "alpha": args.alpha, "count": args.replay_count,
            "short_fraction": args.short_fraction, "seed": args.seed,
            "pool_dir": str(Path(args.pool_dir).resolve()),
            "pool_fingerprint": pool.manifest["fingerprint"],
            "expected_model": identity, "training_sha256": train_sha,
            "metrics_path": str(run / "replay_metrics.jsonl"),
            "token_policy": args.replay_token_policy,
            "direction_eps": args.replay_direction_eps,
            "algorithm_version": "edcr-local-logit-v1" if args.replay_token_policy != "full" else "full-response-nll-v1",
        }
        if args.prompt_length != 1024:
            # 【上下文来源】在线允许更长输入；回放仍用池中原token，不补齐/重写旧回答。
            # 这些差异写入运行配置和身份；不修改池清单，不允许旧checkpoint直接续训。
            replay.update({"prompt_context_policy": "stored-collection-context-v1",
                           "collection_prompt_limit": 1024,
                           "online_prompt_limit": args.prompt_length})
        pool.close()
    if replay_extra is not None:
        if replay is None:
            raise ValueError("replay_extra 只能扩展已通过身份校验的回放配置")
        overlap = set(replay) & set(replay_extra)
        if overlap:
            raise ValueError(f"replay_extra 不能覆盖公共回放字段：{sorted(overlap)}")
        replay.update(copy.deepcopy(replay_extra))
    cfg = resolved_config(args, model, replay)
    from omegaconf import OmegaConf
    versions = {}
    for package in ("torch", "ray", "vllm", "transformers", "flash-attn",
                    "pyarrow", "hydra-core", "omegaconf", "tensordict", "tqdm"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    if any(v is None for v in versions.values()):
        raise ValueError(f"Required runtime packages missing: {versions}")
    if args.wandb_mode != "disabled":
        versions["wandb"] = importlib.metadata.version("wandb")
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != args.num_gpus:
        raise ValueError(f"Expose exactly {args.num_gpus} CUDA GPUs before training")
    devices = [{"name": torch.cuda.get_device_name(i),
                "memory_bytes": torch.cuda.get_device_properties(i).total_memory}
               for i in range(args.num_gpus)]
    expected_name = "A6000" if args.hardware_profile == "a6000" else "H100"
    for device in devices:
        if expected_name not in device["name"]:
            raise ValueError(f"Hardware profile requires {args.num_gpus} {expected_name} GPUs")
    model_config = json.loads((model / "config.json").read_text("utf-8"))
    attention_heads = model_config.get("num_attention_heads")
    if not isinstance(attention_heads, int) or attention_heads % args.num_gpus:
        raise ValueError("Model attention heads must be divisible by TP/SP GPU count")
    external_sources = experiment_sources()
    tokenizer_sha256 = {
        name: value for name, value in identity["model_metadata_sha256"].items()
        if ("tokenizer" in name or name.startswith("vocab")
            or name in {"special_tokens_map.json", "added_tokens.json"})
    }
    if not tokenizer_sha256:
        raise ValueError("模型身份中没有可核验的 tokenizer 元数据")
    data = {
        "schema_version": 1, "phase": args.phase,
        "experiment_group": getattr(args, "experiment_group", args.phase),
        "mode": args.mode if replay else "none",
        "seed": args.seed, "model_identity": identity,
        "train_sha256": train_sha,
        "val_sha256": file_sha256(vals[0]) if len(vals) == 1 else {str(v): file_sha256(v) for v in vals},
        "pool_fingerprint": replay["pool_fingerprint"] if replay else None,
        "tokenizer_sha256": tokenizer_sha256,
        "reward_source_sha256": {
            name: value for name, value in external_sources.items()
            if name.startswith("deepscaler/rewards/")
        },
        "source_sha256": source_hashes,
        "external_and_grading_source_sha256": external_sources,
        "source_tree_fingerprint": digest(external_sources),
        "hardware_profile": args.hardware_profile, "versions": versions, "devices": devices,
        "tracking_options": tracking_options(args),
        "resolved_config": OmegaConf.to_container(cfg, resolve=True),
    }
    # W&B 身份在签名 manifest 前确定，使训练结果无需依赖可变的外部页面才能追溯。
    args.wandb_run_id = digest({
        "run_dir": str(run), "phase": args.phase, "seed": args.seed,
        "model_identity": identity, "resolved_config": data["resolved_config"],
        "source_tree_fingerprint": data["source_tree_fingerprint"],
    })[:16]
    data["wandb_run_id"] = args.wandb_run_id
    if args.phase == "stage1":
        data["stage1_observation"] = {
            "schema_version": 1,
            "rows_per_step": int(args.train_batch_size) * int(args.rollout_n),
            "group_size": int(args.rollout_n),
            "rollout_fields": [
                "step", "question_key", "question_group_id", "sample_id",
                "response_hash", "is_correct", "format_valid", "raw_score",
                "stage1_shaped_reward", "response_token_length", "observed_eos",
                "at_response_limit", "possibly_truncated", "response_entropy_mean",
                "prefix_16_hash", "prefix_32_hash",
            ],
            "config": copy.deepcopy(args.observation),
        }
    if getattr(args, "experiment_group", None) == "G1":
        from .common.runtime import REFERENCE_STAGE2_DIFFERENCES
        data["reference_differences"] = REFERENCE_STAGE2_DIFFERENCES
        data["scientific_invariants"] = {
            "method": "vanilla_grpo", "replay_enabled": False,
            "adv_isreward": False, "use_kl_loss": False,
            "use_kl_in_reward": False, "entropy_coeff": 0.0,
        }
    if getattr(args, "experiment_group", None) == "G2":
        method = getattr(args, "g2_method_config", None)
        history_dir = getattr(args, "g2_history_pool_dir", None)
        if not isinstance(method, dict) or not history_dir:
            raise ValueError("G2运行清单缺少根config方法参数或历史库路径")
        history_manifest = read_signed(Path(history_dir) / "manifest.json")
        selected = Path(history_dir) / "selected_prefixes.jsonl"
        selected_record = history_manifest.get("files", {}).get(selected.name, {})
        if not selected.is_file() or selected_record.get("sha256") != file_sha256(selected):
            raise ValueError("G2历史库selected_prefixes缺失或已改变")
        data["g2_method"] = copy.deepcopy(method)
        data["g2_history"] = {
            "directory": str(Path(history_dir).resolve()),
            "manifest_fingerprint": history_manifest["fingerprint"],
            "selected_prefixes_sha256": selected_record["sha256"],
        }
        data["g2_acceptance_mode"] = bool(getattr(args, "g2_acceptance_mode", False))
        data["g2_smoke_mode"] = bool(getattr(args, "g2_smoke_mode", False))
    return cfg, signed(data), run


class ExternalStageTwoTaskRunner:
    # 【沿用原接口】阶段二沿用原奖励和RayPPOTrainer；这里只做外部装配。
    def run(self, config):
        import numpy as np
        import ray
        import torch
        from verl.single_controller.ray import RayWorkerGroup
        from verl.trainer.l2s_stage2 import L2SRewardManager, create_rl_dataset, create_rl_sampler
        from verl.trainer.ppo.ray_trainer import RayPPOTrainer, ResourcePoolManager, Role
        from verl.utils import hf_processor, hf_tokenizer
        from verl.utils.dataset.rl_dataset import collate_fn
        from verl.utils.fs import copy_to_local
        from verl.workers.fsdp_workers import ActorRolloutRefWorker, CriticWorker

        seed = int(config.data.seed)
        random.seed(seed)
        np.random.seed(seed % (2**32))
        torch.manual_seed(seed)
        verify_sources()
        if (config.actor_rollout_ref.actor.strategy != "fsdp"
                or config.actor_rollout_ref.rollout.mode != "sync"
                or config.reward_model.enable
                or config.reward_model.launch_reward_fn_async
                or config.algorithm.use_kl_in_reward
                or config.actor_rollout_ref.actor.use_kl_loss):
            raise ValueError("Only the declared synchronous, rule-reward FSDP profile is supported")
        local_path = copy_to_local(config.actor_rollout_ref.model.path,
                                   use_shm=config.actor_rollout_ref.model.get("use_shm", False))
        tokenizer = hf_tokenizer(local_path, trust_remote_code=False)
        processor = hf_processor(local_path, trust_remote_code=False, use_fast=True)
        # 【对照边界】none保留原Worker；仅有replay配置时加载外部回放Worker。
        actor_cls = ActorRolloutRefWorker
        if config.actor_rollout_ref.actor.get("replay") is not None:
            from .worker import ReplayActorRolloutRefWorker
            actor_cls = ReplayActorRolloutRefWorker
        mapping = {Role.ActorRollout: "global_pool", Role.Critic: "global_pool"}
        gpu_count = int(config.trainer.n_gpus_per_node)
        resource = ResourcePoolManager({"global_pool": [gpu_count]}, mapping)
        workers = {Role.ActorRollout: ray.remote(actor_cls), Role.Critic: ray.remote(CriticWorker)}
        train_dataset = create_rl_dataset(config.data.train_files, config.data, tokenizer, processor)
        val_dataset = create_rl_dataset(config.data.val_files, config.data, tokenizer, processor)
        trainer = RayPPOTrainer(
            config=config, tokenizer=tokenizer, processor=processor,
            role_worker_mapping=workers, resource_pool_manager=resource,
            ray_worker_group_cls=RayWorkerGroup,
            # 【新增观测】训练奖励张量不变；验证仍用原奖励，避免字符串元数据参与聚合。
            reward_fn=self.observed_reward(L2SRewardManager(tokenizer), local_path, tokenizer, config),
            val_reward_fn=L2SRewardManager(tokenizer),
            train_dataset=train_dataset, val_dataset=val_dataset,
            collate_fn=collate_fn, train_sampler=create_rl_sampler(config.data, train_dataset),
            device_name=config.trainer.device)
        # 【进入verl训练】初始化分布式模型后，fit负责在线采样、更新、验证和保存。
        trainer.init_workers()
        from .observations import attach_entropy_observer
        attach_entropy_observer(trainer.actor_rollout_wg, int(config.actor_rollout_ref.rollout.n))
        trainer.fit()

    @staticmethod
    def observed_reward(original, model, tokenizer, config):
        from .observations import ObservedReward
        path = Path(model) / "generation_config.json"
        generation = json.loads(path.read_text()) if path.exists() else {}
        eos = generation.get("eos_token_id", tokenizer.eos_token_id)
        latest = Path(config.trainer.default_local_dir) / "latest_checkpointed_iteration.txt"
        first_step = int(latest.read_text()) + 1 if config.trainer.resume_mode == "auto" else 1
        return ObservedReward(original, eos if isinstance(eos, list) else [eos], first_step)


def validate_run_identity(run, manifest):
    existing = read_signed(Path(run) / "run_manifest.json")
    candidate = copy.deepcopy(manifest)
    # Resume mode is operational, not a change to the scientific protocol.
    for value in (existing, candidate):
        value["resolved_config"]["trainer"]["resume_mode"] = "disable"
    if digest({k: v for k, v in existing.items() if k != "fingerprint"}) != digest(
            {k: v for k, v in candidate.items() if k != "fingerprint"}):
        raise ValueError("Resume manifest/configuration differs from the original run")


def claim_run(run, manifest, resume):
    if resume:
        validate_run_identity(run, manifest)
        if not (run / "latest_checkpointed_iteration.txt").is_file():
            raise ValueError("No complete original checkpoint is available to resume")
        status_file = run / "execution_status.json"
        if status_file.exists() and json.loads(status_file.read_text("utf-8")).get("status") == "completed":
            raise ValueError("Run already completed; do not resume it for a new experiment")
        step = int((run / "latest_checkpointed_iteration.txt").read_text().strip())
        total = manifest["resolved_config"]["trainer"].get("total_training_steps")
        if step < 1 or (total is not None and step >= total):
            raise ValueError("Checkpoint already reached the requested total steps, or is invalid")
    else:
        if run.exists() and any(run.iterdir()):
            raise ValueError("Run directory is not empty; choose a new name or explicit --resume")
        run.mkdir(parents=True, exist_ok=True)
        write_json_new(run / "run_manifest.json", manifest)
        write_json_new(run / "resolved_config.json", manifest["resolved_config"])


def main(argv=None):
    args = parser().parse_args(argv)
    if args.verify_existing and not args.preflight:
        raise ValueError("--verify-existing只能用于只读预检")
    if args.num_gpus != 4:
        raise ValueError("本实验固定前四卡；其他拓扑需另行验收")
    if args.preflight:
        return run_main(args)
    from .resources import gpu_lease
    with gpu_lease():
        return run_main(args)


def run_main(args, *, stage2_runner_cls=None, stage2_runner_kwargs=None,
             args_validator=None, replay_extra=None):
    # tqdm reads environment defaults when its module is first imported.
    configure_environment(args)
    cfg, manifest, run = input_preflight(
        args, args_validator=args_validator, replay_extra=replay_extra)
    if args.preflight:
        if args.verify_existing:
            validate_run_identity(run, manifest)
        print(json.dumps({"preflight": "passed", "phase": args.phase,
                          "mode": manifest["mode"], "run": str(run),
                          "fingerprint": manifest["fingerprint"]}, indent=2))
        return
    import fcntl
    import ray
    from verl.trainer.constants_ppo import PPO_RAY_RUNTIME_ENV

    if os.environ.get("RAY_ADDRESS") or ray.is_initialized():
        raise ValueError("Use an isolated local Ray launch; do not attach to another running cluster")
    if not getattr(args, "tracking_probe_complete", False):
        require_tracking_runtime(args, probe=True)
    claim_run(run, manifest, args.resume)
    with (run / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        record = tracking_record(run, args, args.resume)
        print(tracking_banner(record), flush=True)
        print(f"Local details: {run / 'driver.log'}", flush=True)
        env = dict(PPO_RAY_RUNTIME_ENV)
        env["env_vars"] = {**env.get("env_vars", {}),
                           "PYTHONPATH": os.pathsep.join((str(PROJECT_ROOT), str(PROJECT_ROOT / "verl"))),
                           "PYTHONDONTWRITEBYTECODE": "1",
                           **ray_logging_environment(args, run, record)}
        from .costs import task_cost
        with driver_log(run / "driver.log", display=terminal_enabled(args)), \
             task_cost(run / ("task_cost_resume.jsonl" if args.resume else "task_cost.jsonl"), args.phase):
            try:
                # 初始化本地 Ray，并把同一 W&B 身份传给 Stage1/G1 的远端 TaskRunner。
                ray.init(num_cpus=cfg.ray_init.num_cpus, runtime_env=env)
                # 【阶段切换】由命令行phase决定；不会自动将stage1接到stage2。
                if args.phase == "stage1":
                    # 与 G1 相同地使用外部装配器；原 Stage1 奖励和 trainer 类保持不变。
                    from .stage1.task_runner import ExternalStageOneTaskRunner
                    runner = ray.remote(num_cpus=1)(ExternalStageOneTaskRunner).remote()
                    ray.get(runner.run.remote(cfg))
                else:
                    from .observations import record_training
                    rollout_n = int(cfg.actor_rollout_ref.rollout.n)
                    train_batch_size = int(cfg.data.train_batch_size)
                    with record_training(
                            run, args.resume, args.phase, expected_steps=args.steps,
                            expected_rows=train_batch_size * rollout_n, group_size=rollout_n):
                        runner_type = stage2_runner_cls or ExternalStageTwoTaskRunner
                        runner = ray.remote(num_cpus=1)(runner_type).remote(
                            **(stage2_runner_kwargs or {}))
                        ray.get(runner.run.remote(cfg))
                write_execution_status(run, "completed")
            except BaseException as error:
                traceback.print_exc()
                write_execution_status(run, "interrupted" if isinstance(error, KeyboardInterrupt) else "failed")
                raise
            finally:
                ray.shutdown()


def write_execution_status(run, status):
    # W&B's original Tracking destructor may finish with exit_code=0 after exceptions.
    # Actual experiment success is determined by this file and checkpoint/step checks.
    import secrets
    path = Path(run) / "execution_status.json"
    temporary = Path(run) / f".status-{secrets.token_hex(6)}.tmp"
    write_json_new(temporary, {"status": status})
    os.replace(temporary, path)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit("Interrupted; check driver.log and the last complete checkpoint.") from None
    except Exception as error:
        summary = str(error).splitlines()[0][:300] if str(error) else ""
        raise SystemExit(f"ERROR: {type(error).__name__}. {summary}\nSee run-directory/driver.log. "
                         "For W&B connectivity failures explicitly choose --wandb-mode offline.") from None
