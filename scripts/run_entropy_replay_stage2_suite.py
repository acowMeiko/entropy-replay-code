#!/usr/bin/env python3
# 【三组训练调度】按none、short_correct、random_correct逐组预检并训练；失败即停止。
# 【2026-10-11修改】支持先独立复现none和严格恢复；全链路采样/评测/报告用run_entropy_replay_pipeline.py。
"""Preflight and train three stage-two controls sequentially; no GPU imports here."""
from __future__ import annotations

import os
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from entropy_replay.config import MODES, validate_args
from entropy_replay.train import parser as training_parser
from entropy_replay.fingerprint import signed, read_signed, write_json_new, experiment_sources, model_identity, file_sha256


def parser():
    p = training_parser()
    p.description = "三组按none/short_correct/random_correct顺序执行；每组启动前预检"
    p.allow_abbrev = False
    p.add_argument("--gpus", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3"))
    p.add_argument("--gpu-memory-threshold", type=int,
                   default=int(os.environ.get("GPU_MEMORY_THRESHOLD_MIB", "1500")))
    p.add_argument("--gpu-poll-seconds", type=int,
                   default=int(os.environ.get("GPU_POLL_SECONDS", "100")))
    p.add_argument("--no-wait", action="store_true")
    p.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES),
                   help="--modes none可立即复现，不要求回放池")
    return p


def validate_suite(args):
    if args.phase != "stage2" or args.mode != "none":
        raise ValueError("This entry fixes stage2 and all three modes; do not choose another phase/mode")
    if not re.fullmatch(r"(?:0|[1-9][0-9]*)(?:,(?:0|[1-9][0-9]*))*", args.gpus):
        raise ValueError("Use canonical comma-separated physical GPU indices")
    ids = args.gpus.split(",")
    if args.gpus != "0,1,2,3":
        raise ValueError("本实验只允许GPU 0,1,2,3")
    args.num_gpus = len(ids)
    validate_args(args)
    if len(set(args.modes)) != len(args.modes) or args.modes != [m for m in MODES if m in args.modes]:
        raise ValueError("模式须唯一并遵循none/short_correct/random_correct顺序")
    # 回放池在该组真正启动前验证；none不依赖其存在。
    if any(m != "none" for m in args.modes) and (not args.pool_dir or args.alpha <= 0):
        raise ValueError("回放组需要声明pool路径和正alpha；路径可在基线之后准备")
    if args.gpu_memory_threshold < 1 or args.gpu_poll_seconds < 1:
        raise ValueError("GPU threshold and polling interval must be positive")
    # config.py始终启用verl原console日志并捕获到driver.log；关闭网页/终端仍保留本地指标。
    suite = Path(args.run_dir).expanduser().resolve()
    allowed = (ROOT / "outputs/entropy_replay").resolve()
    if suite == allowed or not suite.is_relative_to(allowed):
        raise ValueError("Choose a suite directory below outputs/entropy_replay")
    if not args.resume and suite.exists() and (not suite.is_dir() or any(suite.iterdir())):
        raise ValueError("Suite directory is not empty; no existing runs are overwritten or restarted")
    args.run_dir = str(suite)
    args.wandb_group = args.wandb_group or f"stage2-{suite.name}-seed{args.seed}"
    return suite


def command(args, mode, preflight=False, resume=False):
    result = ["bash", str(ROOT / "scripts/run_entropy_train.sh"), "--stage", "stage2",
              "--gpus", args.gpus, "--gpu-memory-threshold", str(args.gpu_memory_threshold),
              "--gpu-poll-seconds", str(args.gpu_poll_seconds), "--mode", mode,
              "--run-dir", str(Path(args.run_dir) / mode)]
    # Keep the scientific protocol, initialization and logging identical across modes.
    for name in ("stage1_model", "train_file", "hardware_profile", "seed", "steps",
                 "save_freq", "test_freq", "alpha", "replay_count", "short_fraction",
                 "actor_token_budget", "wandb_mode", "wandb_project", "wandb_entity",
                 "wandb_group", "terminal_progress", "replay_token_policy",
                 "replay_direction_eps", "entropy_coeff"):
        value = getattr(args, name, None)
        if value is not None:
            result += ["--" + name.replace("_", "-"), str(value)]
    vals = args.val_file or []
    for val in ([vals] if isinstance(vals, str) else vals):
        result += ["--val-file", val]
    if mode != "none":
        result += ["--pool-dir", args.pool_dir]
    if preflight:
        result += ["--preflight"]
    elif resume:
        result += ["--resume"]
    elif args.no_wait:
        result += ["--no-wait"]
    return result


def main(argv=None):
    values = list(sys.argv[1:] if argv is None else argv)
    if any(value.split("=", 1)[0] == "--num-gpus" for value in values):
        raise ValueError("GPU count is derived from --gpus; do not pass --num-gpus")
    args = parser().parse_args(values)
    validate_suite(args)
    print(f"Stage2 controls: {', '.join(args.modes)}; {args.steps} steps EACH; sequential execution", flush=True)
    print(f"Shared stage1 model: {args.stage1_model}; W&B group: {args.wandb_group}", flush=True)
    print("Metrics: critic/rewards/mean = online accuracy (0..1); response_length/mean = tokens", flush=True)
    descriptor = signed({"arguments": {k: v for k, v in vars(args).items()
                                      if k not in ("resume", "preflight", "no_wait")},
                         "sources": experiment_sources(),
                         "model": model_identity(args.stage1_model),
                         "train_sha256": file_sha256(args.train_file)})
    manifest_path = Path(args.run_dir) / "stage2_suite_manifest.json"
    if args.resume and read_signed(manifest_path) != descriptor:
        raise ValueError("调度恢复配置/源码/数据/模型变化，拒绝继续")
    claimed = args.resume
    for mode in args.modes:
        print(f"Preflight: {mode}", flush=True)
        subprocess.run(command(args, mode, preflight=True), cwd=ROOT, check=True)
        if args.preflight:
            continue
        if not claimed:
            Path(args.run_dir).mkdir(parents=True, exist_ok=True)
            write_json_new(manifest_path, descriptor)
            claimed = True
        directory = Path(args.run_dir) / mode
        status = directory / "execution_status.json"
        if args.resume and status.exists() and json.loads(status.read_text()).get("status") == "completed":
            subprocess.run([*command(args, mode, preflight=True), "--verify-existing"], cwd=ROOT, check=True)
            if int((directory / "latest_checkpointed_iteration.txt").read_text()) != args.steps:
                raise ValueError("已完成组checkpoint步数不符")
            continue
        print(f"Starting {mode}: {Path(args.run_dir) / mode}", flush=True)
        subprocess.run(command(args, mode, resume=args.resume and (directory / "run_manifest.json").exists()),
                       cwd=ROOT, check=True)
    if args.preflight:
        print("所选模式只读预检完成，未创建输出或启动训练。", flush=True)
        return
    print("所选stage2进程完成；请检查每组execution_status和最终checkpoint。", flush=True)
    print("本入口仅训练；完整图表请使用run_entropy_replay_pipeline.py。", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit("Interrupted: no subsequent mode will be started.") from None
    except (ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"ERROR: {error}. Stopped; later modes were not launched.") from None
