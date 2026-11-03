#!/usr/bin/env python3
"""【新队列】默认只排G1短回放→G2熵方向筛选；默认仅打印，不训练。"""
from __future__ import annotations
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from entropy_replay.edcr_protocol import GROUPS, ORDER, completed_run, validate_formal_review
from entropy_replay.config import DEFAULT_SAVE_FREQ
from entropy_replay.fingerprint import (experiment_sources, file_sha256, model_identity,
                                        read_signed, signed, write_json_new)


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--stage1-model", required=True)
    p.add_argument("--train-file", required=True)
    p.add_argument("--val-file", required=True)
    p.add_argument("--pool-dir")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--groups", nargs="+", choices=ORDER, default=["G1","G2"])
    p.add_argument("--steps", type=int, choices=(2,100,400), default=100)
    p.add_argument("--seed", type=int, default=20261007)
    p.add_argument("--pilot-review", help="400步执行前需要人工开发诊断审查记录")
    p.add_argument("--wandb-mode", choices=("online","offline","disabled"), default="online")
    p.add_argument("--wandb-project", default="entropy-replay")
    p.add_argument("--wandb-entity", default=os.environ.get("WANDB_ENTITY"))
    p.add_argument("--resume", action="store_true")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--execute", action="store_true")
    group.add_argument("--preflight", action="store_true")
    return p


def command(args, group, preflight=False, resume=False):
    settings = GROUPS[group]
    result = ["bash", str(ROOT/"scripts/run_entropy_train.sh"), "--stage", "stage2",
        "--gpus", "0,1,2,3", "--stage1-model", args.stage1_model, "--train-file", args.train_file,
        "--val-file", args.val_file, "--run-dir", str(Path(args.run_dir)/group),
        "--mode", settings["mode"], "--replay-token-policy", settings["policy"],
        "--replay-direction-eps", "1e-6", "--entropy-coeff", str(settings["entropy"]),
        "--steps",str(args.steps), "--seed",str(args.seed), "--alpha","0.05",
        "--replay-count","8", "--short-fraction","0.25",
        "--save-freq", "1" if args.steps == 2 else str(DEFAULT_SAVE_FREQ),
        "--test-freq", "1" if args.steps == 2 else "50",
        "--wandb-mode",args.wandb_mode,"--wandb-project",args.wandb_project,
        "--wandb-group",f"edcr-{Path(args.run_dir).name}-seed{args.seed}", "--terminal-progress","auto"]
    if settings["mode"] != "none":
        if not args.pool_dir:
            raise ValueError("Replay groups require --pool-dir")
        result += ["--pool-dir",args.pool_dir]
    if args.wandb_entity:
        result += ["--wandb-entity",args.wandb_entity]
    if preflight:
        result.append("--preflight")
    elif resume:
        result.append("--resume")
    return result


def main(argv=None):
    a = parser().parse_args(argv)
    if a.groups != [g for g in ORDER if g in a.groups] or len(set(a.groups)) != len(a.groups):
        raise ValueError("Groups must be unique and follow G0 G1 G2 G4 G5 G3")
    run = Path(a.run_dir).resolve()
    allowed = ROOT/"outputs/entropy_replay"
    if run == allowed or not run.is_relative_to(allowed):
        raise ValueError("New experiment must be below new-project outputs/entropy_replay")
    a.run_dir = str(run)
    commands = {g:command(a,g,a.preflight) for g in a.groups}
    if not a.execute and not a.preflight:
        print(json.dumps({"dry_run":True, "groups":a.groups,"steps_each":a.steps,
                          "commands":commands,"note":"No dirs, GPU, W&B or model loading"},indent=2))
        return
    if a.execute and a.steps == 400:
        if not a.pilot_review:
            raise ValueError("400 steps require --pilot-review after the 100-step pilot")
        validate_formal_review(a.pilot_review,a)
    descriptor = signed({"arguments":{k:v for k,v in vars(a).items() if k not in ("execute","preflight","resume")},
        "sources":experiment_sources(), "stage1":model_identity(a.stage1_model),
        "train":file_sha256(a.train_file), "val":file_sha256(a.val_file),
        "pool":read_signed(Path(a.pool_dir)/"manifest.json")["fingerprint"] if a.pool_dir else None})
    manifest = run/"edcr_suite_manifest.json"
    if a.resume and read_signed(manifest) != descriptor:
        raise ValueError("EDCR suite configuration/source/model/pool identity changed")
    if a.execute and not a.resume:
        run.mkdir(parents=True,exist_ok=False)
        write_json_new(manifest,descriptor)
    # 防止同一队列重复调度；不持GPU锁，实际子任务各自持锁，避免嵌套死锁。
    from contextlib import nullcontext
    with (manifest.with_suffix(".lock").open("a") if a.execute else nullcontext()) as lock:
        if lock is not None:
            import fcntl
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for g in a.groups:
            check = command(a,g,preflight=True)
            subprocess.run(check,cwd=ROOT,check=True)
            if a.preflight:
                continue
            child = run/g
            if a.resume and completed_run(child,a.steps):
                subprocess.run([*check,"--verify-existing"],cwd=ROOT,check=True)
                continue
            # 没有checkpoint的失败初始化不自动重启或删除；保留目录并给出清楚诊断。
            restarting = a.resume and (child/"run_manifest.json").is_file()
            if restarting and not (child/"latest_checkpointed_iteration.txt").is_file():
                raise ValueError(f"{child}: no checkpoint; preserve/rename failed directory before retry")
            subprocess.run(command(a,g,resume=restarting),cwd=ROOT,check=True)

if __name__ == "__main__":
    main()
