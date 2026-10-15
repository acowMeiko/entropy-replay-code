#!/usr/bin/env python3
"""【旧采样承接入口】全量审计→安全建池→两步验收→G1短回放→G2熵方向筛选。

默认只展示计划。只读取旧run的完整采样，不重新训练none、不恢复旧三组队列。
100步试验后保留人工审查门槛；400步从同一个stage1重新开始。
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from entropy_replay.config import DEFAULT_SAVE_FREQ
from entropy_replay.fingerprint import (experiment_sources, file_sha256, model_identity,
                                        read_signed, signed, write_json_new)


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--source-run", required=True, help="原stage2流水线目录；只读使用其中pool_rollout和stage1 HF")
    p.add_argument("--train-file", required=True)
    p.add_argument("--val-file", required=True)
    p.add_argument("--run-dir", required=True, help="与source-run分离的全新承接目录")
    p.add_argument("--pool-dir", help="可复用已有审计池；默认在新run/pool建池，不写旧run")
    p.add_argument("--steps", type=int, choices=(2, 100, 400), default=100)
    p.add_argument("--seed", type=int, default=20261007)
    p.add_argument("--pilot-review", help="400步需要真实100步试验的人工批准记录")
    p.add_argument("--runtime-tmp", default="/home/czhu/tmp", help="只为子进程设置短Ray临时目录，不改系统配置")
    p.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="online")
    p.add_argument("--wandb-project", default="entropy-replay")
    p.add_argument("--wandb-entity", default=os.environ.get("WANDB_ENTITY"))
    p.add_argument("--resume", action="store_true", help="同一代码/输入身份继续承接；不放宽训练恢复校验")
    p.add_argument("--stop-after", choices=("pool", "acceptance"), help="可先仅建池或完成两步验收后停止")
    action = p.add_mutually_exclusive_group()
    action.add_argument("--execute", action="store_true")
    action.add_argument("--preflight", action="store_true", help="只读结构/数据检查，不建目录或启动GPU/W&B")
    action.add_argument("--dry-run", action="store_true")
    return p


def paths(a):
    source, run = Path(a.source_run).expanduser().resolve(), Path(a.run_dir).expanduser().resolve()
    allowed = (ROOT / "outputs/entropy_replay").resolve()
    for value in (source, run):
        if value == allowed or not value.is_relative_to(allowed):
            raise ValueError("Source and continuation must be children of new-project outputs/entropy_replay")
    if source == run or source.is_relative_to(run) or run.is_relative_to(source):
        raise ValueError("Continuation must be separate from the old pipeline directory")
    pool = Path(a.pool_dir).expanduser().resolve() if a.pool_dir else run / "pool"
    if pool == allowed or not pool.is_relative_to(allowed):
        raise ValueError("Replay pool must stay in new-project outputs/entropy_replay")
    # 已有池可以只读复用；新池只能在新的承接目录内创建。
    if not pool.exists() and not pool.is_relative_to(run):
        raise ValueError("A new pool must be created inside the continuation directory")
    # 这是Linux服务器子进程的路径；Windows上的dry-run也按POSIX规则检查。
    temporary = PurePosixPath(a.runtime_tmp)
    if not temporary.is_absolute() or len(os.fsencode(temporary)) > 20:
        raise ValueError("Use a short absolute Ray temporary path (at most20 bytes), e.g. /home/czhu/tmp")
    if DEFAULT_SAVE_FREQ != 20:
        raise ValueError("This continuation protocol requires checkpoint interval20")
    return source, run, pool, temporary


def plan(a):
    source, run, pool, temporary = paths(a)
    model, raw = source / "models/stage1_400", source / "pool_rollout"
    build = [sys.executable, "-u", str(ROOT / "scripts/build_entropy_replay_pool.py"),
             "--rollout-dir", str(raw), "--stage1-model", str(model),
             "--train-file", str(Path(a.train_file).resolve()), "--output-dir", str(pool),
             "--short-fraction", "0.25", "--conflict-policy", "exclude"]

    def suite(steps, directory):
        result = [sys.executable, "-u", str(ROOT / "scripts/run_entropy_edcr_suite.py"),
                  "--stage1-model", str(model), "--train-file", str(Path(a.train_file).resolve()),
                  "--val-file", str(Path(a.val_file).resolve()), "--pool-dir", str(pool),
                  "--run-dir", str(directory), "--groups", "G1", "G2", "--steps", str(steps),
                  "--seed", str(a.seed), "--wandb-mode", a.wandb_mode,
                  "--wandb-project", a.wandb_project, "--execute"]
        if a.wandb_entity:
            result += ["--wandb-entity", a.wandb_entity]
        if steps == 400 and a.pilot_review:
            result += ["--pilot-review", str(Path(a.pilot_review).resolve())]
        return result

    tasks = [{"name": "build_pool", "command": build}]
    if a.stop_after != "pool":
        tasks.append({"name": "acceptance", "command": suite(2, run / "acceptance2"), "steps": 2})
        if a.steps != 2 and a.stop_after != "acceptance":
            label = "pilot100" if a.steps == 100 else "formal400"
            tasks.append({"name": label, "command": suite(a.steps, run / label), "steps": a.steps})
    return tasks


def inspect_source(a):
    """【输入认证】核对全部旧分片，不根据summary.complete猜测完整性。"""
    from entropy_replay.buffer import validate_rollout_manifest
    from entropy_replay.pool_audit import load_training_catalog, audit_rollout
    source, run, pool, temporary = paths(a)
    raw, model = source / "pool_rollout", source / "models/stage1_400"
    if (raw / ".run.lock").exists():
        raise ValueError("Source rollout has a run lock; inspect its process before continuing")
    m = validate_rollout_manifest(raw)
    p = m["parameters"]
    expected = {"num_questions": 2048, "samples_per_question": 8, "prompt_length": 1024,
                "response_length": 8192, "gpus": "0,1,2,3", "tensor_parallel_size": 4,
                "temperature": 1.0, "top_p": 1.0, "top_k": -1, "seed": a.seed}
    if any(p.get(key) != value for key, value in expected.items()):
        raise ValueError("Source rollout differs from the declared fixed-pool protocol")
    from entropy_replay.fingerprint import verify_sources
    verify_sources()
    for name in ("deepscaler/rewards/l2s_reward.py", "deepscaler/rewards/math_utils/utils.py",
                 "deepscaler/rewards/reward_types.py"):
        if m["source_sha256"].get(name) != file_sha256(ROOT / name):
            raise ValueError("Grading source changed since collection: " + name)
    identity = model_identity(model)
    if any(m[key] != identity[key] for key in identity):
        raise ValueError("Source stage1 HF weights/metadata do not match the saved rollout")
    catalog = load_training_catalog(a.train_file)
    if catalog.summary["rows"] != 40315:
        raise ValueError("Require the full40315-row DeepScaleR training file")
    audit = audit_rollout(raw, catalog, file_sha256(a.train_file))
    if not audit["pool_counters"].get("accepted"):
        raise ValueError("No structurally eligible non-conflicting replay candidates")
    if not Path(a.val_file).is_file():
        raise FileNotFoundError(a.val_file)
    return identity, audit


def verify_pool(pool_dir, identity, train_hash, audit):
    """【只读复用】旧池必须携带完整审计凭据，且原始分片未改变。"""
    from entropy_replay.buffer import ReplayBuffer
    from entropy_replay.pool_audit import CONFLICT_POLICY, TOKEN_POLICY
    pool = ReplayBuffer(pool_dir, identity, train_hash)
    try:
        if (pool.manifest.get("training_conflict_policy") != CONFLICT_POLICY
                or pool.manifest.get("token_id_policy") != TOKEN_POLICY
                or pool.manifest["rollout_fingerprint"] != audit["rollout_fingerprint"]
                or "data_audit_sha256" not in pool.manifest):
            raise ValueError("Pool lacks the declared conflict-filter audit; preserve it, do not overwrite")
        saved = read_signed(Path(pool_dir) / "data_audit.json")
        if (saved["all_shards_sha256"] != audit["all_shards_sha256"]
                or saved["rollout_manifest_sha256"] != audit["rollout_manifest_sha256"]
                or saved["excluded_question_keys"] != audit["excluded_question_keys"]):
            raise ValueError("Pool audit/source/conflict set changed")
    finally:
        pool.close()


def main(argv=None):
    a = parser().parse_args(argv)
    tasks = plan(a)
    source, run, pool, temporary = paths(a)
    if not a.execute and not a.preflight:
        print(json.dumps({"dry_run": True, "groups": ["G1", "G2"], "steps_each": a.steps,
            "checkpoint_interval": 20, "tasks": tasks,
            "note": "No directories, source writes, GPU/W&B, downloads or repeated sampling"}, indent=2))
        return
    if a.execute and a.steps == 400 and a.stop_after is None and not a.pilot_review:
        raise ValueError("400 steps require the existing100-step pilot review; no automatic bypass")
    # 先验证输入，失败不留下一个貌似已启动的承接目录。
    identity, audit = inspect_source(a)
    if a.preflight:
        print(json.dumps({"preflight": "passed", "saved_trajectories": audit["raw_counters"]["total"],
            "conflicting_sampled_questions": audit["selected_conflicting_keys"],
            "note": "Read-only structure audit; GPU and token rejudging acceptance not claimed"}, indent=2))
        return
    descriptor = signed({"source_run": str(source), "stage1": identity,
        "rollout_fingerprint": audit["rollout_fingerprint"], "shards": audit["all_shards_sha256"],
        "train_sha256": file_sha256(a.train_file), "val_sha256": file_sha256(a.val_file),
        "pool_dir": str(pool), "seed": a.seed, "groups": ["G1", "G2"],
        "checkpoint_interval": 20, "runtime_tmp": str(temporary),
        "wandb": {"mode": a.wandb_mode, "project": a.wandb_project, "entity": a.wandb_entity},
        "sources": experiment_sources()})
    marker = run / "continuation_manifest.json"
    if a.resume:
        if read_signed(marker) != descriptor:
            raise ValueError("Continuation model/data/source/configuration identity changed")
    else:
        run.mkdir(parents=True, exist_ok=False)
        write_json_new(marker, descriptor)
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "TMPDIR": str(temporary),
           "RAY_TMPDIR": str(temporary),
           "PYTHONPATH": os.pathsep.join((str(ROOT), str(ROOT / "verl")))}
    # 不持GPU锁调度子任务，以免与训练入口嵌套死锁；GPU锁仍由每个子任务持有。
    import fcntl
    with ExitStack() as stack:
        old_lock = source / ".pipeline.lock"
        if old_lock.exists():
            handle = stack.enter_context(old_lock.open("r"))
            try:
                fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ValueError("Old pipeline is still running; do not overlap its queue") from error
        handle = stack.enter_context((run / ".continuation.lock").open("a"))
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        Path(temporary).mkdir(parents=True, exist_ok=True)
        for task in tasks:
            command = list(task["command"])
            if task["name"] == "build_pool":
                if not pool.exists():
                    subprocess.run(command, check=True, cwd=ROOT, env=env)
                verify_pool(pool, identity, descriptor["train_sha256"], audit)
                print("Pool verified; original sampling is preserved and will not run again.", flush=True)
                continue
            target = Path(command[command.index("--run-dir")+1])
            if (target / "edcr_suite_manifest.json").exists():
                command.append("--resume")
            # 任一训练失败会抛出异常，后续组不启动；已有文件/checkpoint保留。
            subprocess.run(command, check=True, cwd=ROOT, env=env)
    print("Selected continuation stages completed. Evaluation/reporting remain explicit separate tasks.")


if __name__ == "__main__":
    main()
