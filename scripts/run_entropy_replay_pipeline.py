#!/usr/bin/env python3
"""【统一入口】默认仅展示计划；--execute显式执行；所有GPU工作共用前四卡锁。"""
from __future__ import annotations
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from entropy_replay.fingerprint import digest, experiment_sources, read_signed, signed, write_json_new
from entropy_replay.config import DEFAULT_SAVE_FREQ

ORDER = ("none", "short_correct", "random_correct")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage1-run", required=True, help="新服务器目录里的已完成stage1运行")
    p.add_argument("--base-model", required=True, help="已有原始DeepSeek-R1-Distill-Qwen-1.5B HF目录")
    p.add_argument("--data-dir", required=True, help="只读完整DeepScaleR与原测试parquet目录")
    p.add_argument("--gsm8k-file", required=True)
    p.add_argument("--run-dir", required=True, help="新项目outputs/entropy_replay下的全新总实验目录")
    p.add_argument("--seed", type=int, default=20261007)
    p.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="online")
    p.add_argument("--wandb-project", default="entropy-replay")
    p.add_argument("--wandb-entity", default=os.environ.get("WANDB_ENTITY"))
    action = p.add_mutually_exclusive_group()
    action.add_argument("--execute", action="store_true", help="未指定时不创建目录、不启动任何任务")
    action.add_argument("--preflight", action="store_true", help="只读检查输入；不创建run")
    action.add_argument("--dry-run", action="store_true", help="仅展示顺序与命令，默认行为")
    p.add_argument("--resume", action="store_true", help="按同一配置与源码恢复队列")
    p.add_argument("--stop-after", help="该任务完成后停下；之后同参数--resume可继续")
    return p


def build_tasks(args):
    """纯计划函数：不查询GPU，不创建目录，不导入训练框架。"""
    run = Path(args.run_dir).expanduser().resolve()
    allowed = (ROOT / "outputs/entropy_replay").resolve()
    if run == allowed or not run.is_relative_to(allowed):
        raise ValueError("总实验必须位于新项目outputs/entropy_replay子目录")
    data, stage1 = Path(args.data_dir).resolve(), Path(args.stage1_run).resolve()
    models = run / "models"
    hf_stage1 = models / "stage1_400"
    suite = run / "eval_suite"
    pool = run / "pool"
    tasks = []
    py = sys.executable
    def add(name, script, *flags, outputs=(), kind="cpu"):
        tasks.append({"name": name, "command": [py, "-u", str(ROOT / "scripts" / script), *map(str, flags)],
                      "outputs": list(map(str, outputs)), "kind": kind})
    def export(name, source, step, target):
        add(name, "export_entropy_replay_checkpoint.py", "--run-dir", source, "--step", step,
            "--output-dir", target, outputs=[target, str(target)+".merge_manifest.json"], kind="export")
    tracking = ["--wandb-mode", args.wandb_mode, "--wandb-project", args.wandb_project,
                "--wandb-group", f"entropy-replay-1p5b-seed{args.seed}", "--terminal-progress", "auto"]
    if args.wandb_entity:
        tracking += ["--wandb-entity", args.wandb_entity]
    def train(name, mode, target, steps, acceptance=False):
        command = ["bash", str(ROOT / "scripts/run_entropy_train.sh"), "--stage", "stage2",
                   "--gpus", "0,1,2,3", "--stage1-model", str(hf_stage1),
                   "--train-file", str(data / "train.parquet"), "--val-file", str(data / "aime24.parquet"),
                   "--mode", mode, "--steps", str(steps), "--run-dir", str(target),
                   "--seed", str(args.seed), "--alpha", "0.05", "--replay-count", "8", "--short-fraction", "0.25",
                   "--save-freq", "1" if acceptance else str(DEFAULT_SAVE_FREQ),
                   "--test-freq", "1" if acceptance else "50",
                   *tracking]
        if mode != "none":
            command += ["--pool-dir", str(pool)]
        tasks.append({"name": name, "command": command, "outputs": [str(target)],
                      "kind": "train", "steps": steps, "run": str(target)})
    def evaluate(name, model, target, subset="full", math_only=False):
        flags = ["--model-path", model, "--suite-dir", suite, "--output-dir", target,
                 "--subset", subset, "--samples", 1, "--seed", 20261008,
                 "--batch-size", 16, "--prompt-length", 4096, "--response-length", 32768,
                 "--gpus", "0,1,2,3", *tracking]
        if math_only:
            flags += ["--benchmarks", "math500"]
        add(name, "eval_entropy_replay_suite.py", *flags,
            outputs=[target / "benchmark_results.json"], kind="eval")
    def report(name):
        add(name, "report_entropy_replay.py", "--spec", run / "report_spec.json",
            "--output-dir", run / "reports" / name, outputs=[run / "reports" / name / "results.xlsx"])

    export("export_stage1", stage1, 400, hf_stage1)
    add("prepare_eval", "prepare_entropy_replay_eval.py",
        "--math-file", data / "math.parquet", "--amc-file", data / "amc.parquet",
        "--aime-file", data / "aime24.parquet", "--minerva-file", data / "minerva.parquet",
        "--olympiad-file", data / "olympiad_bench.parquet", "--gsm8k-file", args.gsm8k_file,
        "--output-dir", suite, outputs=[suite / "suite_manifest.json"])
    train("acceptance_none", "none", run / "acceptance_none", 2, True)
    evaluate("eval_smoke", hf_stage1, run / "eval_smoke", "smoke")
    train("train_none", "none", run / "train_none", 400)
    add("collect_pool", "pre_rollout_diagnostics.py", "--model-path", hf_stage1,
        "--data-path", data / "train.parquet", "--output-dir", run / "pool_rollout",
        "--num-questions", 2048, "--samples-per-question", 8, "--batch-size", 16,
        "--seed", args.seed, "--prompt-length", 1024, "--response-length", 8192,
        "--gpus", "0,1,2,3", "--tensor-parallel-size", 4, *tracking,
        outputs=[run / "pool_rollout/summary.json"], kind="rollout")
    add("build_pool", "build_entropy_replay_pool.py", "--rollout-dir", run / "pool_rollout",
        "--stage1-model", hf_stage1, "--train-file", data / "train.parquet",
        "--output-dir", pool, "--short-fraction", 0.25, outputs=[pool / "manifest.json"])
    for mode in ORDER:
        if mode != "none":
            train("train_"+mode, mode, run / ("train_"+mode), 400)
        target = models / (mode+"_400")
        export("export_"+mode, run / ("train_"+mode), 400, target)
        evaluate("eval_"+mode, target, run / ("eval_"+mode))
        report("report_"+mode)
    evaluate("eval_base", Path(args.base_model).resolve(), run / "eval_base")
    evaluate("eval_stage1", hf_stage1, run / "eval_stage1")
    for model in ("stage1", *ORDER):
        source = stage1 if model == "stage1" else run / ("train_"+model)
        for step in (100, 200, 300):
            target = models / f"{model}_{step}"
            export(f"export_{model}_{step}", source, step, target)
            evaluate(f"eval_{model}_{step}", target, run / f"eval_{model}_{step}", math_only=True)
    history = sorted(stage1.glob("wandb/**/*.wandb"))
    if len(history) != 1:
        raise ValueError("stage1需要唯一.wandb历史文件；不能猜测或合并不同运行")
    add("extract_stage1_history", "extract_entropy_replay_history.py", "--source", history[0],
        "--output", run / "stage1_training_metrics.jsonl", outputs=[run / "stage1_training_metrics.jsonl"])
    prefix = run / "fixed_prefixes"
    add("freeze_prefixes", "entropy_replay_probe.py", "freeze", "--reference-rollout", run / "eval_stage1/math500",
        "--output-dir", prefix, outputs=[prefix / "prefix_manifest.json"])
    probes = [("base", 0, Path(args.base_model).resolve())]
    probes += [(m, step, models / f"{m}_{step}") for m in ("stage1", *ORDER) for step in (100, 200, 300, 400)]
    for model, step, model_path in probes:
        add(f"entropy_{model}_{step}", "entropy_replay_probe.py", "measure", "--model-path", model_path,
            "--prefix-dir", prefix, "--output-dir", run / f"entropy_{model}_{step}",
            outputs=[run / f"entropy_{model}_{step}/summary.json"])
    report("report_final")
    final_models = [{"key": key, "label": label, "evaluation": str(run / ("eval_"+key))}
                    for key, label in [("base", "Base"), ("stage1", "Stage1"),
                                       ("none", "Original stage2"), ("short_correct", "Short-correct replay"),
                                       ("random_correct", "Random-correct replay")]]
    curve = [{"model": "stage1", "global_step": 0, "evaluation": str(run / "eval_base")}]
    for model in ("stage1", *ORDER):
        if model != "stage1":
            curve.append({"model": model, "global_step": 400, "evaluation": str(run / "eval_stage1")})
        for step in (100, 200, 300, 400):
            directory = run / (("eval_"+model) if step == 400 else f"eval_{model}_{step}")
            curve.append({"model": model, "global_step": step+(0 if model == "stage1" else 400),
                          "evaluation": str(directory)})
    spec = {"models": final_models, "curve": curve,
            "training": [{"model": "stage1", "offset": 0, "path": str(run / "stage1_training_metrics.jsonl")}]
                        + [{"model": m, "offset": 400, "path": str(run / f"train_{m}/training_metrics.jsonl")} for m in ORDER],
            "fixed_entropy": [{"model": "stage1" if m == "base" else m,
                               "global_step": step+(400 if m in ORDER else 0),
                               "path": str(run / f"entropy_{m}_{step}")} for m,step,_ in probes]}
    spec["fixed_entropy"] += [{"model":m, "global_step":400, "path":str(run/"entropy_stage1_400")} for m in ORDER]
    return run, tasks, spec


def verify_training(run, steps):
    from entropy_replay.reporting import metric_rows
    from entropy_replay.observations import trajectory_metrics
    from scripts.export_entropy_replay_checkpoint import check_checkpoint
    run = Path(run)
    status = json.loads((run / "execution_status.json").read_text())
    if status["status"] != "completed" or int((run / "latest_checkpointed_iteration.txt").read_text()) != steps:
        raise ValueError("训练未完成或最终checkpoint不符")
    rows = metric_rows(run / "training_metrics.jsonl")
    if [r["step"] for r in rows] != list(range(1, steps+1)):
        raise ValueError("完整训练步记录缺失")
    for row in rows:
        if "actor/entropy" not in row["metrics"]:
            raise ValueError("完整步缺少在线熵")
        trajectory_metrics(run / f"online_rollouts/{row['step']}.jsonl")
    check_checkpoint(run, steps)


def task_evidence(task):
    """完成条件不仅是exists：按任务验证来源/协议，再记录内容证据。"""
    from entropy_replay.fingerprint import model_identity, file_sha256
    paths = [Path(p) for p in task["outputs"]]
    if any(not p.exists() for p in paths):
        raise ValueError(f"任务产物缺失：{task['name']}")
    cmd = task["command"]
    def argument(name):
        return cmd[cmd.index(name)+1]
    evidence = {}
    if task["kind"] == "train":
        verify_training(task["run"], task["steps"])
        root = Path(task["run"])
        for filename in ("run_manifest.json", "resolved_config.json", "execution_status.json",
                         "latest_checkpointed_iteration.txt", "training_metrics.jsonl", "replay_metrics.jsonl"):
            path = root / filename
            if path.exists():
                evidence[str(path)] = file_sha256(path)
        for path in sorted((root / "online_rollouts").glob("*.jsonl")):
            evidence[str(path)] = file_sha256(path)
    elif task["kind"] == "export":
        from scripts.export_entropy_replay_checkpoint import check_checkpoint
        _, _, shards = check_checkpoint(argument("--run-dir"), int(argument("--step")))
        marker = read_signed(paths[1])
        if marker["source"]["actor_sha256"] != {p.name:file_sha256(p) for p in shards}:
            raise ValueError("导出模型对应的Actor分片改变")
        if marker["model_identity"] != model_identity(paths[0]):
            raise ValueError("导出的HF模型内容改变")
        evidence = {"model": marker["model_identity"], "receipt": file_sha256(paths[1])}
    elif task["kind"] == "eval":
        from entropy_replay.benchmarks import suite_inputs
        from entropy_replay.evaluation import load_evaluation, summarize
        directory = Path(argument("--output-dir"))
        parent = read_signed(directory / "evaluation_suite_manifest.json")
        suite, inputs = suite_inputs(argument("--suite-dir"), argument("--subset"))
        if parent["suite_fingerprint"] != suite["fingerprint"]:
            raise ValueError("评测数据清单身份变化")
        if parent["model_identity"] != model_identity(argument("--model-path")):
            raise ValueError("评测模型身份变化")
        result = json.loads(paths[0].read_text())
        if result["evaluation_suite_fingerprint"] != parent["fingerprint"] or result["protocol"] != parent["protocol"]:
            raise ValueError("评测报告与清单不一致")
        names = [argument("--benchmarks")] if "--benchmarks" in cmd else list(inputs)
        if set(result["reports"]) != set(names):
            raise ValueError("评测报告缺少规定测试集")
        for name in names:
            manifest, groups = load_evaluation(directory / name)
            if result["rollout_fingerprints"][name] != manifest["fingerprint"] or result["reports"][name] != summarize(groups):
                raise ValueError("逐题轨迹与汇总结果不一致")
            for path in sorted((directory/name/"batches").glob("*.jsonl")):
                evidence[str(path)] = file_sha256(path)
            evidence[str(directory/name/"manifest.json")] = file_sha256(directory/name/"manifest.json")
        evidence[str(directory/"evaluation_suite_manifest.json")] = file_sha256(directory/"evaluation_suite_manifest.json")
        evidence[str(paths[0])] = file_sha256(paths[0])
    elif task["name"] == "prepare_eval":
        from entropy_replay.benchmarks import suite_inputs
        manifest, inputs = suite_inputs(argument("--output-dir"), "full")
        raw = {"math500":"--math-file", "amc":"--amc-file", "gsm8k":"--gsm8k-file",
               "aime24":"--aime-file", "minerva":"--minerva-file", "olympiad":"--olympiad-file"}
        if set(inputs) != set(raw) or manifest["seed"] != 20261008 or manifest["smoke_size"] != 8:
            raise ValueError("六套测试协议变化")
        if any(manifest["sources"][n]["sha256"] != file_sha256(argument(flag)) for n,flag in raw.items()):
            raise ValueError("测试集原始来源变化")
        suite_inputs(argument("--output-dir"), "smoke")
        evidence = {str(p):file_sha256(p) for p in sorted(paths[0].parent.glob("*")) if p.is_file()}
    elif task["name"] == "build_pool":
        from entropy_replay.buffer import ReplayBuffer
        buffer = ReplayBuffer(argument("--output-dir"), model_identity(argument("--stage1-model")),
                              file_sha256(argument("--train-file")))
        if buffer.manifest["labels_reverified"] is not True:
            raise ValueError("回放标签未重新验证")
        buffer.close()
        evidence = {str(p):file_sha256(p) for p in sorted(paths[0].parent.glob("*")) if p.is_file()}
    elif task["kind"] == "rollout":
        from entropy_replay.buffer import validate_rollout_manifest, iter_rollout_rows
        directory = Path(argument("--output-dir"))
        manifest = validate_rollout_manifest(directory)
        count = sum(1 for _ in iter_rollout_rows(directory, manifest))
        if count != 2048*8 or len(manifest["selected_questions"]) != 2048:
            raise ValueError("回放池采样规模不符")
        for path in [directory/"manifest.json", *sorted((directory/"batches").glob("*.jsonl"))]:
            evidence[str(path)] = file_sha256(path)
    elif task["name"] == "freeze_prefixes":
        from entropy_replay.entropy_probe import read_prefixes
        from entropy_replay.buffer import validate_rollout_manifest
        manifest, rows = read_prefixes(argument("--output-dir"))
        source = validate_rollout_manifest(argument("--reference-rollout"))
        if manifest["reference_fingerprint"] != source["fingerprint"] or manifest["count"] != 128 or manifest["positions"] != 512:
            raise ValueError("固定前缀来源或协议不符")
        evidence = {str(p):file_sha256(p) for p in sorted(paths[0].parent.glob("*")) if p.is_file()}
    elif task["name"].startswith("entropy_"):
        from entropy_replay.entropy_probe import read_prefixes
        manifest, rows = read_prefixes(argument("--prefix-dir"))
        probe = read_signed(paths[0].parent/"probe_manifest.json")
        summary = json.loads(paths[0].read_text())
        if (probe["prefix_fingerprint"] != manifest["fingerprint"]
                or probe["model_identity"] != model_identity(argument("--model-path"))
                or summary["fingerprint"] != probe["fingerprint"] or summary["questions"] != 128):
            raise ValueError("固定前缀观测身份不符")
        observed = [json.loads(line) for line in (paths[0].parent/"per_question.jsonl").read_text().splitlines()]
        if len(observed) != 128 or {r["question_key"] for r in observed} != {r["question_key"] for r in rows}:
            raise ValueError("固定前缀逐题结果缺失")
        total = sum(r["token_count"] for r in observed)
        recomputed = sum(sum(r["token_entropy_nats"]) for r in observed)/total
        if not __import__("math").isclose(recomputed, summary["entropy_nats_mean"], rel_tol=1e-10):
            raise ValueError("固定前缀熵汇总不符")
        evidence = {str(p):file_sha256(p) for p in [paths[0], paths[0].parent/"per_question.jsonl",
                                                 paths[0].parent/"probe_manifest.json"]}
    else:
        evidence = {str(p):file_sha256(p) for p in paths}
    return evidence


def recover_completed_task(task, env):
    """恢复父进程提交前的中断窗口；绝不把已完成训练再次追加--resume。"""
    can_adopt = (task["kind"] == "train"
                 and (Path(task["run"])/"execution_status.json").exists()
                 and json.loads((Path(task["run"])/"execution_status.json").read_text()).get("status") == "completed")
    can_adopt = can_adopt or (task["name"] in ("prepare_eval", "build_pool", "freeze_prefixes")
                             and all(Path(p).exists() for p in task["outputs"]))
    if not can_adopt:
        return None
    if task["kind"] == "train":
        subprocess.run([*task["command"], "--preflight", "--verify-existing"], check=True, cwd=ROOT, env=env)
    return task_evidence(task)


def main(argv=None):
    args = parser().parse_args(argv)
    run, tasks, spec = build_tasks(args)
    names = [t["name"] for t in tasks]
    if args.stop_after and args.stop_after not in names:
        raise ValueError("--stop-after任务名不存在")
    for task in tasks:
        print(f"{task['name']}: " + __import__("shlex").join(task["command"]))
    if not args.execute and not args.preflight:
        print("仅展示计划：未创建目录、加载权重、启动Ray/W&B或查询GPU")
        return
    from scripts.export_entropy_replay_checkpoint import check_checkpoint
    check_checkpoint(args.stage1_run, 400)
    source = Path(args.stage1_run)
    if (read_signed(source/"run_manifest.json").get("phase") != "stage1"
            or json.loads((source/"execution_status.json").read_text()).get("status") != "completed"
            or int((source/"latest_checkpointed_iteration.txt").read_text()) != 400):
        raise ValueError("起点必须是已完成的stage1第400步，不能误用stage2或未完成运行")
    import pyarrow.parquet as pq
    if pq.ParquetFile(Path(args.data_dir)/"train.parquet").metadata.num_rows != 40315:
        raise ValueError("本协议要求完整40315题DeepScaleR")
    from entropy_replay.benchmarks import convert_rows, read_raw, EXPECTED_ROWS
    inputs = {"math500":"math.parquet", "amc":"amc.parquet", "aime24":"aime24.parquet",
              "minerva":"minerva.parquet", "olympiad":"olympiad_bench.parquet"}
    for name, filename in inputs.items():
        if len(convert_rows(read_raw(Path(args.data_dir)/filename), name)) != EXPECTED_ROWS[name]:
            raise ValueError(f"{name}不是完整测试集")
    if len(convert_rows(read_raw(args.gsm8k_file), "gsm8k")) != 1319:
        raise ValueError("GSM8K不是完整测试集")
    if args.preflight:
        task = tasks[0]
        subprocess.run([*task["command"], "--preflight"], check=True, cwd=ROOT)
        print("只读结构/数据检查通过；GPU训练与32768预算仍需两步及smoke验收")
        return
    for package in ("matplotlib", "openpyxl", "wandb"):
        if importlib.util.find_spec(package) is None:
            raise ValueError(f"缺少{package}；请按requirements-report.txt手动配置，未自动安装")
    from entropy_replay.fingerprint import model_identity, file_sha256
    descriptor = signed({"tasks": tasks, "spec": spec, "sources": experiment_sources(),
                         "base_model": model_identity(args.base_model),
                         "stage1_manifest": read_signed(Path(args.stage1_run)/"run_manifest.json"),
                         "train_sha256": file_sha256(Path(args.data_dir)/"train.parquet"),
                         "data_sha256": {n:file_sha256(Path(args.data_dir)/f) for n,f in inputs.items()},
                         "gsm8k_sha256": file_sha256(args.gsm8k_file)})
    if args.resume:
        if read_signed(run / "pipeline_manifest.json") != descriptor:
            raise ValueError("恢复拒绝：配置、源码、数据或模型身份发生变化")
    else:
        run.mkdir(parents=True, exist_ok=False)
        write_json_new(run / "pipeline_manifest.json", descriptor)
        write_json_new(run / "report_spec.json", spec)
    import fcntl
    state_file = run / "pipeline_state.json"
    state = json.loads(state_file.read_text()) if state_file.exists() else {}
    def save_state():
        temporary = state_file.with_suffix(".tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(state, stream, ensure_ascii=False, indent=2)
        temporary.replace(state_file)
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE":"1",
           "PYTHONPATH":os.pathsep.join([str(ROOT),str(ROOT/"verl")])}
    with (run / ".pipeline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for task in tasks:
            name = task["name"]
            if state.get(name, {}).get("status") == "completed":
                if task_evidence(task) != state[name].get("evidence"):
                    raise ValueError(f"已完成任务内容身份变化：{name}")
                if name == args.stop_after:
                    break
                continue
            command = list(task["command"])
            # 父进程提交状态前中断：接管已经完整发布且通过来源校验的产物。
            evidence = recover_completed_task(task, env)
            if evidence is not None:
                state[name] = {"status":"completed", "evidence":evidence, "recovered":True}
                save_state()
                if name == args.stop_after:
                    break
                continue
            if task["kind"] == "train":
                subprocess.run([*command, "--preflight"], check=True, cwd=ROOT, env=env)
                if (Path(task["run"])/"run_manifest.json").exists():
                    command.append("--resume")
            elif task["kind"] in ("eval", "rollout"):
                directory = Path(command[command.index("--output-dir")+1])
                manifest = "evaluation_suite_manifest.json" if task["kind"] == "eval" else "manifest.json"
                if (directory/manifest).exists():
                    command.append("--resume")
            state[name] = {"status":"running"}
            save_state()
            try:
                subprocess.run(command, check=True, cwd=ROOT, env=env)
                evidence = task_evidence(task)
                state[name] = {"status":"completed", "evidence":evidence}
                save_state()
            except BaseException:
                state[name] = {"status":"failed", "hint":"训练失败不启动后续；保留文件并按同一配置--resume"}
                save_state()
                raise
            if name == args.stop_after:
                break


if __name__ == "__main__":
    main()
