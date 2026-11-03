"""从根 config.py 构造六数据集评测命令。"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

from entropy_replay.common.config_schema import ExperimentConfig, PROJECT_ROOT


def _targets(config: ExperimentConfig, target: str) -> list[tuple[str, Path]]:
    names = ("stage1", "G1", "G2") if target == "all" else (target,)
    missing, result = [], []
    for name in names:
        raw = config.paths["test_models"].get(name)
        path = Path(raw).expanduser().resolve() if raw else None
        if path is None or not path.is_dir() or not (path / "config.json").is_file():
            missing.append(f"{name}={raw or '<未配置>'}")
        else:
            result.append((name, path))
    if missing:
        raise FileNotFoundError("Test 模型缺失：" + ", ".join(missing))
    return result


def _command(config: ExperimentConfig, name: str, model: Path,
             preflight: bool, resume: bool) -> tuple[list[str], Path]:
    test, runtime = config.test, config.runtime
    output = Path(config.paths["test_output_root"]).expanduser().resolve() / name / test["subset"]
    command = [
        sys.executable, "-u", str(PROJECT_ROOT / "scripts/eval_entropy_replay_suite.py"),
        "--model-path", str(model), "--suite-dir", config.paths["test_suite_dir"],
        "--output-dir", str(output), "--subset", test["subset"],
        "--smoke-size", str(test["smoke_questions_per_benchmark"]),
        "--seed", str(test["seed"]), "--samples", str(test["samples_per_question"]),
        "--batch-size", str(test["batch_size"]), "--prompt-length", str(test["prompt_length"]),
        "--response-length", str(test["response_length"]),
        "--temperature", str(test["temperature"]), "--top-p", str(test["top_p"]),
        "--top-k", str(test["top_k"]), "--gpu-memory-utilization", str(test["gpu_memory_utilization"]),
        "--ray-cpus", str(test["ray_num_cpus"]), "--gpus", runtime["gpu_ids"],
        "--report-every", str(test["report_every"]), "--refresh-seconds", str(test["refresh_seconds"]),
        "--gpu-poll-seconds", str(test["gpu_poll_seconds"]),
        "--benchmarks", *test["benchmarks"], "--wandb-mode", runtime["wandb_mode"],
        "--wandb-project", runtime["wandb_project"], "--terminal-progress", runtime["terminal_progress"],
    ]
    for flag, value in (("--wandb-entity", runtime["wandb_entity"]),
                        ("--wandb-group", runtime["wandb_group"])):
        if value:
            command += [flag, value]
    if preflight:
        command.append("--preflight")
    if resume:
        command.append("--resume")
    return command, output


def run(config: ExperimentConfig, target: str, preflight: bool = False, resume: bool = False) -> int:
    suite = Path(config.paths["test_suite_dir"]).expanduser().resolve()
    if not (suite / "suite_manifest.json").is_file():
        raise FileNotFoundError(f"缺少测试 suite_manifest.json：{suite}")
    plans = []
    for name, model in _targets(config, target):
        command, output = _command(config, name, model, preflight, resume)
        plans.append({"target": name, "model": str(model), "output": str(output), "command": command})
    if preflight:
        print(json.dumps({"preflight": "passed", "task": "test", "plans": plans},
                         ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    for plan in plans:
        subprocess.run(plan["command"], check=True, cwd=PROJECT_ROOT)
    return 0
