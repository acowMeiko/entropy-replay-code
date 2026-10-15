#!/usr/bin/env python3
# 【模型评测】collect生成并保存测试轨迹，compare比较固定分组；不更新模型参数。
# 【2026-10-11修改】正式预算4096/32768；共用前四卡锁。见ENTROPY_STAGE2_PIPELINE_GUIDE.md。
"""Collect evaluation rollouts or compare a frozen, independently remeasured probe."""
from __future__ import annotations
import argparse
import subprocess
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from entropy_replay.evaluation import compare_evaluations, load_evaluation, summarize
from entropy_replay.fingerprint import write_json_new
from entropy_replay.tracking import add_tracking_arguments, log_evaluation_report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    collect = sub.add_parser("collect")
    collect.add_argument("--model-path", required=True)
    collect.add_argument("--data-path", required=True)
    collect.add_argument("--output-dir", required=True)
    collect.add_argument("--seed", type=int, default=20261008)
    collect.add_argument("--samples", type=int, default=8)
    collect.add_argument("--response-length", type=int, choices=(8192, 16384, 32768), default=32768)
    collect.add_argument("--prompt-length", type=int, choices=(1024, 4096), default=4096)
    collect.add_argument("--batch-size", type=int, default=16)
    collect.add_argument("--gpus", default="0,1,2,3")
    collect.add_argument("--preflight", action="store_true")
    collect.add_argument("--resume", action="store_true")
    add_tracking_arguments(collect)
    summary = sub.add_parser("summarize")
    summary.add_argument("--rollout-dir", required=True)
    summary.add_argument("--output", required=True)
    add_tracking_arguments(summary)
    compare = sub.add_parser("compare")
    compare.add_argument("--screen-rollout", required=True)
    compare.add_argument("--reference-rollout", required=True)
    compare.add_argument("--run", action="append", required=True, help="unique_label=rollout_directory")
    compare.add_argument("--output", required=True)
    add_tracking_arguments(compare)
    args = p.parse_args()
    if args.command == "collect":
        import pyarrow.parquet as pq
        count = pq.ParquetFile(args.data_path).metadata.num_rows
        cmd = [sys.executable, "-u", str(ROOT / "scripts/pre_rollout_diagnostics.py"),
               "--model-path", args.model_path, "--data-path", args.data_path,
               "--output-dir", args.output_dir, "--num-questions", str(count),
               "--samples-per-question", str(args.samples), "--seed", str(args.seed),
               "--response-length", str(args.response_length), "--prompt-length", str(args.prompt_length),
               "--batch-size", str(args.batch_size), "--gpus", args.gpus,
               "--tensor-parallel-size", "4", "--gpu-memory-utilization", "0.6",
               "--temperature", "1", "--top-p", "1", "--top-k", "-1",
               "--reject-prompt-truncation"]
        cmd += ["--wandb-mode", args.wandb_mode, "--wandb-project", args.wandb_project,
                "--terminal-progress", args.terminal_progress]
        if args.wandb_entity:
            cmd += ["--wandb-entity", args.wandb_entity]
        if args.wandb_group:
            cmd += ["--wandb-group", args.wandb_group]
        cmd += ["--preflight"] if args.preflight else []
        cmd += ["--resume"] if args.resume else []
        subprocess.run(cmd, check=True, cwd=ROOT)
        return
    if args.command == "summarize":
        manifest, groups = load_evaluation(args.rollout_dir)
        result = {"rollout_fingerprint": manifest["fingerprint"], **summarize(groups)}
    else:
        runs = {}
        for value in args.run:
            label, separator, directory = value.partition("=")
            if not separator or not label or not directory or label in runs or label == "stage1_reference":
                raise ValueError("Use unique label=directory pairs")
            runs[label] = directory
        result = compare_evaluations(args.screen_rollout, args.reference_rollout, runs)
    output = Path(args.output).resolve()
    if output.is_relative_to((ROOT / "verl").resolve()):
        raise ValueError("Reports must be outside verl")
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json_new(output, result)
    log_evaluation_report(args, output, result)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
