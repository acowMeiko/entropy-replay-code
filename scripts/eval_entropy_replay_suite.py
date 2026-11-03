#!/usr/bin/env python3
# 【测试队列】按清单依次评测六套，兼容三套；同一模型和统一协议。
# 【2026-10-11修改】六套串行评测与历史MATH-500；见ENTROPY_STAGE2_PIPELINE_GUIDE.md。
"""Sequential benchmark evaluation using the existing rollout/grading implementation."""
from __future__ import annotations
import argparse
import subprocess
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from entropy_replay.benchmarks import (BENCHMARKS, claim_suite, collect_command,
                                       suite_inputs, write_suite_reports)
from entropy_replay.evaluation import load_evaluation, summarize
from entropy_replay.fingerprint import experiment_sources, model_identity, signed
from entropy_replay.resources import parse_gpu_ids
from entropy_replay.tracking import add_tracking_arguments, tracking_options


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path", required=True)
    p.add_argument("--suite-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--subset", choices=("smoke", "full"), required=True)
    p.add_argument("--smoke-size", type=int, required=True,
                   help="smoke时从每个full parquet确定性选择的问题数")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--samples", type=int, required=True,
                   help=("independent samples per question; with 8 samples the report includes mean Pass@1, "
                         "observed Pass@8, and the post-hoc best fixed-round diagnostic"))
    p.add_argument("--batch-size", type=int, required=True)
    p.add_argument("--prompt-length", type=int, required=True)
    p.add_argument("--response-length", type=int, required=True)
    p.add_argument("--temperature", type=float, required=True)
    p.add_argument("--top-p", type=float, required=True)
    p.add_argument("--top-k", type=int, required=True)
    p.add_argument("--gpu-memory-utilization", type=float, required=True)
    p.add_argument("--ray-cpus", type=int, required=True)
    p.add_argument("--report-every", type=int, required=True)
    p.add_argument("--refresh-seconds", type=float, required=True)
    p.add_argument("--gpu-poll-seconds", type=float, required=True)
    p.add_argument("--benchmarks", nargs="+", help="默认测试清单中的全部；历史曲线可只指定math500")
    p.add_argument("--gpus", default="0,1,2,3")
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--resume", action="store_true")
    add_tracking_arguments(p)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if args.samples < 1 or args.seed < 0 or args.batch_size < 1 or args.smoke_size < 1:
        raise ValueError("Invalid sample count, seed, or batch size")
    if args.temperature < 0 or not 0 < args.top_p <= 1 or not 0 < args.gpu_memory_utilization < 1:
        raise ValueError("Invalid temperature, top-p, or GPU memory utilization")
    if (args.top_k != -1 and args.top_k < 1) or args.ray_cpus < 1:
        raise ValueError("Invalid top-k or Ray CPU count")
    if args.report_every < 1 or args.refresh_seconds <= 0 or args.gpu_poll_seconds <= 0:
        raise ValueError("Invalid reporting or refresh interval")
    # 审计后的六数据集suite只保存不可变full parquet。smoke在采样器中按
    # seed选择N个确定性问题，不复制或改写源数据。
    input_subset = "full" if args.subset == "smoke" else args.subset
    manifest, inputs = suite_inputs(args.suite_dir, input_subset)
    names = args.benchmarks or list(inputs)
    if len(set(names)) != len(names) or not set(names).issubset(inputs):
        raise ValueError("测试集名称重复或不在准备清单中")
    gpu_ids = parse_gpu_ids(args.gpus)
    if len(gpu_ids) not in (1, 2, 3, 4):
        raise ValueError("评测仅支持1至4张显式指定的物理GPU")
    args.model_path = str(Path(args.model_path).expanduser().resolve(strict=True))
    output = Path(args.output_dir).expanduser().resolve()
    args.output_dir = str(output)
    if output.is_relative_to((ROOT / "verl").resolve()):
        raise ValueError("Evaluation output must be outside verl")
    if output == Path(args.model_path) or output.is_relative_to(Path(args.model_path)):
        raise ValueError("Evaluation output must not be inside the model directory")
    identity = signed({"schema_version": 1, "suite_fingerprint": manifest["fingerprint"],
                       "subset": args.subset, "benchmarks": names,
                       "model_identity": model_identity(args.model_path),
                       "protocol": {k: getattr(args, k) for k in
                                    ("seed", "samples", "batch_size", "prompt_length", "response_length",
                                     "temperature", "top_p", "top_k", "gpu_memory_utilization", "ray_cpus")},
                       "runtime_protocol": {k: getattr(args, k) for k in
                                            ("report_every", "refresh_seconds", "gpu_poll_seconds")},
                       "smoke_questions_per_benchmark": args.smoke_size if args.subset == "smoke" else None,
                       "resources": {"physical_gpus": args.gpus,
                                     "cuda_local_devices": ",".join(map(str, range(len(gpu_ids)))),
                                     "tensor_parallel_size": len(gpu_ids)},
                       "grading_and_external_sources": experiment_sources(),
                       "tracking_options": tracking_options(args)})
    # Every child preflight is read-only: no output directory, Ray, W&B run, or generation.
    if args.preflight:
        for name in names:
            subprocess.run(collect_command(args, name, inputs[name]), check=True, cwd=ROOT)
        print(f"{len(names)}-benchmark preflight passed; no evaluation started.")
        return
    claim_suite(output, identity, args.resume)
    # Prevent two suite launchers from writing the same results. On Linux fcntl is available.
    import fcntl
    with (output / ".suite.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        reports, fingerprints = {}, {}
        for name in names:
            directory = output / name
            child_resume = args.resume and (directory / "manifest.json").is_file()
            subprocess.run(collect_command(args, name, inputs[name], child_resume), check=True, cwd=ROOT)
            rollout, groups = load_evaluation(directory)
            reports[name] = summarize(groups)
            fingerprints[name] = rollout["fingerprint"]
        result = {"schema_version": 1, "evaluation_suite_fingerprint": identity["fingerprint"],
                  "subset": args.subset, "protocol": identity["protocol"],
                  "resources": identity["resources"], "reports": reports,
                  "rollout_fingerprints": fingerprints,
                  "warning": ("Smoke is execution validation only. Accuracy is mean Pass@1 over all sampled "
                              "responses; observed Pass@k is question-level any-success. Best single round is "
                              "a post-hoc diagnostic and must not replace mean Pass@1. Truncated answers remain "
                              "in every relevant denominator.")}
        write_suite_reports(output, result)
    print(f"Saved {output / 'benchmark_results.csv'} and benchmark_results.json")
    print("W&B: one child run per benchmark; suite does not create a duplicate parent run.")


if __name__ == "__main__":
    main()
