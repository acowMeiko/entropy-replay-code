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
from entropy_replay.tracking import add_tracking_arguments, tracking_options


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path", required=True)
    p.add_argument("--suite-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--subset", choices=("smoke", "full"), default="smoke")
    p.add_argument("--seed", type=int, default=20261008)
    p.add_argument("--samples", type=int, default=1, help="1 for primary pass@1; 8 only for separate mechanism probes")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--prompt-length", type=int, choices=(1024, 4096), default=4096)
    p.add_argument("--response-length", type=int, choices=(8192, 16384, 32768), default=32768)
    p.add_argument("--benchmarks", nargs="+", help="默认测试清单中的全部；历史曲线可只指定math500")
    p.add_argument("--gpus", default="0,1,2,3")
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--resume", action="store_true")
    add_tracking_arguments(p)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if args.samples < 1 or args.seed < 0 or args.batch_size < 1:
        raise ValueError("Invalid sample count, seed, or batch size")
    manifest, inputs = suite_inputs(args.suite_dir, args.subset)
    names = args.benchmarks or list(inputs)
    if len(set(names)) != len(names) or not set(names).issubset(inputs):
        raise ValueError("测试集名称重复或不在准备清单中")
    if args.gpus != "0,1,2,3":
        raise ValueError("本实验仅使用GPU 0,1,2,3")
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
                                    ("seed", "samples", "batch_size", "prompt_length", "response_length", "gpus")},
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
                  "subset": args.subset, "protocol": identity["protocol"], "reports": reports,
                  "rollout_fingerprints": fingerprints,
                  "warning": "Smoke is execution validation only; accuracy is mean per sampled response, "
                             "not observed pass@k. Truncated answers remain in the denominator."}
        write_suite_reports(output, result)
    print(f"Saved {output / 'benchmark_results.csv'} and benchmark_results.json")
    print("W&B: one child run per benchmark; suite does not create a duplicate parent run.")


if __name__ == "__main__":
    main()
