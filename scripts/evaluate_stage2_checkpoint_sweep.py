#!/usr/bin/env python3
"""Evaluate all G1 checkpoints on six benchmarks without re-running Stage1."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Event

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "scripts", ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from entropy_replay.benchmarks import EXPECTED_ROWS, SIX_BENCHMARKS
from entropy_replay.edcr_protocol import GROUPS, completed_run
from entropy_replay.fingerprint import (experiment_sources, file_sha256, model_identity, read_signed,
                                        signed, verify_sources)
from entropy_replay.resources import parse_gpu_ids, validate_tensor_parallel_config
from entropy_replay.stage2_sweep import (CORE_PROTOCOL, TOPOLOGY_CAVEAT, aggregate_rows,
                                         build_report, checkpoint_steps, claim_sweep,
                                         make_stage1_reference,
                                         validate_evaluation, validate_suite,
                                         verify_stage1_reference, write_aggregates,
                                         write_wandb_summary)
from entropy_replay.tracking import tracking_options
from export_entropy_replay_checkpoint import check_checkpoint


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--run-dir", required=True, help="Completed formal EDCR training root")
    p.add_argument("--suite-dir", required=True, help="Prepared full six-benchmark suite")
    p.add_argument("--stage1-eval-dir", required=True, help="Existing Stage1 six-benchmark result")
    p.add_argument("--output-dir", required=True, help="New G1-only sweep output")
    p.add_argument("--group", choices=("G1",), default="G1")
    p.add_argument("--checkpoint-start", type=int, default=20)
    p.add_argument("--checkpoint-stop", type=int, default=400)
    p.add_argument("--checkpoint-interval", type=int, default=20)
    p.add_argument("--gpus", default="5,6,7")
    p.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="online")
    p.add_argument("--wandb-project", default="entropy-replay")
    p.add_argument("--wandb-entity", default=os.environ.get("WANDB_ENTITY"))
    p.add_argument("--terminal-progress", choices=("auto", "on", "off"), default="auto")
    action = p.add_mutually_exclusive_group()
    action.add_argument("--execute", action="store_true")
    action.add_argument("--preflight", action="store_true")
    action.add_argument("--resume", action="store_true")
    return p


def _resolve_and_validate(args):
    steps = checkpoint_steps(args.checkpoint_start, args.checkpoint_stop,
                             args.checkpoint_interval)
    if steps != list(range(20, 401, 20)):
        raise ValueError("Formal G1 sweep is fixed to checkpoints 20,40,...,400")
    gpu_ids = parse_gpu_ids(args.gpus)
    if gpu_ids != ("5", "6", "7"):
        raise ValueError("Formal G1 sweep is fixed to three independent TP1 workers on GPUs 5,6,7")
    run = Path(args.run_dir).expanduser().resolve(strict=True)
    suite = Path(args.suite_dir).expanduser().resolve(strict=True)
    stage1 = Path(args.stage1_eval_dir).expanduser().resolve(strict=True)
    output = Path(args.output_dir).expanduser().resolve()
    allowed = (ROOT / "outputs/entropy_replay").resolve()
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError("Sweep output must be a new directory below outputs/entropy_replay")
    label = output.name.lower().replace("-", "").replace("_", "")
    if any(token not in label for token in ("g1", "gpu567", "tp1x3")):
        raise ValueError("Sweep output directory name must explicitly contain G1, GPU567, and TP1x3")
    for source in (run, suite, stage1):
        if output == source or source.is_relative_to(output):
            raise ValueError("Sweep output must not contain or replace an input directory")
    for read_only in (suite, stage1, run / "G1"):
        if output.is_relative_to(read_only):
            raise ValueError("Sweep output must not be nested inside a read-only suite/evaluation/training input")
    options_args = argparse.Namespace(
        wandb_mode=args.wandb_mode, wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
        wandb_group=f"edcr-{run.name}-G1-sweep-TP1x3-GPU567",
        seed=CORE_PROTOCOL["seed"], terminal_progress=args.terminal_progress)
    options = tracking_options(options_args)
    return steps, run, suite, stage1, output, options


def _validate_training(run, steps):
    suite_descriptor = read_signed(run / "edcr_suite_manifest.json")
    if suite_descriptor.get("arguments", {}).get("steps") != 400:
        raise ValueError("G1 sweep requires the completed 400-step formal EDCR run")
    group_run = run / "G1"
    if not completed_run(group_run, 400):
        raise ValueError("G1 training is not marked complete at step 400")
    group_manifest = None
    checkpoints = {}
    checkpoint_identities = {}
    for step in steps:
        manifest, actor, shards = check_checkpoint(group_run, step)
        if group_manifest is None:
            group_manifest = manifest
        elif manifest != group_manifest:
            raise ValueError("G1 run manifest changed while scanning checkpoints")
        checkpoints[step] = {"actor": actor, "shards": shards}
        checkpoint_identities[str(step)] = _checkpoint_identity(actor, shards)
    replay = group_manifest["resolved_config"]["actor_rollout_ref"]["actor"].get("replay", {})
    if (group_manifest.get("mode") != GROUPS["G1"]["mode"]
            or replay.get("token_policy") != GROUPS["G1"]["policy"]):
        raise ValueError("Training directory is not the declared G1 protocol")
    if group_manifest.get("model_identity") != suite_descriptor.get("stage1"):
        raise ValueError("G1 training and EDCR suite disagree on the Stage1 source model")
    config = json.loads((checkpoints[steps[0]]["actor"] / "huggingface/config.json").read_text("utf-8"))
    validate_tensor_parallel_config(config, 1)
    return suite_descriptor, group_manifest, checkpoint_identities


def worker_assignments(steps, gpu_ids=("5", "6", "7")):
    """Deterministically stripe checkpoints across single-GPU workers."""
    if not gpu_ids or len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError("Worker GPUs must be a non-empty distinct sequence")
    return {gpu: list(steps[index::len(gpu_ids)]) for index, gpu in enumerate(gpu_ids)}


def _checkpoint_identity(actor, shards):
    """Bind every source file that affects a four-way checkpoint export."""
    actor = Path(actor).resolve(strict=True)
    files = [*shards, actor / "fsdp_config.json",
             *sorted((actor / "huggingface").rglob("*"))]
    resolved_shards = {Path(path).resolve(strict=True) for path in shards}
    result = {}
    for path in files:
        path = Path(path).resolve(strict=True)
        if not path.is_relative_to(actor):
            raise ValueError(f"Invalid checkpoint source file: {path}")
        if not path.is_file():
            continue
        if path in resolved_shards and path.stat().st_size == 0:
            raise ValueError(f"Invalid empty checkpoint shard: {path}")
        name = str(path.relative_to(actor)).replace("\\", "/")
        result[name] = {"size": path.stat().st_size, "sha256": file_sha256(path)}
    return result


def _verify_checkpoint_identity(run, step, expected):
    _, actor, shards = check_checkpoint(Path(run) / "G1", step)
    if _checkpoint_identity(actor, shards) != expected:
        raise ValueError(f"G1 checkpoint {step} changed after sweep preflight")


def _sweep_identity(args, steps, run, suite_manifest, stage1_reference,
                    suite_descriptor, group_manifest, checkpoint_identities, options):
    return signed({
        "schema_version": 1,
        "group": "G1",
        "training_root": str(run),
        "training_suite_fingerprint": suite_descriptor["fingerprint"],
        "training_run_fingerprint": group_manifest["fingerprint"],
        "stage1_model_identity": suite_descriptor["stage1"],
        "checkpoint_steps": steps,
        "checkpoint_identities": checkpoint_identities,
        "benchmark_suite_directory": str(Path(args.suite_dir).expanduser().resolve()),
        "benchmark_suite_fingerprint": suite_manifest["fingerprint"],
        "benchmarks": list(SIX_BENCHMARKS),
        "expected_questions_per_checkpoint": sum(EXPECTED_ROWS.values()),
        "expected_stage2_trajectories": len(steps) * sum(EXPECTED_ROWS.values()),
        "stage1_reference_fingerprint": stage1_reference["fingerprint"],
        "evaluation_protocol": {**CORE_PROTOCOL, "temperature": 1, "top_p": 1, "top_k": -1},
        "resources": {"physical_gpus": args.gpus, "worker_assignments": worker_assignments(steps),
                      "cuda_local_device_per_worker": "0", "parallel_workers": 3,
                      "tensor_parallel_size_per_worker": 1, "training_checkpoint_shards": 4},
        "tracking": options,
        "topology_caveat": TOPOLOGY_CAVEAT,
        "source_sha256": {**experiment_sources(),
                          "scripts/evaluate_stage2_checkpoint_sweep.py": file_sha256(Path(__file__))},
    })


def _run(command):
    subprocess.run([str(value) for value in command], cwd=ROOT, check=True)


def _export(args, run, output, step, checkpoint_identity, gpu):
    _verify_checkpoint_identity(run, step, checkpoint_identity)
    model = output / "models" / f"G1_step_{step:03d}"
    _run([sys.executable, "-u", ROOT / "scripts/export_entropy_replay_checkpoint.py",
          "--run-dir", run / "G1", "--step", step, "--output-dir", model,
          "--gpus", gpu])
    return model


def _evaluate(args, run, suite, output, model, step, gpu):
    evaluation = output / "evaluations" / f"G1_step_{step:03d}"
    command = [sys.executable, "-u", ROOT / "scripts/eval_entropy_replay_suite.py",
               "--model-path", model, "--suite-dir", suite, "--output-dir", evaluation,
               "--subset", "full", "--benchmarks", *SIX_BENCHMARKS,
               "--seed", CORE_PROTOCOL["seed"], "--samples", CORE_PROTOCOL["samples"],
               "--batch-size", CORE_PROTOCOL["batch_size"],
               "--prompt-length", CORE_PROTOCOL["prompt_length"],
               "--response-length", CORE_PROTOCOL["response_length"],
               "--gpus", gpu, "--wandb-mode", args.wandb_mode,
               "--wandb-project", args.wandb_project,
               "--wandb-group", f"edcr-{run.name}-G1-step{step:03d}-TP1-GPU{gpu}-sweepGPU567",
               "--terminal-progress", args.terminal_progress]
    if args.wandb_entity:
        command += ["--wandb-entity", args.wandb_entity]
    if evaluation.exists():
        if not (evaluation / "evaluation_suite_manifest.json").is_file():
            raise ValueError(f"Unrecognized partial evaluation directory: {evaluation}")
        command.append("--resume")
    _run(command)
    return evaluation


def main(argv=None):
    args = parser().parse_args(argv)
    steps, run, suite, stage1_dir, output, options = _resolve_and_validate(args)
    verify_sources()
    suite_descriptor, group_manifest, checkpoint_identities = _validate_training(run, steps)
    suite_manifest, _ = validate_suite(suite)
    stage1_reference, stage1 = make_stage1_reference(
        stage1_dir, suite_manifest, suite_descriptor["stage1"])
    identity = _sweep_identity(args, steps, run, suite_manifest, stage1_reference,
                               suite_descriptor, group_manifest, checkpoint_identities, options)
    plan = {
        "group": "G1", "checkpoints": steps, "checkpoint_count": len(steps),
        "benchmarks": list(SIX_BENCHMARKS), "dataset_tasks": len(steps) * len(SIX_BENCHMARKS),
        "stage2_trajectories": len(steps) * sum(EXPECTED_ROWS.values()),
        "stage1": "validated existing result; no inference scheduled",
        "resources": identity["resources"], "output": str(output),
    }
    if not (args.execute or args.preflight or args.resume):
        print(json.dumps({"dry_run": True, **plan,
                          "note": "All inputs and 20 four-shard checkpoints validated; no output/GPU/W&B work."},
                         ensure_ascii=False, indent=2))
        return
    if args.preflight:
        print(json.dumps({"preflight": "passed", **plan,
                          "note": "No output directory created and no GPU/W&B task started."},
                         ensure_ascii=False, indent=2))
        return

    claim_sweep(output, identity, stage1_reference, resume=args.resume)

    # Serialize launchers for this sweep. Each worker owns one physical GPU through
    # the existing per-card lease and processes its deterministic checkpoint stripe.
    import fcntl
    with (output / ".sweep.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        validations = {}
        assignments = worker_assignments(steps, parse_gpu_ids(args.gpus))
        stop_requested = Event()

        def run_worker(gpu, assigned_steps):
            completed = {}
            try:
                for step in assigned_steps:
                    if stop_requested.is_set():
                        break
                    model = _export(args, run, output, step, checkpoint_identities[str(step)], gpu)
                    evaluation = _evaluate(args, run, suite, output, model, step, gpu)
                    validated = validate_evaluation(
                        evaluation, suite_manifest, model_identity(model),
                        require_runtime_receipt=True)
                    expected = {"physical_gpus": gpu, "tensor_parallel_size": 1}
                    if validated["resources"] != expected:
                        raise ValueError(
                            f"G1 step {step} was not generated by the assigned TP1/GPU{gpu} worker")
                    completed[step] = validated
            except BaseException:
                stop_requested.set()
                raise
            return completed

        with ThreadPoolExecutor(max_workers=3, thread_name_prefix="g1-tp1") as executor:
            futures = {executor.submit(run_worker, gpu, assigned): gpu
                       for gpu, assigned in assignments.items()}
            try:
                for future in as_completed(futures):
                    result = future.result()
                    if set(validations) & set(result):
                        raise ValueError("A checkpoint was evaluated by more than one worker")
                    validations.update(result)
            except BaseException:
                stop_requested.set()
                for future in futures:
                    future.cancel()
                raise

        verify_stage1_reference(stage1_reference)
        rows = aggregate_rows(stage1, validations)
        aggregate_receipt = write_aggregates(output / "aggregate", rows)
        build_report(output / "report", rows, aggregate_receipt)
        write_wandb_summary(output, rows, aggregate_receipt, options, identity["fingerprint"])
        verify_stage1_reference(stage1_reference)

    print(json.dumps({"status": "complete", **plan, "aggregate_points": 21,
                      "aggregate_rows": len(rows), "topology_caveat": TOPOLOGY_CAVEAT},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
