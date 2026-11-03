#!/usr/bin/env python3
"""Run a concurrent three-GPU TP1 smoke for the G1 checkpoint sweep."""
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

from entropy_replay.benchmarks import SIX_BENCHMARKS
from entropy_replay.evaluation import load_evaluation, summarize
from entropy_replay.fingerprint import (file_sha256, model_identity, read_signed, signed,
                                        write_json_new)
from entropy_replay.resources import parse_gpu_ids
from entropy_replay.stage2_sweep import CORE_PROTOCOL, validate_suite
from entropy_replay.tracking import tracking_options
from evaluate_stage2_checkpoint_sweep import _export, _validate_training


ASSIGNMENTS = {
    "5": ("aime24", "minerva"),
    "6": ("math500", "gsm8k"),
    "7": ("amc", "olympiad"),
}


def parser():
    result = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    result.add_argument("--run-dir", required=True)
    result.add_argument("--suite-dir", required=True)
    result.add_argument("--output-dir", required=True)
    result.add_argument("--group", choices=("G1",), default="G1")
    result.add_argument("--gpus", default="5,6,7")
    result.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="online")
    result.add_argument("--wandb-project", default="entropy-replay")
    result.add_argument("--wandb-entity", default=os.environ.get("WANDB_ENTITY"))
    result.add_argument("--terminal-progress", choices=("auto", "on", "off"), default="auto")
    action = result.add_mutually_exclusive_group()
    action.add_argument("--execute", action="store_true")
    action.add_argument("--preflight", action="store_true")
    action.add_argument("--resume", action="store_true")
    return result


def _resolve(args):
    if parse_gpu_ids(args.gpus) != ("5", "6", "7"):
        raise ValueError("Smoke is fixed to concurrent TP1 workers on GPUs 5,6,7")
    run = Path(args.run_dir).expanduser().resolve(strict=True)
    suite = Path(args.suite_dir).expanduser().resolve(strict=True)
    output = Path(args.output_dir).expanduser().resolve()
    allowed = (ROOT / "outputs/entropy_replay").resolve()
    label = output.name.lower().replace("-", "").replace("_", "")
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError("Smoke output must be below outputs/entropy_replay")
    if any(token not in label for token in ("g1", "gpu567", "tp1x3", "smoke")):
        raise ValueError("Smoke output name must contain G1, GPU567, TP1x3, and smoke")
    if any(output == source or output.is_relative_to(source) for source in (run, suite)):
        raise ValueError("Smoke output must not overwrite or be nested inside an input")
    return run, suite, output


def _command(args, run, suite, output, model, gpu, benchmarks):
    worker = output / "workers" / f"GPU{gpu}"
    command = [
        sys.executable, "-u", ROOT / "scripts/eval_entropy_replay_suite.py",
        "--model-path", model, "--suite-dir", suite, "--output-dir", worker,
        "--subset", "smoke", "--benchmarks", *benchmarks,
        "--seed", CORE_PROTOCOL["seed"], "--samples", CORE_PROTOCOL["samples"],
        "--batch-size", CORE_PROTOCOL["batch_size"],
        "--prompt-length", CORE_PROTOCOL["prompt_length"],
        "--response-length", CORE_PROTOCOL["response_length"],
        "--gpus", gpu, "--wandb-mode", args.wandb_mode,
        "--wandb-project", args.wandb_project,
        "--wandb-group", f"edcr-{run.name}-G1-step020-smoke-TP1-GPU{gpu}-sweepGPU567",
        "--terminal-progress", args.terminal_progress,
    ]
    if args.wandb_entity:
        command += ["--wandb-entity", args.wandb_entity]
    if worker.exists():
        if not (worker / "evaluation_suite_manifest.json").is_file():
            raise ValueError(f"Unrecognized partial smoke worker directory: {worker}")
        command.append("--resume")
    return worker, command


def _validate_worker(directory, suite_manifest, expected_model, gpu, benchmarks):
    parent = read_signed(Path(directory) / "evaluation_suite_manifest.json")
    result = json.loads((Path(directory) / "benchmark_results.json").read_text("utf-8"))
    resources = {"physical_gpus": gpu, "cuda_local_devices": "0", "tensor_parallel_size": 1}
    if (parent.get("suite_fingerprint") != suite_manifest["fingerprint"]
            or parent.get("subset") != "smoke" or tuple(parent.get("benchmarks", ())) != benchmarks
            or parent.get("model_identity") != expected_model or parent.get("resources") != resources
            or result.get("evaluation_suite_fingerprint") != parent["fingerprint"]
            or result.get("resources") != resources
            or set(result.get("reports", {})) != set(benchmarks)):
        raise ValueError(f"GPU{gpu}: smoke suite identity/result mismatch")
    for name in benchmarks:
        child, groups = load_evaluation(Path(directory) / name)
        report = summarize(groups)
        expected_rows = suite_manifest["datasets"]["smoke"][name]["rows"]
        runtime = read_signed(Path(directory) / name / "runtime_resources.json")
        expected_uuids = runtime.get("physical_gpu_uuids", ())
        worker_probes = runtime.get("ray_worker_probes", ())
        if (report != result["reports"][name] or report["questions"] != expected_rows
                or report["trajectories"] != expected_rows
                or report["judge_error_rate"] != 0
                or report["prompt_truncated_rate"] != 0
                or child.get("data_sha256") != suite_manifest["datasets"]["smoke"][name]["sha256"]
                or any(child.get(key) != expected_model[key]
                       for key in ("model_metadata_sha256", "weight_file_sha256"))
                or child["parameters"].get("gpus") != gpu
                or child["parameters"].get("tensor_parallel_size") != 1
                or runtime.get("rollout_fingerprint") != child["fingerprint"]
                or runtime.get("requested_physical_gpus") != gpu
                or runtime.get("cuda_visible_devices") != gpu
                or runtime.get("torch_visible_gpu_count") != 1
                or runtime.get("ray_cluster_gpu_capacity") != 1
                or runtime.get("tensor_parallel_size") != 1
                or runtime.get("schema_version") != 2
                or len(expected_uuids) != 1
                or not expected_uuids[0].startswith("GPU-")
                or len(worker_probes) != 1
                or worker_probes[0].get("physical_gpu_uuid") != expected_uuids[0]
                or worker_probes[0].get("torch_visible_gpu_count") != 1
                or worker_probes[0].get("torch_current_device") != 0
                or not worker_probes[0].get("cuda_visible_devices")
                or not worker_probes[0].get("cuda_pci_bus_id")):
            raise ValueError(f"GPU{gpu}/{name}: smoke rollout or runtime resource mismatch")
    return {"gpu": gpu, "benchmarks": list(benchmarks),
            "suite_fingerprint": parent["fingerprint"],
            "result_sha256": file_sha256(Path(directory) / "benchmark_results.json")}


def main(argv=None):
    args = parser().parse_args(argv)
    run, suite, output = _resolve(args)
    suite_manifest, _ = validate_suite(suite)
    _, group_manifest, checkpoint_identities = _validate_training(run, [20])
    options_args = argparse.Namespace(
        wandb_mode=args.wandb_mode, wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
        wandb_group=f"edcr-{run.name}-G1-step020-smoke-TP1x3-GPU567",
        seed=CORE_PROTOCOL["seed"], terminal_progress=args.terminal_progress)
    options = tracking_options(options_args)
    identity = signed({
        "schema_version": 1, "group": "G1", "checkpoint": 20,
        "training_root": str(run), "training_run_fingerprint": group_manifest["fingerprint"],
        "checkpoint_identity": checkpoint_identities["20"],
        "suite_directory": str(suite), "suite_fingerprint": suite_manifest["fingerprint"],
        "subset": "smoke", "assignments": {gpu: list(names) for gpu, names in ASSIGNMENTS.items()},
        "resources": {"physical_gpus": "5,6,7", "parallel_workers": 3,
                      "tensor_parallel_size_per_worker": 1},
        "protocol": CORE_PROTOCOL, "tracking": options,
        "source_sha256": file_sha256(Path(__file__)),
    })
    plan = {"checkpoint": 20, "assignments": identity["assignments"],
            "resources": identity["resources"], "output": str(output)}
    if not (args.execute or args.preflight or args.resume):
        print(json.dumps({"dry_run": True, **plan}, ensure_ascii=False, indent=2))
        return
    if args.preflight:
        print(json.dumps({"preflight": "passed", **plan,
                          "note": "Inputs checked; no output, GPU, Ray, or W&B work started."},
                         ensure_ascii=False, indent=2))
        return
    manifest_path = output / "smoke_manifest.json"
    if args.resume:
        if read_signed(manifest_path) != identity:
            raise ValueError("Smoke resume refused: source, suite, resources, or tracking changed")
    else:
        output.mkdir(parents=True, exist_ok=False)
        write_json_new(manifest_path, identity)

    import fcntl
    with (output / ".smoke.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        model = _export(args, run, output, 20, checkpoint_identities["20"], "5")
        expected_model = model_identity(model)
        stop_requested = Event()

        def run_worker(gpu, benchmarks):
            try:
                if stop_requested.is_set():
                    return None
                directory, command = _command(args, run, suite, output, model, gpu, benchmarks)
                subprocess.run([str(value) for value in command], cwd=ROOT, check=True)
                return _validate_worker(directory, suite_manifest, expected_model, gpu, benchmarks)
            except BaseException:
                stop_requested.set()
                raise

        receipts = []
        with ThreadPoolExecutor(max_workers=3, thread_name_prefix="g1-smoke-tp1") as executor:
            futures = [executor.submit(run_worker, gpu, benchmarks)
                       for gpu, benchmarks in ASSIGNMENTS.items()]
            try:
                for future in as_completed(futures):
                    receipt = future.result()
                    if receipt is not None:
                        receipts.append(receipt)
            except BaseException:
                stop_requested.set()
                for future in futures:
                    future.cancel()
                raise
        if len(receipts) != 3 or {name for receipt in receipts
                                  for name in receipt["benchmarks"]} != set(SIX_BENCHMARKS):
            raise ValueError("Concurrent smoke did not complete all six benchmarks")
        receipt = signed({"schema_version": 1, "smoke_fingerprint": identity["fingerprint"],
                          "model_identity": expected_model,
                          "workers": sorted(receipts, key=lambda value: value["gpu"]),
                          "status": "passed"})
        receipt_path = output / "smoke_receipt.json"
        if receipt_path.exists():
            if read_signed(receipt_path) != receipt:
                raise ValueError("Existing smoke receipt differs")
        else:
            write_json_new(receipt_path, receipt)
    print(json.dumps({"status": "passed", **plan, "benchmarks": list(SIX_BENCHMARKS)},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
