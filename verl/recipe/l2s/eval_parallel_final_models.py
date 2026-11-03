"""Seven independent TP1 devices, ten jobs, exact three-sample Stage2 metrics.

GPU4 is never allocated. BASE has one draw; each final Stage2 model has three
independently seeded draws over all six datasets. Raw TP4 results remain saved,
but are NOT mixed into this newly identified pure-TP1 comparison.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from eval_final_models import PROJECT, FINAL_ACTORS, BASE_MODEL, sha, read, write

GPUS = (0, 1, 2, 3, 5, 6, 7)
GROUP = "final4-TP1-GPU0123567-pass1pass3-20261023-v3"
LABELS = ["BASE_native", *FINAL_ACTORS]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--exports-from", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    suite = args.suite_dir.resolve(strict=True)
    output = args.output_dir.resolve()
    exports = args.exports_from.resolve(strict=True)
    manifest = read(suite / "suite_manifest.json")
    counts = {name: item["rows"] for name, item in manifest["datasets"]["full"].items()}
    if counts != {"aime24": 30, "minerva": 272, "math500": 500, "gsm8k": 1319, "amc": 83, "olympiad": 674}:
        raise ValueError("Unexpected six-dataset protocol")
    if not manifest.get("known_error_corrections_sha256") or sha(suite / "known_error_corrections.json") != manifest["known_error_corrections_sha256"]:
        raise ValueError("Known-error correction audit is required")
    for item in manifest["datasets"]["full"].values():
        if sha(suite / item["file"]) != item["sha256"]:
            raise ValueError("Dataset fingerprint changed")
    jobs = [{"key": "BASE_native_sample0", "model": "BASE_native", "sample_index": 0, "seed": 20261008}]
    for sample in range(3):
        for label in FINAL_ACTORS:
            jobs.append({"key": f"{label}_sample{sample}", "model": label,
                         "sample_index": sample, "seed": 20261008 + sample * 1000003})
    identity = {"group": GROUP, "physical_gpus": list(GPUS), "tp_per_job": 1,
                "suite_dir": str(suite), "suite_manifest_sha256": sha(suite / "suite_manifest.json"),
                "counts": counts, "jobs": jobs, "expected_answers": len(jobs) * sum(counts.values()),
                "models": {"BASE_native": str(BASE_MODEL), **{k: str(v) for k, v in FINAL_ACTORS.items()}},
                "exports_from": str(exports), "no_training": True,
                "protocol": {"temperature": 0.9, "top_p": 0.95, "top_k": -1,
                             "native_window": 131072, "input_truncation": False,
                             "base_samples": 1, "stage2_samples": 3,
                             "concurrency_A6000": 16, "concurrency_3090": 8},
                "pass_at_1": "mean correctness across the three independent draws (BASE: one draw)",
                "pass_at_3": "fraction of questions with at least one correct answer in three draws; no bootstrap",
                "source_sha256": {str(p.relative_to(PROJECT)): sha(p) for p in [
                    Path(__file__).resolve(), PROJECT / "verl/recipe/l2s/eval_final_models.py",
                    PROJECT / "verl/verl/trainer/ppo/l2s_eval_trainer.py",
                    PROJECT / "verl/verl/trainer/ppo/eval_result_metrics.py"]},
                "limitations": manifest["limitations"] + ["A6000/3090 use different scheduler concurrency; hardware numerical reproducibility is not guaranteed. Old TP4 samples are not reused."]}
    print(json.dumps(identity, ensure_ascii=False, indent=2), flush=True)
    if not args.execute:
        return
    if output.exists():
        raise FileExistsError(f"Never overwrite an existing parallel run: {output}")
    busy = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"], text=True)
    memory = {int(a): int(b) for a, b in (line.split(",") for line in busy.splitlines())}
    if any(memory[gpu] > 2048 for gpu in GPUS):
        raise RuntimeError("One of the seven requested GPUs is busy; no jobs will be killed")
    output.mkdir(parents=True)
    write(output / "parallel_manifest.json", identity)
    (output / "jobs").mkdir()
    pending = list(jobs)
    active = {}
    completed = []
    failures = []

    def save_state(state="running"):
        write(output / "state.json", {"state": state, "completed_jobs": completed,
                                      "active_jobs": [{"gpu": gpu, "job": data["job"]["key"], "pid": data["process"].pid} for gpu, data in active.items()],
                                      "pending_jobs": [x["key"] for x in pending], "failures": failures,
                                      "total_jobs": len(jobs), "expected_answers": identity["expected_answers"]})

    # Make a TERM request follow the same bounded child cleanup as Ctrl-C.
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"Interrupted by signal {signum}")
    signal.signal(signal.SIGTERM, interrupted)
    try:
        while pending or active:
            for gpu in GPUS:
                if not pending or gpu in active:
                    continue
                job = pending.pop(0)
                target = output / "jobs" / job["key"]
                seqs = 16 if gpu <= 3 else 8
                command = [sys.executable, "-u", str(PROJECT / "verl/recipe/l2s/eval_final_models.py"),
                           "--suite-dir", str(suite), "--output-dir", str(target), "--group", GROUP,
                           "--reuse-exports-from", str(exports), "--single-model", job["model"],
                           "--gpu", str(gpu), "--seed", str(job["seed"]), "--max-num-seqs", str(seqs), "--execute"]
                log = (output / (job["key"] + ".log")).open("x")
                process = subprocess.Popen(command, cwd=PROJECT, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
                                           stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                active[gpu] = {"job": job, "process": process, "log": log}
                write(output / (job["key"] + "_assignment.json"), {**job, "physical_gpu": gpu,
                                                               "local_gpu": 0, "tp": 1, "max_num_seqs": seqs, "command": command})
                print(f"START GPU{gpu}: {job['key']} seed={job['seed']} TP1", flush=True)
            for gpu, data in list(active.items()):
                code = data["process"].poll()
                if code is None:
                    continue
                data["log"].close()
                key = data["job"]["key"]
                state_file = output / "jobs" / key / "state.json"
                state = read(state_file) if state_file.exists() else {}
                if code == 0 and state.get("state") == "finished" and state.get("answers") == sum(counts.values()):
                    completed.append(key)
                    print(f"COMPLETE GPU{gpu}: {key}", flush=True)
                else:
                    failures.append({"job": key, "gpu": gpu, "exit_code": code, "state": state})
                    print(f"FAILED GPU{gpu}: {key}; see {key}.log", flush=True)
                del active[gpu]
            save_state()
            if pending or active:
                time.sleep(3)
        if failures:
            save_state("failed")
            raise RuntimeError("Some jobs failed; saved results remain intact; no automatic retry")
        sys.path.insert(0, str(PROJECT / "verl"))
        from verl.trainer.ppo.eval_result_metrics import summarize_rows
        all_summaries = []
        payload = {}
        for label in LABELS:
            combined = []
            for job in jobs:
                if job["model"] != label:
                    continue
                job_dir = output / "jobs" / job["key"]
                run_manifest = read(job_dir / "run_manifest.json")
                if run_manifest["suite_manifest_sha256"] != identity["suite_manifest_sha256"]:
                    raise ValueError("Cannot combine different dataset versions")
                for path in sorted((job_dir / label / "evaluation").glob("step*_batch*.jsonl")):
                    for line in path.read_text().splitlines():
                        if line.strip():
                            row = json.loads(line)
                            if row["sample_index"] != 0:
                                raise ValueError("Per-seed jobs must generate exactly one sample")
                            row["sample_index"] = job["sample_index"]
                            combined.append(row)
            summaries = summarize_rows(combined, 1 if label == "BASE_native" else 3)
            if {x["benchmark"]: x["questions"] for x in summaries} != counts:
                raise ValueError(f"Missing benchmark questions: {label}")
            for row in summaries:
                row["model"] = label
                all_summaries.append(row)
                for key, value in row.items():
                    if isinstance(value, (float, int)):
                        payload[f"{label}/{row['benchmark']}/{key}"] = value
        write(output / "comparison_metrics.json", all_summaries)
        with (output / "comparison_metrics.csv").open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(all_summaries[0]))
            writer.writeheader()
            writer.writerows(all_summaries)
        write(output / "wandb_summary_payload.json", payload)
        import wandb
        run_id = "p1p3-" + hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
        run = wandb.init(project="entropy-replay-checkpoint50", group=GROUP, name=GROUP + "-summary",
                         id=run_id, resume="allow", mode="online", config=identity)
        run.log(payload)
        run.summary.update(payload)
        url = run.url
        run.finish()
        write(output / "wandb_summary_receipt.json", {"id": run_id, "url": url,
                                                     "payload_sha256": sha(output / "wandb_summary_payload.json")})
        save_state("finished")
    except BaseException:
        for data in active.values():
            try:
                os.killpg(data["process"].pid, signal.SIGINT)
            except ProcessLookupError:
                pass
        deadline = time.monotonic() + 25
        while any(x["process"].poll() is None for x in active.values()) and time.monotonic() < deadline:
            time.sleep(1)
        for data in active.values():
            if data["process"].poll() is None:
                os.killpg(data["process"].pid, signal.SIGTERM)
            data["log"].close()
        save_state("interrupted_or_failed")
        raise


if __name__ == "__main__":
    main()
