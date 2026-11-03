#!/usr/bin/env python3
"""Run the six-dataset 1.5B evaluation as balanced independent TP=1 workers.

The scientific sampling protocol still comes only from the root ``config.py``.
Olympiad is deterministically partitioned by original row position; aggregation
refuses missing, duplicated, or protocol-incompatible shards.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from entropy_replay.benchmarks import suite_inputs, write_suite_reports
from entropy_replay.common.config_schema import SIX_BENCHMARKS, load_config
from entropy_replay.evaluation import load_evaluation, summarize
from entropy_replay.fingerprint import file_sha256, write_json_new


SCIENTIFIC_PARAMETER_KEYS = (
    "samples_per_question", "seed", "prompt_length", "response_length",
    "temperature", "top_p", "top_k", "reject_prompt_truncation",
    "evaluation_mode",
)


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--phase", choices=("prepare", "worker", "run", "aggregate",
                                            "wait-aggregate", "all"),
                       required=True)
    value.add_argument("--worker-index", type=int)
    return value


def paths(config):
    root = Path(config.paths["test_output_root"]).expanduser().resolve() / "G2" / "full"
    return root, root / "raw", root / "_input_shards", root / "parallel_logs"


def job_name(job: dict) -> str:
    if "shard_index" not in job:
        return job["benchmark"]
    return (f'{job["benchmark"]}__shard_{job["shard_index"]}'
            f'_of_{job["num_shards"]}')


def validate_plan(config) -> list[dict]:
    workers = config.test.get("parallel_workers")
    if not isinstance(workers, list) or not workers:
        raise ValueError("TEST.parallel_workers must be a non-empty list")
    gpus, jobs = [], []
    for worker_index, worker in enumerate(workers):
        gpu = worker.get("gpu")
        if not isinstance(gpu, str) or not gpu.isdigit() or gpu in gpus:
            raise ValueError("Parallel worker GPUs must be unique decimal strings")
        gpus.append(gpu)
        if not isinstance(worker.get("jobs"), list) or not worker["jobs"]:
            raise ValueError(f"Worker {worker_index} has no jobs")
        for order, job in enumerate(worker["jobs"]):
            benchmark = job.get("benchmark")
            if benchmark not in SIX_BENCHMARKS:
                raise ValueError(f"Unknown benchmark: {benchmark}")
            has_shard = "shard_index" in job or "num_shards" in job
            if has_shard:
                count, index = job.get("num_shards"), job.get("shard_index")
                if (type(count) is not int or count < 2 or type(index) is not int
                        or not 0 <= index < count):
                    raise ValueError(f"Invalid shard declaration: {job}")
            jobs.append({**job, "gpu": gpu, "worker_index": worker_index, "order": order})
    for benchmark in SIX_BENCHMARKS:
        entries = [job for job in jobs if job["benchmark"] == benchmark]
        if not entries:
            raise ValueError(f"Benchmark is unassigned: {benchmark}")
        shard_counts = {job.get("num_shards", 1) for job in entries}
        if len(shard_counts) != 1:
            raise ValueError(f"Mixed shard counts for {benchmark}")
        count = shard_counts.pop()
        indices = sorted(job.get("shard_index", 0) for job in entries)
        if indices != list(range(count)):
            raise ValueError(f"Shards for {benchmark} are missing or duplicated: {indices}")
    return jobs


def prepare(config) -> dict:
    import pyarrow as pa
    import pyarrow.parquet as pq

    jobs = validate_plan(config)
    root, raw, shards, logs = paths(config)
    for directory in (root, raw, shards, logs):
        directory.mkdir(parents=True, exist_ok=True)
    _, inputs = suite_inputs(config.paths["test_suite_dir"], "full")
    records = []
    for job in jobs:
        source = inputs[job["benchmark"]]
        if "shard_index" not in job:
            data_path, rows = source, pq.ParquetFile(source).metadata.num_rows
            indices = None
        else:
            count, index = job["num_shards"], job["shard_index"]
            table = pq.read_table(source)
            indices = list(range(index, table.num_rows, count))
            data_path = shards / f"{job_name(job)}.parquet"
            expected = table.take(pa.array(indices, type=pa.int64()))
            if data_path.exists():
                actual = pq.read_table(data_path)
                if not actual.equals(expected):
                    raise ValueError(f"Existing deterministic shard differs: {data_path}")
            else:
                temporary = data_path.with_suffix(".parquet.tmp")
                pq.write_table(expected, temporary, compression="zstd")
                os.replace(temporary, data_path)
            rows = len(indices)
        records.append({**job, "job_name": job_name(job), "source": str(source),
                        "source_sha256": file_sha256(source), "data_path": str(data_path),
                        "data_sha256": file_sha256(data_path), "rows": rows,
                        "row_indices": indices})
    manifest = {"schema_version": 1, "model_path": config.paths["test_models"]["G2"],
                "output_root": str(root), "batch_size": config.test["batch_size"],
                "jobs": records}
    manifest_path = root / "parallel_plan.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text("utf-8")) != manifest:
            raise ValueError("Parallel evaluation plan changed; choose a new output directory")
    else:
        write_json_new(manifest_path, manifest)
    return manifest


def collect_command(config, record: dict, output: Path) -> list[str]:
    test = config.test
    command = [
        sys.executable, "-u", str(ROOT / "scripts/eval_entropy_replay.py"), "collect",
        "--model-path", config.paths["test_models"]["G2"],
        "--data-path", record["data_path"], "--output-dir", str(output),
        "--seed", str(test["seed"]), "--samples", str(test["samples_per_question"]),
        "--num-questions", str(record["rows"]), "--response-length", str(test["response_length"]),
        "--prompt-length", str(test["prompt_length"]), "--batch-size", str(test["batch_size"]),
        "--temperature", str(test["temperature"]), "--top-p", str(test["top_p"]),
        "--top-k", str(test["top_k"]), "--gpu-memory-utilization",
        str(test["gpu_memory_utilization"]), "--ray-cpus", str(test["ray_num_cpus"]),
        "--report-every", str(test["report_every"]), "--refresh-seconds",
        str(test["refresh_seconds"]), "--gpu-poll-seconds", str(test["gpu_poll_seconds"]),
        "--gpus", record["gpu"], "--wandb-mode", "offline", "--wandb-project",
        config.runtime["wandb_project"], "--wandb-group", config.runtime["wandb_group"],
        "--terminal-progress", "on",
    ]
    if (output / "manifest.json").is_file():
        command.append("--resume")
    return command


def run_worker(config, worker_index: int) -> int:
    manifest = prepare(config)
    root, raw, _, _ = paths(config)
    jobs = sorted((job for job in manifest["jobs"] if job["worker_index"] == worker_index),
                  key=lambda job: job["order"])
    if not jobs:
        raise ValueError(f"No jobs for worker {worker_index}")
    gpu = jobs[0]["gpu"]
    temporary = Path(f"/home/czhu/workplace/t{gpu}")
    ray_temporary = Path(f"/home/czhu/workplace/r{gpu}")
    temporary.mkdir(parents=True, exist_ok=True)
    ray_temporary.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment.update({"TMPDIR": str(temporary), "RAY_TMPDIR": str(ray_temporary),
                        "HF_HOME": str(ROOT / "outputs/tmp/huggingface"),
                        "ENTROPY_INDEPENDENT_GPU_LEASES": "1"})
    for record in jobs:
        output = raw / record["job_name"]
        print(f'[GPU {gpu}] starting {record["job_name"]} ({record["rows"]} questions)', flush=True)
        subprocess.run(collect_command(config, record, output), check=True, cwd=ROOT,
                       env=environment)
        print(f'[GPU {gpu}] completed {record["job_name"]}', flush=True)
    return 0


def run_all(config) -> int:
    manifest = prepare(config)
    _, _, _, logs = paths(config)
    worker_indices = sorted({job["worker_index"] for job in manifest["jobs"]})
    processes, streams = [], []
    try:
        for index in worker_indices:
            stream = (logs / f"worker_{index}.log").open("a", encoding="utf-8")
            streams.append(stream)
            command = [sys.executable, "-u", str(Path(__file__).resolve()),
                       "--phase", "worker", "--worker-index", str(index)]
            processes.append((index, subprocess.Popen(command, cwd=ROOT, stdout=stream,
                                                       stderr=subprocess.STDOUT)))
        failures = []
        for index, process in processes:
            code = process.wait()
            if code:
                failures.append((index, code))
        if failures:
            raise RuntimeError(f"Parallel evaluation workers failed: {failures}")
    finally:
        for stream in streams:
            stream.close()
    aggregate(config)
    return 0


def _compatible(reference: dict, current: dict) -> bool:
    if (reference["weight_file_sha256"] != current["weight_file_sha256"]
            or reference["model_metadata_sha256"] != current["model_metadata_sha256"]
            or reference["source_sha256"] != current["source_sha256"]):
        return False
    return all(reference["parameters"][key] == current["parameters"][key]
               for key in SCIENTIFIC_PARAMETER_KEYS)


def aggregate(config) -> dict:
    import pyarrow.parquet as pq

    manifest = prepare(config)
    root, raw, _, _ = paths(config)
    _, inputs = suite_inputs(config.paths["test_suite_dir"], "full")
    reports, fingerprints, protocols = {}, {}, {}
    reference = None
    for benchmark in SIX_BENCHMARKS:
        records = [job for job in manifest["jobs"] if job["benchmark"] == benchmark]
        combined, benchmark_fingerprints = {}, []
        for record in sorted(records, key=lambda row: row.get("shard_index", 0)):
            rollout, groups = load_evaluation(raw / record["job_name"])
            if reference is None:
                reference = rollout
            elif not _compatible(reference, rollout):
                raise ValueError(f"Model/grader/sampling protocol differs for {record['job_name']}")
            overlap = set(combined).intersection(groups)
            if overlap:
                raise ValueError(f"Duplicate questions while merging {benchmark}: {len(overlap)}")
            combined.update(groups)
            benchmark_fingerprints.append(rollout["fingerprint"])
            protocols[record["job_name"]] = rollout["parameters"]
        expected = pq.ParquetFile(inputs[benchmark]).metadata.num_rows
        if len(combined) != expected:
            raise ValueError(f"{benchmark} merged question count {len(combined)} != {expected}")
        reports[benchmark] = summarize(combined)
        fingerprints[benchmark] = benchmark_fingerprints
    result = {
        "schema_version": 2, "subset": "full",
        "protocol": {key: config.test[key] for key in
                     ("seed", "samples_per_question", "prompt_length", "response_length",
                      "temperature", "top_p", "top_k")},
        "parallel_plan": manifest["jobs"], "per_job_protocol": protocols,
        "reports": reports, "rollout_fingerprints": fingerprints,
        "warning": ("Accuracy is mean Pass@1 over all sampled responses; observed Pass@k is "
                    "question-level any-success. Best single round is a post-hoc diagnostic. "
                    "Olympiad shards are merged only after exact no-overlap/full-coverage checks."),
    }
    write_suite_reports(root, result)
    print(f"Saved {root / 'benchmark_results.csv'} and benchmark_results.json")
    return result


def wait_and_aggregate(config, poll_seconds: int = 60) -> dict:
    """Wait for every independent worker output, then run strict aggregation."""
    manifest = prepare(config)
    _, raw, _, _ = paths(config)
    names = [record["job_name"] for record in manifest["jobs"]]
    while True:
        pending = []
        for name in names:
            summary_path = raw / name / "summary.json"
            try:
                complete = json.loads(summary_path.read_text("utf-8")).get("complete") is True
            except (FileNotFoundError, json.JSONDecodeError):
                complete = False
            if not complete:
                pending.append(name)
        print(f"Waiting for {len(pending)}/{len(names)} jobs: {', '.join(pending)}", flush=True)
        if not pending:
            return aggregate(config)
        time.sleep(poll_seconds)


def main() -> int:
    args = parser().parse_args()
    config = load_config()
    if args.phase == "prepare":
        print(json.dumps(prepare(config), ensure_ascii=False, indent=2))
        return 0
    if args.phase == "worker":
        if args.worker_index is None:
            raise ValueError("--worker-index is required for worker phase")
        return run_worker(config, args.worker_index)
    if args.phase == "aggregate":
        aggregate(config)
        return 0
    if args.phase == "wait-aggregate":
        wait_and_aggregate(config)
        return 0
    if args.phase in ("run", "all"):
        return run_all(config)
    raise AssertionError(args.phase)


if __name__ == "__main__":
    raise SystemExit(main())
