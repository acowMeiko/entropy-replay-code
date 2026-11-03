"""Standalone prefix-recovery pilot; it never imports or updates Stage2/G2 code."""
from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import subprocess
import sys
import tempfile
import time

from .fingerprint import PROJECT_ROOT, digest, file_sha256, question_key


SCHEMA_VERSION = 1
CONDITIONS = ("B0", "B1", "P1", "P2", "P3", "P4-", "P4+")
FINAL_CUES = re.compile(
    r"(?:\\boxed\s*\{|</think>|<\|endoftext\|>|final\s+answer|the\s+answer\s+is)", re.I)
HTML_OR_CONTAMINATION = re.compile(r"</?(?:html|body|script|tool|assistant|user)\b|<\|(?:User|Assistant)\|>", re.I)
MATH_RELATION = re.compile(r"(?:=|<=|>=|<|>|\\(?:implies|Rightarrow|therefore|because|frac|sum|prod)|\b(?:hence|thus|so)\b)", re.I)


def load_probe_config():
    """Load the sole editable configuration without importing training entrypoints."""
    import importlib.util
    path = PROJECT_ROOT / "config.py"
    spec = importlib.util.spec_from_file_location("entropy_project_config", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return dict(module.PREFIX_PROBE)


def atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", dir=path.parent,
                                         suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def atomic_json(path, value):
    atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True,
                                 allow_nan=False) + "\n")


def write_jsonl(path, rows):
    atomic_text(path, "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
                              for row in rows))


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    # str.splitlines() also splits valid JSON strings at Unicode U+2028/U+2029.
    # JSONL has exactly one ASCII LF delimiter, so split only on "\n".
    return [json.loads(line) for line in path.read_text("utf-8").split("\n") if line.strip()]


@contextmanager
def run_lock(directory):
    import fcntl
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".prefix_probe.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another prefix pilot process owns {directory}") from error
        yield


def _normal(value):
    if isinstance(value, dict):
        return {str(k): _normal(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normal(v) for v in value]
    if hasattr(value, "tolist"):
        return _normal(value.tolist())
    if hasattr(value, "item"):
        return _normal(value.item())
    return value


def validate_config(config):
    required = {
        "run_name", "base_model", "stage1_model", "train_file", "test_suite_dir",
        "output_root", "seed", "target_questions", "development_questions",
        "confirmation_questions", "max_screen_questions", "screen_chunk_questions",
        "candidate_source_mode", "priority_rollout_files",
        "stage1_screen_samples", "base_samples_per_question",
        "probe_samples_per_condition", "conditions", "prompt_length",
        "total_response_length", "temperature", "top_p", "top_k", "gpu_ids",
        "gpu_pools", "teacher_force_chunk_tokens",
    }
    missing = required - set(config)
    if missing:
        raise ValueError(f"PREFIX_PROBE missing fields: {sorted(missing)}")
    if tuple(config["conditions"]) != CONDITIONS:
        raise ValueError(f"PREFIX_PROBE.conditions must be exactly {list(CONDITIONS)}")
    if config["target_questions"] != (config["development_questions"]
                                      + config["confirmation_questions"]):
        raise ValueError("Development and confirmation counts must sum to target_questions")
    if config["stage1_screen_samples"] != 8 or config["probe_samples_per_condition"] != 4:
        raise ValueError("The declared experiment requires screen n=8 and probe n=4")
    if config["temperature"] != 1.2 or config["top_p"] != 1.0 or config["top_k"] != -1:
        raise ValueError("The declared experiment requires temperature=1.2, top_p=1, top_k=-1")
    if config["candidate_source_mode"] != "old_n4_all_wrong_only":
        raise ValueError("Prefix pilot candidates must come from old n=4 all-wrong groups")
    if config["max_screen_questions"] != 1000 or config["screen_chunk_questions"] != 1000:
        raise ValueError("This pilot must screen the fixed 1000-question pool in one model load")
    from .resources import parse_gpu_ids
    ids = parse_gpu_ids(config["gpu_ids"])
    if ids != ("0", "1", "2", "3", "5", "6", "7"):
        raise ValueError("Prefix pilot must use physical GPUs 0,1,2,3,5,6,7; GPU4 is excluded")
    declared = []
    for name in ("fast", "3090"):
        pool = config["gpu_pools"].get(name)
        if not pool or not pool.get("gpu_ids") or not pool.get("batch_candidates"):
            raise ValueError(f"Invalid GPU pool: {name}")
        declared.extend(map(str, pool["gpu_ids"]))
        if any(type(n) is not int or n < 1 for n in pool["batch_candidates"]):
            raise ValueError(f"Invalid batch candidates: {name}")
    if tuple(declared) != ids or "4" in declared:
        raise ValueError("GPU pool membership differs from gpu_ids")
    if float(config["worker_exit_grace_seconds"]) <= 0:
        raise ValueError("worker_exit_grace_seconds must be positive")
    for key in ("base_model", "stage1_model"):
        model = Path(config[key]).expanduser().resolve()
        if not (model / "config.json").is_file() or not (model / "tokenizer.json").is_file():
            raise FileNotFoundError(f"Invalid local HF model in PREFIX_PROBE.{key}: {model}")
        if not list(model.glob("*.safetensors")):
            raise FileNotFoundError(f"No safetensors weights in {model}")
    if not Path(config["train_file"]).is_file():
        raise FileNotFoundError(config["train_file"])
    if not (Path(config["test_suite_dir"]) / "suite_manifest.json").is_file():
        raise FileNotFoundError(config["test_suite_dir"])
    return config


def run_directory(config):
    return Path(config["output_root"]).expanduser().resolve() / config["run_name"]


def _config_identity(config):
    return {"schema_version": SCHEMA_VERSION, "experiment": "prefix_recovery_pilot",
            "config": config, "source_sha256": file_sha256(Path(__file__))}


def ensure_run(config, resume):
    directory = run_directory(config)
    descriptor = {**_config_identity(config), "fingerprint": digest(_config_identity(config))}
    path = directory / "config.json"
    if path.exists():
        existing = json.loads(path.read_text("utf-8"))
        if existing != descriptor:
            raise RuntimeError("Existing prefix-pilot config/source differs; choose a new run_name")
    else:
        if resume:
            raise RuntimeError(f"Cannot resume missing run: {directory}")
        directory.mkdir(parents=True, exist_ok=False)
        atomic_json(path, descriptor)
    return directory, descriptor


def problem_text(messages):
    return "\n".join(str(item.get("content", "")) for item in messages if item.get("role") == "user")


def problem_key(messages):
    text = problem_text(messages)
    text = re.sub(r"\s*Let's think step by step and output the final answer within \\boxed\{\}\.\s*$",
                  "", text, flags=re.I)
    return hashlib.sha256(" ".join(text.split()).encode("utf-8")).hexdigest()


def load_test_problem_keys(suite_dir):
    import pyarrow.parquet as pq
    keys = set()
    for path in sorted(Path(suite_dir).glob("*_full.parquet")):
        for row in pq.read_table(path, columns=["prompt"]).to_pylist():
            keys.add(problem_key(_normal(row["prompt"])))
    return keys


def load_training_questions(config):
    import pyarrow.parquet as pq
    rows = pq.read_table(config["train_file"], columns=["prompt", "reward_model", "extra_info"]).to_pylist()
    by_key, conflicts = {}, set()
    truth_hashes = defaultdict(set)
    for position, raw in enumerate(rows):
        messages = _normal(raw["prompt"])
        reward = _normal(raw["reward_model"])
        truth = reward.get("ground_truth") if isinstance(reward, dict) else None
        if not isinstance(messages, list) or truth is None:
            continue
        key = question_key(messages)
        truth_hashes[key].add(digest(truth))
        by_key.setdefault(key, {
            "question_id": f"row-{position}", "row_position": position,
            "source_index": _normal(raw.get("extra_info", {})).get("index")
            if isinstance(_normal(raw.get("extra_info", {})), dict) else None,
            "question_key": key, "problem_key": problem_key(messages),
            "messages": messages, "ground_truth": truth,
        })
    conflicts = {key for key, values in truth_hashes.items() if len(values) > 1}
    test_keys = load_test_problem_keys(config["test_suite_dir"])
    return [row for key, row in by_key.items()
            if key not in conflicts and row["problem_key"] not in test_keys], {
                "rows": len(rows), "unique_questions": len(by_key),
                "conflicting_questions": len(conflicts), "test_problem_keys": len(test_keys),
            }


def priority_problem_keys(paths):
    result = set()
    for value in paths:
        path = Path(value)
        if path.is_dir():
            files = sorted(path.glob("*.jsonl"),
                           key=lambda item: (int(item.stem) if item.stem.isdigit() else sys.maxsize,
                                             item.name))
        elif path.is_file():
            files = [path]
        else:
            continue
        # A question is eligible if any single historical step contains exactly
        # four scored rollouts and all four are wrong. Do not merge the same
        # question across training steps because that would change "K=0 at a step"
        # into the much stronger "never correct during the whole run" condition.
        for file_path in files:
            groups = defaultdict(list)
            for row in read_jsonl(file_path):
                identifier = str(row.get("question_group_id", row.get("input", "")))
                groups[identifier].append(row)
            for rows in groups.values():
                if len(rows) != 4 or any(float(row.get("score", 0)) > 0 for row in rows):
                    continue
                rendered = str(rows[0].get("input", ""))
                match = re.search(r"<｜User｜>(.*?)<｜Assistant｜>", rendered, flags=re.S)
                if match:
                    normalized = " ".join(match.group(1).split())
                    result.add(hashlib.sha256(normalized.encode("utf-8")).hexdigest())
    return result


def ordered_candidates(config):
    questions, audit = load_training_questions(config)
    priority = priority_problem_keys(config.get("priority_rollout_files", ()))
    if config["candidate_source_mode"] == "old_n4_all_wrong_only":
        questions = [row for row in questions if row["problem_key"] in priority]
    rng = random.Random(config["seed"])
    rng.shuffle(questions)
    selected = questions[:config["max_screen_questions"]]
    return selected, {
        **audit,
        "candidate_source_mode": config["candidate_source_mode"],
        "old_n4_all_wrong_unique_keys": len(priority),
        "eligible_old_n4_questions": len(questions),
        "selected_screen_questions": len(selected),
    }


def load_tokenizers(config):
    from transformers import AutoTokenizer
    base = AutoTokenizer.from_pretrained(config["base_model"], local_files_only=True,
                                         trust_remote_code=False, use_fast=True)
    stage1 = AutoTokenizer.from_pretrained(config["stage1_model"], local_files_only=True,
                                           trust_remote_code=False, use_fast=True)
    fields = ("eos_token_id", "pad_token_id", "bos_token_id", "chat_template")
    mismatch = [name for name in fields if getattr(base, name, None) != getattr(stage1, name, None)]
    if base.get_vocab() != stage1.get_vocab():
        mismatch.append("vocabulary")
    if mismatch:
        raise ValueError(f"Base and Step150 tokenizer semantics differ: {mismatch}")
    return base, stage1


def rendered_prompt_ids(tokenizer, messages, limit):
    ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    if len(ids) > limit:
        raise ValueError(f"Prompt has {len(ids)} tokens, exceeding fixed limit {limit}")
    return list(map(int, ids))


def preflight(config):
    validate_config(config)
    questions, audit = ordered_candidates(config)
    base, stage1 = load_tokenizers(config)
    sample_lengths = [len(rendered_prompt_ids(stage1, row["messages"], config["prompt_length"]))
                      for row in questions[:8]]
    result = {
        "preflight": "passed", "output": str(run_directory(config)),
        "eligible_candidates_before_token_length_check": len(questions),
        "data_audit": audit, "sample_prompt_lengths": sample_lengths,
        "tokenizers_semantically_equal": base.get_vocab() == stage1.get_vocab(),
        "physical_gpus": config["gpu_ids"], "tensor_parallel_per_worker": 1,
        "note": "No output directory, model weights, CUDA, Ray, or vLLM engine was created.",
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def sampling_seed(config_seed, task_id):
    return int(digest([int(config_seed), str(task_id)])[:8], 16) % (2**31 - 1)


def _worker_engine(model, config, max_num_seqs):
    from vllm import LLM
    return LLM(
        model=str(model), tokenizer=str(model), tensor_parallel_size=1,
        dtype=config["dtype"], trust_remote_code=False,
        gpu_memory_utilization=float(config["_worker_memory_utilization"]),
        max_model_len=int(config["prompt_length"] + config["total_response_length"]),
        max_num_seqs=int(max_num_seqs), enable_prefix_caching=True,
        enable_chunked_prefill=True, enforce_eager=False, seed=int(config["seed"]),
    )


def _shutdown_worker_engine(engine):
    """Release the V1 engine subprocess instead of relying on Python teardown."""
    llm_engine = getattr(engine, "llm_engine", None)
    engine_core = getattr(llm_engine, "engine_core", None)
    shutdown = getattr(engine_core, "shutdown", None)
    if callable(shutdown):
        shutdown()


def generation_worker(model, input_path, output_path, config, batch_size):
    """Single-GPU vLLM worker. CUDA is already isolated by the parent environment."""
    tasks = read_jsonl(input_path)
    engine = _worker_engine(model, config, batch_size)
    try:
        from vllm import SamplingParams
        rows = []
        partial_path = Path(str(output_path) + ".partial")
        partial_path.unlink(missing_ok=True)
        for start in range(0, len(tasks), batch_size):
            part = tasks[start:start + batch_size]
            prompts = [{"prompt_token_ids": row["prompt_token_ids"]} for row in part]
            parameters = [SamplingParams(
                n=1, temperature=float(config["temperature"]), top_p=float(config["top_p"]),
                top_k=int(config["top_k"]), max_tokens=int(row["max_new_tokens"]),
                seed=int(row["sampling_seed"]), skip_special_tokens=False,
            ) for row in part]
            started = time.monotonic()
            outputs = engine.generate(prompts, parameters, use_tqdm=False)
            elapsed = time.monotonic() - started
            batch_rows = []
            for task, output in zip(part, outputs):
                item = output.outputs[0]
                batch_rows.append({
                    "task_id": task["task_id"], "sampling_seed": task["sampling_seed"],
                    "response_token_ids": list(map(int, item.token_ids)), "response_text": item.text,
                    "finish_reason": item.finish_reason, "stop_reason": item.stop_reason,
                    "generation_seconds_batch": elapsed, "physical_gpu": config["_worker_gpu"],
                })
            rows.extend(batch_rows)
            with partial_path.open("a", encoding="utf-8", newline="\n") as handle:
                for row in batch_rows:
                    handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
        write_jsonl(output_path, rows)
        partial_path.unlink(missing_ok=True)
    finally:
        _shutdown_worker_engine(engine)


def calibration_worker(model, input_path, output_path, config, candidates):
    prompts = json.loads(Path(input_path).read_text("utf-8"))["prompt_token_ids"]
    engine = _worker_engine(model, config, max(candidates))
    try:
        from vllm import SamplingParams
        # A small warm-up prevents compilation time from deciding the batch choice.
        engine.generate([{"prompt_token_ids": prompts[0]}], SamplingParams(
            temperature=config["temperature"], top_p=config["top_p"], top_k=config["top_k"],
            max_tokens=4, seed=config["seed"]), use_tqdm=False)
        trials = []
        for batch in sorted(set(candidates)):
            request_prompts = [{"prompt_token_ids": prompts[i % len(prompts)]} for i in range(batch)]
            params = [SamplingParams(temperature=config["temperature"], top_p=config["top_p"],
                                     top_k=config["top_k"], max_tokens=config["calibration_new_tokens"],
                                     seed=sampling_seed(config["seed"], [batch, i]))
                      for i in range(batch)]
            try:
                started = time.monotonic()
                outputs = engine.generate(request_prompts, params, use_tqdm=False)
                seconds = time.monotonic() - started
                tokens = sum(len(output.outputs[0].token_ids) for output in outputs)
                trials.append({"batch_size": batch, "seconds": seconds, "tokens": tokens,
                               "tokens_per_second": tokens / max(seconds, 1e-9), "stable": True})
            except RuntimeError as error:
                trials.append({"batch_size": batch, "stable": False,
                               "error": f"{type(error).__name__}: {error}"[:500]})
        stable = [row for row in trials if row["stable"]]
        if not stable:
            raise RuntimeError("No stable calibration batch")
        best = max(stable, key=lambda row: (row["tokens_per_second"], -row["batch_size"]))
        atomic_json(output_path, {"selected_batch_size": best["batch_size"],
                                  "tokens_per_second": best["tokens_per_second"], "trials": trials})
    finally:
        _shutdown_worker_engine(engine)


def teacher_force_worker(model, input_path, output_path, config):
    import torch
    from transformers import AutoModelForCausalLM
    tasks = read_jsonl(input_path)
    device = torch.device("cuda:0")
    network = AutoModelForCausalLM.from_pretrained(
        model, local_files_only=True, trust_remote_code=False, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa").to(device).eval()
    chunk = int(config["teacher_force_chunk_tokens"])
    rows = []
    with torch.inference_mode():
        for task in tasks:
            prompt = list(map(int, task["prompt_token_ids"]))
            response = list(map(int, task["response_token_ids"]))
            if not response:
                raise ValueError("Teacher-forcing response is empty")
            prompt_tensor = torch.tensor([prompt], dtype=torch.long, device=device)
            first = network(input_ids=prompt_tensor, use_cache=True, logits_to_keep=1)
            logprob = torch.log_softmax(first.logits[0, -1].float(), -1)[response[0]].item()
            values = [logprob]
            past = first.past_key_values
            for start in range(0, len(response) - 1, chunk):
                stop = min(start + chunk, len(response) - 1)
                tokens = torch.tensor([response[start:stop]], dtype=torch.long, device=device)
                result = network(input_ids=tokens, past_key_values=past, use_cache=True,
                                 logits_to_keep=0)
                target = torch.tensor(response[start + 1:stop + 1], dtype=torch.long, device=device)
                values.extend(torch.log_softmax(result.logits[0].float(), -1)
                              .gather(-1, target[:, None]).squeeze(-1).cpu().tolist())
                past = result.past_key_values
            if len(values) != len(response):
                raise RuntimeError("Teacher-forcing token alignment failed")
            rows.append({"task_id": task["task_id"], "token_logprobs": values,
                         "physical_gpu": config["_worker_gpu"]})
            del past
    write_jsonl(output_path, rows)


def _worker_environment(gpu):
    env = dict(os.environ)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTHONPATH"] = os.pathsep.join(
        [str(PROJECT_ROOT), str(PROJECT_ROOT / "verl"), env.get("PYTHONPATH", "")])
    return env


def internal_worker(kind, model, input_path, output_path, config_path, batch_size=None):
    config = json.loads(Path(config_path).read_text("utf-8"))
    if kind == "generate":
        generation_worker(model, input_path, output_path, config, int(batch_size))
    elif kind == "calibrate":
        calibration_worker(model, input_path, output_path, config,
                           list(map(int, config["_worker_batch_candidates"])))
    elif kind == "teacher-force":
        teacher_force_worker(model, input_path, output_path, config)
    else:
        raise ValueError(kind)


def _worker_command(kind, model, input_path, output_path, config_path, batch_size=None):
    command = [sys.executable, "-u", str(PROJECT_ROOT / "scripts/probe_prefix_recovery.py"),
               "--internal-worker", kind, "--model", str(model), "--input", str(input_path),
               "--output", str(output_path), "--worker-config", str(config_path)]
    if batch_size is not None:
        command += ["--worker-batch-size", str(batch_size)]
    return command


def _write_worker_config(path, config, pool_name, gpu):
    value = dict(config)
    value["_worker_gpu"] = int(gpu)
    value["_worker_memory_utilization"] = config["gpu_memory_utilization"][pool_name]
    value["_worker_batch_candidates"] = config["gpu_pools"][pool_name]["batch_candidates"]
    atomic_json(path, value)


def ensure_calibration(config, directory, model, representative_prompts):
    path = directory / "hardware_calibration.json"
    if path.exists():
        data = json.loads(path.read_text("utf-8"))
        if data.get("gpu_ids") != config["gpu_ids"]:
            raise RuntimeError("Calibration GPU layout differs from current config")
        return data
    calibration_dir = directory / "shards/calibration"
    calibration_dir.mkdir(parents=True, exist_ok=True)
    input_path = calibration_dir / "representative_prompts.json"
    atomic_json(input_path, {"prompt_token_ids": representative_prompts[:3]})
    processes = []
    specs = []
    for pool_name in ("fast", "3090"):
        gpu = config["gpu_pools"][pool_name]["gpu_ids"][0]
        output = calibration_dir / f"{pool_name}.json"
        worker_config = calibration_dir / f"{pool_name}_config.json"
        _write_worker_config(worker_config, config, pool_name, gpu)
        command = _worker_command("calibrate", model, input_path, output, worker_config)
        processes.append(subprocess.Popen(command, cwd=PROJECT_ROOT, env=_worker_environment(gpu)))
        specs.append((pool_name, gpu, output))
    failures = [process.wait() for process in processes]
    if any(failures):
        raise RuntimeError(f"GPU calibration worker failure codes: {failures}")
    pools = {}
    for pool_name, gpu, output in specs:
        result = json.loads(output.read_text("utf-8"))
        pools[pool_name] = {"representative_gpu": gpu, **result}
    data = {"schema_version": 1, "gpu_ids": config["gpu_ids"], "tp_per_worker": 1,
            "model_used": str(model), "pools": pools,
            "note": "Pool-level calibration; each physical GPU runs an independent TP1 replica."}
    atomic_json(path, data)
    return data


def _gpu_pool(config, gpu):
    for name, pool in config["gpu_pools"].items():
        if int(gpu) in pool["gpu_ids"]:
            return name
    raise ValueError(gpu)


def balanced_assignments(tasks, config, calibration):
    gpus = [int(value) for value in config["gpu_ids"].split(",")]
    speed = {gpu: float(calibration["pools"][_gpu_pool(config, gpu)]["tokens_per_second"])
             for gpu in gpus}
    loads = {gpu: 0.0 for gpu in gpus}
    assignments = {gpu: [] for gpu in gpus}
    ordered = sorted(tasks, key=lambda row: (-(len(row["prompt_token_ids"])
                                               + row.get("max_new_tokens", len(row.get("response_token_ids", [])))),
                                             row["task_id"]))
    for task in ordered:
        gpu = min(gpus, key=lambda value: (loads[value] / max(speed[value], 1e-9), value))
        work = len(task["prompt_token_ids"]) + task.get("max_new_tokens", len(task.get("response_token_ids", [])))
        assignments[gpu].append(task)
        loads[gpu] += work
    return assignments


def _validate_worker_result(tasks, rows):
    expected = {row["task_id"] for row in tasks}
    actual = {row.get("task_id") for row in rows}
    if len(rows) != len(expected) or actual != expected:
        raise RuntimeError("Worker output task IDs/count differ from its immutable task shard")


def _runtime_receipt(config, directory):
    path = directory / "runtime_resources.json"
    if path.exists():
        return
    from .resources import gpu_snapshot
    snapshot = gpu_snapshot(config["gpu_ids"])
    value = {
        "physical_gpus": config["gpu_ids"], "excluded_gpu": 4,
        "tensor_parallel_per_worker": 1, "synchronous_world_size": 1,
        "replicas": [{"physical_gpu": int(gpu), "uuid": snapshot[str(gpu)][0],
                      "pool": _gpu_pool(config, gpu)}
                     for gpu in map(int, config["gpu_ids"].split(","))],
    }
    atomic_json(path, value)


def distributed_jobs(kind, tasks, model, config, directory, label, calibration=None,
                     progress_callback=None, worker_command=None):
    if not tasks:
        return []
    shard_dir = directory / "shards" / label
    shard_dir.mkdir(parents=True, exist_ok=True)
    calibration_path = directory / "hardware_calibration.json"
    if calibration is None and calibration_path.exists():
        calibration = json.loads(calibration_path.read_text("utf-8"))
    from .resources import gpu_lease
    if calibration is None:
        with gpu_lease(config["gpu_ids"], threshold=config["gpu_memory_threshold_mib"],
                       poll=config["gpu_poll_seconds"]):
            _runtime_receipt(config, directory)
            calibration = ensure_calibration(
                config, directory, model, [row["prompt_token_ids"] for row in tasks])
    assignments = balanced_assignments(tasks, config, calibration)
    specs = []
    completed_task_ids = set()
    for gpu, assigned in assignments.items():
        if not assigned:
            continue
        input_path = shard_dir / f"tasks_gpu{gpu}.jsonl"
        output_path = shard_dir / f"results_gpu{gpu}.jsonl"
        config_path = shard_dir / f"config_gpu{gpu}.json"
        if input_path.exists():
            existing = read_jsonl(input_path)
            if existing != assigned:
                raise RuntimeError(f"Immutable task shard changed: {input_path}")
        else:
            write_jsonl(input_path, assigned)
        if output_path.exists():
            existing_rows = read_jsonl(output_path)
            _validate_worker_result(assigned, existing_rows)
            completed_task_ids.update(row["task_id"] for row in existing_rows)
            continue
        pool = _gpu_pool(config, gpu)
        _write_worker_config(config_path, config, pool, gpu)
        batch = calibration["pools"][pool]["selected_batch_size"] if kind == "generate" else None
        specs.append({"gpu": gpu, "tasks": assigned, "input": input_path, "output": output_path,
                      "config": config_path, "batch": batch})
    from tqdm import tqdm
    progress = tqdm(total=len(tasks), initial=len(completed_task_ids), desc=label,
                    unit="sample", dynamic_ncols=True, mininterval=1.0, disable=False)
    try:
        if specs:
            with gpu_lease(config["gpu_ids"], threshold=config["gpu_memory_threshold_mib"],
                           poll=config["gpu_poll_seconds"]):
                _runtime_receipt(config, directory)
                pending = specs
                for attempt in range(int(config["worker_retry_limit"])):
                    if not pending:
                        break
                    processes = []
                    for spec in pending:
                        Path(str(spec["output"]) + ".partial").unlink(missing_ok=True)
                        command_builder = worker_command or _worker_command
                        command = command_builder(kind, model, spec["input"], spec["output"],
                                                  spec["config"], spec["batch"])
                        processes.append((spec, subprocess.Popen(
                            command, cwd=PROJECT_ROOT, env=_worker_environment(spec["gpu"]))))
                    positions = {str(spec["output"]): 0 for spec, _ in processes}
                    complete_since = {}
                    forced_after_complete = set()
                    while any(process.poll() is None for _, process in processes):
                        if kind == "generate":
                            for spec, _ in processes:
                                partial = Path(str(spec["output"]) + ".partial")
                                if not partial.exists():
                                    continue
                                try:
                                    content = partial.read_text("utf-8")
                                except FileNotFoundError:
                                    continue
                                lines = content.split("\n")[:-1]
                                start = positions[str(spec["output"])]
                                for line in lines[start:]:
                                    if not line.strip():
                                        continue
                                    row = json.loads(line)
                                    if progress_callback is not None:
                                        progress_callback(row)
                                    if row["task_id"] not in completed_task_ids:
                                        completed_task_ids.add(row["task_id"])
                                        progress.update(1)
                                positions[str(spec["output"])] = len(lines)
                        now = time.monotonic()
                        for spec, process in processes:
                            if process.poll() is not None or not spec["output"].exists():
                                continue
                            output_key = str(spec["output"])
                            try:
                                finished_rows = read_jsonl(spec["output"])
                                _validate_worker_result(spec["tasks"], finished_rows)
                            except (OSError, ValueError, RuntimeError, json.JSONDecodeError):
                                complete_since.pop(output_key, None)
                                continue
                            complete_since.setdefault(output_key, now)
                            if now - complete_since[output_key] <= float(
                                    config["worker_exit_grace_seconds"]):
                                continue
                            process.terminate()
                            try:
                                process.wait(timeout=10)
                            except subprocess.TimeoutExpired:
                                process.kill()
                                process.wait()
                            forced_after_complete.add(output_key)
                            print(f"[{label}] GPU{spec['gpu']} worker cleanup timed out; "
                                  "reusing its complete atomic result.", flush=True)
                        time.sleep(.2)
                    failed = []
                    for spec, process in processes:
                        code = process.wait()
                        output_key = str(spec["output"])
                        if code and output_key not in forced_after_complete:
                            if spec["output"].exists():
                                spec["output"].unlink()
                            rolled_back = {row["task_id"] for row in spec["tasks"]} & completed_task_ids
                            completed_task_ids.difference_update(rolled_back)
                            progress.update(-len(rolled_back))
                            if kind == "generate" and spec["batch"] > 1:
                                spec["batch"] = max(1, spec["batch"] // 2)
                            failed.append(spec)
                        else:
                            final_rows = read_jsonl(spec["output"])
                            _validate_worker_result(spec["tasks"], final_rows)
                            for row in final_rows:
                                if progress_callback is not None and kind == "generate":
                                    progress_callback(row)
                                if row["task_id"] not in completed_task_ids:
                                    completed_task_ids.add(row["task_id"])
                                    progress.update(1)
                    pending = failed
                if pending:
                    raise RuntimeError(
                        f"GPU workers failed after retries: {[row['gpu'] for row in pending]}")
    finally:
        progress.close()
    rows = []
    for gpu, assigned in assignments.items():
        if assigned:
            rows.extend(read_jsonl(shard_dir / f"results_gpu{gpu}.jsonl"))
    _validate_worker_result(tasks, rows)
    by_id = {row["task_id"]: row for row in rows}
    return [by_id[row["task_id"]] for row in tasks]


def judge(response_text, ground_truth):
    from deepscaler.rewards.l2s_reward import deepscaler_reward_fn
    from deepscaler.rewards.math_utils.utils import extract_answer
    scoring = response_text if response_text.startswith("<think>") else "<think>\n" + response_text
    try:
        score, correct = deepscaler_reward_fn(scoring, ground_truth)
        error = None
    except Exception as exc:
        score, correct, error = None, None, f"{type(exc).__name__}: {exc}"
    after = scoring.split("</think>", 1)[1] if "</think>" in scoring else ""
    answer = extract_answer(after) if after else None
    return {"scoring_text": scoring, "raw_score": float(score) if score is not None else None,
            "is_correct": bool(correct) if correct is not None else None,
            "judge_error": error, "extracted_answer": answer,
            "format_valid": "</think>" in scoring and answer is not None}


def strict_k0(rows, expected=8):
    return (len(rows) == expected and {row.get("sample_id") for row in rows} == set(range(expected))
            and all(row.get("is_correct") is False and row.get("judge_error") is None for row in rows))


def _generation_tasks(questions, tokenizer, config, role, samples, prefix_by_key=None):
    tasks = []
    for question in questions:
        prompt = rendered_prompt_ids(tokenizer, question["messages"], config["prompt_length"])
        prefix = list((prefix_by_key or {}).get(question["question_key"], []))
        maximum = config["total_response_length"] - len(prefix)
        if maximum < 1:
            continue
        for sample in range(samples):
            task_id = f"{role}:{question['question_key']}:{sample}"
            tasks.append({"task_id": task_id, "question_key": question["question_key"],
                          "sample_id": sample, "prompt_token_ids": prompt + prefix,
                          "prefix_token_count": len(prefix), "max_new_tokens": maximum,
                          "sampling_seed": sampling_seed(config["seed"], task_id)})
    return tasks


def _merge_screen_rows(existing, generated, questions, role, tokenizer, response_limit,
                       judged_cache=None):
    by_key = {row["question_key"]: row for row in questions}
    old_ids = {row["task_id"] for row in existing}
    for result in generated:
        if result["task_id"] in old_ids:
            continue
        _, key, sample = result["task_id"].split(":", 2)
        question = by_key[key]
        response_ids = result["response_token_ids"]
        text = tokenizer.decode(response_ids, skip_special_tokens=False)
        judged = ((judged_cache or {}).get(result["task_id"])
                  or judge(text, question["ground_truth"]))
        existing.append({
            "task_id": result["task_id"], "model_role": role, "question_key": key,
            "question_id": question["question_id"], "row_position": question["row_position"],
            "messages": question["messages"], "ground_truth": question["ground_truth"],
            "sample_id": int(sample), "sampling_seed": result["sampling_seed"],
            "response_token_ids": response_ids, "response_text": text,
            "response_length": len(response_ids), "finish_reason": result["finish_reason"],
            "physical_gpu": result["physical_gpu"], "at_response_limit":
                len(response_ids) >= response_limit,
            **judged,
        })
    existing.sort(key=lambda row: row["task_id"])
    return existing


def screen(config, directory):
    base_tokenizer, stage_tokenizer = load_tokenizers(config)
    candidates, audit = ordered_candidates(config)
    before_length_filter = len(candidates)
    candidates = [row for row in candidates if len(stage_tokenizer.apply_chat_template(
        row["messages"], tokenize=True, add_generation_prompt=True)) <= config["prompt_length"]]
    audit["prompt_too_long_excluded"] = before_length_filter - len(candidates)
    screening_path = directory / "screening.jsonl"
    rows = read_jsonl(screening_path)
    targets = []
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        groups[row["question_key"]][row["model_role"]].append(row)
    calibration = json.loads((directory / "hardware_calibration.json").read_text("utf-8")) \
        if (directory / "hardware_calibration.json").exists() else None
    for chunk_start in range(0, len(candidates), config["screen_chunk_questions"]):
        chunk = candidates[chunk_start:chunk_start + config["screen_chunk_questions"]]
        needed_stage = [q for q in chunk if len(groups[q["question_key"]]["stage1_screen"])
                        < config["stage1_screen_samples"]]
        tasks = _generation_tasks(needed_stage, stage_tokenizer, config, "stage1_screen",
                                  config["stage1_screen_samples"])
        stage_questions = {row["question_key"]: row for row in needed_stage}
        stage_scores = {}
        def score_stage(result):
            key = result["task_id"].split(":", 2)[1]
            text = stage_tokenizer.decode(result["response_token_ids"], skip_special_tokens=False)
            stage_scores[result["task_id"]] = judge(text, stage_questions[key]["ground_truth"])
        generated = distributed_jobs("generate", tasks, config["stage1_model"], config, directory,
                                     f"screen_stage1_{chunk_start:04d}", calibration,
                                     progress_callback=score_stage)
        rows = _merge_screen_rows(rows, generated, needed_stage, "stage1_screen", stage_tokenizer,
                                  config["total_response_length"], stage_scores)
        write_jsonl(screening_path, rows)
        groups.clear()
        for row in rows:
            groups[row["question_key"]][row["model_role"]].append(row)
        k0 = [q for q in chunk if strict_k0(groups[q["question_key"]]["stage1_screen"],
                                            config["stage1_screen_samples"])]
        needed_base = [q for q in k0 if len(groups[q["question_key"]]["base"])
                       < config["base_samples_per_question"]]
        tasks = _generation_tasks(needed_base, base_tokenizer, config, "base",
                                  config["base_samples_per_question"])
        base_questions = {row["question_key"]: row for row in needed_base}
        base_scores = {}
        def score_base(result):
            key = result["task_id"].split(":", 2)[1]
            text = base_tokenizer.decode(result["response_token_ids"], skip_special_tokens=False)
            base_scores[result["task_id"]] = judge(text, base_questions[key]["ground_truth"])
        generated = distributed_jobs("generate", tasks, config["base_model"], config, directory,
                                     f"screen_base_{chunk_start:04d}", calibration,
                                     progress_callback=score_base)
        rows = _merge_screen_rows(rows, generated, needed_base, "base", base_tokenizer,
                                  config["total_response_length"], base_scores)
        write_jsonl(screening_path, rows)
        groups.clear()
        for row in rows:
            groups[row["question_key"]][row["model_role"]].append(row)
        for question in k0:
            if any(row["question_key"] == question["question_key"] for row in targets):
                continue
            correct = [row for row in groups[question["question_key"]]["base"]
                       if row["is_correct"] is True and row["judge_error"] is None
                       and row["format_valid"] and row["finish_reason"] == "stop"
                       and not row["at_response_limit"]]
            if correct:
                # Fixed sample order avoids choosing a trajectory because it is unusually short.
                source = min(correct, key=lambda row: row["sample_id"])
                targets.append({**question, "base_task_id": source["task_id"],
                                "base_response_token_ids": source["response_token_ids"],
                                "base_response_text": source["response_text"]})
        processed_keys = {row["question_key"] for row in candidates[:chunk_start + len(chunk)]}
        total_k0 = sum(
            strict_k0(groups[key]["stage1_screen"], config["stage1_screen_samples"])
            for key in processed_keys)
        base_correct = len({
            row["question_key"] for row in rows
            if row["model_role"] == "base" and row["is_correct"] is True
            and row["judge_error"] is None and row["format_valid"]
            and row["finish_reason"] == "stop" and not row["at_response_limit"]
        })
        print(
            f"[screen] checked={len(processed_keys)}/{len(candidates)} "
            f"K0={total_k0} base_correct={base_correct} "
            f"targets={len(targets)}/{config['target_questions']}",
            flush=True,
        )
        if len(targets) >= config["target_questions"]:
            break
    # Resume may start with prior target-capable rows; rebuild from all candidates deterministically.
    targets = []
    for question in candidates:
        if not strict_k0(groups[question["question_key"]]["stage1_screen"],
                         config["stage1_screen_samples"]):
            continue
        correct = [row for row in groups[question["question_key"]]["base"]
                   if row["is_correct"] is True and row["judge_error"] is None
                   and row["format_valid"] and row["finish_reason"] == "stop"
                   and not row["at_response_limit"]]
        if correct:
            source = min(correct, key=lambda row: row["sample_id"])
            targets.append({**question, "base_task_id": source["task_id"],
                            "base_response_token_ids": source["response_token_ids"],
                            "base_response_text": source["response_text"]})
        if len(targets) == config["target_questions"]:
            break
    if len(targets) != config["target_questions"]:
        raise RuntimeError(f"Screening found {len(targets)}/{config['target_questions']} targets; "
                           "increase max_screen_questions or base_samples_per_question")
    targets.sort(key=lambda row: digest([config["seed"], row["question_key"]]))
    for index, row in enumerate(targets):
        row["split"] = "development" if index < config["development_questions"] else "confirmation"
    write_jsonl(directory / "targets.jsonl", targets)
    atomic_json(directory / "screening_audit.json", {**audit, "generated_rows": len(rows),
                "targets": len(targets), "development": config["development_questions"],
                "confirmation": config["confirmation_questions"]})
    return {"targets": len(targets), "screening_rows": len(rows)}


def find_subsequence(values, needle):
    for start in range(0, len(values) - len(needle) + 1):
        if values[start:start + len(needle)] == needle:
            return start
    return None


def safe_reasoning_ids(tokenizer, response_ids):
    cut = len(response_ids)
    for marker in ("</think>", "\\boxed", "Final Answer", "The answer is"):
        marker_ids = tokenizer.encode(marker, add_special_tokens=False)
        found = find_subsequence(response_ids, marker_ids)
        if found is not None:
            cut = min(cut, found)
    eos = {value for value in (tokenizer.eos_token_id,) if value is not None}
    for index, token in enumerate(response_ids):
        if token in eos:
            cut = min(cut, index)
            break
    return response_ids[:cut]


def step_char_boundaries(text):
    candidates = {match.end() for match in re.finditer(r"\n\s*\n+", text)}
    candidates.update(match.end() for match in re.finditer(
        r"(?:[.!?](?:[\"')\]]*)|\\\]|\$\$)\s+(?=(?:First|Next|Then|Now|Thus|Hence|Therefore|We|So|Let|Since|From)\b)",
        text, flags=re.I))
    candidates.add(len(text))
    result, previous = [], 0
    for end in sorted(candidates):
        block = text[previous:end].strip()
        if len(block) < 8:
            continue
        # Formula-only blocks stay attached to the explanation that precedes/follows them.
        words = re.findall(r"[A-Za-z]{2,}", block)
        if not words and end != len(text):
            continue
        result.append(end)
        previous = end
    return result or ([len(text)] if text else [])


def token_boundaries(tokenizer, ids):
    text = tokenizer.decode(ids, skip_special_tokens=False)
    desired = step_char_boundaries(text)
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    if list(encoded["input_ids"]) == list(ids):
        offsets = encoded["offset_mapping"]
        result = []
        for char_end in desired:
            token_end = next((index + 1 for index, (_, end) in enumerate(offsets) if end >= char_end), len(ids))
            result.append(token_end)
        return text, sorted(set(result))
    # Rare tokenizer normalization fallback; only boundary preparation pays this cost.
    decoded = [tokenizer.decode(ids[:index], skip_special_tokens=False) for index in range(1, len(ids) + 1)]
    return text, sorted(set(next((i + 1 for i, value in enumerate(decoded) if len(value) >= end), len(ids))
                            for end in desired))


def detect_answer_leakage(text, ground_truth=None):
    reasons = []
    if FINAL_CUES.search(text):
        reasons.append("final_answer_marker")
    if HTML_OR_CONTAMINATION.search(text):
        reasons.append("html_or_role_contamination")
    # Ground-truth occurrence is a review warning because intermediate values can legitimately match.
    warning = False
    if ground_truth is not None:
        values = ground_truth if isinstance(ground_truth, (list, tuple)) else [ground_truth]
        warning = any(str(value).strip() and str(value).strip() in text for value in values)
    return {"leakage": bool(reasons), "leakage_reasons": reasons,
            "ground_truth_text_warning": warning}


def _review_rows(targets, prepared):
    rows = []
    for target in targets:
        item = prepared[target["question_key"]]
        proposed = item["proposed"]
        rows.append({
            "question_key": target["question_key"], "question_id": target["question_id"],
            "split": target["split"], "step_count": len(item["boundaries"]),
            "proposed_p1_step": proposed["P1"], "proposed_p2_step": proposed["P2"],
            "proposed_p3_step": proposed["P3"],
            "approved_p1_step": proposed["P1"], "approved_p2_step": proposed["P2"],
            "approved_p3_step": proposed["P3"], "review_status": "pending",
            "review_note": "Set review_status=approved; adjust only approved_*_step when needed.",
        })
    return rows


def _write_review(path, rows):
    fields = list(rows[0])
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", delete=False) as handle:
        temp = Path(handle.name)
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    try:
        atomic_text(path, temp.read_text("utf-8"))
    finally:
        temp.unlink(missing_ok=True)


def _read_review(path):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return {row["question_key"]: row for row in csv.DictReader(handle)}


def select_support_drop_steps(base_step_logprobs, stage_step_logprobs, boundaries, config):
    """从逐完整步骤平均log-prob选择P4；供Pilot和生产历史库共同使用。"""
    if len(base_step_logprobs) != len(stage_step_logprobs) or len(boundaries) != len(base_step_logprobs):
        raise ValueError("Base/Stage/P4步骤数量不一致")
    rows, start = [], 0
    for index, (end, base_mean, stage_mean) in enumerate(
            zip(boundaries, base_step_logprobs, stage_step_logprobs)):
        rows.append({"step_index": index + 1, "start_token": start, "end_token": end,
                     "step_tokens": end - start,
                     "support_delta": float(base_mean) - float(stage_mean)})
        start = end
    eligible = [row for row in rows if row["step_index"] >= 2
                and row["step_tokens"] >= config["p4_min_step_tokens"]
                and row["end_token"] / max(1, boundaries[-1]) <= config["p4_max_reasoning_ratio"]]
    selected = max(eligible, key=lambda row: row["support_delta"]) if eligible else None
    return rows, selected, selected is None or selected["support_delta"] <= 0


def select_support_drop(base_logprobs, stage_logprobs, boundaries, config):
    if len(base_logprobs) != len(stage_logprobs):
        raise ValueError("Base/Step150 teacher-forcing lengths differ")
    starts = [0, *boundaries[:-1]]
    base_steps = [statistics.fmean(base_logprobs[start:end]) for start, end in zip(starts, boundaries)]
    stage_steps = [statistics.fmean(stage_logprobs[start:end]) for start, end in zip(starts, boundaries)]
    return select_support_drop_steps(base_steps, stage_steps, boundaries, config)


def prepare(config, directory):
    targets = read_jsonl(directory / "targets.jsonl")
    if len(targets) != config["target_questions"]:
        raise RuntimeError("Run screen successfully before prepare")
    base_tokenizer, _ = load_tokenizers(config)
    prepared = {}
    teacher_tasks = []
    for target in targets:
        safe = safe_reasoning_ids(base_tokenizer, target["base_response_token_ids"])
        text, boundaries = token_boundaries(base_tokenizer, safe)
        if not boundaries:
            raise RuntimeError(f"No reasoning boundary: {target['question_id']}")
        p1, p2 = 1, min(2, len(boundaries))
        nearest = min(range(len(boundaries)),
                      key=lambda index: abs(boundaries[index] / len(safe) - config["p3_target_ratio"])) + 1
        ratio = boundaries[nearest - 1] / len(safe)
        p3 = nearest if config["p3_valid_ratio_range"][0] <= ratio <= config["p3_valid_ratio_range"][1] else ""
        prepared[target["question_key"]] = {
            "safe_ids": safe, "safe_text": text, "boundaries": boundaries,
            "proposed": {"P1": p1, "P2": p2, "P3": p3},
        }
        prompt = rendered_prompt_ids(base_tokenizer, target["messages"], config["prompt_length"])
        teacher_tasks.append({"task_id": target["question_key"], "prompt_token_ids": prompt,
                              "response_token_ids": safe})
    calibration = json.loads((directory / "hardware_calibration.json").read_text("utf-8"))
    base_lp = distributed_jobs("teacher-force", teacher_tasks, config["base_model"], config,
                               directory, "teacher_force_base", calibration)
    stage_lp = distributed_jobs("teacher-force", teacher_tasks, config["stage1_model"], config,
                                directory, "teacher_force_stage1", calibration)
    base_by = {row["task_id"]: row for row in base_lp}
    stage_by = {row["task_id"]: row for row in stage_lp}
    support_rows = []
    support_selected = {}
    for target in targets:
        key = target["question_key"]
        details, selected, no_drop = select_support_drop(
            base_by[key]["token_logprobs"], stage_by[key]["token_logprobs"],
            prepared[key]["boundaries"], config)
        support_selected[key] = selected
        support_rows.append({"question_key": key, "question_id": target["question_id"],
                             "no_support_drop": no_drop, "selected": selected, "steps": details})
    write_jsonl(directory / "support_shift.jsonl", support_rows)
    review_path = directory / "prefix_review.csv"
    if not review_path.exists():
        _write_review(review_path, _review_rows(targets, prepared))
    review = _read_review(review_path)
    if set(review) != {row["question_key"] for row in targets}:
        raise RuntimeError("prefix_review.csv question identities changed")
    candidates = []
    pending = []
    for target in targets:
        key, item = target["question_key"], prepared[target["question_key"]]
        row = review[key]
        approved = row.get("review_status", "").strip().lower() == "approved"
        if not approved:
            pending.append(key)
        chosen = {}
        for condition, column in (("P1", "approved_p1_step"), ("P2", "approved_p2_step"),
                                  ("P3", "approved_p3_step")):
            value = row.get(column, "").strip()
            chosen[condition] = int(value) if value else None
            if chosen[condition] is not None and not 1 <= chosen[condition] <= len(item["boundaries"]):
                raise ValueError(f"Invalid reviewed step for {key}/{condition}")
        p4 = support_selected[key]
        ends = {
            "B0": 0, "B1": None,
            "P1": item["boundaries"][chosen["P1"] - 1] if chosen["P1"] else None,
            "P2": item["boundaries"][chosen["P2"] - 1] if chosen["P2"] else None,
            "P3": item["boundaries"][chosen["P3"] - 1] if chosen["P3"] else None,
            "P4-": (p4["start_token"] if p4 else None),
            "P4+": (p4["end_token"] if p4 else None),
        }
        seen = {}
        for condition in CONDITIONS:
            if condition == "B1":
                ids = base_tokenizer.encode(config["generic_prefix"], add_special_tokens=False)
            elif ends[condition] is None:
                ids = None
            else:
                ids = item["safe_ids"][:ends[condition]]
            text = base_tokenizer.decode(ids, skip_special_tokens=False) if ids is not None else ""
            leakage = detect_answer_leakage(text, target["ground_truth"]) if ids is not None else {
                "leakage": False, "leakage_reasons": [], "ground_truth_text_warning": False}
            token_hash = digest(ids) if ids is not None else None
            alias_of = seen.get(token_hash) if token_hash is not None else None
            if token_hash is not None and alias_of is None:
                seen[token_hash] = condition
            candidates.append({
                "question_key": key, "question_id": target["question_id"], "split": target["split"],
                "condition": condition, "available": ids is not None,
                "prefix_token_ids": ids, "prefix_text": text, "prefix_tokens": len(ids or []),
                "safe_reasoning_tokens": len(item["safe_ids"]),
                "prefix_ratio": len(ids or []) / max(1, len(item["safe_ids"])),
                "token_hash": token_hash, "alias_of": alias_of,
                "boundary_reviewed": approved, **leakage,
            })
    write_jsonl(directory / "prefix_candidates.jsonl", candidates)
    if config["require_manual_boundary_review"] and pending:
        print(json.dumps({"prepare": "review_required", "pending_questions": len(pending),
                          "review_file": str(review_path),
                          "instruction": "Confirm/adjust approved_*_step and set review_status=approved, then rerun --phase prepare --resume."},
                         ensure_ascii=False, indent=2))
        return 3
    return 0


def _new_math_relation(prefix, continuation):
    def relations(text):
        result = set()
        for line in text.splitlines():
            if MATH_RELATION.search(line):
                normalized = re.sub(r"\s+", "", line).lower()
                if normalized:
                    result.add(normalized)
        return result
    prefix_relations = relations(prefix)
    return bool(relations(continuation) - prefix_relations)


def build_probe_tasks(config, directory, split):
    targets = {row["question_key"]: row for row in read_jsonl(directory / "targets.jsonl")
               if row["split"] == split}
    # Ground-truth occurrences require human interpretation during review, but they
    # must never enter generation: even a legitimate intermediate occurrence can
    # reveal the target string and inflate rescue metrics.
    candidates = [row for row in read_jsonl(directory / "prefix_candidates.jsonl")
                  if row["split"] == split and row["available"] and not row["leakage"]
                  and not row.get("ground_truth_text_warning", False)]
    if config["require_manual_boundary_review"] and any(not row["boundary_reviewed"] for row in candidates):
        raise RuntimeError("Approve every row in prefix_review.csv and rerun prepare first")
    _, tokenizer = load_tokenizers(config)
    tasks, aliases = [], defaultdict(list)
    canonical = {}
    for candidate in candidates:
        key = candidate["question_key"]
        signature = (key, candidate["token_hash"])
        canonical.setdefault(signature, candidate["condition"])
        aliases[signature].append(candidate["condition"])
    for (key, token_hash), condition in sorted(canonical.items()):
        target = targets[key]
        candidate = next(row for row in candidates if row["question_key"] == key
                         and row["condition"] == condition)
        prefix = candidate["prefix_token_ids"]
        maximum = config["total_response_length"] - len(prefix)
        prompt = rendered_prompt_ids(tokenizer, target["messages"], config["prompt_length"])
        for sample in range(config["probe_samples_per_condition"]):
            task_id = f"probe:{split}:{key}:{token_hash}:{sample}"
            tasks.append({"task_id": task_id, "question_key": key, "condition": condition,
                          "sample_id": sample, "token_hash": token_hash,
                          "prompt_token_ids": prompt + prefix, "prefix_token_count": len(prefix),
                          "max_new_tokens": maximum,
                          "sampling_seed": sampling_seed(config["seed"], task_id)})
    return tasks, aliases, targets, { (row["question_key"], row["condition"]): row for row in candidates }


def probe(config, directory, split):
    if split == "confirmation" and not (directory / "development_decision.json").is_file():
        raise RuntimeError("Run probe-dev and freeze development_decision.json before confirmation")
    tasks, aliases, targets, candidates = build_probe_tasks(config, directory, split)
    calibration = json.loads((directory / "hardware_calibration.json").read_text("utf-8"))
    _, tokenizer = load_tokenizers(config)
    task_map = {row["task_id"]: row for row in tasks}
    probe_scores = {}
    def score_probe(result):
        task = task_map[result["task_id"]]
        candidate = candidates[(task["question_key"], task["condition"])]
        continuation_ids = result["response_token_ids"][:task["max_new_tokens"]]
        continuation = tokenizer.decode(continuation_ids, skip_special_tokens=False)
        probe_scores[result["task_id"]] = judge(
            candidate["prefix_text"] + continuation,
            targets[task["question_key"]]["ground_truth"])
    generated = distributed_jobs("generate", tasks, config["stage1_model"], config, directory,
                                 f"probe_{split}", calibration, progress_callback=score_probe)
    output_path = directory / "probe_rollouts.jsonl"
    existing = read_jsonl(output_path)
    existing_ids = {row["record_id"] for row in existing}
    task_by = {row["task_id"]: row for row in tasks}
    for result in generated:
        task = task_by[result["task_id"]]
        key = task["question_key"]
        continuation_ids = result["response_token_ids"][:task["max_new_tokens"]]
        continuation = tokenizer.decode(continuation_ids, skip_special_tokens=False)
        for condition in aliases[(key, task["token_hash"])]:
            record_id = f"{split}:{key}:{condition}:{task['sample_id']}"
            if record_id in existing_ids:
                continue
            candidate = candidates[(key, condition)]
            prefix = candidate["prefix_text"]
            judged = (probe_scores.get(result["task_id"])
                      or judge(prefix + continuation, targets[key]["ground_truth"]))
            new_reasoning_tokens = len(continuation_ids)
            if "</think>" in continuation:
                before = continuation.split("</think>", 1)[0]
                new_reasoning_tokens = len(tokenizer.encode(before, add_special_tokens=False))
            substantive = (new_reasoning_tokens >= config["substantive_suffix_min_tokens"]
                           and _new_math_relation(prefix, continuation))
            existing.append({
                "record_id": record_id, "task_id": result["task_id"], "split": split,
                "question_key": key, "question_id": targets[key]["question_id"],
                "condition": condition, "canonical_condition": task["condition"],
                "is_alias": condition != task["condition"], "sample_id": task["sample_id"],
                "sampling_seed": result["sampling_seed"], "prefix_token_ids": candidate["prefix_token_ids"],
                "prefix_text": prefix, "prefix_tokens": candidate["prefix_tokens"],
                "prefix_ratio": candidate["prefix_ratio"], "continuation_token_ids": continuation_ids,
                "continuation_text": continuation, "continuation_length": len(continuation_ids),
                "new_reasoning_tokens": new_reasoning_tokens, "substantive_suffix": substantive,
                "finish_reason": result["finish_reason"], "physical_gpu": result["physical_gpu"],
                "at_response_limit": len(continuation_ids) >= task["max_new_tokens"],
                "answer_leakage": candidate["leakage"], **judged,
            })
    existing.sort(key=lambda row: row["record_id"])
    write_jsonl(output_path, existing)
    expected = len(tasks) * sum(len(aliases[(task["question_key"], task["token_hash"])])
                                for task in tasks) / max(1, len(tasks))
    if split == "development":
        decision = choose_development([row for row in existing if row["split"] == split], config)
        atomic_json(directory / "development_decision.json", decision)
    return {"split": split, "generated_canonical_tasks": len(tasks), "stored_rows": len(existing),
            "nominal_expected_rows": int(expected)}


def condition_metrics(rows):
    questions = defaultdict(list)
    for row in rows:
        if row.get("judge_error") is None:
            questions[row["question_key"]].append(row)
    valid = len(questions)
    rescued = sum(any(row["is_correct"] for row in values) for values in questions.values())
    all_rows = [row for values in questions.values() for row in values]
    correct_rows = [row for row in all_rows if row["is_correct"] is True]
    return {
        "valid_questions": valid, "rescued_questions": rescued,
        "rescue_at_4": rescued / valid if valid else None,
        "valid_suffixes": len(all_rows),
        "correct_suffixes": sum(row["is_correct"] is True for row in all_rows),
        "correct_suffix_rate": (sum(row["is_correct"] is True for row in all_rows) / len(all_rows)
                                if all_rows else None),
        "median_prefix_ratio": statistics.median(row["prefix_ratio"] for row in all_rows) if all_rows else None,
        "median_successful_prefix_tokens": (statistics.median(row["prefix_tokens"]
                                                                 for row in correct_rows)
                                             if correct_rows else None),
        "median_successful_prefix_ratio": (statistics.median(row["prefix_ratio"]
                                                                for row in correct_rows)
                                            if correct_rows else None),
        "mean_continuation_length": statistics.fmean(row["continuation_length"] for row in all_rows) if all_rows else None,
        "mean_correct_continuation_length": (statistics.fmean(row["continuation_length"]
                                                               for row in correct_rows)
                                             if correct_rows else None),
        "format_error_rate": (sum(not row["format_valid"] for row in all_rows) / len(all_rows)
                              if all_rows else None),
        "at_limit_rate": (sum(row["at_response_limit"] for row in all_rows) / len(all_rows)
                          if all_rows else None),
        "substantive_correct_rate": (sum(row["is_correct"] is True and row["substantive_suffix"]
                                         for row in all_rows) / len(all_rows) if all_rows else None),
        "substantive_among_correct_rate": (sum(row["substantive_suffix"] for row in correct_rows)
                                             / len(correct_rows) if correct_rows else None),
        "answer_leakage_rate": (sum(row.get("answer_leakage", False) for row in all_rows)
                                / len(all_rows) if all_rows else None),
        "boundary_alias_rate": (sum(row.get("is_alias", False) for row in all_rows)
                                / len(all_rows) if all_rows else None),
        "judge_error_rate": (sum(row.get("judge_error") is not None for row in rows) / len(rows)
                             if rows else None),
    }


def choose_development(rows, config):
    grouped = {condition: condition_metrics([row for row in rows if row["condition"] == condition])
               for condition in CONDITIONS}
    eligible = [condition for condition in CONDITIONS if condition not in {"B0", "B1"}
                and grouped[condition]["valid_questions"] > 0]
    best_rescue = max((grouped[condition]["rescued_questions"] for condition in eligible), default=0)
    # A one-question Rescue@4 difference is treated as a tie at n=20; suffix stability decides it.
    eligible = [condition for condition in eligible
                if grouped[condition]["rescued_questions"] >= best_rescue - 1]
    eligible.sort(key=lambda condition: (
        -(grouped[condition]["correct_suffix_rate"] or 0),
        grouped[condition]["median_prefix_ratio"] if grouped[condition]["median_prefix_ratio"] is not None else math.inf,
        grouped[condition]["format_error_rate"] if grouped[condition]["format_error_rate"] is not None else math.inf,
        condition))
    winner = eligible[0] if eligible else None
    baselines = max(grouped["B0"]["rescued_questions"], grouped["B1"]["rescued_questions"])
    gain = grouped[winner]["rescued_questions"] - baselines if winner else 0
    clear = winner is not None and gain >= config["minimum_development_rescue_gain"]
    return {"schema_version": 1, "winner": winner, "clear_viable_strategy": clear,
            "rescue_gain_over_best_baseline": gain,
            "recommend_g2": clear,
            "decision": ("freeze_winner_for_confirmation" if clear
                         else "no_clear_short_prefix_strategy_do_not_recommend_g2"),
            "conditions": grouped}


def clustered_rescue_ci(rows, seed, draws=2000):
    by_question = defaultdict(list)
    for row in rows:
        by_question[row["question_key"]].append(row)
    values = [int(any(row["is_correct"] is True for row in group)) for group in by_question.values()]
    if not values:
        return [None, None]
    rng = random.Random(seed)
    estimates = sorted(statistics.fmean(rng.choices(values, k=len(values))) for _ in range(draws))
    return [estimates[int(.025 * draws)], estimates[min(draws - 1, int(.975 * draws))]]


def analyze(config, directory):
    rows = read_jsonl(directory / "probe_rollouts.jsonl")
    if not rows:
        raise RuntimeError("No probe rollouts to analyze")
    summaries, per_question = [], []
    for split in ("development", "confirmation", "all"):
        selected = rows if split == "all" else [row for row in rows if row["split"] == split]
        for condition in CONDITIONS:
            condition_rows = [row for row in selected if row["condition"] == condition]
            metrics = condition_metrics(condition_rows)
            ci = clustered_rescue_ci(condition_rows,
                                      sampling_seed(config["seed"], [split, condition]))
            metrics.update({"split": split, "condition": condition,
                            "rescue_ci_low": ci[0], "rescue_ci_high": ci[1]})
            summaries.append(metrics)
            groups = defaultdict(list)
            for row in condition_rows:
                groups[row["question_key"]].append(row)
            for key, values in groups.items():
                per_question.append({"split": split, "condition": condition, "question_key": key,
                                     "rescued": any(row["is_correct"] is True for row in values),
                                     "correct_suffixes": sum(row["is_correct"] is True for row in values),
                                     "valid_suffixes": sum(row["judge_error"] is None for row in values),
                                     "prefix_ratio": values[0]["prefix_ratio"]})
    def csv_text(data):
        if not data:
            return ""
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", delete=False) as handle:
            path = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
        try:
            return path.read_text("utf-8")
        finally:
            path.unlink(missing_ok=True)
    atomic_text(directory / "summary.csv", csv_text(summaries))
    atomic_text(directory / "per_question_summary.csv", csv_text(per_question))
    decision = json.loads((directory / "development_decision.json").read_text("utf-8"))
    lines = ["# Prefix recovery pilot", "", f"Development winner: `{decision['winner']}`.",
             f"Clear viable strategy: `{decision['clear_viable_strategy']}`.",
             f"G2 recommendation from this pilot: `{decision['recommend_g2']}`.", "",
             "| Split | Condition | Rescue@4 | Correct suffix | Median successful prefix ratio |",
             "|---|---:|---:|---:|---:|"]
    for row in summaries:
        rescue = "NA" if row["rescue_at_4"] is None else f"{row['rescue_at_4']:.3f}"
        correct = "NA" if row["correct_suffix_rate"] is None else f"{row['correct_suffix_rate']:.3f}"
        ratio = ("NA" if row["median_successful_prefix_ratio"] is None
                 else f"{row['median_successful_prefix_ratio']:.3f}")
        lines.append(f"| {row['split']} | {row['condition']} | {rescue} | {correct} | {ratio} |")
    atomic_text(directory / "report.md", "\n".join(lines) + "\n")
    return {"rows": len(rows), "summary_rows": len(summaries), "report": str(directory / "report.md")}


def run_phase(phase, resume=False):
    config = validate_config(load_probe_config())
    if phase == "preflight":
        preflight(config)
        return 0
    directory, _ = ensure_run(config, resume)
    with run_lock(directory):
        if phase == "screen":
            result = screen(config, directory)
        elif phase == "prepare":
            return prepare(config, directory)
        elif phase == "probe-dev":
            result = probe(config, directory, "development")
        elif phase == "probe-confirm":
            result = probe(config, directory, "confirmation")
        elif phase == "analyze":
            result = analyze(config, directory)
        elif phase == "all":
            screen(config, directory)
            status = prepare(config, directory)
            if status:
                return status
            probe(config, directory, "development")
            probe(config, directory, "confirmation")
            result = analyze(config, directory)
        else:
            raise ValueError(phase)
    print(json.dumps({"phase": phase, "status": "complete", **result}, ensure_ascii=False, indent=2))
    return 0
