"""离线构建G2 Base正确P4-前缀历史库；在线训练不会导入本模块。"""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time

from entropy_replay.fingerprint import (
    PROJECT_ROOT, digest, file_sha256, model_identity, signed,
)
from entropy_replay.prefix_pilot import (
    _shutdown_worker_engine, _worker_engine, atomic_json,
    detect_answer_leakage, distributed_jobs, judge, load_tokenizers,
    load_training_questions, read_jsonl, rendered_prompt_ids,
    safe_reasoning_ids, sampling_seed, select_support_drop_steps,
    token_boundaries, write_jsonl,
)


SCHEMA_VERSION = 1


def load_history_config() -> dict:
    path = PROJECT_ROOT / "config.py"
    spec = importlib.util.spec_from_file_location("entropy_g2_history_config", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    method, paths, runtime = dict(module.G2), dict(module.PATHS), dict(module.RUNTIME)
    return {
        "output_dir": paths["g2_history_pool_dir"],
        "base_model": paths["base_model"],
        "stage1_model": paths["stage2_input_model"],
        "train_file": paths["train_file"],
        "test_suite_dir": paths["test_suite_dir"],
        "seed": method["selection_seed"],
        "rollout_schedule": list(method["history_rollout_schedule"]),
        "target_correct": method["history_target_correct"],
        "max_rollouts": method["history_max_rollouts"],
        "prompt_length": method["history_prompt_length"],
        "total_response_length": method["history_response_length"],
        "temperature": method["history_temperature"],
        "top_p": method["history_top_p"], "top_k": method["history_top_k"],
        "dtype": method["history_dtype"],
        "prefix_strategy": method["prefix_strategy"],
        "require_positive_support_drop": method["require_positive_support_drop"],
        "history_selection": method["history_selection"],
        "p4_min_step_tokens": method["p4_min_step_tokens"],
        "p4_max_reasoning_ratio": method["p4_max_reasoning_ratio"],
        "teacher_force_chunk_tokens": method["teacher_force_chunk_tokens"],
        "gpu_ids": method["history_gpu_ids"],
        "gpu_pools": method["history_gpu_pools"],
        "gpu_memory_utilization": method["history_gpu_memory_utilization"],
        "calibration_new_tokens": method["history_calibration_new_tokens"],
        "worker_retry_limit": method["history_worker_retry_limit"],
        "worker_exit_grace_seconds": method["history_worker_exit_grace_seconds"],
        "gpu_memory_threshold_mib": runtime["gpu_memory_threshold_mib"],
        "gpu_poll_seconds": runtime["gpu_poll_seconds"],
    }


def validate_history_config(config: dict) -> dict:
    required = {
        "output_dir", "base_model", "stage1_model", "train_file", "test_suite_dir",
        "seed", "rollout_schedule", "target_correct", "max_rollouts", "prompt_length",
        "total_response_length", "temperature", "top_p", "top_k", "dtype",
        "prefix_strategy", "require_positive_support_drop", "history_selection",
        "p4_min_step_tokens", "p4_max_reasoning_ratio", "teacher_force_chunk_tokens",
        "gpu_ids", "gpu_pools", "gpu_memory_utilization", "calibration_new_tokens",
        "worker_retry_limit", "worker_exit_grace_seconds", "gpu_memory_threshold_mib",
        "gpu_poll_seconds",
    }
    missing = required - config.keys()
    if missing:
        raise ValueError(f"G2历史库配置缺失：{sorted(missing)}")
    if not config["output_dir"]:
        raise ValueError("PATHS.g2_history_pool_dir不能为空")
    schedule = config["rollout_schedule"]
    if (not isinstance(schedule, list) or not schedule
            or any(not isinstance(value, int) or isinstance(value, bool) or value <= 0
                   for value in schedule)
            or schedule != sorted(set(schedule))
            or config["max_rollouts"] != schedule[-1]):
        raise ValueError("G2历史采样预算必须为严格递增累计序列")
    if not isinstance(config["target_correct"], int) or not 0 < config["target_correct"] <= config["max_rollouts"]:
        raise ValueError("G2历史目标正确数必须位于采样预算内")
    if config["prefix_strategy"] != "P4-" or config["require_positive_support_drop"] is not True:
        raise ValueError("G2历史库只接受具有正支持下降的P4-")
    if config["history_selection"] != "max_support_drop_then_shorter_then_response_hash":
        raise ValueError("G2历史前缀选择规则无效")
    for name in ("base_model", "stage1_model"):
        model = Path(config[name]).expanduser().resolve()
        if not (model / "config.json").is_file() or not list(model.glob("*.safetensors")):
            raise FileNotFoundError(f"无效HF模型：{model}")
    if not Path(config["train_file"]).is_file():
        raise FileNotFoundError(config["train_file"])
    if not (Path(config["test_suite_dir"]) / "suite_manifest.json").is_file():
        raise FileNotFoundError(config["test_suite_dir"])
    output = Path(config["output_dir"]).expanduser().resolve()
    for protected in (PROJECT_ROOT / "verl", Path("/home/czhu/workplace/verl-train-main")):
        protected = protected.resolve()
        if output == protected or output.is_relative_to(protected):
            raise ValueError(f"G2历史库不能写入只读Verl目录：{output}")
    return config


def run_directory(config: dict) -> Path:
    return Path(config["output_dir"]).expanduser().resolve()


def _source_identity(config: dict) -> dict:
    script = PROJECT_ROOT / "scripts/build_g2_prefix_history.py"
    _, _, model_identities = _tokenizers_and_identity(config)
    suite = Path(config["test_suite_dir"])
    suite_files = [suite / "suite_manifest.json", *sorted(suite.glob("*_full.parquet"))]
    return {
        "schema_version": SCHEMA_VERSION,
        "artifact": "g2_prefix_history",
        "config": config,
        "train_sha256": file_sha256(config["train_file"]),
        "test_suite_sha256": {path.name: file_sha256(path) for path in suite_files},
        "model_identities": model_identities,
        "source_sha256": {
            "entropy_replay/g2_history.py": file_sha256(Path(__file__)),
            "entropy_replay/prefix_pilot.py": file_sha256(PROJECT_ROOT / "entropy_replay/prefix_pilot.py"),
            "scripts/build_g2_prefix_history.py": file_sha256(script),
        },
    }


def ensure_run(config: dict, resume: bool) -> tuple[Path, dict]:
    directory = run_directory(config)
    identity = _source_identity(config)
    descriptor = {**identity, "fingerprint": digest(identity)}
    path = directory / "config.json"
    if path.exists():
        if json.loads(path.read_text("utf-8")) != descriptor:
            raise RuntimeError("现有G2历史库配置、数据或源码身份不同；请使用新目录")
    else:
        if resume:
            raise RuntimeError(f"不能恢复不存在的G2历史库：{directory}")
        directory.mkdir(parents=True, exist_ok=False)
        atomic_json(path, descriptor)
    return directory, descriptor


def _tokenizers_and_identity(config: dict):
    base, stage = load_tokenizers(config)
    vocabulary = digest(sorted(base.get_vocab().items()))
    return base, stage, {
        "base_model": model_identity(config["base_model"]),
        "stage2_initial_model": model_identity(config["stage1_model"]),
        "tokenizer_vocabulary_sha256": vocabulary,
        "tokenizer_semantically_equal": True,
    }


def prepare_questions(config: dict, directory: Path, tokenizer) -> tuple[list[dict], dict]:
    path, audit_path = directory / "questions.jsonl", directory / "questions_audit.json"
    if path.exists():
        rows = read_jsonl(path)
        audit = json.loads(audit_path.read_text("utf-8"))
        return rows, audit
    questions, audit = load_training_questions(config)
    prepared, too_long = [], 0
    for row in questions:
        try:
            prompt = rendered_prompt_ids(tokenizer, row["messages"], config["prompt_length"])
        except ValueError:
            too_long += 1
            continue
        prompt_hash = digest(prompt)
        prepared.append({**row, "source_question_key": row["question_key"],
                         "question_key": prompt_hash, "prompt_token_ids": prompt,
                         "prompt_token_hash": prompt_hash})
    if len({row["question_key"] for row in prepared}) != len(prepared):
        raise ValueError("不同训练题渲染为相同Prompt token，拒绝构建歧义历史库")
    prepared.sort(key=lambda row: row["question_key"])
    audit = {**audit, "prompt_too_long_excluded": too_long,
             "history_questions": len(prepared)}
    write_jsonl(path, prepared)
    atomic_json(audit_path, audit)
    return prepared, audit


def plan_generation_round(questions: list[dict], previous_rows: list[dict],
                          cumulative_budget: int, target_correct: int,
                          config_seed: int, response_length: int) -> list[dict]:
    """为尚未达到正确轨迹目标的题补齐到当前累计预算。"""
    by_key = defaultdict(list)
    for row in previous_rows:
        by_key[row["question_key"]].append(row)
    tasks = []
    for question in questions:
        old = by_key[question["question_key"]]
        if sum(row.get("is_correct") is True for row in old) >= target_correct:
            continue
        existing = {int(row["sample_id"]) for row in old}
        for sample in range(cumulative_budget):
            if sample in existing:
                continue
            task_id = f"base:{question['question_key']}:{sample}"
            tasks.append({
                "task_id": task_id, "question_key": question["question_key"],
                "question_id": question["question_id"], "sample_id": sample,
                "prompt_token_ids": question["prompt_token_ids"],
                "prompt_token_hash": question["prompt_token_hash"],
                "ground_truth": question["ground_truth"],
                "max_new_tokens": response_length,
                "sampling_seed": sampling_seed(config_seed, task_id),
            })
    return tasks


def _history_worker_command(kind, model, input_path, output_path, config_path, batch_size=None):
    command = [sys.executable, "-u", str(PROJECT_ROOT / "scripts/build_g2_prefix_history.py"),
               "--internal-worker", kind, "--model", str(model), "--input", str(input_path),
               "--output", str(output_path), "--worker-config", str(config_path)]
    if batch_size is not None:
        command += ["--worker-batch-size", str(batch_size)]
    return command


def history_generation_worker(model, input_path, output_path, config, batch_size):
    """错误回答只保存摘要；经验证正确的回答保存完整轨迹。"""
    from vllm import SamplingParams
    tasks = read_jsonl(input_path)
    engine = _worker_engine(model, config, batch_size)
    partial = Path(str(output_path) + ".partial")
    partial.unlink(missing_ok=True)
    rows = []
    try:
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
            seconds = time.monotonic() - started
            candidates = []
            for task, output in zip(part, outputs):
                item = output.outputs[0]
                ids = list(map(int, item.token_ids))
                text = item.text
                candidates.append((task, ids, text, item.finish_reason, item.stop_reason))
            with ThreadPoolExecutor(max_workers=min(32, max(1, len(candidates)))) as executor:
                judged = list(executor.map(lambda value: judge(value[2], value[0]["ground_truth"]),
                                           candidates))
            batch_rows = []
            for (task, ids, text, finish_reason, stop_reason), verdict in zip(candidates, judged):
                correct = verdict["judge_error"] is None and verdict["is_correct"] is True
                row = {
                    "task_id": task["task_id"], "question_key": task["question_key"],
                    "question_id": task["question_id"], "sample_id": task["sample_id"],
                    "prompt_token_hash": task["prompt_token_hash"],
                    "sampling_seed": task["sampling_seed"], "response_hash": digest(ids),
                    "response_length": len(ids), "finish_reason": finish_reason,
                    "stop_reason": stop_reason, "physical_gpu": config["_worker_gpu"],
                    "generation_seconds_batch": seconds,
                    "is_correct": verdict["is_correct"], "judge_error": verdict["judge_error"],
                    "raw_score": verdict["raw_score"], "format_valid": verdict["format_valid"],
                    "extracted_answer": verdict["extracted_answer"],
                    "at_response_limit": len(ids) >= int(task["max_new_tokens"]),
                }
                if correct:
                    row.update({"response_token_ids": ids, "response_text": text})
                batch_rows.append(row)
            rows.extend(batch_rows)
            with partial.open("a", encoding="utf-8", newline="\n") as handle:
                for row in batch_rows:
                    handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
        write_jsonl(output_path, rows)
        partial.unlink(missing_ok=True)
    finally:
        _shutdown_worker_engine(engine)


def _token_logprobs(network, prompt: list[int], response: list[int], chunk: int, device):
    import torch
    prompt_tensor = torch.tensor([prompt], dtype=torch.long, device=device)
    first = network(input_ids=prompt_tensor, use_cache=True, logits_to_keep=1)
    values = [torch.log_softmax(first.logits[0, -1].float(), -1)[response[0]].item()]
    past = first.past_key_values
    for start in range(0, len(response) - 1, chunk):
        stop = min(start + chunk, len(response) - 1)
        tokens = torch.tensor([response[start:stop]], dtype=torch.long, device=device)
        result = network(input_ids=tokens, past_key_values=past, use_cache=True, logits_to_keep=0)
        target = torch.tensor(response[start + 1:stop + 1], dtype=torch.long, device=device)
        values.extend(torch.log_softmax(result.logits[0].float(), -1)
                      .gather(-1, target[:, None]).squeeze(-1).cpu().tolist())
        past = result.past_key_values
    if len(values) != len(response):
        raise RuntimeError("G2历史teacher-forcing token对齐失败")
    return values


def history_teacher_force_worker(model, input_path, output_path, config):
    import torch
    from transformers import AutoModelForCausalLM
    tasks = read_jsonl(input_path)
    device = torch.device("cuda:0")
    network = AutoModelForCausalLM.from_pretrained(
        model, local_files_only=True, trust_remote_code=False, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa").to(device).eval()
    rows, chunk = [], int(config["teacher_force_chunk_tokens"])
    with torch.inference_mode():
        for task in tasks:
            response = list(map(int, task["response_token_ids"]))
            boundaries = list(map(int, task["boundaries"]))
            if not response or not boundaries or boundaries[-1] != len(response):
                raise ValueError("G2历史P4完整步骤边界无效")
            values = _token_logprobs(network, list(map(int, task["prompt_token_ids"])),
                                     response, chunk, device)
            starts = [0, *boundaries[:-1]]
            means = [sum(values[start:end]) / (end - start)
                     for start, end in zip(starts, boundaries)]
            if not all(math.isfinite(value) for value in means):
                raise ValueError("G2历史teacher-forcing出现NaN/Inf")
            rows.append({"task_id": task["task_id"], "step_mean_logprobs": means,
                         "physical_gpu": config["_worker_gpu"]})
    write_jsonl(output_path, rows)


def internal_worker(kind, model, input_path, output_path, config_path, batch_size=None):
    config = json.loads(Path(config_path).read_text("utf-8"))
    if kind == "generate":
        history_generation_worker(model, input_path, output_path, config, int(batch_size))
    elif kind == "teacher-force":
        history_teacher_force_worker(model, input_path, output_path, config)
    else:
        raise ValueError(kind)


def generate(config: dict, directory: Path) -> dict:
    base_tokenizer, _ = load_tokenizers(config)
    questions, audit = prepare_questions(config, directory, base_tokenizer)
    all_rows = []
    for budget in config["rollout_schedule"]:
        tasks = plan_generation_round(questions, all_rows, budget, config["target_correct"],
                                      config["seed"], config["total_response_length"])
        round_path = directory / f"generation_to_{budget}.jsonl"
        if round_path.exists():
            rows = read_jsonl(round_path)
            if {row["task_id"] for row in rows} != {row["task_id"] for row in tasks}:
                raise RuntimeError(f"恢复时累计预算{budget}的任务身份发生变化")
        else:
            rows = distributed_jobs(
                "generate", tasks, config["base_model"], config, directory,
                f"base_generate_to_{budget}", worker_command=_history_worker_command)
            write_jsonl(round_path, rows)
        all_rows.extend(rows)
    all_rows.sort(key=lambda row: row["task_id"])
    correct = [row for row in all_rows
               if row.get("is_correct") is True and row.get("judge_error") is None]
    if any("response_token_ids" not in row or "response_text" not in row for row in correct):
        raise RuntimeError("经验证正确的Base轨迹缺少完整payload")
    write_jsonl(directory / "base_rollouts.jsonl", all_rows)
    write_jsonl(directory / "correct_trajectories.jsonl", correct)
    counts = defaultdict(int)
    for row in correct:
        counts[row["question_key"]] += 1
    summary = {
        "questions": len(questions), "generated_rollouts": len(all_rows),
        "correct_trajectories": len(correct),
        "questions_with_any_correct": sum(value > 0 for value in counts.values()),
        "questions_reaching_target": sum(value >= config["target_correct"] for value in counts.values()),
        "questions_without_correct": len(questions) - len(counts), "data_audit": audit,
    }
    atomic_json(directory / "generation_summary.json", summary)
    return summary


def _p4_tasks(config: dict, directory: Path, tokenizer):
    questions = {row["question_key"]: row for row in read_jsonl(directory / "questions.jsonl")}
    trajectories = read_jsonl(directory / "correct_trajectories.jsonl")
    tasks, metadata, rejected, seen = [], {}, [], set()
    for trajectory in trajectories:
        identity = (trajectory["question_key"], trajectory["response_hash"])
        if identity in seen:
            continue
        seen.add(identity)
        question = questions.get(trajectory["question_key"])
        if question is None or trajectory["prompt_token_hash"] != question["prompt_token_hash"]:
            raise ValueError("Base正确轨迹与问题Prompt身份不一致")
        safe = safe_reasoning_ids(tokenizer, trajectory["response_token_ids"])
        if not safe:
            rejected.append({"question_key": trajectory["question_key"],
                             "response_hash": trajectory["response_hash"],
                             "reason": "empty_safe_reasoning"})
            continue
        text, boundaries = token_boundaries(tokenizer, safe)
        if not boundaries or boundaries[-1] != len(safe):
            rejected.append({"question_key": trajectory["question_key"],
                             "response_hash": trajectory["response_hash"],
                             "reason": "invalid_reasoning_boundaries"})
            continue
        task_id = digest([trajectory["question_key"], trajectory["response_hash"]])
        tasks.append({"task_id": task_id, "prompt_token_ids": question["prompt_token_ids"],
                      "response_token_ids": safe, "boundaries": boundaries})
        metadata[task_id] = {"question": question, "trajectory": trajectory,
                             "safe_ids": safe, "safe_text": text, "boundaries": boundaries}
    return tasks, metadata, rejected


def score_p4(config: dict, directory: Path) -> dict:
    if not (directory / "correct_trajectories.jsonl").is_file():
        raise RuntimeError("请先完成--phase generate")
    base_tokenizer, _ = load_tokenizers(config)
    tasks, metadata, rejected = _p4_tasks(config, directory, base_tokenizer)
    base_rows = distributed_jobs(
        "teacher-force", tasks, config["base_model"], config, directory,
        "p4_teacher_force_base", worker_command=_history_worker_command)
    stage_rows = distributed_jobs(
        "teacher-force", tasks, config["stage1_model"], config, directory,
        "p4_teacher_force_stage2_initial", worker_command=_history_worker_command)
    base_by = {row["task_id"]: row for row in base_rows}
    stage_by = {row["task_id"]: row for row in stage_rows}
    candidates, support = [], []
    for task in tasks:
        task_id, item = task["task_id"], metadata[task["task_id"]]
        details, selected, no_drop = select_support_drop_steps(
            base_by[task_id]["step_mean_logprobs"],
            stage_by[task_id]["step_mean_logprobs"], item["boundaries"], config)
        support.append({"task_id": task_id, "question_key": item["question"]["question_key"],
                        "response_hash": item["trajectory"]["response_hash"],
                        "no_support_drop": no_drop, "selected": selected, "steps": details})
        if selected is None or (config["require_positive_support_drop"]
                                and selected["support_delta"] <= 0):
            rejected.append({"question_key": item["question"]["question_key"],
                             "response_hash": item["trajectory"]["response_hash"],
                             "reason": "no_positive_support_drop"})
            continue
        prefix_ids = item["safe_ids"][:selected["start_token"]]
        prefix_text = base_tokenizer.decode(prefix_ids, skip_special_tokens=False)
        leakage = detect_answer_leakage(prefix_text, item["question"]["ground_truth"])
        if not prefix_ids or leakage["leakage"] or leakage["ground_truth_text_warning"]:
            rejected.append({"question_key": item["question"]["question_key"],
                             "response_hash": item["trajectory"]["response_hash"],
                             "reason": "empty_or_answer_leaking_prefix", **leakage})
            continue
        trajectory = item["trajectory"]
        candidates.append({
            "question_key": item["question"]["question_key"],
            "question_id": item["question"]["question_id"],
            "source_index": item["question"].get("source_index"),
            "prompt_token_hash": item["question"]["prompt_token_hash"],
            "base_response_hash": trajectory["response_hash"],
            "base_response_token_ids": trajectory["response_token_ids"],
            "base_response_text": trajectory["response_text"],
            "prefix_strategy": "P4-", "prefix_token_ids": prefix_ids,
            "prefix_text": prefix_text, "prefix_token_count": len(prefix_ids),
            "safe_reasoning_token_count": len(item["safe_ids"]),
            "prefix_ratio": len(prefix_ids) / len(item["safe_ids"]),
            "selected_step": selected, "support_delta": selected["support_delta"],
            "correctness_verified": True, **leakage,
        })
    candidates.sort(key=lambda row: (row["question_key"], -row["support_delta"],
                                     row["prefix_token_count"], row["base_response_hash"]))
    rejected.sort(key=lambda row: (row["question_key"], row["response_hash"], row["reason"]))
    write_jsonl(directory / "support_shift.jsonl", support)
    write_jsonl(directory / "p4_candidates.jsonl", candidates)
    write_jsonl(directory / "p4_rejections.jsonl", rejected)
    summary = {"teacher_forced_trajectories": len(tasks), "valid_p4_candidates": len(candidates),
               "rejected_trajectories": len(rejected),
               "questions_with_valid_p4": len({row["question_key"] for row in candidates})}
    atomic_json(directory / "p4_summary.json", summary)
    return summary


def choose_history_prefixes(candidates: list[dict]) -> list[dict]:
    grouped = defaultdict(list)
    for row in candidates:
        prefix = row.get("prefix_token_ids")
        try:
            support_delta = float(row["support_delta"])
        except (KeyError, TypeError, ValueError):
            support_delta = float("nan")
        if (not math.isfinite(support_delta) or support_delta <= 0
                or not isinstance(prefix, list) or not prefix
                or any(not isinstance(token, int) or isinstance(token, bool) or token < 0
                       for token in prefix)
                or not isinstance(row.get("prefix_token_count"), int)
                or isinstance(row.get("prefix_token_count"), bool)
                or row["prefix_token_count"] != len(prefix)
                or row.get("correctness_verified") is not True
                or row.get("leakage") is not False
                or row.get("ground_truth_text_warning") is not False):
            raise ValueError("最终G2历史库包含无效P4候选")
        grouped[row["question_key"]].append(row)
    selected = []
    for key in sorted(grouped):
        winner = min(grouped[key], key=lambda row: (
            -float(row["support_delta"]), int(row["prefix_token_count"]),
            row["base_response_hash"]))
        selected.append({**winner, "selection_rule":
                         "max_support_drop_then_shorter_then_response_hash"})
    return selected


def finalize(config: dict, directory: Path, descriptor: dict) -> dict:
    candidates_path = directory / "p4_candidates.jsonl"
    if not candidates_path.is_file():
        raise RuntimeError("请先完成--phase score-p4")
    candidates = read_jsonl(candidates_path)
    selected = choose_history_prefixes(candidates)
    write_jsonl(directory / "prefix_history.jsonl", candidates)
    write_jsonl(directory / "selected_prefixes.jsonl", selected)
    files = {}
    for name in ("questions.jsonl", "questions_audit.json", "generation_summary.json",
                 "base_rollouts.jsonl", "correct_trajectories.jsonl", "p4_summary.json",
                 "support_shift.jsonl", "p4_candidates.jsonl", "p4_rejections.jsonl",
                 "prefix_history.jsonl", "selected_prefixes.jsonl"):
        path = directory / name
        if not path.is_file():
            raise RuntimeError(f"G2历史库缺少必要文件：{name}")
        files[name] = {"sha256": file_sha256(path), "bytes": path.stat().st_size}
    manifest_body = {
        "schema_version": SCHEMA_VERSION, "artifact": "g2_prefix_history",
        "config_fingerprint": descriptor["fingerprint"],
        "model_identities": descriptor["model_identities"],
        "train_sha256": descriptor["train_sha256"],
        "test_suite_sha256": descriptor["test_suite_sha256"], "files": files,
        "counts": {"all_valid_prefixes": len(candidates), "selected_questions": len(selected)},
        "selection_rule": config["history_selection"], "prefix_strategy": "P4-",
        "requires_positive_support_drop": True,
    }
    manifest = signed(manifest_body)
    path = directory / "manifest.json"
    if path.exists() and json.loads(path.read_text("utf-8")) != manifest:
        raise RuntimeError("现有G2历史库manifest与本次finalize不一致")
    atomic_json(path, manifest)
    return {"history_pool": str(directory), "selected_questions": len(selected),
            "valid_prefixes": len(candidates), "fingerprint": manifest["fingerprint"]}


def preflight(config: dict) -> dict:
    validate_history_config(config)
    questions, audit = load_training_questions(config)
    base, stage = load_tokenizers(config)
    lengths = [len(rendered_prompt_ids(base, row["messages"], config["prompt_length"]))
               for row in questions[:8]]
    result = {
        "preflight": "passed", "output": str(run_directory(config)),
        "eligible_unique_training_questions": len(questions), "data_audit": audit,
        "sample_prompt_lengths": lengths,
        "tokenizers_semantically_equal": base.get_vocab() == stage.get_vocab(),
        "rollout_schedule": config["rollout_schedule"],
        "maximum_possible_rollouts": len(questions) * config["max_rollouts"],
        "physical_gpus": config["gpu_ids"],
        "note": "未创建输出目录，也未初始化CUDA、Ray或vLLM。",
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def run_phase(phase: str, resume: bool = False) -> int:
    config = validate_history_config(load_history_config())
    if phase == "preflight":
        preflight(config)
        return 0
    directory, descriptor = ensure_run(config, resume)
    with history_run_lock(directory):
        if phase == "generate":
            result = generate(config, directory)
        elif phase == "score-p4":
            result = score_p4(config, directory)
        elif phase == "finalize":
            result = finalize(config, directory, descriptor)
        elif phase == "all":
            generate(config, directory)
            score_p4(config, directory)
            result = finalize(config, directory, descriptor)
        else:
            raise ValueError(phase)
    print(json.dumps({"phase": phase, "status": "complete", **result},
                     ensure_ascii=False, indent=2))
    return 0


@contextmanager
def history_run_lock(directory: Path):
    import fcntl
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".g2_history.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"另一个G2历史库进程正在使用{directory}") from error
        yield
