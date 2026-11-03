"""GPU-free benchmark preparation and immutable evaluation-suite contracts."""
# 【独立评测】准备固定测试集并组织统一测试；smoke子集仅验收，不作为论文主表。
# 【2026-10-11修改】六套完整数据和多参考答案；兼容旧三套，原子发布。见ENTROPY_STAGE2_PIPELINE_GUIDE.md。
from __future__ import annotations

import csv
import json
import math
import random
import tempfile
from pathlib import Path

from .fingerprint import (PROJECT_ROOT, digest, file_sha256, question_key,
                          read_signed, signed, write_json_new)

BENCHMARKS = ("math500", "amc", "gsm8k")
SIX_BENCHMARKS = ("aime24", "minerva", "math500", "gsm8k", "amc", "olympiad")
EXPECTED_ROWS = {"math500": 500, "amc": 83, "gsm8k": 1319,
                 "aime24": 30, "minerva": 272, "olympiad": 675}
ANSWER_INSTRUCTION = r"Let's think step by step and output the final answer within \boxed{}."


def answer_text(value):
    if isinstance(value, dict):
        value = value.get("answer")
    if isinstance(value, bool) or value is None or isinstance(value, (list, dict)):
        raise ValueError("Expected a scalar benchmark answer")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Non-finite answer")
        value = str(int(value)) if value.is_integer() else str(value)
    value = str(value).strip()
    if not value:
        raise ValueError("Empty answer")
    return value


def convert_rows(rows, name):
    if name not in EXPECTED_ROWS:
        raise ValueError("Unknown benchmark")
    converted, seen = [], set()
    for index, row in enumerate(rows):
        if name == "gsm8k":
            question, solution = row.get("question"), row.get("answer")
            if not isinstance(question, str) or not question.strip():
                raise ValueError("GSM8K needs question text")
            if not isinstance(solution, str) or "####" not in solution:
                raise ValueError("GSM8K needs its official #### final-answer separator")
            # Never expose the worked solution to the policy or grader.
            truth = answer_text(solution.rsplit("####", 1)[1]).replace(",", "")
            prompt = [{"role": "user", "content": question + " " + ANSWER_INSTRUCTION}]
        else:
            prompt = row.get("prompt")
            if isinstance(prompt, str):
                prompt = [{"role": "user", "content": prompt}]
            if (not isinstance(prompt, list) or not prompt or any(
                    not isinstance(m, dict) or not isinstance(m.get("content"), str)
                    or m.get("role") not in ("user", "system") for m in prompt)):
                raise ValueError("Expected non-empty question-only chat prompt")
            reward = row.get("reward_model")
            if not isinstance(reward, dict):
                raise ValueError("Expected reward_model.ground_truth")
            original = reward.get("ground_truth")
            # 【六套扩展】Minerva/Olympiad保留多参考答案，原grader接受任一正确匹配。
            truth = [answer_text(value) for value in original] if isinstance(original, list) else answer_text(original)
            if isinstance(truth, list) and not truth:
                raise ValueError("Empty multi-reference answer")
        key = question_key(prompt)
        if key in seen:
            raise ValueError("Duplicate benchmark question; do not silently reweight accuracy")
        seen.add(key)
        converted.append({"prompt": prompt, "data_source": name, "ability": "math",
                          "reward_model": {"style": "rule", "ground_truth": truth},
                          "extra_info": {"index": index}})
    if not converted:
        raise ValueError("Empty benchmark")
    return converted


def read_raw(path):
    path = Path(path).resolve(strict=True)
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        return pq.read_table(path).to_pylist()
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]
    raise ValueError("Use a local parquet or JSONL file")


def prepare_suite(inputs, output, smoke_size=8, seed=20261008, strict_sizes=True, provenance=None):
    import pyarrow as pa
    import pyarrow.parquet as pq
    output = Path(output).resolve()
    if output.is_relative_to((PROJECT_ROOT / "verl").resolve()):
        raise ValueError("Outputs must be outside verl")
    if smoke_size < 1 or seed < 0 or set(inputs) not in (set(BENCHMARKS), set(SIX_BENCHMARKS)):
        raise ValueError("Declare the original three or the full six benchmarks")
    names = SIX_BENCHMARKS if len(inputs) == 6 else BENCHMARKS
    tables, smoke_ids, sources = {}, {}, {}
    for name in names:
        source = Path(inputs[name]).resolve(strict=True)
        rows = convert_rows(read_raw(source), name)
        if strict_sizes and len(rows) != EXPECTED_ROWS[name]:
            raise ValueError(f"{name}: expected {EXPECTED_ROWS[name]} rows, found {len(rows)}")
        tables[name] = pa.Table.from_pylist(rows)
        smoke_ids[name] = sorted(random.Random(seed).sample(range(len(rows)), min(smoke_size, len(rows))))
        sources[name] = {"sha256": file_sha256(source), "rows": len(rows)}
    # 完整写入临时目录后原子发布；中断不留下貌似完整的正式测试目录。
    final_output = output
    if final_output.exists():
        raise FileExistsError(final_output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix=output.name+"-prepare-", dir=output.parent))
    datasets = {"full": {}, "smoke": {}}
    for name, table in tables.items():
        for subset, part in (("full", table), ("smoke", table.take(pa.array(smoke_ids[name], type=pa.int64())))):
            filename = f"{name}_{subset}.parquet"
            pq.write_table(part, output / filename)
            datasets[subset][name] = {"file": filename, "sha256": file_sha256(output / filename),
                                     "rows": part.num_rows}
    manifest = signed({"schema_version": 1, "seed": seed, "smoke_size": smoke_size,
                       "sources": sources, "datasets": datasets, "smoke_source_indices": smoke_ids,
                       "provenance": provenance or {}, "strict_sizes": strict_sizes,
                       "gsm8k_answer_instruction": ANSWER_INSTRUCTION,
                       "warning": "Smoke subsets verify execution only; never report them as full benchmarks"})
    write_json_new(output / "suite_manifest.json", manifest)
    output.rename(final_output)
    return manifest


def suite_inputs(directory, subset):
    directory = Path(directory).resolve(strict=True)
    manifest = read_signed(directory / "suite_manifest.json")
    if subset not in ("smoke", "full"):
        raise ValueError("Invalid suite subset")
    declared = manifest["datasets"][subset]
    if set(declared) not in (set(BENCHMARKS), set(SIX_BENCHMARKS)):
        raise ValueError("Incomplete benchmark suite")
    result = {}
    import pyarrow.parquet as pq
    for name in declared:
        entry = declared[name]
        path = (directory / entry["file"]).resolve(strict=True)
        if not path.is_relative_to(directory) or file_sha256(path) != entry["sha256"]:
            raise ValueError("Benchmark path or content changed")
        table = pq.read_table(path, columns=["data_source", "prompt"])
        if table.num_rows != entry["rows"] or set(table["data_source"].to_pylist()) != {name}:
            raise ValueError("Benchmark size/source label changed")
        result[name] = path
    return manifest, result


def collect_command(args, name, data_path, resume=False):
    import sys
    import pyarrow.parquet as pq
    total = pq.ParquetFile(data_path).metadata.num_rows
    questions = min(args.smoke_size, total) if args.subset == "smoke" else total
    command = [sys.executable, "-u", str(PROJECT_ROOT / "scripts/eval_entropy_replay.py"), "collect",
               "--model-path", args.model_path, "--data-path", str(data_path),
               "--output-dir", str(Path(args.output_dir) / name), "--samples", str(args.samples),
               "--num-questions", str(questions),
               "--seed", str(args.seed), "--batch-size", str(args.batch_size),
               "--prompt-length", str(args.prompt_length), "--response-length", str(args.response_length),
               "--temperature", str(args.temperature), "--top-p", str(args.top_p),
               "--top-k", str(args.top_k), "--gpu-memory-utilization", str(args.gpu_memory_utilization),
               "--ray-cpus", str(args.ray_cpus),
               "--report-every", str(args.report_every), "--refresh-seconds", str(args.refresh_seconds),
               "--gpu-poll-seconds", str(args.gpu_poll_seconds),
               "--gpus", args.gpus, "--wandb-mode", args.wandb_mode,
               "--wandb-project", args.wandb_project, "--terminal-progress", args.terminal_progress]
    for flag, value in (("--wandb-entity", args.wandb_entity), ("--wandb-group", args.wandb_group)):
        if value:
            command += [flag, value]
    if args.preflight:
        command.append("--preflight")
    if resume:
        command.append("--resume")
    return command


def claim_suite(output, identity, resume):
    output = Path(output)
    if resume:
        previous = read_signed(output / "evaluation_suite_manifest.json")
        if previous != identity:
            raise ValueError("Evaluation suite protocol/model/source changed; choose a new directory")
    else:
        output.mkdir(parents=True, exist_ok=False)
        write_json_new(output / "evaluation_suite_manifest.json", identity)


def write_suite_reports(output, result):
    """Immutable local reports; per-question data never goes to the suite's console or W&B."""
    output = Path(output)
    path = output / "benchmark_results.json"
    if path.exists():
        if json.loads(path.read_text("utf-8")) != result:
            raise ValueError("Existing benchmark report differs; refusing overwrite")
    else:
        write_json_new(path, result)
    fields = ["benchmark", "questions", "trajectories", "accuracy", "pass_at_k_observed",
              "best_single_round_accuracy", "best_single_round_correct", "best_single_rounds",
              "selected_best_round", "best_single_round_length_mean",
              "single_round_accuracies", "single_round_lengths", "length_mean",
              "correct_length_mean", "format_rate",
              "at_limit_rate", "judge_error_rate", "valid_tokens"]
    expected = []
    for name, report in result["reports"].items():
        expected.append({
            "benchmark": name,
            **{key: report[key] for key in fields[1:] if key not in
               ("best_single_rounds", "single_round_accuracies", "single_round_lengths")},
            "best_single_rounds": ";".join(map(str, report["best_single_rounds"])),
            "single_round_accuracies": json.dumps(
                [row["accuracy"] for row in report["single_rounds"]],
                ensure_ascii=False, separators=(",", ":")),
            "single_round_lengths": json.dumps(
                [row["length_mean"] for row in report["single_rounds"]],
                ensure_ascii=False, separators=(",", ":")),
        })
    csv_path = output / "benchmark_results.csv"
    if csv_path.exists():
        with csv_path.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            actual_fields, actual = reader.fieldnames, list(reader)
        normalized = [{k: "" if v is None else str(v) for k, v in row.items()} for row in expected]
        if actual_fields != fields or actual != normalized:
            raise ValueError("Existing benchmark CSV differs; refusing overwrite")
    else:
        # 【原子发布】中断时只留下临时文件，恢复不误认半份CSV为完整结果。
        temporary = csv_path.with_suffix(".csv.tmp")
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(expected)
            stream.flush()
            import os
            os.fsync(stream.fileno())
        temporary.replace(csv_path)
