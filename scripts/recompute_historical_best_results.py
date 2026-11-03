#!/usr/bin/env python3
"""Recompute the best fixed sampling round and its matched response length.

This is a reporting-only utility.  It never launches inference and never alters
the immutable rollout directories.  MATH-Algebra is rescored with the original
project's post-processing evaluator so that the result is comparable with the
published table rather than lm-eval's fragile boxed-answer regex.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import re
import shutil
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill

try:
    import orjson
except ImportError:  # pragma: no cover - standard-library fallback
    orjson = None


ROOT = Path(__file__).resolve().parents[1]
VERL_ROOT = ROOT.parent / "verl-train-main"
BENCHMARKS = ("aime24", "minerva", "math500", "gsm8k", "amc", "olympiad")
DISPLAY = {"aime24": "AIME24", "minerva": "Minerva Algebra", "math500": "MATH500",
           "gsm8k": "GSM8K", "amc": "AMC", "olympiad": "Olympiad"}

# The local machine has no 7B AMC/Olympiad trajectory files.  These two rows
# retain the user-provided best-round accuracy and pooled eight-round length;
# the provenance column makes the limitation explicit instead of fabricating a
# matched-round length.
SEVEN_B_EXTERNAL = {
    "aime24": {"questions": 30, "accuracy": 17 / 30, "correct": 17,
               "best_rounds": [2], "length": 5316.93},
    "math500": {"questions": 500, "accuracy": 462 / 500, "correct": 462,
                "best_rounds": [8], "length": 1438.31},
    "gsm8k": {"questions": 1319, "accuracy": 1232 / 1319, "correct": 1232,
              "best_rounds": [2], "length": 597.00},
    "amc": {"questions": 83, "accuracy": 71 / 83, "correct": 71,
            "best_rounds": [1, 2], "length": 2903.74},
    "olympiad": {"questions": 674, "accuracy": 399 / 674, "correct": 399,
                 "best_rounds": [2], "length": 3038.81},
}


def loads(line: bytes):
    return orjson.loads(line) if orjson is not None else json.loads(line)


def correct(row: dict) -> bool:
    return (row.get("judge_error") is None and row.get("is_correct") is True
            and row.get("format_valid") is True)


def summarize_batch_dirs(batch_dirs: list[Path]) -> dict:
    counts: dict[int, int] = defaultdict(int)
    corrects: dict[int, int] = defaultdict(int)
    lengths: dict[int, int] = defaultdict(int)
    for directory in batch_dirs:
        for path in sorted(directory.glob("*.jsonl")):
            with path.open("rb") as stream:
                for line in stream:
                    row = loads(line)
                    sample_id = row.get("sample_id")
                    if type(sample_id) is not int or sample_id < 0:
                        raise ValueError(f"Invalid sample_id in {path}")
                    counts[sample_id] += 1
                    corrects[sample_id] += int(correct(row))
                    lengths[sample_id] += int(row["response_length"])
    if not counts:
        raise ValueError(f"No rollout rows in {batch_dirs}")
    if len(set(counts.values())) != 1:
        raise ValueError(f"Incomplete fixed rounds: {dict(counts)}")
    rounds = []
    for sample_id in sorted(counts):
        rounds.append({
            "round": sample_id + 1,
            "questions": counts[sample_id],
            "correct": corrects[sample_id],
            "accuracy": corrects[sample_id] / counts[sample_id],
            "length": lengths[sample_id] / counts[sample_id],
        })
    best_correct = max(row["correct"] for row in rounds)
    ties = [row for row in rounds if row["correct"] == best_correct]
    selected = min(ties, key=lambda row: (row["length"], row["round"]))
    return {
        "questions": selected["questions"], "correct": selected["correct"],
        "accuracy": selected["accuracy"], "length": selected["length"],
        "selected_round": selected["round"],
        "best_rounds": [row["round"] for row in ties], "rounds": rounds,
        "length_provenance": "matched_best_round_response_tokens",
    }


def load_original_minerva_module():
    eval_dir = VERL_ROOT / "scripts" / "eval"
    math_dir = eval_dir / "math_eval"
    sys.path[:0] = [str(eval_dir), str(math_dir)]
    spec = importlib.util.spec_from_file_location(
        "original_eval_minerva", eval_dir / "eval_minerva.py")
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def minerva_original_score(samples: Path, model: Path, response_length: float) -> dict:
    from transformers import AutoTokenizer

    module = load_original_minerva_module()
    tokenizer = AutoTokenizer.from_pretrained(model)
    accuracy, _, *_ = module.extract_and_calculate_accuracy(samples, tokenizer)

    # Count the branch that is accepted only by the original first-number
    # fallback.  It is retained for table comparability but exposed for audit.
    numeric_only = 0
    direct_math = 0
    total = 0
    with samples.open(encoding="utf-8") as stream:
        for line in stream:
            entry = json.loads(line)
            total += 1
            response = entry["resps"][0][0]
            target = entry["target"]
            boxes = module.extract_all_boxed_content(str(entry["resps"]))
            prediction = None
            if boxes:
                prediction = boxes[-1]
                if "\\boxed" in prediction:
                    prediction = prediction.replace("\\boxed{", "")[:-1]
            else:
                for pattern in (r"<answer>(.*?)</answer>", r"</answer>(.*?)</answer>",
                                r"<answer>(.*?)<answer>",
                                r"\*\*Answer:\*\* ([\d\.]+)",
                                r"[-+]?\d*\.\d+|\d+"):
                    matches = re.findall(pattern, str(entry["resps"]))
                    if matches:
                        prediction = matches[-1]
                        break
            if prediction is None:
                continue
            if module.grade_answer(prediction, target):
                direct_math += 1
                continue
            lhs = re.findall(r"[-+]?\d*\.\d+|\d+", prediction)
            rhs = re.findall(r"[-+]?\d*\.\d+|\d+", target)
            if lhs and rhs and float(lhs[0]) == float(rhs[0]):
                numeric_only += 1
    return {
        "questions": total, "correct": round(accuracy * total), "accuracy": accuracy,
        "length": response_length, "selected_round": 1, "best_rounds": [1],
        "rounds": [{"round": 1, "questions": total,
                    "correct": round(accuracy * total), "accuracy": accuracy,
                    "length": response_length}],
        "length_provenance": "single_round_retokenized_response_tokens",
        "direct_math_correct": direct_math,
        "numeric_fallback_only": numeric_only,
        "scorer": "original_project_math_grade_plus_numeric_fallback",
    }


def minerva_paths(size: str) -> tuple[Path, Path, float]:
    directory = ROOT / "outputs" / "evaluations" / "minerva_algebra" / f"full_{size}"
    samples = next(directory.glob("**/samples_minerva_algebra_local_*.jsonl"))
    model = ROOT / "models" / "hcz_paper" / size
    with (ROOT / "outputs" / "evaluations" / "minerva_algebra" /
          "comparison_summary.csv").open(encoding="utf-8", newline="") as stream:
        row = next(row for row in csv.DictReader(stream) if row["model"] == size)
    return samples, model, float(row["mean_response_tokens_retokenized"])


def collect() -> dict[str, dict[str, dict]]:
    results: dict[str, dict[str, dict]] = {"1.5B": {}, "7B": {}}
    one_root = ROOT / "outputs" / "evaluations" / "1.5B" / "G2" / "full" / "raw"
    for name in ("aime24", "math500", "gsm8k", "amc"):
        results["1.5B"][name] = summarize_batch_dirs([one_root / name / "batches"])
    results["1.5B"]["olympiad"] = summarize_batch_dirs(sorted(
        path / "batches" for path in one_root.glob("olympiad__shard_*")))

    for name, row in SEVEN_B_EXTERNAL.items():
        results["7B"][name] = {
            "questions": row["questions"], "correct": row["correct"],
            "accuracy": row["accuracy"], "length": row["length"],
            "selected_round": min(row["best_rounds"]),
            "best_rounds": row["best_rounds"], "rounds": None,
            "length_provenance": "pooled_8_round_length_no_local_trajectory",
        }

    for size in ("1.5B", "7B"):
        samples, model, length = minerva_paths(size)
        results[size]["minerva"] = minerva_original_score(samples, model, length)
    return results


def add_averages(results: dict) -> None:
    for size in results:
        rows = [results[size][name] for name in BENCHMARKS]
        questions = sum(row["questions"] for row in rows)
        results[size]["_averages"] = {
            "macro_accuracy": statistics.mean(row["accuracy"] for row in rows),
            "weighted_accuracy": sum(row["correct"] for row in rows) / questions,
            "macro_length": statistics.mean(row["length"] for row in rows),
            "weighted_length": sum(row["length"] * row["questions"] for row in rows) / questions,
            "questions": questions,
        }


def write_csv(results: dict, path: Path) -> None:
    fields = ("model_size", "benchmark", "questions", "correct", "historical_best_accuracy",
              "selected_round", "all_tied_best_rounds", "matched_length",
              "length_provenance", "direct_math_correct", "numeric_fallback_only", "scorer")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for size in ("1.5B", "7B"):
            for name in BENCHMARKS:
                row = results[size][name]
                writer.writerow({
                    "model_size": size, "benchmark": name, "questions": row["questions"],
                    "correct": row["correct"],
                    "historical_best_accuracy": row["accuracy"],
                    "selected_round": row["selected_round"],
                    "all_tied_best_rounds": ";".join(map(str, row["best_rounds"])),
                    "matched_length": row["length"],
                    "length_provenance": row["length_provenance"],
                    "direct_math_correct": row.get("direct_math_correct", ""),
                    "numeric_fallback_only": row.get("numeric_fallback_only", ""),
                    "scorer": row.get("scorer", "local_deepscaler_math_judge"),
                })


def update_workbook(results: dict, source: Path, output: Path) -> None:
    shutil.copy2(source, output)
    workbook = load_workbook(output)
    for size in ("1.5B", "7B"):
        title = f"{size}主结果"
        if title not in workbook.sheetnames:
            continue
        sheet = workbook[title]
        sheet["A1"] = f"{size} 六数据集主结果（ACC 为历史最高固定采样轮）"
        ours_row = next(row for row in range(1, sheet.max_row + 1)
                        if str(sheet.cell(row, 1).value).strip().lower() == "ours")
        for index, name in enumerate(BENCHMARKS):
            row = results[size][name]
            acc_col = 2 + index * 3
            sheet.cell(ours_row, acc_col, row["accuracy"] * 100)
            sheet.cell(ours_row, acc_col + 1, row["length"])
        sheet["A2"] = (
            "Ours ACC统一取全部已保存固定采样轮中的最高值；LEN取获胜轮输出长度。"
            "7B AMC/Olympiad因本机缺少逐条轨迹，LEN暂保留8轮总体均值并在重统计表标记。"
        )

    title = "历史最高重统计"
    if title in workbook.sheetnames:
        del workbook[title]
    sheet = workbook.create_sheet(title, 1)
    sheet.append(("模型", "数据集", "题数", "最高ACC(%)", "答对数", "选中轮次",
                  "并列最高轮次", "对应LEN", "LEN来源", "数字兜底命中"))
    for cell in sheet[1]:
        cell.font = Font(bold=True)
        cell.fill = PatternFill("solid", fgColor="D9EAF7")
    for size in ("1.5B", "7B"):
        for name in BENCHMARKS:
            row = results[size][name]
            sheet.append((size, DISPLAY[name], row["questions"], row["accuracy"] * 100,
                          row["correct"], row["selected_round"],
                          ",".join(map(str, row["best_rounds"])), row["length"],
                          row["length_provenance"], row.get("numeric_fallback_only", "")))
        avg = results[size]["_averages"]
        sheet.append((size, "六集等权平均", "-", avg["macro_accuracy"] * 100, "-", "-", "-",
                      avg["macro_length"], "mixed; see per-dataset provenance", ""))
        sheet.append((size, "按题数加权", avg["questions"], avg["weighted_accuracy"] * 100,
                      "-", "-", "-", avg["weighted_length"],
                      "mixed; see per-dataset provenance", ""))
    for row in sheet.iter_rows():
        for cell in row:
            cell.alignment = Alignment(vertical="center", wrap_text=True)
    for column, width in zip("ABCDEFGHIJ", (10, 22, 10, 16, 10, 12, 18, 14, 48, 16)):
        sheet.column_dimensions[column].width = width
    workbook.save(output)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-workbook", type=Path,
                        default=ROOT / "outputs" / "paper" /
                        "六数据集对比与训练过程_补充1.5B与7B.xlsx")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "outputs" / "paper" / "historical_best_recount")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = collect()
    add_averages(results)
    json_path = args.output_dir / "historical_best_results.json"
    csv_path = args.output_dir / "historical_best_results.csv"
    workbook_path = args.output_dir / "六数据集对比与训练过程_历史最高.xlsx"
    json_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(results, csv_path)
    update_workbook(results, args.source_workbook, workbook_path)
    print(json_path)
    print(csv_path)
    print(workbook_path)


if __name__ == "__main__":
    main()
