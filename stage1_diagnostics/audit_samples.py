"""CPU检查：已知坏片段、跨题重复、正确/格式/触顶/长度、奖励盲区与人工抽查。"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random

from common import batch_records, known_marker, prompt_text, question_key, read_json, write_json


def summarize(rows):
    n = len(rows)
    hits = [r for r in rows if known_marker(r["response_text"])]
    lengths = [int(r["response_length"]) for r in rows]
    prefixes = defaultdict(set)
    # 【只是预警】统一开头可能是正常模板，需结合题目人工判断是否无关。
    for r in rows:
        ids = r.get("response_token_ids", [])
        if len(ids) >= 13:
            prefixes[tuple(ids[:13])].add(question_key(r))
    top = sorted(prefixes.items(), key=lambda item: (-len(item[1]), item[0]))[:3]
    examples = {}
    for r in rows:
        ids = r.get("response_token_ids", [])
        if len(ids) >= 13:
            examples.setdefault(tuple(ids[:13]), r["response_text"][:220])
    correct = sum(r["correct"] is True for r in rows)
    return {
        "records": n, "correct": correct, "accuracy": correct / n,
        "known_marker_count": len(hits), "known_marker_rate": len(hits) / n,
        "correct_with_known_marker": sum(r["correct"] is True for r in hits),
        "known_marker_in_prompt": sum(known_marker(prompt_text(r), window=10**9) for r in hits),
        "format_invalid": sum(r.get("format_valid") is False for r in rows),
        "format_unreported": sum("format_valid" not in r for r in rows),
        "at_limit": sum(r.get("at_response_limit") is True for r in rows),
        "at_limit_unreported": sum("at_response_limit" not in r for r in rows),
        "judge_error": sum(bool(r.get("judge_error")) for r in rows),
        "response_length_mean": sum(lengths) / n,
        "response_length_min": min(lengths), "response_length_max": max(lengths),
        "unique_questions": len({question_key(r) for r in rows}),
        "top_13token_prefixes": [
            {"token_ids": list(ids), "distinct_questions": len(qs), "example": examples[ids]}
            for ids, qs in top],
    }


def discover(eval_root):
    # 仅寻找checkpoints布局，自动区分results、不同round、G1/G2。
    groups = {}
    for checkpoint_root in sorted(Path(eval_root).rglob("checkpoints")):
        if not checkpoint_root.is_dir() or checkpoint_root.is_symlink():
            continue
        for step in sorted(checkpoint_root.glob("step[0-9]*")):
            if step.is_dir() and any(step.glob("*/rank*_batch*.json")):
                groups[str(step.relative_to(eval_root)).replace("\\", "/")] = step
    if not groups:
        raise ValueError("未找到checkpoints/stepXXXX/测试集/rank*_batch*.json")
    return groups


def reward_context(stage1_run):
    if stage1_run is None:
        return {"status": "not_checked", "reason": "未提供--stage1-run"}
    config = read_json(Path(stage1_run) / "resolved_config.json")
    ar = config["actor_rollout_ref"]
    return {
        "status": "configuration_only_not_runtime_proof",
        "adv_isreward": config["algorithm"].get("adv_isreward"),
        "adv_estimator_label": config["algorithm"].get("adv_estimator"),
        "entropy_coeff": ar["actor"].get("entropy_coeff"),
        "use_kl_loss": ar["actor"].get("use_kl_loss"),
        "use_kl_in_reward": config["algorithm"].get("use_kl_in_reward"),
        "response_limit": ar["rollout"].get("response_length"),
        "warning": "配置标识不替代奖励源码/运行张量检查；评测raw_score不是压缩奖励。",
    }


def training_process(metrics_file):
    if metrics_file is None:
        return {"status": "not_checked", "reason": "没有本地training_metrics.jsonl；可显式传--training-metrics，不从熵推断内容故障。"}
    rows = {}
    for line in Path(metrics_file).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        metrics = obj.get("metrics", {})
        if "actor/entropy" not in metrics or "response_length/mean" not in metrics:
            continue  # 只有验证数据的记录不伪装成完整训练步。
        step = obj.get("step")
        if not isinstance(step, int) or step < 1:
            raise ValueError("训练指标必须提供正整数step")
        if step in rows and rows[step] != metrics:
            raise ValueError(f"训练指标同一步存在不同记录：{step}；请先明确恢复轮次")
        for key, value in metrics.items():
            if isinstance(value, (int, float)) and not math.isfinite(value):
                raise ValueError(f"训练指标含非有限值：step={step}, {key}")
        rows[step] = metrics
    windows = []
    keys = ["actor/entropy", "response_length/mean", "response_length/clip_ratio",
            "response_length/correct_ratio", "online/accuracy", "critic/score/mean"]
    for start in range(1, max(rows, default=0) + 1, 50):
        block = [metrics for step, metrics in rows.items() if start <= step < start + 50]
        means = {}
        for key in keys:
            values = [m[key] for m in block if key in m]
            means[key] = {"mean": sum(values) / len(values), "records": len(values)} if values else None
        windows.append({"step_start": start, "step_end": start + 49, "complete_rows": len(block), "metrics": means})
    return {"status": "read_existing_complete_rows", "source": str(Path(metrics_file).resolve()),
        "steps": sorted(rows), "windows": windows,
        "limits": "在线熵、训练正确率与独立测试不是同一指标；没有固定的熵故障阈值，相关性不代表因果。"}


def sample_view(path, row):
    return {
        "source_file": str(path.resolve()), "index": row["index"],
        "question_key": question_key(row), "prompt": prompt_text(row),
        "response": row["response_text"], "correct": row["correct"],
        "ground_truth": row.get("ground_truth"), "extracted_answer": row.get("extracted_answer"),
        "format_valid": row.get("format_valid"), "response_length": row["response_length"],
        "known_marker": known_marker(row["response_text"]),
    }


def audit(eval_root, output, stage1_run=None, review_per_benchmark=2, metrics_file=None):
    root = Path(eval_root).resolve(strict=True)
    groups = discover(root)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    summaries = []
    input_files = {}
    # 【人工审计】随机抽查与已知异常示例分开，避免把偏置抽样当发生率。
    with (output / "examples.jsonl").open("x", encoding="utf-8") as examples, \
         (output / "manual_review.jsonl").open("x", encoding="utf-8") as review:
        for label, directory in groups.items():
            per_bench = defaultdict(list)
            seen = set()
            for path, row in batch_records(directory):
                for key in ("index", "response_text", "response_length", "correct"):
                    if key not in row:
                        raise ValueError(f"缺少字段{key}：{path}")
                if type(row["correct"]) is not bool:
                    raise ValueError(f"correct必须为布尔值：{path}")
                key = (path.parent.name, row["index"])
                if key in seen:
                    raise ValueError(f"同一检查点发现重复题目行号：{label} {key}")
                seen.add(key)
                per_bench[path.parent.name].append((path, row))
                if str(path.resolve()) not in input_files:
                    stat = path.stat()
                    input_files[str(path.resolve())] = {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
            total = []
            bench_summaries = {}
            for bench, pairs in sorted(per_bench.items()):
                total.extend(row for _, row in pairs)
                bench_summaries[bench] = summarize([row for _, row in pairs])
                report_path = directory / bench / "report.json"
                report = read_json(report_path) if report_path.is_file() else {}
                bench_summaries[bench]["reported_stage"] = report.get("stage")
                bench_summaries[bench]["reported_local_step"] = report.get("local_step")
                hits = [(path, row) for path, row in pairs if known_marker(row["response_text"])]
                if hits:
                    path, row = next(((p, r) for p, r in hits if r["correct"]), hits[0])
                    examples.write(json.dumps({"checkpoint": label, "benchmark": bench,
                                               **sample_view(path, row)}, ensure_ascii=False) + "\n")
                seed = int(hashlib.sha256(f"{label}/{bench}".encode()).hexdigest()[:16], 16)
                chosen = random.Random(seed).sample(pairs, min(review_per_benchmark, len(pairs)))
                for path, row in chosen:
                    review.write(json.dumps({"checkpoint": label, "benchmark": bench,
                        **sample_view(path, row), "human_irrelevant_opening": None,
                        "human_reasoning_error": None, "human_notes": ""}, ensure_ascii=False) + "\n")
            manifest_path = directory.parent.parent / "evaluation_manifest.json"
            manifest = read_json(manifest_path) if manifest_path.is_file() else {}
            expected = {key: value.get("rows") for key, value in manifest.get("datasets", {}).items()}
            value = {"checkpoint": label, "overall": summarize(total), "benchmarks": bench_summaries,
                "protocol": manifest.get("protocol"),
                "dataset_completeness": {bench: {"expected": n,
                    "observed": bench_summaries.get(bench, {}).get("records", 0),
                    "complete": bench_summaries.get(bench, {}).get("records", 0) == n}
                    for bench, n in expected.items()},
                "complete_against_manifest": all(bench_summaries.get(b, {}).get("records", 0) == n
                    for b, n in expected.items()) if expected else None}
            summaries.append(value)
            print(f"{label}: N={len(total)}, 已知异常={value['overall']['known_marker_rate']:.2%}", flush=True)
    result = {"schema": 1, "eval_root": str(root), "groups": summaries,
              "reward_configuration": reward_context(stage1_run),
              "training_process": training_process(metrics_file),
              "limits": ["关键词命中率不是完整语义异常率", "固定开头集中不等于该开头有错",
                         "答案正确不等于推理正确", "本检查不证明导出或加载一致，也不证明训练原因"],
              "input_file_stats": input_files}
    write_json(output / "summary.json", result)
    lines = ["# 已有评测样本检查", "", "已知异常：回答前350字符同时含 history 与 年前。未命中不代表干净。", "",
             "|检查点路径|回答数|已知异常比例|其中答案正确条数|准确率|平均完整长度|", "|---|---:|---:|---:|---:|---:|"]
    for group in summaries:
        s = group["overall"]
        lines.append(f"|{group['checkpoint']}|{s['records']}|{s['known_marker_rate']:.2%}|"
                     f"{s['correct_with_known_marker']}|{s['accuracy']:.2%}|{s['response_length_mean']:.1f}|")
    lines += ["", "## 如何读结果", "", "不同round分别统计，不合并不同采样种子。缺少测试集的checkpoint不会伪装成完整评测。",
              "summary.json含逐测试集、格式、触顶、判分异常和跨题前13token集中情况。",
              "examples.jsonl保存异常示例；manual_review.jsonl为固定随机种子人工抽查，待人工填标签。",
              "只按关键词不能发现所有新型异常，也不能证明异常造成准确率降低。",
              "奖励配置检查只读取resolved_config；可选四卡检查调用原判分器重评分并重建直接奖励优势、核对mask，不是历史训练张量。",
              "training_process汇总已提供训练指标的每50步熵、长度、训练正确率等；缺失明确标not_checked。"]
    with (output / "README_results.md").open("x", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--eval-root", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--stage1-run")
    p.add_argument("--training-metrics", help="可选：已有stage1完整步JSONL，不联网、不补造缺失日志")
    p.add_argument("--review-per-benchmark", type=int, default=2)
    args = p.parse_args()
    if args.review_per_benchmark < 1:
        p.error("人工抽查数量必须为正")
    metrics = args.training_metrics
    if metrics is None and args.stage1_run:
        candidate = Path(args.stage1_run) / "training_metrics.jsonl"
        metrics = candidate if candidate.is_file() else None
    audit(args.eval_root, args.output_dir, args.stage1_run, args.review_per_benchmark, metrics)


if __name__ == "__main__":
    main()
