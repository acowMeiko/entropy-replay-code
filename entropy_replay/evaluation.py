"""Fixed-question evaluation summaries; no inference or training in this module."""
# 【机制统计】由已保存评测轨迹计算分组与配对统计；不是训练过程中自动执行的评测。
# 【本轮修改】仅补充中文检查说明，不改变原有执行语句；详细改动见CODE_GUIDE_ZH.md。
from __future__ import annotations
import random
import statistics
from .buffer import iter_rollout_rows, validate_rollout_manifest
from .fingerprint import question_key


def load_evaluation(directory):
    manifest = validate_rollout_manifest(directory)
    groups = {}
    for row in iter_rollout_rows(directory, manifest):
        groups.setdefault(question_key(row["messages"]), []).append(row)
    return manifest, groups


def is_correct(row):
    return row["judge_error"] is None and row["is_correct"] is True and row["format_valid"] is True


def _single_round_summary(groups):
    """Summarize each fixed sample slot as one comparable evaluation round.

    Rollout collection assigns the same zero-based ``sample_id`` to one draw
    from every question.  A round is valid only when every question contains
    every declared sample slot exactly once.  This prevents a partial shard or
    duplicated sample from silently inflating the post-hoc best-round result.
    """
    expected = None
    for key, group in groups.items():
        sample_ids = [row.get("sample_id") for row in group]
        if any(type(value) is not int or value < 0 for value in sample_ids):
            raise ValueError(f"Missing/invalid sample_id for question {key}")
        if len(sample_ids) != len(set(sample_ids)):
            raise ValueError(f"Duplicate sample_id for question {key}")
        current = tuple(sorted(sample_ids))
        if expected is None:
            expected = current
        elif current != expected:
            raise ValueError("Evaluation questions do not share identical sample rounds")
    if not expected:
        raise ValueError("Evaluation has no sample rounds")

    rounds = []
    for sample_id in expected:
        rows = [next(row for row in group if row["sample_id"] == sample_id)
                for group in groups.values()]
        correct = sum(is_correct(row) for row in rows)
        rounds.append({"sample_id": sample_id, "round": sample_id + 1,
                       "questions": len(rows), "correct": correct,
                       "accuracy": correct / len(rows),
                       "length_mean": statistics.mean(
                           row["response_length"] for row in rows)})
    best_correct = max(row["correct"] for row in rounds)
    best = [row for row in rounds if row["correct"] == best_correct]
    # ACC 与 LEN 必须来自同一轮。若最高准确率并列，固定选择平均输出最短的
    # 一轮；round 作为最终平局规则，保证跨机器重算结果稳定。
    selected = min(best, key=lambda row: (row["length_mean"], row["round"]))
    return {
        "single_rounds": rounds,
        "best_single_round_accuracy": selected["accuracy"],
        "best_single_round_correct": best_correct,
        "best_single_rounds": [row["round"] for row in best],
        "selected_best_round": selected["round"],
        "best_single_round_length_mean": selected["length_mean"],
    }


def summarize(groups, budgets=None):
    rows = [r for group in groups.values() for r in group]
    if not rows:
        raise ValueError("Empty evaluation")
    correct = [r for r in rows if is_correct(r)]
    per_question = {}
    for key, group in groups.items():
        success = sum(is_correct(r) for r in group)
        per_question[key] = {"n": len(group), "correct": success,
                             "accuracy": success / len(group),
                             "pass_at_k_observed": int(success > 0),
                             "length_mean": statistics.mean(r["response_length"] for r in group)}
        if budgets and key in budgets:
            per_question[key]["budget_correct_rate"] = sum(
                is_correct(r) and r["observed_eos"] and not r["at_response_limit"]
                and r["response_length"] <= budgets[key] for r in group) / len(group)
    result = {
        "questions": len(groups), "trajectories": len(rows),
        "accuracy": len(correct) / len(rows),
        "pass_at_k_observed": statistics.mean(v["pass_at_k_observed"] for v in per_question.values()),
        "format_rate": sum(r["format_valid"] for r in rows) / len(rows),
        "judge_error_rate": sum(r["judge_error"] is not None for r in rows) / len(rows),
        "at_limit_rate": sum(r["at_response_limit"] for r in rows) / len(rows),
        "prompt_truncated_rate": sum(r["prompt_truncated"] for r in rows) / len(rows),
        "length_mean": statistics.mean(r["response_length"] for r in rows),
        "correct_length_mean": statistics.mean(r["response_length"] for r in correct) if correct else None,
        "valid_tokens": sum(r["response_length"] for r in rows), "per_question": per_question}
    result.update(_single_round_summary(groups))
    rates = [v["budget_correct_rate"] for v in per_question.values() if "budget_correct_rate" in v]
    result["budget_correct_rate"] = statistics.mean(rates) if rates else None
    return result


def freeze_probe(groups):
    categories, budgets = {}, {}
    for key, group in groups.items():
        if len(group) != 8:
            raise ValueError("Probe screening needs 8 responses per question")
        correct = [r for r in group if is_correct(r)]
        count = len(correct)
        categories[key] = "stable" if count >= 6 else "partial" if count else "unresolved"
        if count >= 6:
            complete = [r["response_length"] for r in correct
                        if r["observed_eos"] and not r["at_response_limit"]]
            if complete:
                budgets[key] = statistics.median(complete)
    return {"categories": categories, "budgets": budgets}


def bootstrap_mean_ci(values, seed=20261007, repeats=2000):
    if not values:
        return None
    rng = random.Random(seed)
    estimates = sorted(statistics.mean(rng.choices(values, k=len(values))) for _ in range(repeats))
    return [estimates[int(repeats * 0.025)], estimates[min(repeats-1, int(repeats * 0.975))]]


def verify_evaluation_protocol(manifest, reference, independent_seed=False):
    fields = ("samples_per_question", "batch_size", "prompt_length",
              "response_length", "temperature", "top_p", "top_k")
    if not independent_seed:
        fields += ("seed",)
    if any(manifest["parameters"][k] != reference["parameters"][k] for k in fields):
        raise ValueError("Evaluation sampling protocol differs")
    for path in ("deepscaler/rewards/l2s_reward.py",
                 "deepscaler/rewards/math_utils/utils.py",
                 "deepscaler/rewards/reward_types.py"):
        expected = reference.get("source_sha256", {}).get(path)
        if not expected or manifest.get("source_sha256", {}).get(path) != expected:
            raise ValueError("Evaluation grading source differs or is missing")
    def tokenizer_files(value):
        return {k: v for k, v in value["model_metadata_sha256"].items()
                if "tokenizer" in k or k in ("special_tokens_map.json",
                                             "added_tokens.json", "vocab.json")}
    expected = tokenizer_files(reference)
    if not expected or tokenizer_files(manifest) != expected:
        raise ValueError("Evaluation tokenizer identity differs or is missing")
    if any(manifest[k] != reference[k] for k in ("eos_token_ids", "pad_token_id")):
        raise ValueError("Evaluation special token IDs differ")


def compare_evaluations(screen_dir, reference_dir, run_dirs):
    screen_manifest, screen = load_evaluation(screen_dir)
    ref_manifest, reference = load_evaluation(reference_dir)
    if screen_manifest["parameters"]["seed"] == ref_manifest["parameters"]["seed"]:
        raise ValueError("Use an independent reference seed to avoid selection bias")
    verify_evaluation_protocol(screen_manifest, ref_manifest, independent_seed=True)
    if screen_manifest["data_sha256"] != ref_manifest["data_sha256"] or set(screen) != set(reference):
        raise ValueError("Screen/reference must evaluate the same question set")
    if any(screen_manifest[k] != ref_manifest[k]
           for k in ("model_metadata_sha256", "weight_file_sha256")):
        raise ValueError("Screen/reference must use the same stage-one model")
    probe = freeze_probe(screen)
    manifests, all_groups = {"stage1_reference": ref_manifest}, {"stage1_reference": reference}
    for label, directory in run_dirs.items():
        manifest, groups = load_evaluation(directory)
        if manifest["data_sha256"] != ref_manifest["data_sha256"] or set(groups) != set(reference):
            raise ValueError("Every comparison must evaluate identical questions")
        verify_evaluation_protocol(manifest, ref_manifest)
        manifests[label], all_groups[label] = manifest, groups
    reports = {}
    ref_stats = summarize(reference, probe["budgets"])["per_question"]
    for label, groups in all_groups.items():
        summary = summarize(groups, probe["budgets"])
        summary["accuracy_ci_question_bootstrap"] = bootstrap_mean_ci(
            [v["accuracy"] for v in summary["per_question"].values()])
        summary["by_stage1_screen_category"] = {}
        for category in ("stable", "partial", "unresolved"):
            subset = {k: v for k, v in groups.items() if probe["categories"][k] == category}
            summary["by_stage1_screen_category"][category] = summarize(subset, probe["budgets"]) if subset else None
        if label != "stage1_reference":
            differences = [v["accuracy"] - ref_stats[k]["accuracy"]
                           for k, v in summary["per_question"].items()]
            summary["paired_accuracy_change_from_stage1"] = statistics.mean(differences)
            summary["paired_change_ci_question_bootstrap"] = bootstrap_mean_ci(differences)
        reports[label] = summary
    return {"probe": probe, "reports": reports,
            "rollout_fingerprints": {k: v["fingerprint"] for k, v in manifests.items()},
            "warning": "These intervals condition on checkpoints; training-seed uncertainty is separate"}
