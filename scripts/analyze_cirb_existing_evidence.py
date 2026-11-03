#!/usr/bin/env python3
"""Summarize the existing CIRB evidence and generate paper-candidate figures.

This script is intentionally read-only with respect to experiment outputs.  It
writes a new analysis bundle containing CSV, XLSX, PNG, SVG, and a Chinese
evidence report.  Historical methods in the supplied workbook are renamed in
the plots so they cannot be confused with the current Prefix-Guided G2.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Iterable


CONDITIONS = ["B0", "B1", "P1", "P2", "P3", "P4-", "P4+"]
COLORS = {
    "B0": "#8A8F98",
    "B1": "#B4B8BF",
    "P1": "#8CBBD9",
    "P2": "#5B9CC5",
    "P3": "#2F78A8",
    "P4-": "#D65F5F",
    "P4+": "#E9A15B",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workbook",
        required=True,
        help="Existing 六数据集对比与训练过程.xlsx",
    )
    parser.add_argument(
        "--repo",
        default=str(Path(__file__).resolve().parents[1]),
        help="entropy-replay-code repository root",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Analysis output directory",
    )
    parser.add_argument("--bootstrap", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20261027)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def beta_interval(successes: int, total: int, alpha: float = 0.05) -> tuple[float, float]:
    from scipy.stats import beta

    if total <= 0:
        return math.nan, math.nan
    low = 0.0 if successes == 0 else float(beta.ppf(alpha / 2, successes, total - successes + 1))
    high = 1.0 if successes == total else float(beta.ppf(1 - alpha / 2, successes + 1, total - successes))
    return low, high


def bootstrap_mean_ci(values: Iterable[float], rng: Any, draws: int) -> tuple[float, float]:
    import numpy as np

    array = np.asarray(list(values), dtype=float)
    if array.size == 0:
        return math.nan, math.nan
    sampled = rng.choice(array, size=(draws, array.size), replace=True).mean(axis=1)
    return tuple(float(x) for x in np.quantile(sampled, [0.025, 0.975]))


def load_support_shift(path: Path):
    import numpy as np
    import pandas as pd

    rows: list[dict[str, Any]] = []
    for record in read_jsonl(path):
        step_tokens = np.asarray([step["step_tokens"] for step in record["steps"]], dtype=float)
        deltas = np.asarray([step["support_delta"] for step in record["steps"]], dtype=float)
        selected = record.get("selected")
        rows.append(
            {
                "question_key": record["question_key"],
                "question_id": record["question_id"],
                "full_trace_pss_nats_per_token": float(np.average(deltas, weights=step_tokens)),
                "mean_step_delta": float(deltas.mean()),
                "positive_support_token_fraction": float(step_tokens[deltas > 0].sum() / step_tokens.sum()),
                "selected_p4_delta": float(selected["support_delta"]) if selected else math.nan,
                "selected_p4_step": int(selected["step_index"]) if selected else None,
                "selected_p4_step_tokens": int(selected["step_tokens"]) if selected else None,
                "no_support_drop": bool(record.get("no_support_drop", False)),
            }
        )
    return pd.DataFrame(rows)


def paired_prefix_comparisons(per_question, rng: Any, draws: int):
    import pandas as pd
    from scipy.stats import binomtest

    rows: list[dict[str, Any]] = []
    comparison_specs = [
        ("B0", "B1"),
        ("B0", "P1"),
        ("B0", "P2"),
        ("B0", "P3"),
        ("B0", "P4-"),
        ("B0", "P4+"),
        ("B1", "P4-"),
        ("P3", "P4-"),
        ("P4+", "P4-"),
    ]
    for split in ["development", "confirmation", "all"]:
        frame = per_question[per_question["split"] != "all"] if split == "all" else per_question[per_question["split"] == split]
        for reference, target in comparison_specs:
            left = frame[frame["condition"] == reference][
                ["question_key", "rescued", "correct_suffixes", "valid_suffixes"]
            ]
            right = frame[frame["condition"] == target][
                ["question_key", "rescued", "correct_suffixes", "valid_suffixes"]
            ]
            merged = left.merge(right, on="question_key", suffixes=("_reference", "_target"))
            if merged.empty:
                continue
            rescue_diff = merged["rescued_target"].astype(float) - merged["rescued_reference"].astype(float)
            suffix_reference = merged["correct_suffixes_reference"] / merged["valid_suffixes_reference"]
            suffix_target = merged["correct_suffixes_target"] / merged["valid_suffixes_target"]
            suffix_diff = suffix_target - suffix_reference
            rescue_ci = bootstrap_mean_ci(rescue_diff, rng, draws)
            suffix_ci = bootstrap_mean_ci(suffix_diff, rng, draws)
            improved = int(((~merged["rescued_reference"]) & merged["rescued_target"]).sum())
            worsened = int((merged["rescued_reference"] & (~merged["rescued_target"])).sum())
            discordant = improved + worsened
            mcnemar_p = float(binomtest(improved, discordant, 0.5).pvalue) if discordant else 1.0
            rows.append(
                {
                    "split": split,
                    "reference": reference,
                    "target": target,
                    "matched_questions": len(merged),
                    "reference_rescue_at_4": float(merged["rescued_reference"].mean()),
                    "target_rescue_at_4": float(merged["rescued_target"].mean()),
                    "rescue_gain": float(rescue_diff.mean()),
                    "rescue_gain_ci_low": rescue_ci[0],
                    "rescue_gain_ci_high": rescue_ci[1],
                    "reference_suffix_rate": float(suffix_reference.mean()),
                    "target_suffix_rate": float(suffix_target.mean()),
                    "suffix_rate_gain": float(suffix_diff.mean()),
                    "suffix_gain_ci_low": suffix_ci[0],
                    "suffix_gain_ci_high": suffix_ci[1],
                    "rescued_only_by_target": improved,
                    "rescued_only_by_reference": worsened,
                    "mcnemar_exact_p": mcnemar_p,
                }
            )
    return pd.DataFrame(rows)


def load_stage1_pool(summary_path: Path):
    import pandas as pd

    summary = json.loads(summary_path.read_text())
    distribution = {int(key): int(value) for key, value in summary["question_correct_count_distribution"].items()}
    total = sum(distribution.values())
    rows: list[dict[str, Any]] = []
    for k in sorted(distribution):
        count = distribution[k]
        low, high = beta_interval(count, total)
        rows.append(
            {
                "correct_rollouts_k": k,
                "questions": count,
                "question_fraction": count / total,
                "ci_low": low,
                "ci_high": high,
            }
        )
    categories = pd.DataFrame(
        [
            {"category": "K=0", "questions": distribution.get(0, 0)},
            {"category": "0<K<8", "questions": sum(distribution.get(k, 0) for k in range(1, 8))},
            {"category": "K=8", "questions": distribution.get(8, 0)},
        ]
    )
    categories["question_fraction"] = categories["questions"] / total
    return summary, pd.DataFrame(rows), categories


def summarize_screening(path: Path):
    import pandas as pd

    grouped: dict[str, dict[str, list[int]]] = collections.defaultdict(
        lambda: collections.defaultdict(lambda: [0, 0])
    )
    with path.open() as handle:
        for line in handle:
            record = json.loads(line)
            question = record["question_key"]
            role = record["model_role"]
            grouped[question][role][0] += 1
            grouped[question][role][1] += int(bool(record["is_correct"]))
    rows: list[dict[str, Any]] = []
    for question, roles in grouped.items():
        for role, (samples, correct) in roles.items():
            rows.append(
                {
                    "question_key": question,
                    "model_role": role,
                    "samples": samples,
                    "correct": correct,
                    "k0": correct == 0,
                }
            )
    return pd.DataFrame(rows)


def training_prompt_key(prompt: Any) -> tuple[str, str]:
    messages = list(prompt)
    content = str(messages[0]["content"]) if messages else ""
    model_input = f"<｜User｜>{content}<｜Assistant｜><think>\n"
    return hashlib.sha256(model_input.encode()).hexdigest(), model_input


def find_conflicted_prompt_keys(train_path: Path) -> set[str]:
    import pandas as pd

    frame = pd.read_parquet(train_path, columns=["prompt", "reward_model"])
    answers: dict[str, set[str]] = collections.defaultdict(set)
    for row in frame.itertuples(index=False):
        key, _ = training_prompt_key(row.prompt)
        reward_model = row.reward_model
        answer = reward_model.get("ground_truth") if isinstance(reward_model, dict) else None
        answers[key].add(str(answer))
    return {key for key, values in answers.items() if len(values) > 1}


def analyze_standard_grpo(rollout_dir: Path, train_path: Path, metrics_path: Path):
    import numpy as np
    import pandas as pd
    from scipy.stats import fisher_exact

    conflicts = find_conflicted_prompt_keys(train_path)
    by_question: dict[str, dict[int, list[int]]] = collections.defaultdict(
        lambda: collections.defaultdict(lambda: [0, 0])
    )
    files = sorted(rollout_dir.glob("*.jsonl"), key=lambda item: int(item.stem))
    for path in files:
        with path.open() as handle:
            for line in handle:
                record = json.loads(line)
                key = hashlib.sha256(record["input"].encode()).hexdigest()
                if key in conflicts:
                    continue
                step = int(record["step"])
                by_question[key][step][0] += 1
                by_question[key][step][1] += int(float(record["score"]) > 0)

    repeated_rows: list[dict[str, Any]] = []
    for key, exposures in by_question.items():
        steps = sorted(exposures)
        if len(steps) < 2:
            continue
        first_step = steps[0]
        first_k = exposures[first_step][1]
        later_correct_steps = [step for step in steps[1:] if exposures[step][1] > 0]
        repeated_rows.append(
            {
                "question_key": key,
                "first_step": first_step,
                "first_k": first_k,
                "first_group": "K=0" if first_k == 0 else ("0<K<4" if first_k < 4 else "K=4"),
                "later_exposures": len(steps) - 1,
                "last_followup_step_gap": steps[-1] - first_step,
                "later_any_correct": bool(later_correct_steps),
                "first_correct_step_gap": later_correct_steps[0] - first_step if later_correct_steps else math.nan,
            }
        )
    repeated = pd.DataFrame(repeated_rows)

    association_rows: list[dict[str, Any]] = []
    for group in ["K=0", "0<K<4", "K=4", "K>0"]:
        if group == "K>0":
            selected = repeated[repeated["first_k"] > 0]
        else:
            selected = repeated[repeated["first_group"] == group]
        successes = int(selected["later_any_correct"].sum()) if len(selected) else 0
        low, high = beta_interval(successes, len(selected))
        association_rows.append(
            {
                "first_group": group,
                "questions_reobserved": len(selected),
                "later_any_correct": successes,
                "later_correct_rate": successes / len(selected) if len(selected) else math.nan,
                "ci_low": low,
                "ci_high": high,
            }
        )
    association = pd.DataFrame(association_rows)

    def fisher(reference_mask, target_mask, label: str) -> dict[str, Any]:
        reference = repeated[reference_mask]
        target = repeated[target_mask]
        table = [
            [int(reference["later_any_correct"].sum()), int((~reference["later_any_correct"]).sum())],
            [int(target["later_any_correct"].sum()), int((~target["later_any_correct"]).sum())],
        ]
        result = fisher_exact(table)
        return {
            "comparison": label,
            "reference": "K=0",
            "target": label.split(" vs ")[-1],
            "reference_n": len(reference),
            "target_n": len(target),
            "reference_later_correct_rate": float(reference["later_any_correct"].mean()),
            "target_later_correct_rate": float(target["later_any_correct"].mean()),
            "odds_ratio": float(result.statistic),
            "fisher_exact_p": float(result.pvalue),
        }

    k0 = repeated["first_group"] == "K=0"
    association_tests = pd.DataFrame(
        [
            fisher(k0, repeated["first_k"] > 0, "K=0 vs K>0"),
            fisher(k0, repeated["first_group"] == "0<K<4", "K=0 vs 0<K<4"),
        ]
    )

    # Derive evidence coverage directly from the complete 400-step rollout
    # archive. The historical training_metrics.jsonl ends at step 304, so it
    # is used only for entropy/length columns and never to truncate K trends.
    by_step: dict[int, list[tuple[int, int]]] = collections.defaultdict(list)
    for exposures in by_question.values():
        for step, (samples, correct) in exposures.items():
            by_step[step].append((samples, correct))
    coverage_rows: list[dict[str, Any]] = []
    for step in sorted(by_step):
        groups = by_step[step]
        total_samples = sum(samples for samples, _ in groups)
        total_correct = sum(correct for _, correct in groups)
        coverage_rows.append(
            {
                "step": step,
                "questions": len(groups),
                "k0_rate": sum(correct == 0 for _, correct in groups) / len(groups),
                "mixed_rate": sum(0 < correct < samples for samples, correct in groups) / len(groups),
                "all_correct_rate": sum(correct == samples for samples, correct in groups) / len(groups),
                "accuracy": total_correct / total_samples,
            }
        )
    coverage = pd.DataFrame(coverage_rows)

    auxiliary_rows: list[dict[str, Any]] = []
    with metrics_path.open() as handle:
        for line in handle:
            record = json.loads(line)
            metrics = record["metrics"]
            auxiliary_rows.append(
                {
                    "step": int(record["step"]),
                    "response_length": float(metrics["online/response_length_mean"]),
                    "entropy": float(metrics["actor/entropy"]),
                }
            )
    metrics = coverage.merge(pd.DataFrame(auxiliary_rows), on="step", how="left", validate="one_to_one")
    for column in ["k0_rate", "mixed_rate", "accuracy"]:
        metrics[f"{column}_rolling20"] = metrics[column].rolling(20, min_periods=1).mean()
    windows = []
    for name, selected in [("first_50", metrics.head(50)), ("middle_50", metrics.iloc[175:225]), ("last_50", metrics.tail(50))]:
        windows.append(
            {
                "window": name,
                "k0_rate": float(selected["k0_rate"].mean()),
                "mixed_rate": float(selected["mixed_rate"].mean()),
                "accuracy": float(selected["accuracy"].mean()),
                "all_correct_rate": float(selected["all_correct_rate"].mean()),
            }
        )
    return repeated, association, association_tests, metrics, pd.DataFrame(windows), len(conflicts)


def load_workbook_data(workbook: Path):
    import pandas as pd

    evaluation = pd.read_excel(workbook, sheet_name="评测明细")
    training = pd.read_excel(workbook, sheet_name="训练记录")
    local = evaluation[evaluation["来源类型"] == "本地正式评测"].copy()
    method_names = {
        "普通GRPO": "Standard GRPO",
        "熵探索": "Historical entropy exploration",
        "短回放": "Historical short replay",
    }
    local["plot_method"] = local["方法"].map(method_names)
    method_rows = []
    for method, group in local.groupby("方法", sort=False):
        method_rows.append(
            {
                "方法": method,
                "plot_method": method_names.get(method, method),
                "datasets": len(group),
                "macro_accuracy": float(group["ACC"].mean()),
                "micro_accuracy": float(group["正确数"].sum() / group["题数"].sum()),
                "macro_response_length": float(group["LEN（输出token）"].mean()),
                "question_weighted_response_length": float(
                    (group["LEN（输出token）"] * group["题数"]).sum() / group["题数"].sum()
                ),
            }
        )
    method_summary = pd.DataFrame(method_rows)
    standard = local[local["方法"] == "普通GRPO"].set_index("数据集")
    entropy = local[local["方法"] == "熵探索"].set_index("数据集")
    delta = standard[["ACC", "LEN（输出token）"]].join(
        entropy[["ACC", "LEN（输出token）"]], lsuffix="_standard", rsuffix="_entropy"
    )
    delta["accuracy_delta_entropy_minus_standard"] = delta["ACC_entropy"] - delta["ACC_standard"]
    delta["length_delta_entropy_minus_standard"] = (
        delta["LEN（输出token）_entropy"] - delta["LEN（输出token）_standard"]
    )
    delta = delta.reset_index()
    return evaluation, local, training, method_summary, delta


def load_g2_smoke(path: Path):
    import pandas as pd

    rows = []
    for record in read_jsonl(path):
        metrics = record["metrics"]
        rows.append({"step": record["step"], "policy_version": record["policy_version"], **metrics})
    return pd.DataFrame(rows)


def apply_plot_style():
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 11,
            "axes.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.alpha": 0.22,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def save_figure(fig: Any, output: Path, stem: str) -> None:
    fig.savefig(output / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(output / f"{stem}.svg", bbox_inches="tight")


def plot_prefix(prefix_summary, paired, output: Path):
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.5))
    x = np.arange(len(CONDITIONS))
    width = 0.36
    for offset, split, hatch in [(-width / 2, "development", ""), (width / 2, "confirmation", "//")]:
        selected = prefix_summary[prefix_summary["split"] == split].set_index("condition").reindex(CONDITIONS)
        values = selected["rescue_at_4"].to_numpy(float)
        low = values - selected["rescue_ci_low"].to_numpy(float)
        high = selected["rescue_ci_high"].to_numpy(float) - values
        axes[0].bar(
            x + offset,
            values,
            width,
            label=split.capitalize(),
            color=[COLORS[c] for c in CONDITIONS],
            alpha=0.82 if split == "development" else 1.0,
            hatch=hatch,
            edgecolor="white",
            linewidth=0.5,
            yerr=np.vstack([low, high]),
            capsize=2,
        )
    axes[0].set_title("a  Prefix rescue on targeted hard questions")
    axes[0].set_ylabel("Rescue@4")
    axes[0].set_xticks(x, CONDITIONS)
    axes[0].set_ylim(0, 1.08)
    axes[0].legend(loc="upper left")

    all_rows = prefix_summary[prefix_summary["split"] == "all"].set_index("condition").reindex(CONDITIONS)
    suffix = all_rows["correct_suffix_rate"].to_numpy(float)
    ratios = all_rows["median_prefix_ratio"].to_numpy(float)
    axes[1].bar(x, suffix, color=[COLORS[c] for c in CONDITIONS], edgecolor="white")
    axes[1].set_title("b  Correct continuation rate (descriptive all)")
    axes[1].set_ylabel("Correct continuations / valid continuations")
    axes[1].set_xticks(x, CONDITIONS)
    axes[1].set_ylim(0, 0.46)
    for index, row in enumerate(all_rows.itertuples()):
        axes[1].text(index, row.correct_suffix_rate + 0.012, f"n={int(row.valid_suffixes)}", ha="center", fontsize=7)

    for condition in CONDITIONS:
        row = all_rows.loc[condition]
        axes[2].scatter(
            row["median_prefix_ratio"],
            row["rescue_at_4"],
            s=110 if condition == "P4-" else 70,
            color=COLORS[condition],
            edgecolor="black" if condition == "P4-" else "white",
            linewidth=0.8,
            zorder=3,
        )
        axes[2].annotate(condition, (row["median_prefix_ratio"], row["rescue_at_4"]), xytext=(4, 4), textcoords="offset points")
    axes[2].set_title("c  Rescue–prefix-length trade-off")
    axes[2].set_xlabel("Median prefix / safe reasoning tokens")
    axes[2].set_ylabel("Rescue@4")
    axes[2].set_xlim(-0.012, max(ratios) + 0.035)
    axes[2].set_ylim(0.25, 0.80)
    axes[2].axvline(0.25, color="#666666", linestyle=":", linewidth=1, label="25% reference")
    axes[2].legend(loc="lower right")

    fig.suptitle(
        "Prefix intervention: route-specific evidence substantially improves conditional recovery",
        y=1.02,
        fontsize=13,
    )
    fig.text(
        0.01,
        -0.02,
        "P4 has 35 valid questions (5 generated-condition records are missing); all-panel rates are descriptive after development selection.",
        fontsize=8,
    )
    fig.tight_layout()
    save_figure(fig, output, "figure_1_prefix_rescue")
    plt.close(fig)


def plot_mechanism(training, support, pool_k, grpo_metrics, output: Path):
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0))
    stage1 = training[training["run别名"] == "stage1"].sort_values("局部step")
    axis = axes[0, 0]
    axis.plot(stage1["局部step"], stage1["response_length/mean EMA0.7"], color="#2F78A8", linewidth=1.8, label="Response length")
    axis.set_title("a  Stage1 compression dynamics")
    axis.set_xlabel("Stage1 step")
    axis.set_ylabel("EMA response tokens", color="#2F78A8")
    axis.tick_params(axis="y", labelcolor="#2F78A8")
    twin = axis.twinx()
    twin.plot(stage1["局部step"], stage1["actor/entropy EMA0.7"], color="#D65F5F", linewidth=1.5, label="Token entropy")
    twin.set_ylabel("EMA actor entropy", color="#D65F5F")
    twin.tick_params(axis="y", labelcolor="#D65F5F")
    twin.grid(False)

    ordered = support.sort_values("full_trace_pss_nats_per_token").reset_index(drop=True)
    axes[0, 1].bar(np.arange(len(ordered)), ordered["full_trace_pss_nats_per_token"], color="#D65F5F")
    axes[0, 1].axhline(0, color="black", linewidth=0.8)
    axes[0, 1].set_title("b  Verified-route support reduction on selected hard subset")
    axes[0, 1].set_xlabel("Target question (sorted, n=40)")
    axes[0, 1].set_ylabel("Base log-prob − Stage1 log-prob (nats/token)")
    axes[0, 1].text(
        0.02,
        0.95,
        f"median={support['full_trace_pss_nats_per_token'].median():.3f}\npositive={int((support['full_trace_pss_nats_per_token'] > 0).sum())}/40",
        transform=axes[0, 1].transAxes,
        va="top",
    )

    axes[1, 0].bar(pool_k["correct_rollouts_k"], pool_k["question_fraction"], color="#5B9CC5", edgecolor="white")
    axes[1, 0].set_title("c  Stage1-400 evidence coverage (2,048 train questions)")
    axes[1, 0].set_xlabel("Correct rollouts K out of 8")
    axes[1, 0].set_ylabel("Fraction of questions")
    axes[1, 0].set_xticks(range(9))
    k0 = float(pool_k.loc[pool_k["correct_rollouts_k"] == 0, "question_fraction"].iloc[0])
    axes[1, 0].text(0, k0 + 0.012, f"{k0:.1%}", ha="center", color="#9A2F2F", fontweight="bold")

    axes[1, 1].plot(grpo_metrics["step"], grpo_metrics["k0_rate_rolling20"], label="K=0", color="#D65F5F", linewidth=1.8)
    axes[1, 1].plot(grpo_metrics["step"], grpo_metrics["mixed_rate_rolling20"], label="0<K<4", color="#2F78A8", linewidth=1.8)
    axes[1, 1].plot(grpo_metrics["step"], grpo_metrics["accuracy_rolling20"], label="Rollout accuracy", color="#4C9A68", linewidth=1.5)
    axes[1, 1].set_title("d  Standard GRPO evidence coverage remains limited")
    axes[1, 1].set_xlabel("Stage2 step from Stage1-step150")
    axes[1, 1].set_ylabel("20-step rolling fraction")
    axes[1, 1].set_ylim(0, 0.75)
    axes[1, 1].legend(loc="best")

    fig.suptitle("Evidence for the Post-Compression Recoverability Bottleneck", fontsize=14)
    fig.text(
        0.01,
        0.005,
        "Panel b is a deliberately selected Base-solvable/Stage1-K=0 subset and does not estimate population prevalence. Panel c lacks a matched Base control.",
        fontsize=8,
    )
    fig.tight_layout(rect=[0, 0.025, 1, 0.97])
    save_figure(fig, output, "figure_2_cirb_mechanism_existing_evidence")
    plt.close(fig)


def plot_historical_control(local_eval, method_summary, entropy_delta, training, output: Path):
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))
    datasets = ["aime24", "minerva", "math500", "gsm8k", "amc", "olympiad"]
    methods = ["普通GRPO", "熵探索"]
    labels = ["Standard GRPO", "Historical entropy exploration"]
    colors = ["#2F78A8", "#D65F5F"]
    x = np.arange(len(datasets))
    width = 0.36
    for offset, method, label, color in zip([-width / 2, width / 2], methods, labels, colors):
        values = local_eval[local_eval["方法"] == method].set_index("数据集").reindex(datasets)["ACC"]
        axes[0].bar(x + offset, values, width, label=label, color=color)
    axes[0].set_title("a  Final accuracy across six datasets")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_xticks(x, ["AIME", "Minerva", "MATH", "GSM8K", "AMC", "Olympiad"], rotation=25)
    axes[0].legend(fontsize=8)

    ordered = entropy_delta.set_index("数据集").reindex(datasets)
    axes[1].axhline(0, color="black", linewidth=0.8)
    bars = axes[1].bar(
        x,
        100 * ordered["accuracy_delta_entropy_minus_standard"],
        color=["#4C9A68" if value >= 0 else "#D65F5F" for value in ordered["accuracy_delta_entropy_minus_standard"]],
    )
    axes[1].set_title("b  Accuracy change from entropy exploration")
    axes[1].set_ylabel("Accuracy difference (percentage points)")
    axes[1].set_xticks(x, ["AIME", "Minerva", "MATH", "GSM8K", "AMC", "Olympiad"], rotation=25)
    for bar, value in zip(bars, ordered["accuracy_delta_entropy_minus_standard"]):
        axes[1].text(bar.get_x() + bar.get_width() / 2, 100 * value + (0.25 if value >= 0 else -0.55), f"{100*value:+.1f}", ha="center", fontsize=8)

    axes[2].axhline(0, color="black", linewidth=0.8)
    axes[2].axvline(0, color="black", linewidth=0.8)
    for dataset, row in ordered.iterrows():
        axes[2].scatter(
            row["length_delta_entropy_minus_standard"],
            100 * row["accuracy_delta_entropy_minus_standard"],
            s=70,
            color="#D65F5F",
            edgecolor="white",
        )
        axes[2].annotate(dataset, (row["length_delta_entropy_minus_standard"], 100 * row["accuracy_delta_entropy_minus_standard"]), xytext=(4, 4), textcoords="offset points", fontsize=8)
    axes[2].set_title("c  More output does not imply more correctness")
    axes[2].set_xlabel("Response-length difference (tokens)")
    axes[2].set_ylabel("Accuracy difference (percentage points)")

    standard_entropy = training[training["run别名"] == "train_none"].sort_values("局部step")["actor/entropy EMA0.7"].iloc[-1]
    historical_entropy = training[training["run别名"] == "G2"].sort_values("局部step")["actor/entropy EMA0.7"].iloc[-1]
    fig.suptitle(
        f"Historical control: endpoint entropy rose {historical_entropy/standard_entropy:.2f}×, but accuracy fell on 4/6 datasets",
        fontsize=13,
    )
    fig.text(
        0.01,
        -0.02,
        "This historical 'entropy exploration' branch is not the current Prefix-Guided G2 and is shown only as a negative control.",
        fontsize=8,
    )
    fig.tight_layout()
    save_figure(fig, output, "figure_3_historical_entropy_control")
    plt.close(fig)


def plot_g2_smoke(smoke, output: Path):
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))
    x = np.arange(len(smoke))
    width = 0.25
    axes[0].bar(x - width, smoke["g2/original_zero_group_ratio"], width, label="Original K=0 rate", color="#8A8F98")
    axes[0].bar(x, smoke["g2/guided_accuracy"], width, label="Guided suffix accuracy", color="#D65F5F")
    axes[0].bar(x + width, smoke["g2/mixed_correctness_groups"] / smoke["g2/guided_questions"], width, label="Guided mixed-group rate", color="#2F78A8")
    axes[0].set_xticks(x, [f"Step {int(step)}" for step in smoke["step"]])
    axes[0].set_ylim(0, 0.9)
    axes[0].set_ylabel("Fraction")
    axes[0].set_title("a  Guided sampling creates usable evidence")
    axes[0].legend(fontsize=8)

    grad_names = [
        ("g2/standard_grad_norm_before_aux", "Standard GRPO"),
        ("g2/suffix_backward_signal_norm_weighted", "Suffix GRPO"),
        ("g2/prefix_backward_signal_norm_weighted", "Prefix NLL"),
    ]
    offsets = [-width, 0, width]
    colors = ["#8A8F98", "#2F78A8", "#D65F5F"]
    for (column, label), offset, color in zip(grad_names, offsets, colors):
        axes[1].bar(x + offset, smoke[column], width, label=label, color=color)
    axes[1].set_xticks(x, [f"Step {int(step)}" for step in smoke["step"]])
    axes[1].set_ylabel("Logged gradient signal norm")
    axes[1].set_title("b  All three branches backpropagate")
    axes[1].legend(fontsize=8)
    fig.suptitle("Two-step G2 implementation smoke test (not an effectiveness result)", fontsize=13)
    fig.text(0.01, -0.02, "Step 1 used learning rate 0; only Step 2 can demonstrate a non-zero parameter update.", fontsize=8)
    fig.tight_layout()
    save_figure(fig, output, "figure_4_g2_smoke_signal_activation")
    plt.close(fig)


def write_excel(output: Path, tables: dict[str, Any]) -> Path:
    workbook = output / "CIRB_existing_evidence_statistics.xlsx"
    with __import__("pandas").ExcelWriter(workbook, engine="openpyxl") as writer:
        for sheet, frame in tables.items():
            frame.to_excel(writer, sheet_name=sheet[:31], index=False)
        book = writer.book
        for sheet in book.worksheets:
            sheet.freeze_panes = "A2"
            sheet.auto_filter.ref = sheet.dimensions
            for cell in sheet[1]:
                cell.font = __import__("openpyxl").styles.Font(bold=True)
            for column in sheet.columns:
                values = [str(cell.value) if cell.value is not None else "" for cell in list(column)[:200]]
                width = min(max(max((len(value) for value in values), default=0) + 2, 10), 48)
                sheet.column_dimensions[column[0].column_letter].width = width
    return workbook


def make_evidence_matrix(
    support,
    pool_categories,
    screening,
    windows,
    association,
    association_tests,
    prefix_summary,
    paired,
    method_summary,
    entropy_delta,
    training,
):
    import pandas as pd

    p4_all = prefix_summary[(prefix_summary["split"] == "all") & (prefix_summary["condition"] == "P4-")].iloc[0]
    b0_all = prefix_summary[(prefix_summary["split"] == "all") & (prefix_summary["condition"] == "B0")].iloc[0]
    p4_confirm = paired[(paired["split"] == "confirmation") & (paired["reference"] == "B0") & (paired["target"] == "P4-")].iloc[0]
    stage1_screen = screening[screening["model_role"] == "stage1_screen"]
    base_screen = screening[screening["model_role"] == "base"]
    base_any = int((base_screen["correct"] > 0).sum())
    stage1 = training[training["run别名"] == "stage1"].sort_values("局部step")
    standard_summary = method_summary[method_summary["方法"] == "普通GRPO"].iloc[0]
    entropy_summary = method_summary[method_summary["方法"] == "熵探索"].iloc[0]
    rows = [
        {
            "核心结论": "1 路径可访问性受抑制",
            "当前证据": f"困难子群40/40条Base正确轨迹的完整PSS>0；PSS均值{support['full_trace_pss_nats_per_token'].mean():.4f} nats/token，中位数{support['full_trace_pss_nats_per_token'].median():.4f}。Stage1响应长度EMA从{stage1['response_length/mean EMA0.7'].iloc[0]:.1f}降至{stage1['response_length/mean EMA0.7'].iloc[-1]:.1f}。",
            "证据强度": "部分支持（存在性证据）",
            "不能据此声称": "不能估计全部训练题中的路径抑制比例；样本按Stage1 K=0且Base可解筛选，P4又选择最大局部差值。",
            "仍需实验": "在随机同题样本上对Base与多个Stage1 checkpoint做预注册的整轨迹PSS/前缀log-prob配对比较。",
        },
        {
            "核心结论": "2 有限采样下正确证据覆盖下降",
            "当前证据": f"Stage1-400、8路采样的2048题中K=0为{int(pool_categories.loc[pool_categories['category']=='K=0','questions'].iloc[0])}/2048={float(pool_categories.loc[pool_categories['category']=='K=0','question_fraction'].iloc[0]):.1%}；旧n=4全错困难池复测1000题后，{int(stage1_screen['k0'].sum())}题仍为n=8全错，其中Base在{base_any}/{len(base_screen)}={base_any/len(base_screen):.1%}题上能在8次内给出正确证据。",
            "证据强度": "部分支持（Stage1覆盖与困难子群配对存在性）",
            "不能据此声称": "缺少随机总体同题、同温度、同长度预算的Base K分布，不能量化压缩造成的总体K=0增量。",
            "仍需实验": "对同一随机题集同时运行Base与Stage1，各8次采样，报告K分布、McNemar配对变化及问题级p下降。",
        },
        {
            "核心结论": "3 正确证据不足与普通GRPO恢复困难有关",
            "当前证据": f"标准GRPO前50步K=0均值{windows.iloc[0]['k0_rate']:.1%}，后50步仍为{windows.iloc[-1]['k0_rate']:.1%}。排除冲突题后190个重复问题中，初始K=0的后续出现正确证据率为{float(association.loc[association['first_group']=='K=0','later_correct_rate'].iloc[0]):.1%}，初始K>0为{float(association.loc[association['first_group']=='K>0','later_correct_rate'].iloc[0]):.1%}。",
            "证据强度": "探索性关联",
            "不能据此声称": f"K=0与K>0比较混入难度；只与初始混合组比较时Fisher p={float(association_tests.loc[association_tests['comparison']=='K=0 vs 0<K<4','fisher_exact_p'].iloc[0]):.3f}，当前不足以建立独立或因果效应。",
            "仍需实验": "固定题目面板周期性重评，记录首次正确时间；控制Base正确率、Stage1正确率、题型和长度后做生存/回归分析。",
        },
        {
            "核心结论": "4 针对性正确证据能缓解瓶颈",
            "当前证据": f"P4−总体描述性Rescue@4={p4_all['rescue_at_4']:.1%}、正确后缀率={p4_all['correct_suffix_rate']:.1%}，B0分别为{b0_all['rescue_at_4']:.1%}和{b0_all['correct_suffix_rate']:.1%}。确认集匹配18题P4−相对B0救援增益{p4_confirm['rescue_gain']:.1%}。",
            "证据强度": "条件生成干预得到支持",
            "不能据此声称": "尚未证明训练后的G2在无前缀正式评测中提升；P4有5题缺失生成，且开发集用于选择策略。",
            "仍需实验": "完成当前G2正式训练，与同预算G1及额外rollout对照比较无前缀Accuracy、Pass@K与长度。",
        },
        {
            "核心结论": "辅助负对照：提高熵不是充分条件",
            "当前证据": f"历史熵探索分支最终训练熵约为普通GRPO的{training[training['run别名']=='G2'].sort_values('局部step')['actor/entropy EMA0.7'].iloc[-1] / training[training['run别名']=='train_none'].sort_values('局部step')['actor/entropy EMA0.7'].iloc[-1]:.2f}倍，但六数据集准确率在{int((entropy_delta['accuracy_delta_entropy_minus_standard']<0).sum())}/6上下降；宏平均从{standard_summary['macro_accuracy']:.1%}降至{entropy_summary['macro_accuracy']:.1%}。",
            "证据强度": "历史负对照",
            "不能据此声称": "旧熵探索不是当前G2，也不能单独证明熵与正确证据无关。",
            "仍需实验": "将历史结果仅用于动机或附录，当前主方法必须使用新名称和独立结果。",
        },
    ]
    return pd.DataFrame(rows)


def write_report(output: Path, evidence, prefix_summary, paired, support, pool_categories, screening, windows, association, association_tests, method_summary, entropy_delta, smoke) -> Path:
    def pct(value: float) -> str:
        return f"{100 * value:.1f}%"

    p4_all = prefix_summary[(prefix_summary["split"] == "all") & (prefix_summary["condition"] == "P4-")].iloc[0]
    b0_all = prefix_summary[(prefix_summary["split"] == "all") & (prefix_summary["condition"] == "B0")].iloc[0]
    p4_confirmation = paired[(paired["split"] == "confirmation") & (paired["reference"] == "B0") & (paired["target"] == "P4-")].iloc[0]
    p4_development = paired[(paired["split"] == "development") & (paired["reference"] == "B0") & (paired["target"] == "P4-")].iloc[0]
    stage1_screen = screening[screening["model_role"] == "stage1_screen"]
    base_screen = screening[screening["model_role"] == "base"]
    k0_pool = pool_categories[pool_categories["category"] == "K=0"].iloc[0]
    mixed_pool = pool_categories[pool_categories["category"] == "0<K<8"].iloc[0]
    all_pool = pool_categories[pool_categories["category"] == "K=8"].iloc[0]
    k0_assoc = association[association["first_group"] == "K=0"].iloc[0]
    mixed_assoc = association[association["first_group"] == "0<K<4"].iloc[0]
    kpos_assoc = association[association["first_group"] == "K>0"].iloc[0]
    test_mixed = association_tests[association_tests["comparison"] == "K=0 vs 0<K<4"].iloc[0]
    test_kpos = association_tests[association_tests["comparison"] == "K=0 vs K>0"].iloc[0]
    standard = method_summary[method_summary["方法"] == "普通GRPO"].iloc[0]
    entropy = method_summary[method_summary["方法"] == "熵探索"].iloc[0]

    text = f"""# CIRB已有数据统计与结论审核

## 1. 总判断

目前已有数据已经能形成一条较完整的**机制证据链**，但还不能把四条目标结论全部写成已经证实的论文结论。

- 结论1得到的是经过筛选困难子群上的路径抑制存在性证据。
- 结论2已经测到Stage1的正确证据覆盖不足，但缺少随机同题Base对照。
- 结论3目前是探索性关联；控制难度后证据仍不充分。
- 结论4的Prefix Rescue干预最清楚，但它证明的是条件续写可恢复，不是最终无前缀能力已经恢复。

因此，当前最稳妥的阶段性结论是：

> 在一组经验证为Base可解、但Stage1有限采样持续全错的困难问题上，Stage1对历史正确轨迹的概率支持系统性下降；提供路线相关的正确前缀能够大幅提高Stage1生成正确后缀的机会。现有结果支持CIRB机制的存在性与可干预性，但其总体发生率、对普通GRPO恢复速度的独立影响，以及G2能否转化为无前缀能力提升，仍需正式对照实验确认。

## 2. P1–P4实验最适合展示什么

### 2.1 它最强地支持“正确路线仍可被重新引出”

在40道针对性困难题上，B0无前缀的总体描述性Rescue@4为{pct(b0_all['rescue_at_4'])}，P4−为{pct(p4_all['rescue_at_4'])}；正确后缀比例从{pct(b0_all['correct_suffix_rate'])}提高到{pct(p4_all['correct_suffix_rate'])}，约为原来的{p4_all['correct_suffix_rate']/b0_all['correct_suffix_rate']:.2f}倍。

P4−是在开发集预先选择的策略。开发集匹配{int(p4_development['matched_questions'])}题上，相对B0的Rescue@4增益为{pct(p4_development['rescue_gain'])}，McNemar精确检验p={p4_development['mcnemar_exact_p']:.3f}。冻结策略后，在确认集匹配{int(p4_confirmation['matched_questions'])}题上的增益仍为{pct(p4_confirmation['rescue_gain'])}，但p={p4_confirmation['mcnemar_exact_p']:.3f}，样本量不足以单独达到常用显著性阈值。

### 2.2 它说明有效信息不是普通“认真思考”提示

B1通用提示的总体Rescue@4仅为{pct(prefix_summary[(prefix_summary['split']=='all') & (prefix_summary['condition']=='B1')]['rescue_at_4'].iloc[0])}，只比B0高{pct(prefix_summary[(prefix_summary['split']=='all') & (prefix_summary['condition']=='B1')]['rescue_at_4'].iloc[0] - b0_all['rescue_at_4'])}。P4−的增益明显更大，因此现有数据更符合“路线相关的正确证据有效”，而不是“增加任意提示token就会改善”。

### 2.3 P1→P2→P3呈现出描述性的前缀剂量关系

总体描述性Rescue@4依次为：P1 {pct(prefix_summary[(prefix_summary['split']=='all') & (prefix_summary['condition']=='P1')]['rescue_at_4'].iloc[0])}、P2 {pct(prefix_summary[(prefix_summary['split']=='all') & (prefix_summary['condition']=='P2')]['rescue_at_4'].iloc[0])}、P3 {pct(prefix_summary[(prefix_summary['split']=='all') & (prefix_summary['condition']=='P3')]['rescue_at_4'].iloc[0])}。这说明增加正确历史推理内容通常会提高救援机会。

P4−的中位前缀比例为{pct(p4_all['median_prefix_ratio'])}，低于P3的{pct(prefix_summary[(prefix_summary['split']=='all') & (prefix_summary['condition']=='P3')]['median_prefix_ratio'].iloc[0])}，但Rescue@4更高。因此P4−更适合被描述为“更有针对性的前缀位置”，而不能直接说成“最短前缀”。

### 2.4 P4−与P4+的优劣尚不稳定

P4−在开发集更好，P4+在确认集的描述性Rescue@4更高。现有结果足以支持P4类定向前缀有效，但不足以断言“在支持下降步骤之前截断”始终优于“包含该步骤”。当前G2固定P4−的合理性来自开发集预选择和稳定性，而不是P4−在每个划分都取最高值。

### 2.5 必须写入图注的数据缺口

P4−/P4+只有35道题完成有效rollout，少于计划的40题；P3只有34题。现有汇总不能把缺失题默认成失败或成功。主图必须标样本量，最终论文前建议补跑缺失条件。

## 3. 四条核心结论的当前支持程度

### 3.1 结论1：路径支持下降——部分支持

在40道目标困难题上，完整历史正确轨迹的PSS全部大于0：均值{support['full_trace_pss_nats_per_token'].mean():.4f} nats/token，中位数{support['full_trace_pss_nats_per_token'].median():.4f}，范围{support['full_trace_pss_nats_per_token'].min():.4f}–{support['full_trace_pss_nats_per_token'].max():.4f}。这说明对这些特定问题，Stage1确实降低了Base历史正确轨迹的token概率支持。

但这40题本身是“Stage1 K=0且Base有正确轨迹”的选择性子群；P4位置又是从候选步骤中选择支持下降较大的位置。因此它能证明这种现象存在，不能估计总体发生比例。

此外，当前35道有效P4−题中，完整PSS与正确后缀数的Spearman相关并不显著。也就是说，不能从当前数据宣称“抑制越严重，P4救援越强”。

### 3.2 结论2：正确证据覆盖不足——部分支持

Stage1-400在随机抽取的2048道训练题上，以温度1.0、每题8条rollout采样：

- K=0：{int(k0_pool['questions'])}题，{pct(k0_pool['question_fraction'])}；
- 0<K<8：{int(mixed_pool['questions'])}题，{pct(mixed_pool['question_fraction'])}；
- K=8：{int(all_pool['questions'])}题，{pct(all_pool['question_fraction'])}。

这证明Stage1下存在相当规模的全错组，但没有Base同题同配置对照，因此还不能把{pct(k0_pool['question_fraction'])}全部归因于压缩。

在旧n=4全错问题中抽取1000题重新用Stage1采样8次，仍有{int(stage1_screen['k0'].sum())}/1000={pct(stage1_screen['k0'].mean())}保持K=0。随后只对这些持续K=0题运行Base，其中{int((base_screen['correct']>0).sum())}/{len(base_screen)}={pct((base_screen['correct']>0).mean())}至少得到一条Base正确轨迹。这直接证明了“Base有可采样正确证据、Stage1在同等8次采样下没有发现”的问题确实存在，但该比例只适用于预先筛过的困难池。

### 3.3 结论3：K=0与恢复困难有关——目前是探索性关联

从Stage1-step150开始的400步标准GRPO中：

- 前50步平均K=0比例为{pct(windows.iloc[0]['k0_rate'])}，混合组比例为{pct(windows.iloc[0]['mixed_rate'])}；
- 后50步平均K=0比例仍为{pct(windows.iloc[-1]['k0_rate'])}，混合组比例为{pct(windows.iloc[-1]['mixed_rate'])}；
- rollout正确率由{pct(windows.iloc[0]['accuracy'])}提高到{pct(windows.iloc[-1]['accuracy'])}。

这说明普通GRPO确实在恢复，但即使到训练后期，约一半当前batch问题仍在有限采样下形成K=0。

排除训练集答案冲突后，共有{int(k0_assoc['questions_reobserved'] + kpos_assoc['questions_reobserved'])}个问题在不同训练step再次出现。初次K=0问题的后续正确证据率为{pct(k0_assoc['later_correct_rate'])}，初次K>0为{pct(kpos_assoc['later_correct_rate'])}，Fisher精确检验OR={test_kpos['odds_ratio']:.3f}，p={test_kpos['fisher_exact_p']:.2e}。

但是K>0组包含大量K=4的简单题。只把K=0与初始混合组比较时，后续正确率为{pct(k0_assoc['later_correct_rate'])}对{pct(mixed_assoc['later_correct_rate'])}，OR={test_mixed['odds_ratio']:.3f}，p={test_mixed['fisher_exact_p']:.3f}。因此当前数据只支持“明显关联”，还不足以证明K=0本身在控制题目难度后独立导致恢复变慢。

### 3.4 结论4：针对性证据能缓解条件生成瓶颈——已得到干预支持

Prefix Rescue提供了目前最直接的干预证据：同一个Stage1模型、同一批困难题，只改变是否提供经过验证的Base正确前缀，正确续写机会显著提高。

但这仍是前缀条件下的能力。只有当前Prefix-Guided G2完成训练，并在完全无历史前缀的六数据集评测中优于预算匹配的标准GRPO，才能把结论升级为“恢复了自主推理能力”。

## 4. 旧六数据集数据能支持什么

本地正式评测中，历史熵探索分支相对普通GRPO：

- 六数据集宏平均准确率从{pct(standard['macro_accuracy'])}降到{pct(entropy['macro_accuracy'])}；
- 在{int((entropy_delta['accuracy_delta_entropy_minus_standard']<0).sum())}/6个数据集上准确率下降；
- 在{int((entropy_delta['length_delta_entropy_minus_standard']>0).sum())}/6个数据集上评测输出更长。

结合训练终点熵明显提高，这是一项有价值的负对照：**更高的总体熵、更长的回答或更多无定向探索，都不自动等于更多正确证据。**

必须注意，Excel中的“熵探索/G2”是旧算法。本报告和图中统一改称`Historical entropy exploration`，它不能作为当前Prefix-Guided G2的效果结果。

Excel中的LC-R1与AutoThink来自截图，数据集版本、判分器和长度定义没有核对，不应与本地结果进行显著性或优劣结论比较。

## 5. 当前G2冒烟测试能证明什么

两步冒烟测试已经证明计算路径可被激活：每步引导8题；引导混合组分别为3组和5组；Prefix NLL分别作用于3题和6题；Prefix、Suffix及标准GRPO三路均记录到非零反向信号。

但Step 1的学习率为0，因此它只能验证梯度计算，不能证明参数实际改变。Step 2学习率为非零。两步测试只能作为实现验收，不能作为方法准确率或训练稳定性结果。

## 6. 图表用途

1. `figure_1_prefix_rescue`：最适合放在机制图或方法动机中，证明正确路线前缀能够重新引出正确续写。
2. `figure_2_cirb_mechanism_existing_evidence`：串联Stage1压缩、PSS、K分布和标准GRPO覆盖变化，是当前最接近CIRB主机制图的版本。
3. `figure_3_historical_entropy_control`：作为负对照或附录，说明非定向熵探索不足以稳定恢复准确率。
4. `figure_4_g2_smoke_signal_activation`：只用于代码与优化链路验收，不建议进入论文主实验图。

## 7. 下一步最优先补齐的数据

1. 在随机训练题面板上，用Base和Stage1在完全一致的温度、长度和8路采样下生成，直接比较问题级K分布。
2. 补跑P3、P4−、P4+缺失题，使每个条件达到完整40题；确认集只检验冻结的P4−假设。
3. 建立固定问题面板，每隔若干GRPO step重新采样，测量首次正确证据时间，并控制Base难度和Stage1初始正确率。
4. 完成当前G2训练后，使用无前缀正式评测比较G1、G2和预算匹配的额外rollout基线。
5. Stage1诊断目录中旧checkpoint存在大比例固定异常标记，相关历史结果不应用于正式结论，除非重新生成干净评测。

## 8. 文件口径

- Prefix Pilot：`outputs/prefix_probe/stage1_step150_old_n4_k0_1000_v1/`
- Stage1 K分布：`outputs/entropy_replay/stage2_four_gpu_seed20261007_v2/pool_rollout/`
- 标准GRPO逐步rollout：`outputs/entropy_replay/train_none_from_stage1_step150_prompt1536_seed20261007_v1/`
- G2冒烟：`outputs/entropy_replay/experiments/stage2_g2_minimal_smoke_v1/`
- 六数据集与训练过程：用户提供的Excel。
"""
    path = output / "CIRB已有数据结论与图表说明.md"
    path.write_text(text)
    return path


def main() -> None:
    args = parse_args()
    repo = Path(args.repo).resolve()
    output = Path(args.output).resolve() if args.output else repo / "outputs" / "cirb_existing_evidence_20261027"
    output.mkdir(parents=True, exist_ok=True)
    temp_dir = output / ".tmp"
    mpl_dir = output / ".mplconfig"
    temp_dir.mkdir(exist_ok=True)
    mpl_dir.mkdir(exist_ok=True)
    os.environ["TMPDIR"] = str(temp_dir)
    os.environ["MPLCONFIGDIR"] = str(mpl_dir)

    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(args.seed)
    probe = repo / "outputs" / "prefix_probe" / "stage1_step150_old_n4_k0_1000_v1"
    prefix_summary = pd.read_csv(probe / "summary.csv")
    per_question = pd.read_csv(probe / "per_question_summary.csv")
    paired = paired_prefix_comparisons(per_question, rng, args.bootstrap)
    support = load_support_shift(probe / "support_shift.jsonl")
    p4_outcomes = per_question[(per_question["split"] == "all") & (per_question["condition"] == "P4-")]
    support = support.merge(
        p4_outcomes[["question_key", "rescued", "correct_suffixes", "valid_suffixes", "prefix_ratio"]],
        on="question_key",
        how="left",
    )

    pool_summary_path = repo / "outputs" / "entropy_replay" / "stage2_four_gpu_seed20261007_v2" / "pool_rollout" / "summary.json"
    pool_summary, pool_k, pool_categories = load_stage1_pool(pool_summary_path)
    screening = summarize_screening(probe / "screening.jsonl")

    standard_root = repo / "outputs" / "entropy_replay" / "train_none_from_stage1_step150_prompt1536_seed20261007_v1"
    repeated, association, association_tests, grpo_metrics, windows, conflict_count = analyze_standard_grpo(
        standard_root / "online_rollouts",
        repo / "data" / "deepscaler" / "train.parquet",
        standard_root / "training_metrics.jsonl",
    )

    evaluation, local_eval, training, method_summary, entropy_delta = load_workbook_data(Path(args.workbook))
    smoke = load_g2_smoke(
        repo / "outputs" / "entropy_replay" / "experiments" / "stage2_g2_minimal_smoke_v1" / "g2_guidance_metrics.jsonl"
    )

    evidence = make_evidence_matrix(
        support,
        pool_categories,
        screening,
        windows,
        association,
        association_tests,
        prefix_summary,
        paired,
        method_summary,
        entropy_delta,
        training,
    )

    tables = {
        "结论证据矩阵": evidence,
        "P1-P4汇总": prefix_summary,
        "前缀配对比较": paired,
        "路径支持PSS": support,
        "Stage1_K分布": pool_k,
        "Stage1_K三分类": pool_categories,
        "困难池筛选": screening,
        "GRPO重复题": repeated,
        "GRPO恢复率": association,
        "GRPO关联检验": association_tests,
        "GRPO窗口统计": windows,
        "GRPO逐步指标": grpo_metrics,
        "六数据集本地结果": local_eval,
        "六数据集汇总": method_summary,
        "历史熵探索差值": entropy_delta,
        "G2冒烟指标": smoke,
    }
    for name, frame in tables.items():
        safe_name = name.replace("/", "_")
        frame.to_csv(output / f"source_{safe_name}.csv", index=False)
    write_excel(output, tables)

    apply_plot_style()
    plot_prefix(prefix_summary, paired, output)
    plot_mechanism(training, support, pool_k, grpo_metrics, output)
    plot_historical_control(local_eval, method_summary, entropy_delta, training, output)
    plot_g2_smoke(smoke, output)
    write_report(
        output,
        evidence,
        prefix_summary,
        paired,
        support,
        pool_categories,
        screening,
        windows,
        association,
        association_tests,
        method_summary,
        entropy_delta,
        smoke,
    )

    manifest = {
        "schema_version": 1,
        "analysis": "CIRB existing evidence",
        "seed": args.seed,
        "bootstrap_draws": args.bootstrap,
        "workbook": str(Path(args.workbook).resolve()),
        "repo": str(repo),
        "output": str(output),
        "conflicted_prompt_keys_excluded": conflict_count,
        "warnings": [
            "P4- and P4+ have 35 valid questions rather than 40.",
            "The PSS sample is a selected hard subset and cannot estimate population prevalence.",
            "The Stage1 K distribution lacks a matched Base control.",
            "Historical entropy exploration is not the current Prefix-Guided G2.",
            "G2 smoke Step 1 used learning rate zero.",
        ],
    }
    (output / "analysis_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
