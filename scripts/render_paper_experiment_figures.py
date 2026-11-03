#!/usr/bin/env python3
"""Render compact paper figures from the frozen CIRB evidence bundle."""

from __future__ import annotations

import argparse
from pathlib import Path


COLORS = {
    "gray": "#8A8F98",
    "light_gray": "#B4B8BF",
    "blue": "#2F78A8",
    "light_blue": "#5B9CC5",
    "red": "#D65F5F",
    "green": "#4C9A68",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--analysis-dir",
        default="outputs/cirb_existing_evidence_20261027",
        help="Directory containing the frozen source_*.csv files.",
    )
    parser.add_argument(
        "--output-dir",
        default="paper/figures",
        help="Directory for paper-ready PNG and PDF figures.",
    )
    return parser.parse_args()


def configure_plotting() -> None:
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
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


def save(fig, output: Path, stem: str) -> None:
    fig.savefig(output / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(output / f"{stem}.pdf", bbox_inches="tight")


def beta_interval(successes: int, total: int) -> tuple[float, float]:
    from scipy.stats import beta

    low = 0.0 if successes == 0 else float(beta.ppf(0.025, successes, total - successes + 1))
    high = 1.0 if successes == total else float(beta.ppf(0.975, successes + 1, total - successes))
    return low, high


def plot_route_accessibility(analysis: Path, output: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    entropy = pd.read_csv(analysis / "source_历史熵探索差值.csv")
    support = pd.read_csv(analysis / "source_路径支持PSS.csv")
    paired = pd.read_csv(analysis / "source_前缀配对比较.csv")

    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.15))

    order = ["aime24", "minerva", "math500", "gsm8k", "amc", "olympiad"]
    labels = ["AIME", "Minerva", "MATH", "GSM8K", "AMC", "Olympiad"]
    frame = entropy.set_index("数据集").reindex(order)
    delta = 100 * frame["accuracy_delta_entropy_minus_standard"].to_numpy(float)
    x = np.arange(len(order))
    axes[0].axhline(0, color="black", linewidth=0.7)
    axes[0].bar(x, delta, color=[COLORS["green"] if value >= 0 else COLORS["red"] for value in delta])
    axes[0].set_xticks(x, labels, rotation=30, ha="right")
    axes[0].set_ylabel(r"$\Delta$ accuracy (points)")
    axes[0].set_title("a  Higher entropy is insufficient")
    axes[0].text(
        0.02,
        0.04,
        "endpoint entropy: 2.81$\\times$\nmacro acc.: 47.6$\\rightarrow$45.3",
        transform=axes[0].transAxes,
        fontsize=7,
        va="bottom",
    )

    ordered = support.sort_values("full_trace_pss_nats_per_token").reset_index(drop=True)
    values = ordered["full_trace_pss_nats_per_token"].to_numpy(float)
    axes[1].bar(np.arange(len(values)), values, color=COLORS["red"], width=0.9)
    axes[1].axhline(0, color="black", linewidth=0.7)
    axes[1].set_xlabel("Selected hard questions (sorted)")
    axes[1].set_ylabel("Base $-$ Stage 1 log-prob.\n(nats/token)")
    axes[1].set_title("b  Verified-route support")
    axes[1].text(
        0.03,
        0.96,
        f"positive: {(values > 0).sum()}/{len(values)}\nmedian: {np.median(values):.3f}",
        transform=axes[1].transAxes,
        va="top",
        fontsize=7,
    )

    def paired_row(reference: str):
        return paired[
            (paired["split"] == "confirmation")
            & (paired["reference"] == reference)
            & (paired["target"] == "P4-")
        ].iloc[0]

    b0 = paired_row("B0")
    b1 = paired_row("B1")
    rates = np.asarray([b0.reference_rescue_at_4, b1.reference_rescue_at_4, b1.target_rescue_at_4])
    totals = np.asarray([int(b0.matched_questions), int(b1.matched_questions), int(b1.matched_questions)])
    successes = np.rint(rates * totals).astype(int)
    intervals = np.asarray([beta_interval(int(s), int(n)) for s, n in zip(successes, totals)])
    errors = np.vstack([rates - intervals[:, 0], intervals[:, 1] - rates])
    axes[2].bar(
        np.arange(3),
        rates,
        yerr=errors,
        capsize=2,
        color=[COLORS["gray"], COLORS["light_gray"], COLORS["red"]],
    )
    axes[2].set_xticks(np.arange(3), ["No prefix", "Generic", "P4$^-$"])
    axes[2].set_ylim(0, 1.02)
    axes[2].set_ylabel("Rescue@4")
    axes[2].set_title("c  Route-specific rescue")
    axes[2].text(
        0.98,
        0.97,
        "$p=.016$ vs. generic\n$p=.125$ vs. no prefix",
        transform=axes[2].transAxes,
        ha="right",
        va="top",
        fontsize=7,
    )

    fig.tight_layout(w_pad=1.1)
    save(fig, output, "figure_route_accessibility")
    plt.close(fig)


def plot_evidence_recovery(analysis: Path, output: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    coverage = pd.read_csv(analysis / "source_Stage1_K三分类.csv")
    windows = pd.read_csv(analysis / "source_GRPO窗口统计.csv")
    recovery = pd.read_csv(analysis / "source_GRPO恢复率.csv")

    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.15))

    categories = ["K=0", "0<K<8", "K=8"]
    coverage = coverage.set_index("category").reindex(categories)
    fractions = coverage["question_fraction"].to_numpy(float)
    axes[0].bar(
        np.arange(3),
        fractions,
        color=[COLORS["red"], COLORS["light_blue"], COLORS["green"]],
    )
    axes[0].set_xticks(np.arange(3), ["All wrong", "Mixed", "All correct"])
    axes[0].set_ylabel("Fraction of questions")
    axes[0].set_ylim(0, 0.70)
    axes[0].set_title("a  Stage 1, $G=8$ ($n=2{,}048$)")
    for index, value in enumerate(fractions):
        axes[0].text(index, value + 0.025, f"{value:.1%}", ha="center", fontsize=7)

    labels = ["First 50", "Middle 50", "Last 50"]
    x = np.arange(3)
    axes[1].plot(x, windows["k0_rate"], marker="o", color=COLORS["red"], label="All wrong")
    axes[1].plot(x, windows["mixed_rate"], marker="o", color=COLORS["blue"], label="Reward-diverse")
    axes[1].plot(x, windows["accuracy"], marker="o", color=COLORS["green"], label="Rollout accuracy")
    axes[1].set_xticks(x, labels, rotation=20, ha="right")
    axes[1].set_ylim(0, 0.70)
    axes[1].set_ylabel("Mean group fraction")
    axes[1].set_title("b  Standard Stage 2")
    axes[1].legend(fontsize=6.5, loc="best")

    recovery = recovery.set_index("first_group")
    groups = ["K=0", "0<K<4"]
    rates = recovery.loc[groups, "later_correct_rate"].to_numpy(float)
    low = recovery.loc[groups, "ci_low"].to_numpy(float)
    high = recovery.loc[groups, "ci_high"].to_numpy(float)
    axes[2].bar(
        np.arange(2),
        rates,
        yerr=np.vstack([rates - low, high - rates]),
        capsize=2,
        color=[COLORS["red"], COLORS["blue"]],
    )
    axes[2].set_xticks(np.arange(2), ["Initially\nall wrong", "Initially\nreward-diverse"])
    axes[2].set_ylim(0, 0.85)
    axes[2].set_ylabel("Later correct-evidence rate")
    axes[2].set_title("c  Exploratory re-observation")
    axes[2].text(0.98, 0.97, "$p=.154$\n(difficulty uncontrolled)", transform=axes[2].transAxes, ha="right", va="top", fontsize=7)

    fig.tight_layout(w_pad=1.1)
    save(fig, output, "figure_evidence_recovery")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    analysis = Path(args.analysis_dir).resolve()
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    configure_plotting()
    plot_route_accessibility(analysis, output)
    plot_evidence_recovery(analysis, output)


if __name__ == "__main__":
    main()
