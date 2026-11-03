#!/usr/bin/env python3
"""Render the two essential prefix-rescue panels at single-column width."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / (
    "outputs/prefix_probe/stage1_step150_old_n4_k0_1000_v1/summary.csv"
)
OUTPUT = ROOT / "outputs/paper/figures/prefix_rescue_single_column"
CONDITIONS = ["B0", "B1", "P1", "P2", "P3", "P4-", "P4+"]

# Okabe–Ito-derived qualitative mapping used consistently across paper figures.
COLORS = {
    "B0": "#777777",
    "B1": "#B3B3B3",
    "P1": "#56B4E9",
    "P2": "#0072B2",
    "P3": "#009E73",
    "P4-": "#D55E00",
    "P4+": "#E69F00",
}


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.2,
            "axes.titlesize": 8.2,
            "axes.labelsize": 7.5,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 6.8,
            "axes.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": "#D9DEE5",
            "grid.linewidth": 0.55,
            "grid.alpha": 0.75,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def load_data() -> pd.DataFrame:
    data = pd.read_csv(SOURCE)
    required = {
        "split",
        "condition",
        "valid_questions",
        "rescue_at_4",
        "rescue_ci_low",
        "rescue_ci_high",
        "correct_suffix_rate",
        "median_prefix_ratio",
    }
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing prefix summary columns: {sorted(missing)}")
    selected = data.loc[data["condition"].isin(CONDITIONS)].copy()
    for split in ("development", "confirmation", "all"):
        split_rows = selected.loc[selected["split"].eq(split)]
        if set(split_rows["condition"]) != set(CONDITIONS):
            raise ValueError(f"Incomplete conditions for split={split}")
    selected["prefix_ratio_pct"] = 100.0 * selected["median_prefix_ratio"]
    selected["rescue_at_4_pct"] = 100.0 * selected["rescue_at_4"]
    selected["correct_suffix_rate_pct"] = 100.0 * selected["correct_suffix_rate"]
    return selected


def draw(data: pd.DataFrame) -> None:
    configure_style()
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(3.45, 5.05),
        dpi=220,
        gridspec_kw={"height_ratios": [1.12, 1.0], "hspace": 0.42},
    )

    x = np.arange(len(CONDITIONS))
    width = 0.36
    top = axes[0]
    for offset, split, hatch, alpha in (
        (-width / 2, "development", "", 0.72),
        (width / 2, "confirmation", "///", 1.0),
    ):
        rows = data.loc[data["split"].eq(split)].set_index("condition").reindex(CONDITIONS)
        values = rows["rescue_at_4"].to_numpy(float)
        errors = np.vstack(
            [
                values - rows["rescue_ci_low"].to_numpy(float),
                rows["rescue_ci_high"].to_numpy(float) - values,
            ]
        )
        top.bar(
            x + offset,
            values,
            width,
            color=[COLORS[c] for c in CONDITIONS],
            alpha=alpha,
            hatch=hatch,
            edgecolor="#FFFFFF" if split == "confirmation" else "#333333",
            linewidth=0.45,
            yerr=errors,
            capsize=1.8,
            error_kw={"elinewidth": 0.7, "capthick": 0.7, "ecolor": "#222222"},
            zorder=3,
        )

    top.set_title("a   Prefix rescue", loc="left", fontweight="semibold")
    top.set_ylabel("Rescue@4")
    top.set_xticks(x, CONDITIONS)
    top.set_ylim(0.0, 1.03)
    top.set_yticks(np.arange(0.0, 1.01, 0.2))
    top.legend(
        handles=[
            Patch(facecolor="#777777", alpha=0.72, edgecolor="#333333", label="Development"),
            Patch(facecolor="#777777", hatch="///", edgecolor="white", label="Confirmation"),
        ],
        loc="upper left",
        ncol=2,
        handlelength=1.5,
        columnspacing=0.9,
        borderaxespad=0.15,
    )

    bottom = axes[1]
    all_rows = data.loc[data["split"].eq("all")].set_index("condition").reindex(CONDITIONS)
    for condition in CONDITIONS:
        row = all_rows.loc[condition]
        emphasized = condition == "P4-"
        bottom.scatter(
            row["median_prefix_ratio"],
            row["rescue_at_4"],
            s=54 if emphasized else 36,
            color=COLORS[condition],
            edgecolor="#111111" if emphasized else "white",
            linewidth=0.75,
            zorder=4,
        )
        offsets = {
            "B0": (4, 2),
            "B1": (4, 2),
            "P1": (4, 2),
            "P2": (4, 2),
            "P3": (4, 2),
            "P4-": (4, 4),
            "P4+": (4, 3),
        }
        bottom.annotate(
            condition,
            (row["median_prefix_ratio"], row["rescue_at_4"]),
            xytext=offsets[condition],
            textcoords="offset points",
            fontsize=6.8,
        )

    bottom.axvline(
        0.25, color="#6B7280", linestyle=(0, (1.5, 2.0)), linewidth=0.8, zorder=1
    )
    bottom.text(
        0.247,
        0.267,
        "25% reference",
        ha="right",
        va="bottom",
        fontsize=6.3,
        color="#5F6670",
    )
    bottom.set_title("b   Rescue–prefix-length trade-off", loc="left", fontweight="semibold")
    bottom.set_xlabel("Median prefix / safe reasoning tokens")
    bottom.set_ylabel("Rescue@4")
    bottom.set_xlim(-0.012, 0.29)
    bottom.set_ylim(0.25, 0.80)
    bottom.set_xticks(np.arange(0.0, 0.26, 0.05))
    bottom.set_yticks(np.arange(0.3, 0.81, 0.1))

    fig.subplots_adjust(left=0.18, right=0.98, top=0.985, bottom=0.105)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(OUTPUT.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(OUTPUT.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    data = load_data()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    source = OUTPUT.with_name(OUTPUT.name + "_source_data.csv")
    data.to_csv(source, index=False)
    draw(data)
    print(OUTPUT.with_suffix(".png"))
    print(OUTPUT.with_suffix(".svg"))
    print(OUTPUT.with_suffix(".pdf"))
    print(source)


if __name__ == "__main__":
    main()
