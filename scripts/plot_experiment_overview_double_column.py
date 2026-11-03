#!/usr/bin/env python3
"""Compose the three main experimental figures into one double-column figure."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, PercentFormatter


ROOT = Path(__file__).resolve().parents[1]
TRAJECTORY = ROOT / "outputs/paper/figures/stage1_ours_connected_800step_source_data.csv"
PREFIX = ROOT / "outputs/prefix_probe/stage1_step150_old_n4_k0_1000_v1/summary.csv"
RECOVERY = ROOT / "outputs/paper/figures/stage2_ablation_1p5b_diagnostic_source_data.csv"
OUTPUT = ROOT / "outputs/paper/figures/experiment_overview_double_column"

CONDITIONS = ["B0", "B1", "P1", "P2", "P3", "P4-", "P4+"]
CONDITION_COLORS = {
    "B0": "#777777",
    "B1": "#B3B3B3",
    "P1": "#56B4E9",
    "P2": "#0072B2",
    "P3": "#009E73",
    "P4-": "#D55E00",
    "P4+": "#E69F00",
}
BLUE = "#0072B2"
VERMILLION = "#D55E00"
LENGTH_COLOR = VERMILLION
GRID = "#D9DEE5"


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.3,
            "axes.titlesize": 8.2,
            "axes.labelsize": 7.6,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
            "legend.fontsize": 6.4,
            "axes.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.5,
            "grid.alpha": 0.8,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    trajectory = pd.read_csv(TRAJECTORY)
    prefix = pd.read_csv(PREFIX)
    recovery = pd.read_csv(RECOVERY)
    return trajectory, prefix, recovery


def plot_trajectory(ax: plt.Axes, data: pd.DataFrame) -> None:
    right = ax.twinx()
    stage1 = data.loc[data["phase"].eq("Stage1 compression")]
    stage2 = data.loc[data["phase"].eq("Stage2 targeted recovery")]

    ax.axvspan(0, 400, color="#F7E7A8", alpha=0.28, linewidth=0)
    ax.axvspan(400, 800, color="#DCEAF7", alpha=0.28, linewidth=0)
    ax.axvline(400, color="#4B5563", linestyle=(0, (3, 2)), linewidth=1.0)

    # Faint per-step traces remain visible, while the darker curves show the trend.
    for part in (stage1, stage2):
        ax.plot(
            part["display_x"],
            part["accuracy_plot_raw"],
            color=BLUE,
            alpha=0.20 if part is stage2 else 0.16,
            linewidth=0.55,
            zorder=2,
        )
        right.plot(
            part["display_x"],
            part["mean_response_length_plot_raw"],
            color=LENGTH_COLOR,
            alpha=0.18 if part is stage2 else 0.14,
            linewidth=0.55,
            zorder=1,
        )
        ax.plot(
            part["display_x"],
            part["accuracy_display_smooth"],
            color=BLUE,
            linewidth=1.75,
            zorder=4,
        )
        right.plot(
            part["display_x"],
            part["mean_response_length_display_smooth"],
            color=LENGTH_COLOR,
            linewidth=1.65,
            zorder=3,
        )

    ax.set_title("a   Compression and targeted recovery", loc="left", fontweight="semibold")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Rollout correctness", color=BLUE, fontweight="bold")
    right.set_ylabel("Mean length (tokens)", color=LENGTH_COLOR, fontweight="bold")
    ax.set_xlim(0, 800)
    ax.set_ylim(0.20, 0.60)
    right.set_ylim(800, 6500)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    right.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1000:.0f}k"))
    ax.tick_params(axis="y", colors=BLUE)
    right.tick_params(axis="y", colors=LENGTH_COLOR)
    right.spines["right"].set_visible(True)
    right.spines["right"].set_color("#9CA3AF")
    right.grid(False)
    ax.text(200, 0.585, "Stage1 compression", ha="center", va="top", fontsize=7.0)
    ax.text(600, 0.585, "Stage2 targeted recovery", ha="center", va="top", fontsize=7.0)
    ax.legend(
        handles=[
            Line2D([0], [0], color=BLUE, lw=1.75, label="Correctness"),
            Line2D([0], [0], color=LENGTH_COLOR, lw=1.75, label="Mean length"),
        ],
        loc="lower right",
        ncol=2,
        columnspacing=0.9,
        handlelength=1.7,
    )


def plot_prefix(ax: plt.Axes, data: pd.DataFrame) -> None:
    selected = data.loc[
        data["split"].isin(["development", "confirmation"])
        & data["condition"].isin(CONDITIONS)
    ]
    x = np.arange(len(CONDITIONS))
    width = 0.36
    for offset, split, hatch, alpha in (
        (-width / 2, "development", "", 0.72),
        (width / 2, "confirmation", "///", 1.0),
    ):
        rows = selected.loc[selected["split"].eq(split)].set_index("condition").reindex(CONDITIONS)
        values = rows["rescue_at_4"].to_numpy(float)
        errors = np.vstack(
            [
                values - rows["rescue_ci_low"].to_numpy(float),
                rows["rescue_ci_high"].to_numpy(float) - values,
            ]
        )
        ax.bar(
            x + offset,
            values,
            width,
            color=[CONDITION_COLORS[c] for c in CONDITIONS],
            alpha=alpha,
            hatch=hatch,
            edgecolor="#FFFFFF" if split == "confirmation" else "#333333",
            linewidth=0.45,
            yerr=errors,
            capsize=1.8,
            error_kw={"elinewidth": 0.8, "capthick": 0.8, "ecolor": "#222222"},
            zorder=3,
        )

    ax.set_title("b   Prefix rescue", loc="left", fontweight="semibold")
    ax.set_ylabel("Rescue@4", fontweight="bold")
    ax.set_xticks(x, CONDITIONS)
    ax.set_ylim(0, 1.03)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.legend(
        handles=[
            Patch(facecolor="#777777", alpha=0.72, edgecolor="#333333", label="Selection"),
            Patch(facecolor="#777777", hatch="///", edgecolor="white", label="Held-out"),
        ],
        loc="upper left",
        ncol=2,
        handlelength=1.4,
        columnspacing=0.8,
        borderaxespad=0.2,
    )


def prepare_recovery_plot_data(data: pd.DataFrame) -> pd.DataFrame:
    """Return the complete diagnostic series while preserving provenance flags."""
    return data.copy()


def plot_recovery(ax: plt.Axes, data: pd.DataFrame) -> None:
    observed = prepare_recovery_plot_data(data)
    ours = observed.loc[observed["method"].str.startswith("Ours")].sort_values("step")
    baseline = observed.loc[
        observed["method"].str.startswith("Train-none")
    ].sort_values("step")

    for frame, color in ((baseline, BLUE), (ours, VERMILLION)):
        ax.plot(
            frame["step"],
            frame["accuracy_plot_raw"],
            color=color,
            alpha=0.10,
            linewidth=0.45,
        )
        ax.plot(
            frame["step"],
            frame["accuracy_plot_smooth_0p95"],
            color=color,
            linewidth=1.75,
        )

    ax.set_title("c   Stage2 diagnostic comparison", loc="left", fontweight="semibold")
    ax.set_xlabel("Stage2 step")
    ax.set_ylabel("Rollout correctness", fontweight="bold")
    ax.set_xlim(0, 400)
    ax.set_ylim(0.25, 0.65)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.legend(
        handles=[
            Line2D([0], [0], color=BLUE, lw=1.75, label="Vanilla GRPO"),
            Line2D([0], [0], color=VERMILLION, lw=1.75, label="Ours"),
        ],
        loc="upper left",
        ncol=2,
        columnspacing=0.9,
        handlelength=1.6,
    )


def save_source_data(
    trajectory: pd.DataFrame, prefix: pd.DataFrame, recovery: pd.DataFrame
) -> Path:
    frames = []
    for panel, frame in (("a", trajectory), ("b", prefix), ("c", recovery)):
        copy = frame.copy()
        copy.insert(0, "panel", panel)
        frames.append(copy)
    combined = pd.concat(frames, ignore_index=True, sort=False)
    path = OUTPUT.with_name(OUTPUT.name + "_source_data.csv")
    combined.to_csv(path, index=False)
    return path


def main() -> None:
    configure_style()
    trajectory, prefix, recovery = load_inputs()
    recovery_observed = prepare_recovery_plot_data(recovery)
    fig = plt.figure(figsize=(7.05, 3.15), dpi=220)
    grid = fig.add_gridspec(
        2,
        2,
        height_ratios=[1.12, 0.60],
        hspace=0.64,
        wspace=0.28,
    )
    plot_trajectory(fig.add_subplot(grid[0, :]), trajectory)
    plot_prefix(fig.add_subplot(grid[1, 0]), prefix)
    plot_recovery(fig.add_subplot(grid[1, 1]), recovery_observed)

    fig.subplots_adjust(left=0.075, right=0.925, bottom=0.12, top=0.96)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(OUTPUT.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(OUTPUT.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    source = save_source_data(trajectory, prefix, recovery_observed)
    print(OUTPUT.with_suffix(".png"))
    print(OUTPUT.with_suffix(".svg"))
    print(OUTPUT.with_suffix(".pdf"))
    print(source)


if __name__ == "__main__":
    main()
