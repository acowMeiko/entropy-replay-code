#!/usr/bin/env python3
"""Export the three experiment panels as independent single-column figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, PercentFormatter

import plot_experiment_overview_double_column as overview


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs/paper/figures/single_column"
FIGURE_WIDTH = 3.45
KEY_STEPS = (1, 100, 200, 300, 400, 500, 600, 700, 800)
KEY_POINT_SMOOTHING = 0.95


def configure_style() -> None:
    overview.configure_style()
    mpl.rcParams.update(
        {
            "font.size": 6.4,
            "axes.titlesize": 7.0,
            "axes.labelsize": 6.8,
            "xtick.labelsize": 6.1,
            "ytick.labelsize": 6.1,
            "legend.fontsize": 5.8,
        }
    )


def save_figure(fig: plt.Figure, stem: str) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for suffix, kwargs in (
        (".png", {"dpi": 600}),
        (".svg", {}),
        (".pdf", {}),
    ):
        fig.savefig(OUTPUT_DIR / f"{stem}{suffix}", **kwargs)
    plt.close(fig)


def export_trajectory(data: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH, 2.65), dpi=220)
    right = ax.twinx()

    phase_frames = []
    for phase in ("Stage1 compression", "Stage2 targeted recovery"):
        frame = data.loc[data["phase"].eq(phase)].sort_values("global_step").copy()
        alpha = 1.0 - KEY_POINT_SMOOTHING
        frame["accuracy_key_smooth_0p95"] = frame["accuracy_plot_raw"].ewm(
            alpha=alpha, adjust=False
        ).mean()
        frame["length_key_smooth_0p95"] = frame[
            "mean_response_length_plot_raw"
        ].ewm(alpha=alpha, adjust=False).mean()
        phase_frames.append(frame)

    smoothed = pd.concat(phase_frames, ignore_index=True)
    # At the shared boundary, retain the observed Stage1 endpoint rather than
    # the duplicate Stage2 anchor row.
    smoothed = smoothed.loc[
        ~(
            smoothed["phase"].eq("Stage2 targeted recovery")
            & smoothed["global_step"].eq(400)
        )
    ]
    key_points = (
        smoothed.loc[smoothed["global_step"].isin(KEY_STEPS)]
        .sort_values("global_step")
        .reset_index(drop=True)
    )
    if tuple(key_points["global_step"].astype(int)) != KEY_STEPS:
        raise ValueError("Could not resolve all fixed trajectory key points")

    ax.plot(
        key_points["global_step"],
        key_points["accuracy_key_smooth_0p95"],
        color=overview.BLUE,
        marker="o",
        markersize=3.5,
        markerfacecolor="white",
        markeredgewidth=0.8,
        linewidth=1.25,
        zorder=3,
    )
    right.plot(
        key_points["global_step"],
        key_points["length_key_smooth_0p95"],
        color=overview.VERMILLION,
        linestyle="--",
        marker="s",
        markersize=3.2,
        markeredgewidth=0.5,
        linewidth=1.15,
        zorder=2,
    )
    ax.axvline(400, color="#6B7280", linestyle=(0, (2, 2)), linewidth=0.8)
    ax.text(200, 0.97, "Compression", ha="center", va="top", transform=ax.get_xaxis_transform())
    ax.text(600, 0.97, "Recovery", ha="center", va="top", transform=ax.get_xaxis_transform())

    ax.set_xlim(0, 800)
    ax.set_xticks((0, 200, 400, 600, 800))
    ax.set_ylim(0.20, 0.60)
    right.set_ylim(800, 6500)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    right.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1000:.0f}k"))
    ax.set_xlabel("Training step", fontweight="bold")
    ax.set_ylabel("Rollout correctness", color=overview.BLUE, fontweight="bold")
    right.set_ylabel("Mean length (tokens)", color=overview.VERMILLION, fontweight="bold")
    ax.tick_params(axis="y", colors=overview.BLUE)
    right.tick_params(axis="y", colors=overview.VERMILLION)
    right.spines["right"].set_visible(True)
    right.spines["right"].set_color("#9CA3AF")
    right.grid(False)
    ax.legend(
        handles=[
            Line2D(
                [0], [0], color=overview.BLUE, marker="o", markerfacecolor="white",
                lw=1.25, markersize=3.5, label="Correctness",
            ),
            Line2D(
                [0], [0], color=overview.VERMILLION, marker="s", linestyle="--",
                lw=1.15, markersize=3.2, label="Mean length",
            ),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.13),
        ncol=2,
        columnspacing=0.9,
        handlelength=1.6,
    )
    fig.subplots_adjust(left=0.17, right=0.82, bottom=0.20, top=0.88)
    save_figure(fig, "experiment_1")
    key_points.to_csv(
        OUTPUT_DIR / "experiment_1.csv",
        index=False,
    )


def export_prefix(data: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH, 2.65), dpi=220)
    overview.plot_prefix(ax, data)
    ax.set_title("", loc="left")
    fig.subplots_adjust(left=0.16, right=0.98, bottom=0.20, top=0.97)
    save_figure(fig, "experiment_2")
    data.to_csv(OUTPUT_DIR / "experiment_2.csv", index=False)


def export_recovery(data: pd.DataFrame) -> None:
    observed = overview.prepare_recovery_plot_data(data)
    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH, 2.65), dpi=220)
    overview.plot_recovery(ax, observed)
    ax.set_title("", loc="left")
    fig.subplots_adjust(left=0.17, right=0.98, bottom=0.22, top=0.97)
    save_figure(fig, "experiment_3")
    observed.to_csv(
        OUTPUT_DIR / "experiment_3.csv",
        index=False,
    )


def main() -> None:
    configure_style()
    trajectory, prefix, recovery = overview.load_inputs()
    export_trajectory(trajectory)
    export_prefix(prefix)
    export_recovery(recovery)
    for name in ("experiment_1", "experiment_2", "experiment_3"):
        print(OUTPUT_DIR / f"{name}.pdf")


if __name__ == "__main__":
    main()
