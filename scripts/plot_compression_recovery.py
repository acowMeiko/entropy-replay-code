#!/usr/bin/env python3
"""Plot Stage1 compression and Stage2 G1 recovery from recorded metrics.

The two stages are intentionally plotted as separate segments because their
online rollout distributions use different sampling configurations.  The
script never rescales either stage to create an artificial continuous anchor.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter, PercentFormatter


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STAGE1 = (
    PROJECT_ROOT
    / "models/hcz_paper/experiment_non_model_data_20261031/stage1_1p5B_metrics.csv"
)
DEFAULT_STAGE2 = (
    PROJECT_ROOT / "models/hcz_paper/1.5B/training_logs/training_metrics.csv"
)
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs/paper/figures/compression_recovery_1p5b"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Draw the 800-step Stage1 compression + Stage2 G1 recovery figure."
    )
    parser.add_argument("--stage1", type=Path, default=DEFAULT_STAGE1)
    parser.add_argument("--stage2", type=Path, default=DEFAULT_STAGE2)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--smooth-window", type=int, default=21)
    parser.add_argument("--dark", action="store_true", help="Use a dark preview style.")
    return parser.parse_args()


def load_metrics(stage1_path: Path, stage2_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    stage1 = pd.read_csv(stage1_path)
    stage2 = pd.read_csv(stage2_path)

    required_stage1 = {"step", "stage1/raw_accuracy", "stage1/response_length_mean"}
    required_stage2 = {"step", "online/accuracy", "online/response_length_mean"}
    missing_stage1 = required_stage1.difference(stage1.columns)
    missing_stage2 = required_stage2.difference(stage2.columns)
    if missing_stage1 or missing_stage2:
        raise ValueError(
            f"Missing columns: stage1={sorted(missing_stage1)}, "
            f"stage2={sorted(missing_stage2)}"
        )

    stage1 = stage1.loc[:, list(required_stage1)].rename(
        columns={
            "stage1/raw_accuracy": "accuracy",
            "stage1/response_length_mean": "mean_response_length",
        }
    )
    stage1["phase"] = "Stage1 compression"
    stage1["phase_step"] = stage1["step"].astype(int)
    stage1["global_step"] = stage1["phase_step"]

    stage2 = stage2.loc[:, list(required_stage2)].rename(
        columns={
            "online/accuracy": "accuracy",
            "online/response_length_mean": "mean_response_length",
        }
    )
    stage2["phase"] = "Stage2 G1 recovery"
    stage2["phase_step"] = stage2["step"].astype(int)
    stage2["global_step"] = 400 + stage2["phase_step"]

    for frame in (stage1, stage2):
        if frame[["accuracy", "mean_response_length"]].isna().any().any():
            raise ValueError(f"NaN detected in {frame['phase'].iloc[0]} metrics")
        if not frame["global_step"].is_monotonic_increasing:
            raise ValueError(f"Steps are not ordered in {frame['phase'].iloc[0]}")
    return stage1, stage2


def add_smoothing(frame: pd.DataFrame, window: int) -> pd.DataFrame:
    if window < 1 or window % 2 == 0:
        raise ValueError("--smooth-window must be a positive odd integer")
    result = frame.copy()
    for column in ("accuracy", "mean_response_length"):
        result[f"{column}_smooth"] = result[column].rolling(
            window=window,
            center=True,
            min_periods=max(3, window // 3),
        ).mean()
    return result


def plot(stage1: pd.DataFrame, stage2: pd.DataFrame, output: Path, dark: bool) -> None:
    if dark:
        plt.style.use("dark_background")
        background = "#171717"
        grid = "#4a4a4a"
        text = "#f3f4f6"
    else:
        plt.style.use("seaborn-v0_8-whitegrid")
        background = "#ffffff"
        grid = "#d1d5db"
        text = "#111827"

    blue = "#2f73c9"
    yellow = "#e2b93b"
    fig, left = plt.subplots(figsize=(11.2, 5.8), dpi=180)
    right = left.twinx()
    fig.patch.set_facecolor(background)
    left.set_facecolor(background)

    # Raw curves remain visible, while centered rolling means carry the trend.
    for frame in (stage1, stage2):
        left.plot(
            frame["global_step"], frame["accuracy"],
            color=blue, alpha=0.16, linewidth=0.75, zorder=2,
        )
        right.plot(
            frame["global_step"], frame["mean_response_length"],
            color=yellow, alpha=0.14, linewidth=0.75, zorder=1,
        )
        left.plot(
            frame["global_step"], frame["accuracy_smooth"],
            color=blue, linewidth=2.4, zorder=4,
        )
        right.plot(
            frame["global_step"], frame["mean_response_length_smooth"],
            color=yellow, linewidth=2.4, zorder=3,
        )

    left.axvspan(1, 400, color=yellow, alpha=0.055, linewidth=0)
    left.axvspan(401, 800, color=blue, alpha=0.045, linewidth=0)
    left.axvline(400.5, color="#8b949e", linestyle=(0, (3, 4)), linewidth=1.1)

    left.text(200, 1.025, "Stage1 · Compression", ha="center", va="bottom",
              transform=left.get_xaxis_transform(), color=text, fontsize=11)
    left.text(600, 1.025, "Stage2 · G1 recovery", ha="center", va="bottom",
              transform=left.get_xaxis_transform(), color=text, fontsize=11)
    left.annotate(
        "different rollout settings\n(curves intentionally not joined)",
        xy=(400.5, 0.96), xycoords=("data", "axes fraction"),
        xytext=(12, -4), textcoords="offset points", fontsize=8.5,
        color="#6b7280", va="top",
    )

    left.set_xlim(0, 800)
    left.set_ylim(0, 1)
    max_length = max(stage1["mean_response_length"].max(), stage2["mean_response_length"].max())
    right.set_ylim(0, max_length * 1.08)
    left.set_xlabel("Global training step", fontsize=11, color=text, labelpad=9)
    left.set_ylabel("Online rollout correctness", fontsize=11, color=blue, labelpad=9)
    right.set_ylabel("Mean response length (tokens)", fontsize=11, color=yellow, labelpad=11)
    left.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    right.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value/1000:.0f}k" if value >= 1000 else f"{value:.0f}"))
    left.grid(axis="both", color=grid, alpha=0.42, linewidth=0.7)
    right.grid(False)
    left.tick_params(axis="y", colors=blue)
    right.tick_params(axis="y", colors=yellow)
    left.tick_params(axis="x", colors=text)

    correctness_line, = left.plot([], [], color=blue, linewidth=2.4, label="Correctness")
    length_line, = left.plot([], [], color=yellow, linewidth=2.4, label="Mean response length")
    left.legend(
        handles=[correctness_line, length_line], loc="upper center",
        bbox_to_anchor=(0.5, 1.16), ncol=2, frameon=False,
        fontsize=10.5, labelcolor=text, handlelength=2.4, columnspacing=1.8,
    )

    for spine in left.spines.values():
        spine.set_color(grid)
    for spine in right.spines.values():
        spine.set_color(grid)

    fig.suptitle(
        "Compression and standard-GRPO recovery dynamics (1.5B)",
        y=0.995, fontsize=13, fontweight="semibold", color=text,
    )
    fig.text(
        0.5, 0.012,
        "Faint lines: per-step observations. Solid lines: centered rolling mean. "
        "Stage2 data are G1, not Prefix-Guided G2.",
        ha="center", fontsize=8.5, color="#6b7280",
    )
    fig.tight_layout(rect=(0.035, 0.045, 0.97, 0.93))

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix(".png"), dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    fig.savefig(output.with_suffix(".svg"), bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    args = parse_args()
    stage1, stage2 = load_metrics(args.stage1, args.stage2)
    stage1 = add_smoothing(stage1, args.smooth_window)
    stage2 = add_smoothing(stage2, args.smooth_window)
    source = pd.concat([stage1, stage2], ignore_index=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    source.to_csv(args.output.with_name(args.output.name + "_source_data.csv"), index=False)
    plot(stage1, stage2, args.output, args.dark)
    print(args.output.with_suffix(".png"))
    print(args.output.with_suffix(".svg"))
    print(args.output.with_name(args.output.name + "_source_data.csv"))


if __name__ == "__main__":
    main()
