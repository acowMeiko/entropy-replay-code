#!/usr/bin/env python3
"""Plot 1.5B G1 W&B-equivalent metrics with multiple smoothing levels."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter, PercentFormatter


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "models/hcz_paper/1.5B/training_logs/training_metrics.csv"
DEFAULT_OUTPUT = ROOT / "outputs/paper/figures/g1_1p5b_wandb_smoothing"
SMOOTHING_LEVELS = (0.0, 0.5, 0.8, 0.95)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Overlay raw and W&B-style exponentially smoothed G1 curves."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def wandb_style_smooth(values: pd.Series, smoothing: float) -> pd.Series:
    """Apply causal EMA where larger W&B slider values mean stronger smoothing."""
    if smoothing == 0:
        return values.astype(float)
    if not 0 <= smoothing < 1:
        raise ValueError("smoothing must satisfy 0 <= smoothing < 1")
    return values.astype(float).ewm(alpha=1.0 - smoothing, adjust=False).mean()


def prepare(input_path: Path) -> pd.DataFrame:
    data = pd.read_csv(input_path)
    required = {"training/global_step", "online/accuracy", "online/response_length_mean"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing G1 metric columns: {sorted(missing)}")
    result = data.loc[:, sorted(required)].rename(
        columns={
            "training/global_step": "step",
            "online/accuracy": "accuracy_raw",
            "online/response_length_mean": "mean_response_length_raw",
        }
    ).sort_values("step")
    if len(result) != 400 or result["step"].duplicated().any():
        raise ValueError("Expected exactly 400 unique G1 steps")
    for level in SMOOTHING_LEVELS[1:]:
        suffix = str(level).replace(".", "p")
        result[f"accuracy_smooth_{suffix}"] = wandb_style_smooth(
            result["accuracy_raw"], level
        )
        result[f"mean_response_length_smooth_{suffix}"] = wandb_style_smooth(
            result["mean_response_length_raw"], level
        )
    result["source"] = "1.5B Stage2/G1 training_metrics.csv (W&B-equivalent history)"
    return result


def draw(data: pd.DataFrame, output: Path) -> None:
    colors = {
        0.0: "#9ca3af",
        0.5: "#93c5fd",
        0.8: "#3b82f6",
        0.95: "#1e3a8a",
    }
    widths = {0.0: 0.8, 0.5: 1.25, 0.8: 1.9, 0.95: 2.5}
    alphas = {0.0: 0.28, 0.5: 0.75, 0.8: 0.92, 0.95: 1.0}

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 1, figsize=(10.6, 7.3), sharex=True, dpi=180)
    specifications = (
        (axes[0], "accuracy", "Online rollout correctness", "Accuracy"),
        (axes[1], "mean_response_length", "Mean response length", "Length (tokens)"),
    )
    for axis, stem, title, ylabel in specifications:
        for level in SMOOTHING_LEVELS:
            column = f"{stem}_raw" if level == 0 else f"{stem}_smooth_{str(level).replace('.', 'p')}"
            label = "Raw (Smooth=0)" if level == 0 else f"Smooth={level:g}"
            axis.plot(
                data["step"], data[column], label=label, color=colors[level],
                linewidth=widths[level], alpha=alphas[level],
                zorder=2 if level == 0 else 3,
            )
        axis.set_title(title, loc="left", fontsize=11.5, fontweight="semibold")
        axis.set_ylabel(ylabel, fontsize=10.5)
        axis.grid(color="#d1d5db", linewidth=0.7, alpha=0.7)
        axis.spines[["top", "right"]].set_visible(False)

    axes[0].yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    axes[0].set_ylim(0, min(1.0, data["accuracy_raw"].max() * 1.14))
    axes[1].yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value/1000:.1f}k"))
    axes[1].set_xlim(1, 400)
    axes[1].set_xlabel("G1 training step", fontsize=10.5)
    axes[0].legend(
        loc="upper center", bbox_to_anchor=(0.5, 1.29), ncol=4,
        frameon=False, fontsize=9.5, handlelength=2.4,
    )
    fig.suptitle(
        "1.5B post-compression recovery with standard high-exploration GRPO (G1)",
        fontsize=13.5, fontweight="semibold", y=0.995,
    )
    fig.text(
        0.5, 0.012,
        "All curves use the same 400-step G1 history. Smoothing is a causal EMA; "
        "larger values suppress more per-step sampling noise.",
        ha="center", fontsize=8.7, color="#4b5563",
    )
    fig.tight_layout(rect=(0.035, 0.045, 0.985, 0.94), h_pad=1.5)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(output.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    data = prepare(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    source = args.output.with_name(args.output.name + "_source_data.csv")
    data.to_csv(source, index=False)
    draw(data, args.output)
    print(args.output.with_suffix(".png"))
    print(args.output.with_suffix(".svg"))
    print(source)


if __name__ == "__main__":
    main()
