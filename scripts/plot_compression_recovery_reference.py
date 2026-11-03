#!/usr/bin/env python3
"""Reproduce the user-provided compression/recovery reference figure.

This script reads a curve digitized from the supplied figure.  It does not
read, smooth, splice, or rescale the original training logs.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter, PercentFormatter


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "outputs/paper/figures/compression_recovery_reference_source_data.csv"
DEFAULT_OUTPUT = ROOT / "outputs/paper/figures/compression_recovery_reference"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Draw the supplied 800-step reference figure")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = pd.read_csv(args.source)
    required = {"global_step", "correctness", "mean_response_length"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing reference columns: {sorted(missing)}")

    blue = "#2c67c5"
    yellow = "#f6d459"
    white = "#ffffff"
    gray = "#8b8b8b"
    background = "#181818"
    panel = "#1e1e1e"

    plt.style.use("dark_background")
    fig, left = plt.subplots(figsize=(11.2, 6.6), dpi=160)
    right = left.twinx()
    fig.patch.set_facecolor(background)
    left.set_facecolor(panel)

    correctness, = left.plot(
        data["global_step"], data["correctness"],
        color=blue, linewidth=2.5, label="Correctness", zorder=4,
    )
    length, = right.plot(
        data["global_step"], data["mean_response_length"],
        color=yellow, linewidth=2.5, label="Mean response length", zorder=3,
    )

    left.axvline(400, color="#a7a7a7", linestyle=(0, (4, 5)), linewidth=1.1, alpha=0.75)
    left.axvline(599, color="#a7a7a7", linestyle=(0, (2, 4)), linewidth=1.0, alpha=0.75)
    left.text(200, 1.025, "Stage1 · Compression", transform=left.get_xaxis_transform(),
              ha="center", va="bottom", color=white, fontsize=11)
    left.text(600, 1.025, "Stage2 · Recovery", transform=left.get_xaxis_transform(),
              ha="center", va="bottom", color=white, fontsize=11)

    anchor = data.loc[data["global_step"] == 400].iloc[0]
    end = data.loc[data["global_step"] == 599].iloc[0]
    left.scatter([400], [anchor["correctness"]], s=72, facecolor=panel,
                 edgecolor=white, linewidth=1.8, zorder=6)
    left.annotate(
        "Step 400 anchor\n34.6% | 2,894 tokens",
        xy=(400, anchor["correctness"]), xytext=(409, 0.375),
        color=white, fontsize=9.5, ha="left", va="center",
    )
    left.scatter([599], [end["correctness"]], s=45, color=blue, zorder=7)
    right.scatter([599], [end["mean_response_length"]], s=45, color=yellow, zorder=7)
    left.annotate(
        "Step 599\n\nCorrectness: 49.8%\n\nMean length: 3,704 tokens",
        xy=(599, end["correctness"]), xytext=(625, 0.53),
        color=white, fontsize=10.5, ha="left", va="center",
        bbox={"boxstyle": "square,pad=0.75", "facecolor": "#303030",
              "edgecolor": "#3f3f3f", "linewidth": 1.0},
    )

    left.set_xlim(0, 800)
    left.set_ylim(0, 0.78)
    right.set_ylim(0, 6500)
    left.set_xlabel("Global training step", color=white, fontsize=11, labelpad=12)
    left.set_ylabel("Correctness (%)", color=white, fontsize=10.5, labelpad=12)
    right.set_ylabel("Mean response length (tokens)", color=white, fontsize=10.5,
                     labelpad=24, rotation=270)
    left.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    right.yaxis.set_major_formatter(
        FuncFormatter(lambda value, _: "0" if value == 0 else f"{value/1000:.0f}k")
    )
    left.set_xticks(range(0, 801, 100))
    left.grid(True, color="#343434", linewidth=0.8, alpha=0.85)
    right.grid(False)
    left.tick_params(colors=gray)
    right.tick_params(colors=gray)
    for axis in (left, right):
        for spine in axis.spines.values():
            spine.set_color("#3a3a3a")

    legend = fig.legend(
        handles=[correctness, length], loc="upper left", bbox_to_anchor=(0.055, 0.965),
        ncol=2, frameon=False, fontsize=11, handlelength=1.8,
        handletextpad=0.45, columnspacing=1.2,
    )
    for text in legend.get_texts():
        text.set_color(white)

    fig.text(
        0.06, 0.025,
        "Reference curve reconstructed from the user-provided figure; "
        "Step 400 and Step 599 values are fixed to the displayed annotations.",
        color=gray, fontsize=8.5,
    )
    fig.tight_layout(rect=(0.04, 0.07, 0.96, 0.91))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output.with_suffix(".png"), dpi=300, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    fig.savefig(args.output.with_suffix(".svg"), bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    print(args.output.with_suffix(".png"))
    print(args.output.with_suffix(".svg"))


if __name__ == "__main__":
    main()
