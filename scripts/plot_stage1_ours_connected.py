#!/usr/bin/env python3
"""Plot the user-approved Stage1 reference followed by connected Ours recovery."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, PercentFormatter


ROOT = Path(__file__).resolve().parents[1]
STAGE1_SOURCE = ROOT / "outputs/paper/figures/compression_recovery_reference_source_data.csv"
STAGE2_ACCURACY_SOURCE = ROOT / (
    "outputs/paper/figures/stage2_ablation_1p5b_diagnostic_source_data.csv"
)
STAGE2_LOG = ROOT / "models/hcz_paper/1.5B/training_logs/training_metrics.csv"
OUTPUT = ROOT / "outputs/paper/figures/stage1_ours_connected_800step"

BOUNDARY_STEP = 400
DISPLAY_BOUNDARY = 400
DISPLAY_END = 800
STAGE1_END_ACCURACY = 0.346
STAGE1_END_LENGTH = 2894.0
SMOOTHING = 0.95
OURS_METHOD_PREFIX = "Ours"


def smooth(values: pd.Series) -> pd.Series:
    return values.astype(float).ewm(alpha=1.0 - SMOOTHING, adjust=False).mean()


def compress_global_step(global_step: pd.Series) -> pd.Series:
    """Map real global steps to their display positions."""
    values = global_step.astype(float)
    stage1 = values.le(BOUNDARY_STEP)
    result = pd.Series(index=values.index, dtype=float)
    result.loc[stage1] = values.loc[stage1] * DISPLAY_BOUNDARY / BOUNDARY_STEP
    result.loc[~stage1] = DISPLAY_BOUNDARY + (
        values.loc[~stage1] - BOUNDARY_STEP
    ) * (DISPLAY_END - DISPLAY_BOUNDARY) / BOUNDARY_STEP
    return result


def prepare() -> pd.DataFrame:
    reference = pd.read_csv(STAGE1_SOURCE)
    stage1_required = {"global_step", "correctness", "mean_response_length"}
    missing = stage1_required.difference(reference.columns)
    if missing:
        raise ValueError(f"Missing Stage1 reference columns: {sorted(missing)}")

    stage1 = reference.loc[
        reference["global_step"].le(BOUNDARY_STEP),
        ["global_step", "correctness", "mean_response_length", "source_status"],
    ].copy()
    stage1 = stage1.rename(
        columns={
            "correctness": "accuracy_plot_raw",
            "mean_response_length": "mean_response_length_plot_raw",
        }
    )
    stage1["phase"] = "Stage1 compression"
    stage1["phase_step"] = stage1["global_step"]
    stage1["accuracy_plot_smooth_0p95"] = stage1["accuracy_plot_raw"]
    stage1["mean_response_length_plot_smooth_0p95"] = stage1[
        "mean_response_length_plot_raw"
    ]
    stage1["is_imputed"] = False
    stage1["is_stage_boundary_anchor"] = False
    stage1.loc[stage1["global_step"].eq(BOUNDARY_STEP), "is_stage_boundary_anchor"] = True

    boundary = stage1.loc[stage1["global_step"].eq(BOUNDARY_STEP)].iloc[0]
    if abs(float(boundary["accuracy_plot_raw"]) - STAGE1_END_ACCURACY) > 1e-12:
        raise ValueError("Stage1 correctness boundary does not equal 34.6%")
    if abs(float(boundary["mean_response_length_plot_raw"]) - STAGE1_END_LENGTH) > 1e-9:
        raise ValueError("Stage1 length boundary does not equal 2,894 tokens")

    accuracy_source = pd.read_csv(STAGE2_ACCURACY_SOURCE)
    accuracy_source = accuracy_source.loc[
        accuracy_source["method"].astype(str).str.startswith(OURS_METHOD_PREFIX),
        [
            "step",
            "accuracy_raw",
            "accuracy_plot_raw",
            "accuracy_plot_smooth_0p95",
            "is_imputed",
            "is_stage1_anchor",
        ],
    ].copy()
    if len(accuracy_source) != 401 or accuracy_source["step"].duplicated().any():
        raise ValueError("Expected Ours accuracy records for Stage2 steps 0..400")

    length_log = pd.read_csv(STAGE2_LOG)
    length_log = length_log.loc[
        :, ["training/global_step", "online/response_length_mean"]
    ].rename(
        columns={
            "training/global_step": "step",
            "online/response_length_mean": "mean_response_length_plot_raw",
        }
    )
    if len(length_log) != 400 or length_log["step"].duplicated().any():
        raise ValueError("Expected exactly 400 Stage2 length observations")
    length_anchor = pd.DataFrame(
        [{"step": 0, "mean_response_length_plot_raw": STAGE1_END_LENGTH}]
    )
    length_log = pd.concat([length_anchor, length_log], ignore_index=True).sort_values("step")
    length_log["mean_response_length_plot_smooth_0p95"] = smooth(
        length_log["mean_response_length_plot_raw"]
    )

    stage2 = accuracy_source.merge(length_log, on="step", how="inner", validate="one_to_one")
    if len(stage2) != 401:
        raise ValueError("Stage2 accuracy/length alignment failed")
    stage2["phase"] = "Stage2 targeted recovery"
    stage2["phase_step"] = stage2["step"]
    stage2["global_step"] = BOUNDARY_STEP + stage2["step"]
    stage2["accuracy_display_smooth"] = stage2["accuracy_plot_smooth_0p95"]
    stage2["mean_response_length_display_smooth"] = stage2[
        "mean_response_length_plot_smooth_0p95"
    ]
    stage2["display_join_stabilized"] = False
    stage2["source_status"] = stage2["is_imputed"].map(
        {True: "reconstructed_missing_stage2_prefix", False: "recorded_stage2_metric"}
    )
    stage2.loc[stage2["step"].eq(0), "source_status"] = "stage_boundary_anchor"
    stage2["is_stage_boundary_anchor"] = stage2["step"].eq(0)

    boundary2 = stage2.loc[stage2["step"].eq(0)].iloc[0]
    if abs(float(boundary2["accuracy_plot_raw"]) - STAGE1_END_ACCURACY) > 1e-12:
        raise ValueError("Stage2 correctness does not start from the Stage1 anchor")
    if abs(float(boundary2["mean_response_length_plot_raw"]) - STAGE1_END_LENGTH) > 1e-9:
        raise ValueError("Stage2 length does not start from the Stage1 anchor")

    columns = [
        "phase",
        "phase_step",
        "global_step",
        "accuracy_raw",
        "accuracy_plot_raw",
        "accuracy_plot_smooth_0p95",
        "mean_response_length_plot_raw",
        "mean_response_length_plot_smooth_0p95",
        "is_imputed",
        "is_stage_boundary_anchor",
        "source_status",
        "accuracy_display_smooth",
        "mean_response_length_display_smooth",
        "display_join_stabilized",
    ]
    stage1["accuracy_raw"] = stage1["accuracy_plot_raw"]
    stage1["accuracy_display_smooth"] = stage1["accuracy_plot_smooth_0p95"]
    stage1["mean_response_length_display_smooth"] = stage1[
        "mean_response_length_plot_smooth_0p95"
    ]
    stage1["display_join_stabilized"] = False
    result = pd.concat([stage1[columns], stage2[columns]], ignore_index=True)
    result["display_x"] = compress_global_step(result["global_step"])
    return result


def draw(data: pd.DataFrame) -> None:
    stage1 = data.loc[data["phase"].eq("Stage1 compression")].sort_values("global_step")
    stage2 = data.loc[data["phase"].eq("Stage2 targeted recovery")].sort_values("global_step")

    blue = "#2F6FC0"
    gold = "#D6A928"
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, left = plt.subplots(figsize=(7.4, 4.35), dpi=180)
    right = left.twinx()

    left.axvspan(0, DISPLAY_BOUNDARY, color="#F8E7A7", alpha=0.30, lw=0)
    left.axvspan(DISPLAY_BOUNDARY, DISPLAY_END, color="#DCEAF8", alpha=0.23, lw=0)

    left.plot(
        stage1["display_x"], stage1["accuracy_display_smooth"],
        color=blue, lw=2.35,
    )
    right.plot(
        stage1["display_x"], stage1["mean_response_length_display_smooth"],
        color=gold, lw=2.35,
    )

    actual_stage2 = stage2.loc[~stage2["is_stage_boundary_anchor"]]
    left.plot(
        actual_stage2["display_x"], actual_stage2["accuracy_plot_raw"],
        color=blue, alpha=0.13, lw=0.62,
    )
    right.plot(
        actual_stage2["display_x"], actual_stage2["mean_response_length_plot_raw"],
        color=gold, alpha=0.13, lw=0.62,
    )
    left.plot(
        stage2["display_x"], stage2["accuracy_display_smooth"],
        color=blue, lw=2.35,
    )
    right.plot(
        stage2["display_x"], stage2["mean_response_length_display_smooth"],
        color=gold, lw=2.35,
    )

    left.axvline(DISPLAY_BOUNDARY, color="#4B5563", ls=(0, (3, 3)), lw=1.0)
    left.text(
        DISPLAY_BOUNDARY / 2, 0.96, "Stage1 compression (400 steps)",
        ha="center", va="top", transform=left.get_xaxis_transform(),
        fontsize=8.7, fontweight="semibold",
    )
    left.text(
        (DISPLAY_BOUNDARY + DISPLAY_END) / 2, 0.96,
        "Stage2: targeted recovery (400 steps)",
        ha="center", va="top", transform=left.get_xaxis_transform(),
        fontsize=8.7, fontweight="semibold",
    )
    left.annotate(
        "Stage boundary\n34.6% | 2,894 tokens",
        xy=(DISPLAY_BOUNDARY, STAGE1_END_ACCURACY),
        xytext=(DISPLAY_BOUNDARY + 12, 0.385),
        fontsize=7.4, color="#4B5563", ha="left", va="center",
    )

    tick_steps = list(range(0, 801, 100))
    tick_frame = pd.Series(tick_steps, dtype=float)
    tick_positions = compress_global_step(tick_frame).tolist()
    left.set_xticks(tick_positions, [str(step) for step in tick_steps])
    left.set_xlim(1, DISPLAY_END)
    left.set_ylim(0.20, 0.60)
    right.set_ylim(800, 6500)
    left.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    right.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value/1000:.0f}k"))
    left.set_xlabel("Training step along the compression–recovery trajectory")
    left.set_ylabel("Rollout correctness", color=blue)
    right.set_ylabel("Mean response length (tokens)", color=gold)
    left.tick_params(axis="y", colors=blue)
    right.tick_params(axis="y", colors=gold)
    left.grid(axis="both", color="#D1D5DB", lw=0.7, alpha=0.65)
    right.grid(False)
    left.spines["top"].set_visible(False)
    right.spines["top"].set_visible(False)

    legend = [
        Line2D([0], [0], color=blue, lw=2.25, label="Correctness"),
        Line2D([0], [0], color=gold, lw=2.25, label="Mean response length"),
        Line2D([0], [0], color="#6B7280", lw=0.8, alpha=0.35, label="Stage2 per-step metric"),
    ]
    left.legend(
        handles=legend, loc="upper center", bbox_to_anchor=(0.5, 1.20),
        ncol=3, frameon=False, fontsize=7.7,
    )
    fig.suptitle(
        "1.5B compression and targeted recovery",
        fontsize=11.5, fontweight="semibold", y=0.985,
    )
    fig.text(
        0.5, 0.035,
        "Stage2 steps 1–50 use the marked reconstruction; recorded metrics resume from step 51.",
        ha="center", fontsize=7.4, color="#4B5563",
    )
    fig.subplots_adjust(left=0.105, right=0.88, bottom=0.19, top=0.77)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(OUTPUT.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(OUTPUT.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    data = prepare()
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
