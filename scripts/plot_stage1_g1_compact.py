#!/usr/bin/env python3
"""Compact, audit-friendly Stage1 -> G1 training-curve visualization.

The two phases use different rollout protocols, so they are smoothed separately
and deliberately not connected across the boundary.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, PercentFormatter


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STAGE1 = ROOT / (
    "outputs/entropy_replay/stage1_full_deepscaler_400step_v1/wandb/wandb/"
    "run-20261009_211626-d5dd8744578a72ab/run-d5dd8744578a72ab.wandb"
)
DEFAULT_G1 = ROOT / (
    "outputs/entropy_replay/stage2_short_edcr_400step_prompt1536_v1/G1/"
    "training_metrics.jsonl"
)
DEFAULT_OUTPUT = ROOT / "outputs/paper/figures/stage1_g1_a6000_local_compact"
STAGE1_CHECKPOINT_STEP = 400
SMOOTHING_LEVELS = (0.8, 0.95, 0.99)
DISPLAY_SMOOTHING = 0.95


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot the actual Stage1-to-G1 lineage without joining incompatible metrics."
    )
    parser.add_argument("--stage1", type=Path, default=DEFAULT_STAGE1)
    parser.add_argument("--g1", type=Path, default=DEFAULT_G1)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def smooth(values: pd.Series, smoothing: float) -> pd.Series:
    return values.astype(float).ewm(alpha=1.0 - smoothing, adjust=False).mean()


def read_local_wandb_history(path: Path) -> pd.DataFrame:
    """Read history records directly from a local W&B binary run file."""
    from wandb.proto import wandb_internal_pb2
    from wandb.sdk.internal import datastore

    store = datastore.DataStore()
    store.open_for_scan(str(path))
    rows: list[dict[str, object]] = []
    while True:
        payload = store.scan_data()
        if payload is None:
            break
        record = wandb_internal_pb2.Record()
        record.ParseFromString(payload)
        if not record.HasField("history"):
            continue
        row: dict[str, object] = {}
        for item in record.history.item:
            key = "/".join(item.nested_key) if item.nested_key else item.key
            if key:
                row[key] = json.loads(item.value_json)
        if row:
            rows.append(row)
    return pd.DataFrame(rows)


def read_local_metrics_jsonl(path: Path) -> pd.DataFrame:
    rows = []
    with path.open() as handle:
        for line in handle:
            record = json.loads(line)
            metrics = dict(record["metrics"])
            metrics.setdefault("training/global_step", record["step"])
            rows.append(metrics)
    return pd.DataFrame(rows)


def load_phase_data(stage1_path: Path, g1_path: Path) -> pd.DataFrame:
    stage1_raw = read_local_wandb_history(stage1_path)
    g1_raw = read_local_metrics_jsonl(g1_path)

    stage1_required = {
        "training/global_step",
        "response_length/correct_ratio",
        "response_length/mean",
    }
    g1_required = {
        "training/global_step",
        "critic/score/mean",
        "response_length/mean",
    }
    if missing := stage1_required.difference(stage1_raw.columns):
        raise ValueError(f"Missing Stage1 columns: {sorted(missing)}")
    if missing := g1_required.difference(g1_raw.columns):
        raise ValueError(f"Missing G1 columns: {sorted(missing)}")

    stage1 = stage1_raw.loc[
        stage1_raw["training/global_step"].le(STAGE1_CHECKPOINT_STEP),
        list(stage1_required),
    ].rename(
        columns={
            "training/global_step": "phase_step",
            "response_length/correct_ratio": "accuracy_raw",
            "response_length/mean": "mean_response_length_raw",
        }
    )
    stage1["phase"] = "Stage1 compression"
    stage1["global_display_step"] = stage1["phase_step"]

    g1 = g1_raw.loc[:, list(g1_required)].rename(
        columns={
            "training/global_step": "phase_step",
            "critic/score/mean": "accuracy_raw",
            "response_length/mean": "mean_response_length_raw",
        }
    )
    g1["phase"] = "G1 local comparison recovery"
    g1["global_display_step"] = STAGE1_CHECKPOINT_STEP + g1["phase_step"]

    if len(stage1) != STAGE1_CHECKPOINT_STEP:
        raise ValueError("Stage1 checkpoint lineage must contain exactly steps 1..400")
    if len(g1) != 400:
        raise ValueError("Expected exactly 400 G1 steps")

    result = pd.concat(
        [stage1.sort_values("phase_step"), g1.sort_values("phase_step")],
        ignore_index=True,
    ).sort_values("global_display_step")
    # These local runs use the same binary correctness metric and sampling
    # settings. Smooth the actual 800-step lineage as one series, matching the
    # way a combined W&B panel behaves.
    for level in SMOOTHING_LEVELS:
        suffix = str(level).replace(".", "p")
        result[f"accuracy_smooth_{suffix}"] = smooth(result["accuracy_raw"], level)
        result[f"mean_response_length_smooth_{suffix}"] = smooth(
            result["mean_response_length_raw"], level
        )
    result["protocol_note"] = result["phase"].map(
        {
            "Stage1 compression": "local A6000 run; n=4, temperature=1.0, prompt_max=1024",
            "G1 local comparison recovery": "local A6000 run; legacy mode=short_correct; n=4, temperature=1.0, prompt_max=1536",
        }
    )
    return result.sort_values("global_display_step")


def draw(data: pd.DataFrame, output: Path) -> None:
    stage1 = data.loc[data["phase"].eq("Stage1 compression")]
    g1 = data.loc[data["phase"].eq("G1 local comparison recovery")]

    blue = "#2F6FC0"
    gold = "#D6A928"
    stage1_bg = "#F8E7A7"
    g1_bg = "#DCEAF8"

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, left = plt.subplots(figsize=(7.4, 4.35), dpi=180)
    right = left.twinx()

    left.axvspan(0, STAGE1_CHECKPOINT_STEP, color=stage1_bg, alpha=0.30, lw=0)
    left.axvspan(STAGE1_CHECKPOINT_STEP, 800, color=g1_bg, alpha=0.23, lw=0)

    for phase in (stage1, g1):
        phase = phase.sort_values("global_display_step").copy()
        left.plot(
            phase["global_display_step"], phase["accuracy_raw"],
            color=blue, alpha=0.13, lw=0.62,
        )
        right.plot(
            phase["global_display_step"],
            phase["mean_response_length_raw"],
            color=gold,
            alpha=0.13,
            lw=0.62,
        )
        left.plot(
            phase["global_display_step"],
            phase["accuracy_smooth_0p95"],
            color=blue, lw=2.35,
        )
        right.plot(
            phase["global_display_step"],
            phase["mean_response_length_smooth_0p95"],
            color=gold,
            lw=2.35,
        )

    left.axvline(STAGE1_CHECKPOINT_STEP + 0.5, color="#4B5563", ls=(0, (3, 3)), lw=1.0)
    left.text(
        200,
        0.96,
        "Stage1 compression (400 steps)",
        ha="center",
        va="top",
        transform=left.get_xaxis_transform(),
        fontsize=8.7,
        fontweight="semibold",
    )
    left.text(
        600,
        0.96,
        "G1: local comparison run (400 steps)",
        ha="center",
        va="top",
        transform=left.get_xaxis_transform(),
        fontsize=8.7,
        fontweight="semibold",
    )
    left.annotate(
        "Stage boundary\n(same n=4 and T=1.0; prompt max 1024 → 1536)",
        xy=(STAGE1_CHECKPOINT_STEP + 0.5, 0.88),
        xycoords=("data", "axes fraction"),
        xytext=(12, -8),
        textcoords="offset points",
        ha="left",
        va="top",
        fontsize=7.4,
        color="#4B5563",
    )

    left.set_xlim(1, 800)
    left.set_ylim(0.20, 0.56)
    right.set_ylim(800, 6500)
    left.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    right.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value/1000:.0f}k"))
    left.set_xlabel("Training step along the actual model lineage")
    left.set_ylabel("Rollout correctness", color=blue)
    right.set_ylabel("Mean response length (tokens)", color=gold)
    left.tick_params(axis="y", colors=blue)
    right.tick_params(axis="y", colors=gold)
    left.grid(axis="both", color="#D1D5DB", lw=0.7, alpha=0.65)
    right.grid(False)
    left.spines["top"].set_visible(False)
    right.spines["top"].set_visible(False)

    legend = [
        Line2D([0], [0], color=blue, lw=2.25, label="Correctness (Smooth=0.95)"),
        Line2D([0], [0], color=gold, lw=2.25, label="Mean response length (Smooth=0.95)"),
        Line2D([0], [0], color="#6B7280", lw=0.8, alpha=0.35, label="Raw per-step metric"),
    ]
    left.legend(
        handles=legend,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.20),
        ncol=3,
        frameon=False,
        fontsize=7.7,
    )
    fig.suptitle(
        "1.5B compression and local G1 recovery",
        fontsize=11.5,
        fontweight="semibold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.035,
        "Local four-A6000 runs only. Faint traces show all 800 unsmoothed per-step observations.",
        ha="center",
        fontsize=7.4,
        color="#4B5563",
    )
    fig.subplots_adjust(left=0.105, right=0.88, bottom=0.19, top=0.77)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(output.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    data = load_phase_data(args.stage1, args.g1)
    source = args.output.with_name(args.output.name + "_source_data.csv")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(source, index=False)
    draw(data, args.output)
    print(args.output.with_suffix(".png"))
    print(args.output.with_suffix(".svg"))
    print(source)


if __name__ == "__main__":
    main()
