#!/usr/bin/env python3
"""由已完成Prefix Pilot构造独立G2最小验证数据和签名历史池。"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from entropy_replay.common.config_schema import load_config
from entropy_replay.fingerprint import digest, file_sha256, model_identity, signed
from entropy_replay.g2_history import load_history_config
from entropy_replay.prefix_pilot import (
    atomic_json, detect_answer_leakage, judge, load_tokenizers,
    load_training_questions, rendered_prompt_ids, write_jsonl,
)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]


def prepare() -> dict:
    config = load_config()
    settings = config.g2["smoke"]
    pilot = Path(config.paths["g2_smoke_pilot_dir"]).expanduser().resolve(strict=True)
    root = Path(config.paths["g2_smoke_root"]).expanduser().resolve()
    history_dir = Path(config.paths["g2_smoke_history_pool_dir"]).expanduser().resolve()
    train_path = Path(config.paths["g2_smoke_train_file"]).expanduser().resolve()
    if root.exists() and any(root.iterdir()):
        raise RuntimeError(f"G2 smoke目录已存在且非空；拒绝覆盖：{root}")
    history_dir.mkdir(parents=True, exist_ok=False)

    targets = {row["question_key"]: row for row in _read_jsonl(pilot / "targets.jsonl")}
    candidates = {row["question_key"]: row for row in _read_jsonl(
        pilot / "prefix_candidates.jsonl") if row.get("condition") == "P4-"}
    shifts = {row["question_key"]: row for row in _read_jsonl(pilot / "support_shift.jsonl")}
    history_config = load_history_config()
    base_tokenizer, stage_tokenizer = load_tokenizers(history_config)
    if base_tokenizer.get_vocab() != stage_tokenizer.get_vocab():
        raise ValueError("Pilot转换要求Base与Stage2 tokenizer词表一致")

    selected, rejected = [], []
    target_positions = set()
    for old_key in sorted(targets):
        target, candidate, shift = targets[old_key], candidates[old_key], shifts[old_key]
        support = (shift.get("selected") or {}).get("support_delta")
        prefix = candidate.get("prefix_token_ids")
        checks = {
            "p4_available": candidate.get("available") is True,
            "boundary_reviewed": candidate.get("boundary_reviewed") is True,
            "no_leakage": candidate.get("leakage") is False,
            "no_ground_truth_warning": candidate.get("ground_truth_text_warning") is False,
            "valid_prefix_tokens": isinstance(prefix, list) and bool(prefix)
                and all(isinstance(token, int) and not isinstance(token, bool) and token >= 0
                        for token in prefix),
            "positive_support_delta": isinstance(support, (int, float))
                and math.isfinite(float(support)) and support > 0,
        }
        failed = [name for name, passed in checks.items() if not passed]
        if failed:
            rejected.append({"pilot_question_key": old_key, "question_id": target["question_id"],
                             "reasons": failed})
            continue
        verdict = judge(target["base_response_text"], target["ground_truth"])
        leakage = detect_answer_leakage(candidate["prefix_text"], target["ground_truth"])
        if verdict.get("is_correct") is not True or verdict.get("judge_error") is not None:
            raise ValueError(f"Pilot Base轨迹复判失败：{target['question_id']}")
        if leakage.get("leakage") is not False or leakage.get("ground_truth_text_warning") is not False:
            raise ValueError(f"Pilot P4-前缀复查发现答案泄漏：{target['question_id']}")
        prompt_ids = rendered_prompt_ids(
            stage_tokenizer, target["messages"], config.stage2_shared["prompt_length"])
        question_key = digest(prompt_ids)
        response_ids = list(map(int, target["base_response_token_ids"]))
        selected.append({
            "question_key": question_key,
            "question_id": target["question_id"],
            "source_index": target["source_index"],
            "prompt_token_hash": question_key,
            "pilot_question_key": old_key,
            "base_response_hash": digest(response_ids),
            "base_response_token_ids": response_ids,
            "base_response_text": target["base_response_text"],
            "prefix_strategy": "P4-",
            "prefix_token_ids": list(map(int, prefix)),
            "prefix_text": candidate["prefix_text"],
            "prefix_token_count": len(prefix),
            "safe_reasoning_token_count": int(candidate["safe_reasoning_tokens"]),
            "prefix_ratio": float(candidate["prefix_ratio"]),
            "selected_step": shift["selected"],
            "support_delta": float(support),
            "correctness_verified": True,
            "leakage": False,
            "ground_truth_text_warning": False,
            "selection_rule": "pilot_P4-_strict_then_prompt_rekey",
        })
        target_positions.add(int(target["row_position"]))

    minimum = int(settings["minimum_history_questions"])
    maximum = int(settings["maximum_history_questions"])
    if not minimum <= len(selected) <= maximum:
        raise ValueError(f"严格合法历史题数{len(selected)}不在[{minimum}, {maximum}]内")
    if len({row["question_key"] for row in selected}) != len(selected):
        raise ValueError("Pilot转换后出现重复Prompt token哈希")

    original = pd.read_parquet(config.paths["train_file"])
    eligible, _ = load_training_questions(history_config)
    controls = [row for row in eligible if int(row["row_position"]) not in target_positions]
    controls.sort(key=lambda row: digest([config.runtime["seed"], row["question_key"]]))
    controls = controls[:int(settings["control_questions"])]
    positions = sorted(target_positions) + [int(row["row_position"]) for row in controls]
    smoke_df = original.iloc[positions].copy()
    # 固定顺序与固定seed sampler共同保证可复现；保留原始parquet全部字段。
    smoke_df.to_parquet(train_path, index=False)

    selected.sort(key=lambda row: row["question_key"])
    selected_path = history_dir / "selected_prefixes.jsonl"
    write_jsonl(selected_path, selected)
    report = {
        "artifact": "g2_minimal_smoke_dataset",
        "pilot_dir": str(pilot),
        "strict_history_questions": len(selected),
        "rejected_pilot_questions": len(rejected),
        "control_questions": len(controls),
        "training_rows": len(smoke_df),
        "train_batch_size": settings["train_batch_size"],
        "steps": settings["steps"],
        "rollout_n": config.stage2_shared["rollout_n"],
        "temperature": config.stage2_shared["temperature"],
        "formal_history_pool_unchanged": True,
        "formal_acceptance_receipt_will_not_be_issued": True,
        "rejections": rejected,
    }
    report_path = root / "preparation_report.json"
    atomic_json(report_path, report)
    manifest_body = {
        "schema_version": 1,
        "artifact": "g2_prefix_history",
        "purpose": "minimal_gpu_smoke_only",
        "prefix_strategy": "P4-",
        "requires_positive_support_drop": True,
        "selection_rule": "pilot_P4-_strict_then_prompt_rekey",
        "train_sha256": file_sha256(train_path),
        "model_identities": {
            "base_model": model_identity(config.paths["base_model"]),
            "stage2_initial_model": model_identity(config.paths["stage2_input_model"]),
            "tokenizer_vocabulary_sha256": digest(sorted(base_tokenizer.get_vocab().items())),
            "tokenizer_semantically_equal": True,
        },
        "counts": {"selected_questions": len(selected)},
        "files": {
            selected_path.name: {"sha256": file_sha256(selected_path),
                                 "bytes": selected_path.stat().st_size},
            report_path.name: {"sha256": file_sha256(report_path),
                               "bytes": report_path.stat().st_size},
        },
    }
    manifest = signed(manifest_body)
    atomic_json(history_dir / "manifest.json", manifest)
    return {**report, "train_file": str(train_path), "history_pool": str(history_dir),
            "manifest_fingerprint": manifest["fingerprint"]}


if __name__ == "__main__":
    print(json.dumps(prepare(), ensure_ascii=False, indent=2, sort_keys=True))
