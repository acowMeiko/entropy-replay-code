#!/usr/bin/env python3
"""【只读审计】检查全部采样及训练答案冲突；只在指定的新目录写审计报告，不训练。"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--rollout-dir", required=True)
    p.add_argument("--train-file", required=True)
    p.add_argument("--output-dir", help="全新审计目录；不提供则仅打印摘要，不写文件")
    p.add_argument("--stage1-model", help="提供时核对tokenizer并检查全部token/文本，重判可入池候选")
    a = p.parse_args(argv)
    from entropy_replay.fingerprint import file_sha256, write_json_new, model_identity, verify_sources
    from entropy_replay.pool_audit import load_training_catalog, audit_rollout
    from entropy_replay.buffer import validate_rollout_manifest
    output = Path(a.output_dir).resolve() if a.output_dir else None
    if output is not None:
        if not output.is_relative_to(ROOT / "outputs/entropy_replay") or output == ROOT / "outputs/entropy_replay":
            raise ValueError("Audit output must be a new-project outputs/entropy_replay child")
        if output.exists():
            raise FileExistsError(output)
    tokenizer = verifier = model_vocab_size = None
    if a.stage1_model:
        verify_sources()
        identity = model_identity(a.stage1_model)
        source = validate_rollout_manifest(a.rollout_dir)
        for name in ("deepscaler/rewards/l2s_reward.py", "deepscaler/rewards/math_utils/utils.py",
                     "deepscaler/rewards/reward_types.py"):
            if source["source_sha256"].get(name) != file_sha256(ROOT / name):
                raise ValueError("Grading source changed since collection: " + name)
        if any(source[key] != identity[key] for key in ("model_metadata_sha256", "weight_file_sha256")):
            raise ValueError("Supplied model is not the source stage1 model")
        from transformers import AutoTokenizer
        from deepscaler.rewards.l2s_reward import deepscaler_reward_fn
        tokenizer = AutoTokenizer.from_pretrained(a.stage1_model, local_files_only=True, trust_remote_code=False)
        model_vocab_size = json.loads((Path(a.stage1_model) / "config.json").read_text())["vocab_size"]

        def verifier(row):
            score, correct = deepscaler_reward_fn(row["scoring_text"], row["ground_truth"])
            return bool(correct) and float(score) > 0

    report = audit_rollout(a.rollout_dir, load_training_catalog(a.train_file),
                           file_sha256(a.train_file), tokenizer=tokenizer, verifier=verifier,
                           model_vocab_size=model_vocab_size)
    if output is not None:
        output.mkdir(parents=True, exist_ok=False)
        write_json_new(output / "data_audit.json", report)
    summary = {key: report[key] for key in ("fingerprint", "training", "selected_rows",
        "selected_conflicting_rows", "selected_conflicting_keys", "raw_counters", "pool_counters",
        "accepted_unique_questions", "token_text_checked", "labels_reverified")}
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
