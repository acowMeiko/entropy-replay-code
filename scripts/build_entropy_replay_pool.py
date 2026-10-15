#!/usr/bin/env python3
# 【构建固定池】从已保存采样轨迹筛选可验证正确解；输出池清单用于阶段二回放。
# 【本轮修改】仅补充中文检查说明，不改变原有执行语句；详细改动见CODE_GUIDE_ZH.md。
"""Build a fixed pool from a complete matching stage-one run; reverify accepted labels."""
from __future__ import annotations
import argparse
import json
import sys
import tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from entropy_replay.buffer import build_pool, validate_rollout_manifest
from entropy_replay.fingerprint import file_sha256, model_identity, verify_sources
from entropy_replay.pool_audit import load_training_catalog, audit_rollout


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rollout-dir", required=True)
    p.add_argument("--stage1-model", required=True)
    p.add_argument("--train-file", required=True, help="Full prepared train split, not just pool_questions")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--short-fraction", type=float, default=0.25)
    p.add_argument("--conflict-policy", choices=("error", "exclude"), default="error",
                   help="exclude仅排除答案冲突题的回放资格；不改训练集，不合并矛盾标签")
    args = p.parse_args()
    output = Path(args.output_dir).resolve()
    if output.is_relative_to((ROOT / "verl").resolve()):
        raise ValueError("Pool outputs must be outside verl")
    if not 0 < args.short_fraction <= 1:
        raise ValueError("short fraction must be in (0,1]")
    verify_sources()
    manifest = validate_rollout_manifest(args.rollout_dir)
    if manifest["parameters"]["prompt_length"] != 1024 or manifest["parameters"]["response_length"] != 8192:
        raise ValueError("Use the declared prompt1024/response8192 pool protocol")
    for path in ("deepscaler/rewards/l2s_reward.py",
                 "deepscaler/rewards/math_utils/utils.py", "deepscaler/rewards/reward_types.py"):
        if manifest["source_sha256"].get(path) != file_sha256(ROOT / path):
            raise ValueError(f"Grading source changed since collection: {path}")
    train = Path(args.train_file).resolve(strict=True)
    catalog = load_training_catalog(train)
    if catalog.conflicting_keys and args.conflict_policy == "error":
        raise ValueError(f"Conflicting training ground truths: {len(catalog.conflicting_keys)} prompt groups. "
                         "Use the audit tool, then explicitly choose --conflict-policy exclude; "
                         "never silently overwrite a ground truth.")
    if output.exists():
        raise FileExistsError(output)
    from transformers import AutoTokenizer
    from deepscaler.rewards.l2s_reward import deepscaler_reward_fn
    tokenizer = AutoTokenizer.from_pretrained(args.stage1_model, local_files_only=True,
                                             trust_remote_code=False)
    model_vocab_size = json.loads((Path(args.stage1_model) / "config.json").read_text())["vocab_size"]
    registered_token_ids = frozenset(tokenizer.get_vocab().values())

    def rejudge(row):
        text = tokenizer.decode(row["prompt_token_ids"] + row["response_token_ids"],
                                skip_special_tokens=False)
        if text != row["scoring_text"]:
            raise ValueError("Stored tokens and scoring text disagree")
        score, correct = deepscaler_reward_fn(text, row["ground_truth"])
        return bool(correct) and float(score) > 0

    # 【全量审计】保留所有原始轨迹；逐条核对身份/token文本，重判非冲突合格候选。
    train_hash = file_sha256(train)
    print("Auditing all saved trajectories on CPU; no new sampling...", file=sys.stderr, flush=True)
    audit = audit_rollout(args.rollout_dir, catalog, train_hash,
                         tokenizer=tokenizer, verifier=rejudge, model_vocab_size=model_vocab_size)
    print(f"Audit passed: {audit['raw_counters']['total']} trajectories; "
          f"{audit['pool_counters'].get('conflicting_training_ground_truth', 0)} excluded for conflicting labels. "
          "Verifying model identity and building the pool...", file=sys.stderr, flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=output.name+"-build-", dir=output.parent)) / "pool"
    result = build_pool(args.rollout_dir, staging, model_identity(args.stage1_model),
                        train_hash, catalog.answer_hashes, args.short_fraction, verifier=rejudge,
                        excluded_question_keys=catalog.conflicting_keys, data_audit=audit,
                        registered_token_ids=registered_token_ids, model_vocab_size=model_vocab_size)
    staging.rename(output)
    print(json.dumps({"pool_fingerprint": result["fingerprint"],
                      "questions": result["num_questions"],
                      "accepted": result["counters"]["accepted"],
                      "excluded_conflicting_trajectories": result["counters"].get("conflicting_training_ground_truth", 0),
                      "excluded_unregistered_token_trajectories": result["counters"].get("unregistered_token_id", 0),
                      "data_audit": str(output / "data_audit.json"),
                      "questions_with_length_choice": result["questions_with_length_choice"]}, indent=2))


if __name__ == "__main__":
    main()
