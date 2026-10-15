"""【回放数据审计】保留原始采样；答案冲突只影响回放资格，不修改训练集。"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import statistics

from .fingerprint import digest, file_sha256, question_key, signed

CONFLICT_POLICY = "exclude_conflicting_normalized_prompts_v1"
TOKEN_POLICY = "exclude_model_valid_unregistered_ids_v1"


def token_id_issue(row, registered_token_ids=None, model_vocab_size=None):
    """数量不等于ID上限：真正模型越界是错误；未注册但模型内的ID隔离出回放。"""
    ids = row["prompt_token_ids"] + row["response_token_ids"]
    if model_vocab_size is not None and any(token >= model_vocab_size for token in ids):
        raise ValueError("Stored token ID exceeds the model vocabulary")
    if registered_token_ids is not None and any(token not in registered_token_ids for token in ids):
        return "unregistered_token_id"
    return None


@dataclass
class TrainingCatalog:
    answer_hashes: dict
    exact_prompts: dict
    row_identities: list
    conflicts: list
    summary: dict

    @property
    def conflicting_keys(self):
        return {item["question_key"] for item in self.conflicts}


def catalogue_training_rows(rows):
    """【身份检查】不同原始答案不自动合并成多参考答案，也不猜测哪一个正确。"""
    groups, exact, identities = {}, defaultdict(set), []
    for number, row in enumerate(rows):
        prompt = row["prompt"]
        truth = row["reward_model"]["ground_truth"]
        key, truth_hash = question_key(prompt), digest(truth)
        variants = groups.setdefault(key, {})
        value = variants.setdefault(truth_hash, {
            "ground_truth": truth, "row_indices": [], "prompt": prompt})
        value["row_indices"].append(number)
        exact[(key, truth_hash)].add(digest(prompt))
        identities.append((key, truth_hash, digest(prompt)))
    if not identities:
        raise ValueError("Training data is empty")
    conflicts = []
    for key, variants in sorted(groups.items()):
        if len(variants) > 1:
            conflicts.append({
                "question_key": key,
                "prompt": next(iter(variants.values()))["prompt"],
                "variants": [{"ground_truth": value["ground_truth"],
                              "row_indices": value["row_indices"]}
                             for _, value in sorted(variants.items())]})
    return TrainingCatalog(
        {key: frozenset(variants) for key, variants in groups.items()},
        dict(exact), identities, conflicts,
        {"rows": len(identities), "unique_prompt_keys": len(groups),
         "duplicate_rows_by_normalized_prompt": len(identities)-len(groups),
         "conflicting_prompt_keys": len(conflicts),
         "rows_in_conflicting_groups": sum(len(v["row_indices"])
             for item in conflicts for v in item["variants"])})


def load_training_catalog(path):
    # 延迟导入：--help不加载Arrow或GPU框架。
    import pyarrow.parquet as pq
    return catalogue_training_rows(
        pq.read_table(path, columns=["prompt", "reward_model"]).to_pylist())


def check_training_membership(row, catalog):
    key, truth = question_key(row["messages"]), digest(row["ground_truth"])
    if key not in catalog.answer_hashes or truth not in catalog.answer_hashes[key]:
        raise ValueError("Rollout prompt/ground truth is absent from the training data")
    if digest(row["messages"]) not in catalog.exact_prompts[(key, truth)]:
        raise ValueError("Rollout raw prompt differs from the original training prompt")
    identifier = str(row["question_id"])
    if identifier.startswith("row-"):
        try:
            number = int(identifier[4:])
        except ValueError as error:
            raise ValueError("Invalid original training row ID") from error
        if (number < 0 or number >= len(catalog.row_identities)
                or catalog.row_identities[number] != (key, truth, digest(row["messages"]))):
            raise ValueError("Rollout original training row ID/answer mismatch")
    return key


def _length_summary(values):
    if not values:
        return {"count": 0, "min": None, "mean": None, "median": None, "max": None}
    return {"count": len(values), "min": min(values), "mean": statistics.mean(values),
            "median": statistics.median(values), "max": max(values)}


def audit_rollout(directory, catalog, training_sha256, *, tokenizer=None, verifier=None,
                  model_vocab_size=None):
    """【全量检查】遍历每个分片；结构错误立即停止，绝不以不完整池继续训练。

    tokenizer检查所有回答的token/文本对应；verifier只重判非冲突且满足入池条件的候选。
    两者为空时只能声称结构审计，不能声称完成token检查或标签重新验证。
    """
    from .buffer import validate_rollout_manifest, iter_rollout_rows, eligibility_reason
    directory = Path(directory)
    manifest = validate_rollout_manifest(directory)
    if manifest.get("data_sha256") != training_sha256:
        raise ValueError("Rollout was collected from a different training file")
    manifest_hash = file_sha256(directory / "manifest.json")
    before = {p.name: file_sha256(p) for p in sorted((directory / "batches").glob("*.jsonl"))}
    selected = defaultdict(list)
    for question in manifest["selected_questions"]:
        check_training_membership(question, catalog)
        selected[question_key(question["messages"])].append(question["question_id"])
    conflicts = catalog.conflicting_keys
    # tokenizer.__len__可能访问后端词表；只计算一次，不能对数千万token重复查询。
    vocabulary_size = len(tokenizer) if tokenizer is not None else None
    registered = frozenset(tokenizer.get_vocab().values()) if tokenizer is not None else None
    if model_vocab_size is not None and (type(model_vocab_size) is not int or model_vocab_size < 1):
        raise ValueError("Invalid model vocabulary size")
    raw, reasons, pool_counts = Counter(), Counter(), Counter()
    seen, accepted = set(), defaultdict(list)
    all_lengths, correct_counts = [], Counter()
    for row in iter_rollout_rows(directory, manifest):
        key = check_training_membership(row, catalog)
        raw["total"] += 1
        raw["correct"] += int(row.get("is_correct") is True)
        raw["judge_errors"] += int(row.get("judge_error") is not None)
        if row.get("is_correct") is True:
            correct_counts[str(row["question_id"])] += 1
        for flag in ("format_valid", "observed_eos", "at_response_limit", "prompt_truncated"):
            raw[flag] += int(row[flag])
        all_lengths.append(row["response_length"])
        token_issue = token_id_issue(row, registered, model_vocab_size)
        if tokenizer is not None:
            ids = row["prompt_token_ids"] + row["response_token_ids"]
            if tokenizer.decode(ids, skip_special_tokens=False) != row["scoring_text"]:
                raise ValueError("Stored tokens and scoring text disagree")
            if token_issue:
                raw["rows_with_unregistered_token_ids"] += 1
                raw["correct_with_unregistered_token_ids"] += int(row.get("is_correct") is True)
        reason = eligibility_reason(row, manifest)
        reasons[reason or "eligible_before_dedup"] += 1
        if key in conflicts:
            pool_counts["conflicting_training_ground_truth"] += 1
            raw["conflicting_correct"] += int(row.get("is_correct") is True)
            continue
        if reason is not None:
            pool_counts[reason] += 1
            continue
        if token_issue is not None:
            pool_counts[token_issue] += 1
            continue
        if verifier is not None:
            raw["rejudged"] += 1
            if not verifier(row):
                pool_counts["rejudged_incorrect"] += 1
                continue
        response_hash = digest(row["response_token_ids"])
        if (key, response_hash) in seen:
            pool_counts["duplicate"] += 1
            continue
        seen.add((key, response_hash))
        accepted[key].append(row["response_length"])
        pool_counts["accepted"] += 1
    expected = len(manifest["selected_questions"]) * manifest["parameters"]["samples_per_question"]
    if raw["total"] != expected:
        raise ValueError("Incomplete rollout trajectory count")
    after = {p.name: file_sha256(p) for p in sorted((directory / "batches").glob("*.jsonl"))}
    if before != after or file_sha256(directory / "manifest.json") != manifest_hash:
        raise ValueError("Rollout files changed during the audit; preserve them and retry when idle")
    return signed({
        "schema_version": 1, "conflict_policy": CONFLICT_POLICY,
        "token_id_policy": TOKEN_POLICY if tokenizer is not None else "not_checked",
        "model_vocab_size": model_vocab_size, "tokenizer_length": vocabulary_size,
        "training_sha256": training_sha256, "training": catalog.summary,
        "rollout_fingerprint": manifest["fingerprint"],
        "rollout_manifest_sha256": manifest_hash, "all_shards_sha256": after,
        "selected_rows": len(manifest["selected_questions"]),
        "selected_unique_prompt_keys": len(selected),
        "selected_conflicting_rows": sum(len(v) for key, v in selected.items() if key in conflicts),
        "selected_conflicting_keys": len(set(selected) & conflicts),
        "excluded_question_keys": sorted(conflicts),
        "training_conflicts": [{**item, "selected_question_ids": selected.get(item["question_key"], [])}
                               for item in catalog.conflicts],
        "raw_counters": dict(raw), "eligibility_before_conflict_filter": dict(reasons),
        "pool_counters": dict(pool_counts),
        "accepted_unique_questions": len(accepted),
        "questions_with_multiple_unique_lengths": sum(len(set(v)) > 1 for v in accepted.values()),
        # JSON签名要求键在写盘/读盘前后类型一致；候选数可能超过8（重复题合并）。
        "candidate_count_distribution": {str(k): v for k, v in sorted(Counter(map(len, accepted.values())).items())},
        "question_correct_count_distribution": {str(k): v for k, v in sorted(Counter(
            correct_counts[str(q["question_id"])] for q in manifest["selected_questions"]).items())},
        "raw_lengths": _length_summary(all_lengths),
        "accepted_lengths": _length_summary([n for values in accepted.values() for n in values]),
        "token_text_checked": tokenizer is not None, "labels_reverified": verifier is not None,
        "note": "Conflicting raw labels are not declared mathematically inequivalent; the entire prompt is excluded conservatively from replay only.",
    })
