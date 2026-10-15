"""Fixed successful trajectories and question-balanced deterministic sampling."""
# 【固定回放池】读取池清单并核对模型/训练数据身份；随机正确和题内短正确选择在此检查。
# 【本轮修改】仅补充中文检查说明，不改变原有执行语句；详细改动见CODE_GUIDE_ZH.md。
from __future__ import annotations

import json
import math
import random
from collections import Counter
from pathlib import Path

from .fingerprint import digest, file_sha256, question_key, read_signed, signed, write_json_new


def seeded_rng(seed, update, minibatch, stream):
    return random.Random(int(digest([int(seed), int(update), int(minibatch), stream]), 16))


def choose_candidates(index, mode, count, seed, update, minibatch, short_fraction=0.25):
    if mode not in ("random_correct", "short_correct"):
        raise ValueError("Replay mode must be random_correct or short_correct")
    if count < 1 or not 0 < short_fraction <= 1:
        raise ValueError("Invalid replay count or short fraction")
    keys = sorted(index)
    if not keys:
        raise ValueError("Replay pool has no eligible questions")
    question_rng = seeded_rng(seed, update, minibatch, "questions")
    answer_rng = seeded_rng(seed, update, minibatch, ["answers", mode])
    selected = []
    for _ in range(count):
        key = question_rng.choice(keys)
        candidates = sorted(index[key], key=lambda row: (row["length"], row["response_hash"]))
        if mode == "short_correct":
            candidates = candidates[:max(1, math.ceil(len(candidates) * short_fraction))]
        selected.append((key, answer_rng.choice(candidates)))
    return selected


def validate_rollout_manifest(directory):
    path = Path(directory)
    manifest = json.loads((path / "manifest.json").read_text("utf-8"))
    ignored = {"fingerprint", "created_utc", "notes", "selected_questions_sha256"}
    identity = {k: v for k, v in manifest.items() if k not in ignored}
    if manifest.get("fingerprint") != digest(identity):
        raise ValueError("Rollout manifest identity was altered")
    parameters = manifest["parameters"]
    questions = manifest["selected_questions"]
    if len(questions) != parameters["num_questions"]:
        raise ValueError("Rollout question count mismatch")
    if len({str(q["question_id"]) for q in questions}) != len(questions):
        raise ValueError("Duplicate rollout question IDs")
    return manifest


def iter_rollout_rows(directory, manifest):
    """Require every declared shard, including failures; never accept a partial run."""
    directory = Path(directory)
    questions = manifest["selected_questions"]
    p = manifest["parameters"]
    expected_names = set()
    for start in range(0, len(questions), p["batch_size"]):
        batch_id = start // p["batch_size"]
        group = questions[start:start + p["batch_size"]]
        for sample_id in range(p["samples_per_question"]):
            name = f"batch_{batch_id:05d}_sample_{sample_id:02d}.jsonl"
            expected_names.add(name)
            shard = directory / "batches" / name
            if not shard.is_file():
                raise ValueError(f"Incomplete rollout: missing {name}")
            rows = [json.loads(line) for line in shard.read_text("utf-8").splitlines()
                    if line.strip()]
            if len(rows) != len(group):
                raise ValueError(f"Incorrect shard size: {name}")
            for row, question in zip(rows, group):
                if (row.get("fingerprint") != manifest["fingerprint"]
                        or row.get("question_id") != question["question_id"]
                        or row.get("sample_id") != sample_id
                        or row.get("batch_id") != batch_id):
                    raise ValueError(f"Incorrect shard identity: {name}")
                if (row.get("messages") != question["messages"]
                        or row.get("ground_truth") != question["ground_truth"]):
                    raise ValueError("Shard prompt/answer differs from selected question")
                response = row.get("response_token_ids")
                prompt = row.get("prompt_token_ids")
                for ids in (prompt, response):
                    if (not isinstance(ids, list) or not ids
                            or any(type(t) is not int or t < 0 for t in ids)):
                        raise ValueError("Invalid token IDs")
                if len(response) != row.get("response_length") or len(prompt) != row.get("prompt_length"):
                    raise ValueError("Token length mismatch")
                if len(response) > p["response_length"] or len(prompt) > p["prompt_length"]:
                    raise ValueError("Tokens exceed declared limits")
                for flag in ("format_valid", "observed_eos", "at_response_limit",
                             "possibly_truncated", "prompt_truncated"):
                    if type(row.get(flag)) is not bool:
                        raise ValueError(f"Missing/invalid flag: {flag}")
                if row.get("judge_error") is None and type(row.get("is_correct")) is not bool:
                    raise ValueError("Missing correctness label")
                yield row
    actual_names = {p.name for p in (directory / "batches").glob("*.jsonl")}
    if actual_names != expected_names:
        raise ValueError("Unexpected rollout shard files")


def eligibility_reason(row, manifest):
    if row.get("judge_error") is not None:
        return "judge_error"
    score = row.get("raw_score")
    if (row.get("is_correct") is not True or type(score) not in (int, float)
            or not math.isfinite(score) or score <= 0):
        return "incorrect"
    if row.get("prompt_truncated"):
        return "prompt_truncated"
    if row.get("format_valid") is not True:
        return "invalid_format"
    if (row.get("at_response_limit") or row.get("possibly_truncated")
            or len(row["response_token_ids"]) >= manifest["parameters"]["response_length"]):
        return "at_limit"
    eos = set(manifest["eos_token_ids"])
    ids = row["response_token_ids"]
    if not row.get("observed_eos") or ids[-1] not in eos:
        return "no_terminal_eos"
    if any(t in eos for t in ids[:-1]):
        return "tokens_after_eos"
    return None


def build_pool(rollout_dir, output_dir, model_identity, training_sha256,
               training_keys, short_fraction=0.25, verifier=None, *,
               excluded_question_keys=(), data_audit=None,
               registered_token_ids=None, model_vocab_size=None):
    import pyarrow as pa

    manifest = validate_rollout_manifest(rollout_dir)
    for key in ("model_metadata_sha256", "weight_file_sha256"):
        if manifest[key] != model_identity[key]:
            raise ValueError("Rollout was not generated by the supplied stage-one model")
    # 【2026-10-15修复】冲突题仍验证属于训练集，但不参与正确池；不改训练集或奖励。
    excluded_question_keys = frozenset(excluded_question_keys)
    if not excluded_question_keys.issubset(training_keys):
        raise ValueError("Excluded conflict keys are absent from the training data")
    if isinstance(training_keys, dict):
        for key, expected in training_keys.items():
            if (isinstance(expected, (set, frozenset, list, tuple)) and len(set(expected)) > 1
                    and key not in excluded_question_keys):
                raise ValueError("Ambiguous training labels require explicit exclusion from replay")
    if data_audit is not None:
        from .pool_audit import TOKEN_POLICY
        unsigned = {k: v for k, v in data_audit.items() if k != "fingerprint"}
        if (data_audit.get("fingerprint") != digest(unsigned)
                or data_audit.get("training_sha256") != training_sha256
                or data_audit.get("rollout_fingerprint") != manifest["fingerprint"]
                or set(data_audit.get("excluded_question_keys", ())) != excluded_question_keys
                or not data_audit.get("labels_reverified") or not data_audit.get("token_text_checked")
                or data_audit.get("token_id_policy") != TOKEN_POLICY
                or registered_token_ids is None or model_vocab_size != data_audit.get("model_vocab_size")):
            raise ValueError("Pool audit identity/verification does not match the requested build")
    def check_audited_files():
        if data_audit is None:
            return
        raw = Path(rollout_dir)
        files = {p.name: file_sha256(p) for p in sorted((raw / "batches").glob("*.jsonl"))}
        if (files != data_audit["all_shards_sha256"]
                or file_sha256(raw / "manifest.json") != data_audit["rollout_manifest_sha256"]):
            raise ValueError("Source rollout files changed after the data audit")
    check_audited_files()
    schema = pa.schema([
        ("question_key", pa.string()), ("question_id", pa.string()),
        ("prompt_token_ids", pa.list_(pa.int32())),
        ("response_token_ids", pa.list_(pa.int32())),
        ("response_length", pa.int32()), ("response_hash", pa.string()),
        ("sample_id", pa.int32()),
        ("messages_json", pa.string()), ("ground_truth_json", pa.string()),
        ("scoring_text", pa.string()), ("sampling_seed", pa.int64()),
        ("data_source", pa.string()), ("is_correct", pa.bool_()),
    ])
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=False)
    arrow_path = destination / "correct_trajectories.arrow"
    index, seen, counters, pending = {}, set(), Counter(), []
    batch_number = 0
    with pa.OSFile(str(arrow_path), "wb") as sink, pa.ipc.new_file(sink, schema) as writer:
        for row in iter_rollout_rows(rollout_dir, manifest):
            counters["total"] += 1
            key = question_key(row["messages"])
            if key not in training_keys:
                raise ValueError("Rollout contains a question outside the training split")
            if isinstance(training_keys, dict):
                expected = training_keys[key]
                # 集合仅用于原始记录身份核对，不把矛盾标签合并成正确答案集合。
                allowed = expected if isinstance(expected, (set, frozenset, list, tuple)) else (expected,)
                if digest(row["ground_truth"]) not in allowed:
                    raise ValueError("Rollout ground truth differs from the training split")
            from .pool_audit import token_id_issue
            token_issue = token_id_issue(row, registered_token_ids, model_vocab_size)
            if key in excluded_question_keys:
                counters["conflicting_training_ground_truth"] += 1
                continue
            reason = eligibility_reason(row, manifest)
            if reason is not None:
                counters[reason] += 1
                continue
            if token_issue is not None:
                counters[token_issue] += 1
                continue
            if verifier is not None and not verifier(row):
                counters["rejudged_incorrect"] += 1
                continue
            response_hash = digest(row["response_token_ids"])
            if (key, response_hash) in seen:
                counters["duplicate"] += 1
                continue
            seen.add((key, response_hash))
            index.setdefault(key, []).append({
                "batch": batch_number, "offset": len(pending),
                "length": row["response_length"], "response_hash": response_hash,
                "question_id": str(row["question_id"]),
            })
            pending.append({
                "question_key": key, "question_id": str(row["question_id"]),
                "prompt_token_ids": row["prompt_token_ids"],
                "response_token_ids": row["response_token_ids"],
                "response_length": row["response_length"], "response_hash": response_hash,
                "sample_id": row["sample_id"],
                "messages_json": json.dumps(row["messages"], ensure_ascii=False),
                "ground_truth_json": json.dumps(row["ground_truth"], ensure_ascii=False),
                "scoring_text": row.get("scoring_text", ""),
                "sampling_seed": row.get("sampling_seed", 0),
                "data_source": row.get("data_source", ""),
                "is_correct": True,
            })
            counters["accepted"] += 1
            if len(pending) == 128:
                writer.write_batch(pa.RecordBatch.from_pylist(pending, schema=schema))
                pending = []
                batch_number += 1
        if pending:
            writer.write_batch(pa.RecordBatch.from_pylist(pending, schema=schema))
    if not index:
        raise ValueError("No complete correct trajectories; partial output is not a valid pool")
    check_audited_files()
    if data_audit is not None and (dict(counters) != data_audit["pool_counters"] | {"total": data_audit["raw_counters"]["total"]}
                                   or len(index) != data_audit["accepted_unique_questions"]):
        raise ValueError("Build result differs from the full data audit; do not publish the pool")
    write_json_new(destination / "index.json", {"questions": index})
    write_json_new(destination / "source_rollout_manifest.json", manifest)
    extra = {}
    if data_audit is not None:
        write_json_new(destination / "data_audit.json", data_audit)
        extra = {"data_audit_sha256": file_sha256(destination / "data_audit.json"),
                 "training_conflict_policy": data_audit["conflict_policy"],
                 "token_id_policy": data_audit["token_id_policy"],
                 "excluded_training_question_keys": sorted(excluded_question_keys)}
    pool_manifest = signed({
        "schema_version": 1, "origin": "declared_stage1_complete_rollout",
        "rollout_fingerprint": manifest["fingerprint"],
        "rollout_parameters": manifest["parameters"],
        **model_identity, "training_data_sha256": training_sha256,
        "pad_token_id": manifest["pad_token_id"], "eos_token_ids": manifest["eos_token_ids"],
        "arrow_sha256": file_sha256(arrow_path),
        "index_sha256": file_sha256(destination / "index.json"),
        "source_manifest_sha256": file_sha256(destination / "source_rollout_manifest.json"),
        "labels_reverified": verifier is not None,
        "counters": dict(counters), "num_questions": len(index),
        "questions_with_length_choice": sum(len({r["length"] for r in v}) > 1 for v in index.values()),
        "short_fraction": short_fraction,
        **extra,
    })
    write_json_new(destination / "manifest.json", pool_manifest)
    return pool_manifest


class ReplayBuffer:
    def __init__(self, directory, expected_model=None, training_sha256=None):
        import pyarrow as pa

        self.directory = Path(directory)
        self.manifest = read_signed(self.directory / "manifest.json")
        if self.manifest.get("schema_version") != 1:
            raise ValueError("Unsupported pool schema")
        for filename, field in (("correct_trajectories.arrow", "arrow_sha256"),
                                ("index.json", "index_sha256"),
                                ("source_rollout_manifest.json", "source_manifest_sha256")):
            if file_sha256(self.directory / filename) != self.manifest[field]:
                raise ValueError(f"Pool file changed: {filename}")
        if "data_audit_sha256" in self.manifest:
            if file_sha256(self.directory / "data_audit.json") != self.manifest["data_audit_sha256"]:
                raise ValueError("Pool file changed: data_audit.json")
            audit = read_signed(self.directory / "data_audit.json")
            if (audit["training_sha256"] != self.manifest["training_data_sha256"]
                    or audit["rollout_fingerprint"] != self.manifest["rollout_fingerprint"]
                    or audit["conflict_policy"] != self.manifest["training_conflict_policy"]
                    or audit["token_id_policy"] != self.manifest["token_id_policy"]
                    or audit["excluded_question_keys"] != self.manifest["excluded_training_question_keys"]
                    or not audit["labels_reverified"] or not audit["token_text_checked"]):
                raise ValueError("Pool data audit identity mismatch")
        source = json.loads((self.directory / "source_rollout_manifest.json").read_text("utf-8"))
        ignored = {"fingerprint", "created_utc", "notes", "selected_questions_sha256"}
        if (source.get("fingerprint") != self.manifest["rollout_fingerprint"]
                or digest({k: v for k, v in source.items() if k not in ignored}) != source["fingerprint"]):
            raise ValueError("Source rollout manifest identity mismatch")
        if expected_model is not None:
            for field in ("model_metadata_sha256", "weight_file_sha256"):
                if expected_model[field] != self.manifest[field]:
                    raise ValueError("Replay pool/model mismatch")
        if training_sha256 is not None and training_sha256 != self.manifest["training_data_sha256"]:
            raise ValueError("Replay pool/training data mismatch")
        self.index = json.loads((self.directory / "index.json").read_text("utf-8"))["questions"]
        if not self.index or len(self.index) != self.manifest["num_questions"]:
            raise ValueError("Empty or inconsistent pool index")
        if set(self.index) & set(self.manifest.get("excluded_training_question_keys", ())):
            raise ValueError("Excluded ambiguous training prompt is present in the replay pool")
        self._mapping = pa.memory_map(str(self.directory / "correct_trajectories.arrow"), "r")
        self._reader = pa.ipc.open_file(self._mapping)

    def draw(self, mode, count, seed, update, minibatch, short_fraction=0.25):
        chosen = choose_candidates(self.index, mode, count, seed, update, minibatch, short_fraction)
        result = []
        for key, ref in chosen:
            row = self._reader.get_batch(ref["batch"]).slice(ref["offset"], 1).to_pylist()[0]
            if (row["question_key"] != key or row["response_hash"] != ref["response_hash"]
                    or row["response_length"] != ref["length"]
                    or digest(row["response_token_ids"]) != ref["response_hash"]):
                raise ValueError("Arrow/index inconsistency")
            result.append(row)
        return result

    def close(self):
        self._mapping.close()
