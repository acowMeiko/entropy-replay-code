"""G2阶段3在线引导的数据契约；本模块不加载Base模型。"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Iterable

from entropy_replay.fingerprint import digest, file_sha256, read_signed


@dataclass(frozen=True)
class GuidedSelection:
    question_group_id: str
    question_key: str
    source_row: int
    history: dict[str, Any]
    remaining_tokens: int
    length_bucket: int


class PrefixHistoryIndex:
    """签名历史库的只读索引；所有身份不一致都视为硬错误。"""

    def __init__(self, directory: str | Path, *, expected_stage_model: dict,
                 expected_train_sha256: str):
        root = Path(directory).expanduser().resolve(strict=True)
        manifest = read_signed(root / "manifest.json")
        if manifest.get("artifact") != "g2_prefix_history":
            raise ValueError("G2历史库artifact类型错误")
        if manifest.get("prefix_strategy") != "P4-" or not manifest.get(
                "requires_positive_support_drop"):
            raise ValueError("G2在线训练只接受正support_delta的P4-历史库")
        if manifest.get("train_sha256") != expected_train_sha256:
            raise ValueError("G2历史库训练数据版本与当前运行不一致")
        recorded_model = manifest.get("model_identities", {}).get("stage2_initial_model")
        if recorded_model != expected_stage_model:
            raise ValueError("G2历史库Stage2初始模型身份与当前运行不一致")
        selected = root / "selected_prefixes.jsonl"
        record = manifest.get("files", {}).get(selected.name, {})
        if not selected.is_file() or record.get("sha256") != file_sha256(selected):
            raise ValueError("G2历史库selected_prefixes文件缺失或已改变")
        rows = [json.loads(line) for line in selected.read_text("utf-8").splitlines()
                if line.strip()]
        self.root, self.manifest = root, manifest
        self.by_key: dict[str, dict[str, Any]] = {}
        for row in rows:
            key = str(row.get("question_key", ""))
            prefix = row.get("prefix_token_ids")
            try:
                support_delta = float(row["support_delta"])
            except (KeyError, TypeError, ValueError):
                support_delta = float("nan")
            if (not key or key in self.by_key or not isinstance(prefix, list) or not prefix
                    or any(not isinstance(token, int) or isinstance(token, bool) or token < 0
                           for token in prefix)
                    or not isinstance(row.get("prefix_token_count"), int)
                    or isinstance(row.get("prefix_token_count"), bool)
                    or row["prefix_token_count"] != len(prefix)
                    or row.get("prefix_strategy") != "P4-"
                    or not math.isfinite(support_delta) or support_delta <= 0
                    or row.get("correctness_verified") is not True
                    or row.get("leakage") is not False
                    or row.get("ground_truth_text_warning") is not False):
                raise ValueError(f"G2历史库含无效或重复前缀：{key or '<empty>'}")
            if row.get("prompt_token_hash") != key:
                raise ValueError(f"G2历史库Prompt哈希不一致：{key}")
            self.by_key[key] = row

    def get(self, question_key: str) -> dict[str, Any] | None:
        return self.by_key.get(str(question_key))


def stable_zero_group_order(groups: Iterable[dict[str, Any]], *, seed: int,
                            global_step: int) -> list[dict[str, Any]]:
    """候选数超预算时仍与进程、GPU及Python哈希随机化无关。"""
    return sorted(groups, key=lambda row: digest({
        "seed": int(seed), "global_step": int(global_step),
        "question_key": str(row["question_key"]),
    }))


def select_guided_questions(zero_groups: Iterable[dict[str, Any]], history: PrefixHistoryIndex,
                            *, seed: int, global_step: int, limit: int,
                            response_budget: int, bucket_size: int) -> tuple[list[GuidedSelection], dict]:
    if limit <= 0 or response_budget <= 0 or bucket_size <= 0:
        raise ValueError("G2引导预算必须为正整数")
    selected, skipped = [], {"missing_history": 0, "prefix_too_long": 0,
                             "overflow": 0, "duplicate_question": 0,
                             "unique_questions": 0}
    # 同一训练batch可能含重复题。G2只取当前Tensor顺序中最早的一组；不删除、不改写
    # 原始GRPO数据。排序不再依赖Verl随机生成的UUID，因此固定seed下可复现。
    unique: dict[str, dict[str, Any]] = {}
    for group in zero_groups:
        key = str(group.get("question_key", ""))
        indices = tuple(group.get("row_indices", ()))
        if not key or not indices or any(not isinstance(index, int) for index in indices):
            raise ValueError("G2 K=0候选缺少有效question_key或row_indices")
        previous = unique.get(key)
        if previous is None or min(indices) < min(previous["row_indices"]):
            if previous is not None:
                skipped["duplicate_question"] += 1
            unique[key] = group
        else:
            skipped["duplicate_question"] += 1
    skipped["unique_questions"] = len(unique)
    for group in stable_zero_group_order(unique.values(), seed=seed, global_step=global_step):
        row = history.get(group["question_key"])
        if row is None:
            skipped["missing_history"] += 1
            continue
        prefix_length = len(row["prefix_token_ids"])
        remaining = response_budget - prefix_length
        if remaining <= 0:
            skipped["prefix_too_long"] += 1
            continue
        if len(selected) >= limit:
            skipped["overflow"] += 1
            continue
        # 不足一个桶时保留全部剩余预算；否则向下取整以合并生成批次。
        # 旧写法会把0 < remaining < bucket_size错误压缩为1个token。
        bucket = (remaining if remaining < bucket_size
                  else (remaining // bucket_size) * bucket_size)
        if not 0 < bucket <= remaining or prefix_length + bucket > response_budget:
            raise RuntimeError("G2长度桶违反Prefix+Suffix响应预算")
        selected.append(GuidedSelection(
            question_group_id=str(group["question_group_id"]),
            question_key=str(group["question_key"]),
            source_row=int(group["row_indices"][0]), history=row,
            remaining_tokens=remaining, length_bucket=bucket,
        ))
    return selected, skipped


def validate_guided_group_metadata(question_keys: Iterable[Any], prefix_hashes: Iterable[Any],
                                   group_ids: Iterable[Any], group_size: int) -> None:
    question_keys, prefix_hashes, group_ids = (list(question_keys), list(prefix_hashes),
                                               list(group_ids))
    if not (len(question_keys) == len(prefix_hashes) == len(group_ids)):
        raise ValueError("G2引导元数据数组长度不一致")
    grouped: dict[str, list[tuple[str, str]]] = {}
    for key, prefix, group in zip(question_keys, prefix_hashes, group_ids):
        grouped.setdefault(str(group), []).append((str(key), str(prefix)))
    for group, values in grouped.items():
        if len(values) != group_size or len(set(values)) != 1:
            raise ValueError(f"G2引导组{group}没有共享同一个题目和前缀")


def guided_metrics(correctness: Iterable[Any], group_ids: Iterable[Any], group_size: int) -> dict[str, float]:
    correctness, group_ids = list(correctness), list(group_ids)
    if len(correctness) != len(group_ids):
        raise ValueError("G2引导正确性与group_id数组长度不一致")
    grouped: dict[str, list[bool]] = {}
    for flag, group in zip(correctness, group_ids):
        if flag is not True and flag is not False:
            raise ValueError("G2引导正确性必须为显式bool")
        grouped.setdefault(str(group), []).append(bool(flag))
    if not grouped:
        return {"g2/guided_questions": 0.0, "g2/guided_accuracy": 0.0,
                "g2/mixed_correctness_groups": 0.0, "g2/prefix_nll_questions": 0.0}
    counts = []
    for group, flags in grouped.items():
        if len(flags) != group_size:
            raise ValueError(f"G2引导组{group}大小错误")
        counts.append(sum(flags))
    total = len(counts) * group_size
    return {
        "g2/guided_questions": float(len(counts)),
        "g2/guided_accuracy": sum(counts) / total,
        "g2/mixed_correctness_groups": float(sum(0 < count < group_size for count in counts)),
        "g2/prefix_nll_questions": float(sum(count > 0 for count in counts)),
        **{f"g2/guided_correct_{count}_of_{group_size}_groups":
           float(counts.count(count)) for count in range(group_size + 1)},
    }


def assert_finite_metrics(metrics: dict[str, Any]) -> None:
    bad = [name for name, value in metrics.items()
           if isinstance(value, (int, float)) and not math.isfinite(float(value))]
    if bad:
        raise FloatingPointError(f"G2指标出现NaN/Inf：{bad}")


def trim_rollout_to_max_tokens(output, max_tokens: int):
    """把Verl的全局宽度Padding裁为当前G2桶宽；仅在调用时要求Tensor对象。"""
    full_width = output.batch["responses"].shape[-1]
    prompt_width = output.batch["prompts"].shape[-1]
    if not isinstance(max_tokens, int) or max_tokens <= 0 or max_tokens > full_width:
        raise ValueError("G2长度桶超过Verl全局response_length")
    rows = output.batch["responses"].shape[0]
    for name in ("prompts", "responses", "input_ids", "attention_mask", "position_ids"):
        if name not in output.batch or output.batch[name].shape[0] != rows:
            raise ValueError(f"G2 rollout张量{name}缺失或batch维不一致")
    for name in ("input_ids", "attention_mask", "position_ids"):
        if output.batch[name].shape[-1] != prompt_width + full_width:
            raise ValueError(f"G2 rollout张量{name}的Prompt/Suffix宽度未对齐")
    for name in ("response_mask", "rollout_log_probs"):
        if name in output.batch and output.batch[name].shape != output.batch["responses"].shape:
            raise ValueError(f"G2 rollout张量{name}与Responses形状未对齐")
    output.batch["responses"] = output.batch["responses"][:, :max_tokens]
    for name in ("input_ids", "attention_mask", "position_ids"):
        output.batch[name] = output.batch[name][..., :prompt_width + max_tokens]
    if "response_mask" in output.batch:
        output.batch["response_mask"] = output.batch["response_mask"][:, :max_tokens]
    if "rollout_log_probs" in output.batch:
        output.batch["rollout_log_probs"] = output.batch["rollout_log_probs"][:, :max_tokens]
    if any(output.batch[name].shape[-1] != prompt_width + max_tokens
           for name in ("input_ids", "attention_mask", "position_ids")):
        raise RuntimeError("G2 rollout裁剪后序列张量宽度不一致")
    return output


def fixed_budget_contribution(loss, represented_questions: float, budget: int, weight: float = 1.0):
    """固定B_guide缩放；成功题少时不会重新平均放大。支持float或Tensor。"""
    if (not isinstance(budget, int) or isinstance(budget, bool) or budget <= 0
            or represented_questions < 0 or represented_questions > budget
            or not math.isfinite(float(weight)) or weight < 0):
        raise ValueError("G2固定预算归一化参数无效")
    return loss * (represented_questions / budget) * weight
