"""G2的CPU可测数据契约：显式正确性、稳定题目标识与K分组。"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from typing import Any, Callable, Iterable

from entropy_replay.fingerprint import digest


def _plain_list(value: Any) -> list:
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "tolist"):
        value = value.tolist()
    return list(value)


def _strict_bool(value: Any) -> bool:
    if value is True or value is False:
        return bool(value)
    raise ValueError("G2 is_correct 必须是显式布尔值，不能由Reward数值推断")


@dataclass(frozen=True)
class CorrectnessPartition:
    """一个原始rollout batch按题分组后的不可变摘要。"""

    zero_groups: tuple[dict[str, Any], ...]
    mixed_groups: tuple[dict[str, Any], ...]
    all_correct_groups: tuple[dict[str, Any], ...]
    correct_count_histogram: dict[int, int]
    total_groups: int
    group_size: int

    def metrics(self) -> dict[str, float]:
        denominator = self.total_groups
        if denominator <= 0:
            raise ValueError("G2不能统计空rollout batch")
        return {
            "g2/original_zero_group_ratio": len(self.zero_groups) / denominator,
            "g2/original_mixed_group_ratio": len(self.mixed_groups) / denominator,
            "g2/original_all_correct_group_ratio": len(self.all_correct_groups) / denominator,
            **{
                f"g2/original_correct_{count}_of_{self.group_size}_group_ratio":
                self.correct_count_histogram.get(count, 0) / denominator
                for count in range(self.group_size + 1)
            },
        }


def classify_correctness_groups(group_ids: Iterable[Any], question_keys: Iterable[Any],
                                correctness: Iterable[Any], group_size: int) -> CorrectnessPartition:
    """只用显式is_correct分组；Reward为0或正值均不能替代此输入。"""
    if not isinstance(group_size, int) or isinstance(group_size, bool) or group_size <= 0:
        raise ValueError("G2 group_size 必须为正整数")
    ids, keys = [str(value) for value in group_ids], [str(value) for value in question_keys]
    flags = [_strict_bool(value) for value in correctness]
    if not ids or not (len(ids) == len(keys) == len(flags)):
        raise ValueError("G2分组字段为空或行数不一致")

    grouped: dict[str, list[int]] = defaultdict(list)
    for index, group_id in enumerate(ids):
        grouped[group_id].append(index)

    zero, mixed, complete, histogram = [], [], [], defaultdict(int)
    for group_id in sorted(grouped):
        indices = grouped[group_id]
        if len(indices) != group_size:
            raise ValueError(f"G2题目组{group_id}大小为{len(indices)}，预期{group_size}")
        group_keys = {keys[index] for index in indices}
        if len(group_keys) != 1 or not next(iter(group_keys)):
            raise ValueError(f"G2题目组{group_id}混用了不同或空question_key")
        count = sum(flags[index] for index in indices)
        record = {
            "question_group_id": group_id,
            "question_key": next(iter(group_keys)),
            "row_indices": tuple(indices),
            "correct_count": count,
            "group_size": group_size,
        }
        histogram[count] += 1
        if count == 0:
            zero.append(record)
        elif count == group_size:
            complete.append(record)
        else:
            mixed.append(record)
    return CorrectnessPartition(tuple(zero), tuple(mixed), tuple(complete),
                                dict(histogram), len(grouped), group_size)


def classify_rollout_batch(data: Any, group_size: int) -> CorrectnessPartition:
    """从Verl reward_extra_info落入的non_tensor字段构造K=0分组。"""
    required = ("uid", "question_key", "is_correct")
    missing = [name for name in required if name not in data.non_tensor_batch]
    if missing:
        raise ValueError(f"G2 rollout缺少显式正确性字段：{missing}")
    return classify_correctness_groups(
        _plain_list(data.non_tensor_batch["uid"]),
        _plain_list(data.non_tensor_batch["question_key"]),
        _plain_list(data.non_tensor_batch["is_correct"]),
        group_size,
    )


class G2ExplicitCorrectnessReward:
    """原奖励张量原样返回，另用同一数学判分器记录显式is_correct。"""

    def __init__(self, original: Any, tokenizer: Any,
                 judge: Callable[[str, Any], tuple[float, bool]] | None = None):
        self.original = original
        self.tokenizer = tokenizer
        self._judge = judge
        self._pending_score = None

    def pop_scored(self, data: Any) -> dict[str, list]:
        """训练器在old-log-prob前消费；身份不一致说明Reward/rollout发生错配。"""
        pending = self._pending_score
        self._pending_score = None
        if pending is None or pending[0] != id(data):
            raise RuntimeError("G2显式正确性结果没有与当前rollout一一对应")
        return pending[1]

    def _resolve_judge(self):
        if self._judge is not None:
            return self._judge
        from deepscaler.rewards.l2s_reward import deepscaler_reward_fn
        return lambda text, truth: deepscaler_reward_fn(
            solution_str=text, ground_truth=truth)

    def __call__(self, data: Any, return_dict: bool = False):
        if not return_dict:
            return self.original(data, return_dict=False)
        result = self.original(data, return_dict=True)
        reward_tensor = result["reward_tensor"]
        prompts, responses = data.batch["prompts"], data.batch["responses"]
        attention = data.batch["attention_mask"]
        prompt_width, response_width = prompts.shape[-1], responses.shape[-1]
        if len(prompts) != len(responses):
            raise ValueError("G2 reward的prompt/response行数不一致")
        judge = self._resolve_judge()
        flags, keys = [], []
        for index in range(len(responses)):
            prompt_mask = attention[index, :prompt_width].bool()
            response_mask = attention[index, -response_width:].bool()
            valid_prompt = prompts[index][prompt_mask].detach().cpu().tolist()
            valid_response = responses[index][response_mask].detach().cpu().tolist()
            if not valid_prompt:
                raise ValueError("G2显式判分不接受空prompt")
            full_text = self.tokenizer.decode(valid_prompt + valid_response)
            reward_model = data.non_tensor_batch["reward_model"][index]
            truth = reward_model["ground_truth"]
            explicit_score, is_correct = judge(full_text, truth)
            if not isinstance(is_correct, bool):
                raise ValueError("原数学判分器没有返回显式bool正确性")
            observed_score = float(reward_tensor[index].sum().detach().cpu())
            expected_score = max(float(explicit_score), 0.0)
            if not math.isclose(observed_score, expected_score, rel_tol=1e-6, abs_tol=1e-7):
                raise RuntimeError("G2显式正确性复判与原Reward张量不一致")
            flags.append(is_correct)
            # 历史库使用同一份chat-template渲染后的有效prompt token哈希。
            # 不能混用原始messages文本哈希，否则在线训练永远无法稳定匹配。
            original_key = data.non_tensor_batch.get("g2_original_question_key")
            keys.append(str(original_key[index]) if original_key is not None
                        else digest(valid_prompt))
        extras = dict(result.get("reward_extra_info", {}))
        if "is_correct" in extras or "question_key" in extras:
            raise ValueError("Reward extra info已占用G2正确性字段")
        extras.update({"is_correct": flags, "question_key": keys})
        self._pending_score = (id(data), extras)
        return {**result, "reward_extra_info": extras}
