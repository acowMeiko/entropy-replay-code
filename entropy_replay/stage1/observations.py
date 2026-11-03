"""Stage1 的只读训练观察器。

本模块只读取原 Stage1 已经产生的奖励、旧策略熵和优化 batch。它不替换奖励、
不修改优势，也不参与反向传播。所有大对象只在单个训练 step 内暂存。
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
import numbers
import os
from pathlib import Path
import shutil
import statistics

from entropy_replay.fingerprint import question_key


ROLLOUT_FIELDS = (
    "step", "question_key", "question_group_id", "sample_id", "response_hash",
    "is_correct", "format_valid", "raw_score", "stage1_shaped_reward",
    "response_token_length", "observed_eos", "at_response_limit",
    "possibly_truncated", "response_entropy_mean", "prefix_16_hash",
    "prefix_32_hash",
)


def _token_hash(token_ids) -> str:
    payload = json.dumps([int(value) for value in token_ids], separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _linear_quantile(values, q: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise ValueError("不能计算空集合分位数")
    position = (len(ordered) - 1) * q
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def _mean(values) -> float:
    return float(statistics.mean(values))


def _std(values) -> float:
    return float(statistics.pstdev(values))


def aggregate_stage1_metrics(rows, advantages, entropy_metrics, group_size):
    """从逐回答事实计算 Stage1 标量；空条件子集不伪造为零。"""
    if not rows or len(rows) != len(advantages):
        raise ValueError("Stage1 指标行数与优势行数不一致")
    lengths = [int(row["response_token_length"]) for row in rows]
    correct = [bool(row["is_correct"]) for row in rows]
    raw_scores = [float(row["raw_score"]) for row in rows]
    shaped = [float(row["stage1_shaped_reward"]) for row in rows]
    metrics = {
        "stage1/response_length_mean": _mean(lengths),
        "stage1/response_length_median": float(statistics.median(lengths)),
        "stage1/response_length_p10": _linear_quantile(lengths, .10),
        "stage1/response_length_p90": _linear_quantile(lengths, .90),
        "stage1/at_response_limit_ratio": _mean([row["at_response_limit"] for row in rows]),
        "stage1/observed_eos_ratio": _mean([row["observed_eos"] for row in rows]),
        "stage1/raw_accuracy": _mean(correct),
        "stage1/format_valid_ratio": _mean([row["format_valid"] for row in rows]),
        "stage1/raw_score_mean": _mean(raw_scores),
        "stage1/raw_score_std": _std(raw_scores),
        "stage1/shaped_reward_mean": _mean(shaped),
        "stage1/shaped_reward_std": _std(shaped),
        "stage1/advantage_mean": _mean(advantages),
        "stage1/advantage_std": _std(advantages),
        "stage1/reward_mean": _mean(shaped),
        "stage1/reward_std": _std(shaped),
        **{name: float(value) for name, value in entropy_metrics.items()},
    }
    correct_lengths = [length for length, flag in zip(lengths, correct) if flag]
    incorrect_lengths = [length for length, flag in zip(lengths, correct) if not flag]
    correct_rewards = [reward for reward, flag in zip(shaped, correct) if flag]
    incorrect_rewards = [reward for reward, flag in zip(shaped, correct) if not flag]
    if correct_lengths:
        metrics["stage1/correct_response_length_mean"] = _mean(correct_lengths)
        metrics["stage1/correct_shaped_reward_mean"] = _mean(correct_rewards)
    if incorrect_lengths:
        metrics["stage1/incorrect_response_length_mean"] = _mean(incorrect_lengths)
        metrics["stage1/incorrect_shaped_reward_mean"] = _mean(incorrect_rewards)

    groups = defaultdict(list)
    for row in rows:
        groups[str(row["question_group_id"])].append(row)
    if not groups or any(len(group) != group_size for group in groups.values()):
        sizes = sorted({len(group) for group in groups.values()})
        raise ValueError(f"Stage1 GRPO 组大小错误：期望 {group_size}，实际 {sizes}")
    counts, variances = [], []
    for group in groups.values():
        counts.append(sum(bool(row["is_correct"]) for row in group))
        variances.append(statistics.pvariance(
            float(row["stage1_shaped_reward"]) for row in group))
    metrics.update({
        **{f"stage1/correct_{count}_of_{group_size}_group_ratio":
           counts.count(count) / len(counts) for count in range(group_size + 1)},
        "stage1/all_wrong_group_ratio": counts.count(0) / len(counts),
        "stage1/mixed_group_ratio": sum(0 < count < group_size for count in counts) / len(counts),
        "stage1/all_correct_group_ratio": counts.count(group_size) / len(counts),
        "stage1/zero_variance_group_ratio": sum(value == 0 for value in variances) / len(variances),
        "stage1/group_reward_variance_mean": _mean(variances),
    })
    if any(not math.isfinite(value) for value in metrics.values()):
        raise ValueError("Stage1 聚合指标包含 NaN/Inf")
    return metrics


def _atomic_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _write_new_jsonl(path, rows):
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Stage1 rollout 已存在，拒绝覆盖：{path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class Stage1ObservedReward:
    """调用原奖励一次并原样返回张量，只追加可序列化观察字段。"""

    def __init__(self, original, tokenizer, eos_ids, first_step, total_steps,
                 save_freq, observation_config, store):
        self.original = original
        self.tokenizer = tokenizer
        self.eos_ids = {int(value) for value in eos_ids if value is not None}
        self.next_step = int(first_step)
        self.total_steps = int(total_steps)
        self.save_freq = int(save_freq)
        self.config = dict(observation_config)
        self.store = store

    def _full_payload(self, step):
        return ((self.config["full_payload_first_step"] and step == 1)
                or (self.config["full_payload_checkpoint_steps"] and step % self.save_freq == 0)
                or (self.config["full_payload_final_step"] and step == self.total_steps))

    def __call__(self, data, return_dict=False):
        import torch
        from deepscaler.rewards.l2s_reward import (
            THOUGHT_DELIMITER_END, THOUGHT_DELIMITER_START,
        )
        from deepscaler.rewards.math_utils.utils import extract_answer

        result = self.original(data, return_dict=True)
        reward_tensor = result["reward_tensor"]
        response = data.batch["responses"]
        prompts = data.batch["prompts"]
        prompt_width, response_width = prompts.shape[-1], response.shape[-1]
        attention = data.batch["attention_mask"]
        response_mask = attention[:, -response_width:].bool()
        response_lengths = response_mask.sum(-1).detach().cpu().tolist()
        shaped_rewards = reward_tensor.sum(-1).detach().cpu().tolist()
        uids = data.non_tensor_batch.get("uid")
        if uids is None or len(uids) != len(response_lengths):
            raise ValueError("Stage1 缺少原训练器生成的题目组 uid")
        if any(int(length) <= 0 for length in response_lengths):
            raise ValueError("Stage1 产生了空 response")
        if not torch.isfinite(reward_tensor).all():
            raise ValueError("Stage1 原奖励包含 NaN/Inf")

        step = self.next_step
        full_payload = self._full_payload(step)
        records = []
        for index, (length, shaped, uid) in enumerate(zip(response_lengths, shaped_rewards, uids)):
            length = int(length)
            valid_response = response[index, :length].detach().cpu().tolist()
            prompt_mask = attention[index, :prompt_width].bool()
            valid_prompt = prompts[index][prompt_mask].detach().cpu().tolist()
            full_sequence = self.tokenizer.decode(valid_prompt + valid_response)
            after_think = (full_sequence.split(THOUGHT_DELIMITER_END, 1)[1]
                           if THOUGHT_DELIMITER_END in full_sequence else "")
            format_valid = (THOUGHT_DELIMITER_START in full_sequence
                            and THOUGHT_DELIMITER_END in full_sequence
                            and extract_answer(after_think) is not None)
            is_correct = float(shaped) > 0
            if float(shaped) < 0:
                raise ValueError("当前 Stage1 奖励协议不允许负 shaped reward")
            response_hash = _token_hash(valid_response)
            record = {
                "step": step,
                "question_key": question_key(self.tokenizer.decode(valid_prompt)),
                "question_group_id": str(uid),
                "response_hash": response_hash,
                "is_correct": bool(is_correct),
                "format_valid": bool(format_valid),
                "raw_score": 1.0 if is_correct else -1.0,
                "stage1_shaped_reward": float(shaped),
                "response_token_length": length,
                "observed_eos": any(int(token) in self.eos_ids for token in valid_response),
                "at_response_limit": length == response_width,
                "possibly_truncated": length == response_width and not any(
                    int(token) in self.eos_ids for token in valid_response),
                "prefix_16_hash": _token_hash(valid_response[:16]),
                "prefix_32_hash": _token_hash(valid_response[:32]),
                "training_observation_step": step,
            }
            if full_payload:
                record.update({
                    "prompt_token_ids": valid_prompt,
                    "response_token_ids": valid_response,
                    "response_text": self.tokenizer.decode(valid_response),
                })
            records.append(record)

        grouped = defaultdict(list)
        for index, record in enumerate(records):
            grouped[record["question_group_id"]].append((record["response_hash"], index))
        for members in grouped.values():
            for sample_id, (_, index) in enumerate(sorted(members)):
                records[index]["sample_id"] = sample_id

        self.store.capture_reward(records)
        self.next_step += 1
        # reward_extra_info 也保持原样；观察字段不进入训练 batch 或 Actor RPC。
        observed = {**result, "reward_tensor": reward_tensor}
        return observed if return_dict else reward_tensor


class Stage1ObservationStore:
    """把同一步奖励元数据、熵和最终 logger 指标汇合为唯一事实源。"""

    def __init__(self, run_dir, observation_config, group_size, rows_per_step,
                 total_steps, resume=False):
        self.run_dir = Path(run_dir)
        self.config = dict(observation_config)
        self.group_size = int(group_size)
        self.rows_per_step = int(rows_per_step)
        self.total_steps = int(total_steps)
        self.rollout_dir = self.run_dir / "online_rollouts"
        self.metrics_path = self.run_dir / "training_metrics.jsonl"
        self.pending_reward = None
        self.pending_entropy = None
        self.committed = {}
        self.metric_rows = {}
        self._prepare(resume)

    def _prepare(self, resume):
        cutoff = 0
        latest = self.run_dir / "latest_checkpointed_iteration.txt"
        if resume:
            cutoff = int(latest.read_text(encoding="utf-8").strip())
        if self.metrics_path.exists():
            existing = [json.loads(line) for line in self.metrics_path.read_text(
                encoding="utf-8").splitlines() if line]
            for row in existing:
                if row["step"] <= cutoff:
                    self.metric_rows[int(row["step"])] = row
            if not resume and existing:
                raise ValueError("新 Stage1 运行目录已有 training_metrics.jsonl")
        if resume and sorted(self.metric_rows) != list(range(1, cutoff + 1)):
            raise ValueError("checkpoint 之前的 Stage1 training_metrics 不完整，不能安全恢复")
        if resume:
            _atomic_jsonl(self.metrics_path,
                          [self.metric_rows[step] for step in sorted(self.metric_rows)])
        self.rollout_dir.mkdir(parents=True, exist_ok=True)
        if resume:
            missing = [step for step in range(1, cutoff + 1)
                       if not (self.rollout_dir / f"{step}.jsonl").is_file()]
            if missing:
                raise ValueError(f"checkpoint 之前的 Stage1 rollout 缺失：{missing[:8]}")
            stale = [path for path in self.rollout_dir.glob("*.jsonl")
                     if path.stem.isdigit() and int(path.stem) > cutoff]
            if stale:
                tracking = self.run_dir / "tracking.json"
                attempt = json.loads(tracking.read_text(encoding="utf-8")).get("attempt", 1)
                archive = self.run_dir / "observation_orphans" / f"attempt_{attempt}"
                suffix = 1
                while archive.exists():
                    archive = (self.run_dir / "observation_orphans"
                               / f"attempt_{attempt}_resume_{suffix}")
                    suffix += 1
                archive.mkdir(parents=True, exist_ok=False)
                for path in stale:
                    shutil.move(str(path), archive / path.name)

    def capture_reward(self, records):
        if self.pending_reward is not None:
            raise RuntimeError("上一 Stage1 step 的奖励观察尚未消费")
        if len(records) != self.rows_per_step:
            raise ValueError(
                f"Stage1 奖励观察行数错误：{len(records)} != {self.rows_per_step}")
        self.pending_reward = records

    def capture_entropy(self, data, result):
        if self.pending_entropy is not None:
            raise RuntimeError("上一 Stage1 step 的熵尚未消费")
        import torch
        entropy = result.batch["entropys"].detach().float()
        mask = data.batch["response_mask"].bool()
        if entropy.shape != mask.shape or (mask.sum(-1) == 0).any() or not torch.isfinite(entropy[mask]).all():
            raise ValueError("Stage1 entropy 与 response mask 不对齐")
        counts = mask.sum(-1)
        valid = torch.where(mask, entropy, 0.)
        per_response = (valid.sum(-1) / counts).cpu().tolist()
        metrics = {
            "stage1/entropy_token_mean": float(valid.sum() / counts.sum()),
            "stage1/entropy_response_mean": float((valid.sum(-1) / counts).mean()),
        }
        bins = self.config["entropy_position_bins"]
        for start, end in bins:
            left = int(start) - 1
            right = entropy.shape[1] if end is None else min(int(end), entropy.shape[1])
            label = f"{start}_{end}" if end is not None else f"{start}_plus"
            bucket_mask = mask[:, left:right]
            if right > left and bucket_mask.any():
                metrics[f"stage1/entropy_position_{label}_mean"] = float(
                    entropy[:, left:right][bucket_mask].mean())
        self.pending_entropy = {"per_response": per_response, "metrics": metrics}
        return result

    def prepare_update(self, data):
        if self.pending_entropy is None:
            raise RuntimeError("Stage1 update 前没有对应的熵观察")
        if self.pending_reward is None:
            raise RuntimeError("Stage1 update 前没有对应的奖励观察")
        steps = {int(row["step"]) for row in self.pending_reward}
        if len(steps) != 1:
            raise ValueError(f"一个 Stage1 batch 出现多个 step：{sorted(steps)}")
        step = steps.pop()
        if len(data) != self.rows_per_step:
            raise ValueError(f"Stage1 step {step} 行数错误：{len(data)} != {self.rows_per_step}")
        response_mask = data.batch["response_mask"].bool()
        advantages_tensor = data.batch["advantages"].detach().float()
        counts = response_mask.sum(-1)
        advantages = ((advantages_tensor * response_mask).sum(-1) / counts).cpu().tolist()
        per_response = self.pending_entropy["per_response"]
        if len(per_response) != len(data) or len(self.pending_reward) != len(data):
            raise ValueError("Stage1 奖励/熵/训练 batch 行数不一致")
        observed_uids = [str(value) for value in data.non_tensor_batch["uid"]]
        recorded_uids = [str(row["question_group_id"]) for row in self.pending_reward]
        if observed_uids != recorded_uids:
            raise ValueError("Stage1 奖励记录与 Actor batch 顺序不一致")
        rows = []
        for index in range(len(data)):
            row = dict(self.pending_reward[index])
            row["response_entropy_mean"] = float(per_response[index])
            rows.append(row)
        metrics = aggregate_stage1_metrics(
            rows, advantages, self.pending_entropy["metrics"], self.group_size)
        return {"step": step, "rows": rows, "metrics": metrics,
                "response_tokens": sum(row["response_token_length"] for row in rows)}

    def commit_update(self, prepared):
        step = int(prepared["step"])
        if step in self.committed or step in self.metric_rows:
            raise ValueError(f"Stage1 step {step} 被重复提交")
        _write_new_jsonl(self.rollout_dir / f"{step}.jsonl", prepared["rows"])
        self.committed[step] = prepared
        self.pending_reward = None
        self.pending_entropy = None

    def enrich_and_record(self, data, step):
        if int(step) <= 0:
            return data
        step = int(step)
        if step not in self.committed:
            raise RuntimeError(f"Stage1 logger 找不到 step {step} 的观察结果")
        result = dict(data)
        result.update(self.committed[step]["metrics"])
        aliases = {
            "actor/clip_fraction": "actor/pg_clipfrac",
            "actor/learning_rate": "actor/lr",
            "timing_s/rollout": "timing_s/gen",
            "timing_s/policy_update": "timing_s/update_actor",
        }
        missing = [source for source in aliases.values() if source not in result]
        required = ["actor/pg_loss", "actor/entropy", "actor/grad_norm",
                    "timing_s/step", "perf/max_memory_allocated_gb",
                    "perf/max_memory_reserved_gb"]
        missing += [name for name in required if name not in result]
        if missing:
            raise ValueError(f"Stage1 原生优化/成本指标缺失：{sorted(set(missing))}")
        for target, source in aliases.items():
            result[target] = result[source]
        rollout_seconds = float(result["timing_s/rollout"])
        if rollout_seconds <= 0:
            raise ValueError("Stage1 rollout 时间必须为正")
        result["perf/response_tokens_per_second"] = (
            self.committed[step]["response_tokens"] / rollout_seconds)
        scalars = {}
        for key, value in result.items():
            if isinstance(value, numbers.Real) and not isinstance(value, bool):
                value = float(value)
                if not math.isfinite(value):
                    raise ValueError(f"Stage1 最终指标非有限：{key}")
                scalars[str(key)] = value
        row = {"step": step, "metrics": scalars}
        self.metric_rows[step] = row
        _atomic_jsonl(self.metrics_path,
                      [self.metric_rows[index] for index in sorted(self.metric_rows)])
        del self.committed[step]
        return result

    def verify_complete(self):
        expected = list(range(1, self.total_steps + 1))
        if sorted(self.metric_rows) != expected:
            raise ValueError("Stage1 training_metrics 没有覆盖所有完整训练步")
        for step in expected:
            path = self.rollout_dir / f"{step}.jsonl"
            if not path.is_file():
                raise ValueError(f"Stage1 rollout 缺失：{path}")
            count = sum(1 for line in path.open(encoding="utf-8") if line.strip())
            if count != self.rows_per_step:
                raise ValueError(f"Stage1 rollout 行数错误：{path} ({count})")


def attach_stage1_observer(worker_group, store):
    """在原 worker-group RPC 外层读取返回值，不替换任何 worker。"""
    original_compute = worker_group.compute_log_prob
    original_update = worker_group.update_actor

    def compute(data, *args, **kwargs):
        result = original_compute(data, *args, **kwargs)
        return store.capture_entropy(data, result)

    def update(data, *args, **kwargs):
        prepared = store.prepare_update(data)
        result = original_update(data, *args, **kwargs)
        store.commit_update(prepared)
        return result

    worker_group.compute_log_prob = compute
    worker_group.update_actor = update


def observed_tracking_class(original, store):
    """产生仅供当前 Stage1 TaskRunner 使用的 Tracking 子类。"""
    class Stage1Tracking(original):
        def log(self, data, step, backend=None):
            enriched = store.enrich_and_record(data, step)
            return super().log(enriched, step, backend=backend)

    Stage1Tracking.__name__ = "Stage1ObservedTracking"
    return Stage1Tracking
