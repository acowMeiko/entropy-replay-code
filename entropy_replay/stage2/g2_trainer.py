"""项目侧G2训练调度；阶段3生成/评分辅助数据，尚不施加辅助梯度。"""
from __future__ import annotations

from collections import defaultdict
import json
import os
from pathlib import Path
from typing import Any


def auxiliary_signals_disabled(g2_config: dict[str, Any]) -> bool:
    return (float(g2_config["suffix_grpo_weight"]) == 0.0
            and float(g2_config["prefix_nll_weight"]) == 0.0)


def _append_jsonl(path: Path, row: dict) -> None:
    """单driver追加；每行flush，异常中断仍保留已完成step。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _prepare_resume_safe_metrics(path: Path, run_dir: Path, resume: bool) -> None:
    """让G2专属指标与最后一个完整checkpoint保持同一恢复边界。"""
    if not resume:
        if path.exists():
            raise ValueError("新G2运行目录已有g2_guidance_metrics.jsonl")
        return
    latest = run_dir / "latest_checkpointed_iteration.txt"
    if not latest.is_file():
        raise ValueError("G2恢复运行缺少完整checkpoint标记")
    cutoff = int(latest.read_text(encoding="utf-8").strip())
    if not path.exists():
        if cutoff:
            raise ValueError("G2 checkpoint之前的专属指标缺失，不能安全恢复")
        return
    kept, steps = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        step = row.get("step")
        if not isinstance(step, int):
            raise ValueError("G2专属指标缺少整数step")
        if step <= cutoff:
            kept.append(row)
            steps.append(step)
    if steps != list(range(1, cutoff + 1)):
        raise ValueError("G2 checkpoint之前的专属指标不完整或重复，不能安全恢复")
    temporary = path.parent / f".{path.name}.resume.tmp"
    with temporary.open("x", encoding="utf-8", newline="\n") as stream:
        for row in kept:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True,
                                    allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def prefix_guided_trainer_class():
    """延迟导入GPU训练栈；main/G2 preflight导入本模块不会加载Torch或Ray。"""
    import numpy as np
    import torch
    from verl import DataProto
    from verl.trainer.ppo.ray_trainer import (
        AdvantageEstimator, RayPPOTrainer, compute_advantage, compute_response_mask,
    )
    from verl.utils.model import compute_position_id_with_mask

    from entropy_replay.stage2.g2_core import classify_correctness_groups
    from entropy_replay.stage2.g2_online import (
        PrefixHistoryIndex, assert_finite_metrics, guided_metrics,
        select_guided_questions, validate_guided_group_metadata,
    )

    class PrefixGuidedRayPPOTrainer(RayPPOTrainer):
        """在原old-log-prob前插入引导采样；无需复制或修改Verl fit。"""

        def __init__(self, *args, g2_config: dict[str, Any], history_pool_dir: str,
                     expected_stage_model: dict, expected_train_sha256: str, **kwargs):
            super().__init__(*args, **kwargs)
            self.g2_config = dict(g2_config)
            self._g2_disabled = auxiliary_signals_disabled(self.g2_config)
            self._g2_history = None
            self._g2_explicit_reward = None
            if not self._g2_disabled:
                self._g2_history = PrefixHistoryIndex(
                    history_pool_dir, expected_stage_model=expected_stage_model,
                    expected_train_sha256=expected_train_sha256)
                self._g2_explicit_reward = getattr(self.reward_fn, "original", None)
                if self._g2_explicit_reward is None or not hasattr(
                        self._g2_explicit_reward, "pop_scored"):
                    raise TypeError("G2 trainer必须使用G2ExplicitCorrectnessReward")
            self._g2_pending_guided = None
            self._g2_last_metrics: dict[str, float] = {}
            self._g2_metrics_path = (Path(self.config.trainer.default_local_dir)
                                     / "g2_guidance_metrics.jsonl")
            if not self._g2_disabled:
                _prepare_resume_safe_metrics(
                    self._g2_metrics_path,
                    Path(self.config.trainer.default_local_dir),
                    str(self.config.trainer.resume_mode) == "auto")

        def classify_original_rollouts(self, data, extras):
            return classify_correctness_groups(
                data.non_tensor_batch["uid"], extras["question_key"], extras["is_correct"],
                int(self.config.actor_rollout_ref.rollout.n))

        def init_workers(self):
            super().init_workers()
            if not self._g2_disabled:
                self._install_phase3_schedule()

        def _install_phase3_schedule(self):
            """显式评分后、任何参数更新前运行；异常不会被Reward fallback吞掉。"""
            original_log_prob = self.actor_rollout_wg.compute_log_prob
            original_update = self.actor_rollout_wg.update_actor

            def compute_log_prob(data, *args, **kwargs):
                if self._g2_pending_guided is not None:
                    raise RuntimeError("G2上一训练step的引导数据未被消费")
                extras = self._g2_explicit_reward.pop_scored(data)
                data.meta_info["g2_policy_version"] = int(self.global_steps)
                self._g2_pending_guided, self._g2_last_metrics = self._prepare_guided_rollouts(
                    data, extras, original_log_prob)
                return original_log_prob(data, *args, **kwargs)

            def update_actor(data, *args, **kwargs):
                if self._g2_pending_guided is None:
                    raise RuntimeError("G2在actor更新前没有完成阶段3引导调度")
                if data.meta_info.get("g2_policy_version") != int(self.global_steps):
                    raise RuntimeError("G2两类rollout与Actor更新的策略版本不一致")
                self._g2_pending_guided.update({
                    "global_step": int(self.global_steps),
                    "temperature": float(data.meta_info["temperature"]),
                })
                data.meta_info["g2_auxiliary"] = self._g2_pending_guided
                result = original_update(data, *args, **kwargs)
                stores = result.meta_info.setdefault("metrics", {})
                actor_metrics = {}
                for name, values in stores.items():
                    if not name.startswith("g2/"):
                        continue
                    numeric = np.asarray(values, dtype=float).reshape(-1)
                    actor_metrics[name] = float(numeric.mean())
                metrics = {**actor_metrics, **self._g2_last_metrics,
                           "g2/auxiliary_path_enabled": 1.0}
                assert_finite_metrics(metrics)
                for name, value in self._g2_last_metrics.items():
                    stores[name] = [float(value)]
                stores["g2/auxiliary_path_enabled"] = [1.0]
                _append_jsonl(self._g2_metrics_path, {
                    "step": int(self.global_steps), "policy_version": int(self.global_steps),
                    "metrics": metrics,
                })
                self._g2_pending_guided = None
                self._g2_last_metrics = {}
                return result

            self.actor_rollout_wg.compute_log_prob = compute_log_prob
            self.actor_rollout_wg.update_actor = update_actor

        @property
        def _guided_n(self):
            return int(self.g2_config.get("guided_rollout_n")
                       or self.config.actor_rollout_ref.rollout.n)

        def _prepare_guided_rollouts(self, original, extras, compute_log_prob_fn):
            partition = self.classify_original_rollouts(original, extras)
            metrics = partition.metrics()
            selections, skips = select_guided_questions(
                partition.zero_groups, self._g2_history,
                seed=int(self.g2_config["selection_seed"]), global_step=int(self.global_steps),
                limit=int(self.g2_config["max_guided_questions"]),
                response_budget=int(self.config.data.max_response_length),
                bucket_size=int(self.g2_config["guided_length_bucket_size"]),
            )
            unique_questions = int(skips["unique_questions"])
            metrics.update({
                "g2/history_match_rate": ((unique_questions - skips["missing_history"])
                                          / unique_questions if unique_questions else 0.0),
                "g2/actual_guided_questions": float(len(selections)),
                "g2/unique_zero_questions": float(unique_questions),
                "g2/duplicate_zero_questions": float(skips["duplicate_question"]),
                "g2/history_missing_questions": float(skips["missing_history"]),
                "g2/prefix_too_long_questions": float(skips["prefix_too_long"]),
                "g2/guidance_overflow_questions": float(skips["overflow"]),
            })
            if not selections:
                metrics.update(guided_metrics([], [], self._guided_n))
                metrics["g2/effective_suffix_groups"] = 0.0
                return {"suffix_batches": [], "prefix_targets": [],
                        "policy_version": int(self.global_steps)}, metrics

            by_bucket = defaultdict(list)
            for selection in selections:
                self._validate_source_identity(original, selection)
                by_bucket[selection.length_bucket].append(selection)

            guided_batches, all_flags, all_groups, effective_advantage_groups = [], [], [], 0
            for max_tokens in sorted(by_bucket, reverse=True):
                generated = self._generate_bucket(original, by_bucket[max_tokens], max_tokens)
                result = self._g2_explicit_reward(generated, return_dict=True)
                guided_extras = self._g2_explicit_reward.pop_scored(generated)
                generated.batch["token_level_scores"] = result["reward_tensor"]
                generated.batch["token_level_rewards"] = result["reward_tensor"]
                generated.non_tensor_batch.update({
                    name: np.asarray(values, dtype=object) for name, values in guided_extras.items()
                })
                generated.batch["response_mask"] = compute_response_mask(generated)
                validate_guided_group_metadata(
                    generated.non_tensor_batch["question_key"],
                    generated.non_tensor_batch["g2_prefix_hash"],
                    generated.non_tensor_batch["uid"], self._guided_n)
                log_prob = compute_log_prob_fn(generated)
                if "entropys" in log_prob.batch:
                    log_prob.batch.pop("entropys")
                generated = generated.union(log_prob)
                if (generated.batch["old_log_probs"].shape
                        != generated.batch["response_mask"].shape):
                    raise RuntimeError("G2引导Old Log Probability与Suffix mask形状不一致")
                generated = compute_advantage(
                    generated, adv_estimator=AdvantageEstimator.GRPO,
                    gamma=self.config.algorithm.gamma, lam=self.config.algorithm.lam,
                    num_repeat=self._guided_n,
                    norm_adv_by_std_in_grpo=self.config.algorithm.get(
                        "norm_adv_by_std_in_grpo", True), config=self.config.algorithm)
                for group in sorted(set(map(str, generated.non_tensor_batch["uid"]))):
                    rows = np.asarray([str(value) == group
                                       for value in generated.non_tensor_batch["uid"]])
                    row_tensor = torch.from_numpy(rows)
                    active = generated.batch["response_mask"][row_tensor].bool()
                    advantages = generated.batch["advantages"][row_tensor]
                    if bool(torch.any(torch.abs(advantages[active]) > float(
                            self.g2_config["effective_advantage_epsilon"]))):
                        effective_advantage_groups += 1
                if generated.batch["response_mask"].shape != generated.batch["responses"].shape:
                    raise RuntimeError("G2 Suffix策略mask形状错误")
                generated.meta_info.update({
                    "g2_policy_version": int(self.global_steps),
                    "g2_max_new_tokens": int(max_tokens),
                })
                guided_batches.append(generated)
                all_flags.extend(bool(value) for value in guided_extras["is_correct"])
                all_groups.extend(str(value) for value in generated.non_tensor_batch["uid"])

            metrics.update(guided_metrics(all_flags, all_groups, self._guided_n))
            metrics["g2/effective_suffix_groups"] = float(effective_advantage_groups)
            metrics["g2/guided_rollout_rows"] = float(len(all_flags))
            metrics["g2/guided_length_buckets"] = float(len(by_bucket))
            metrics["g2/guided_response_tokens_mean"] = float(sum(
                int(batch.batch["response_mask"].sum().item()) for batch in guided_batches
            ) / max(1, len(all_flags)))
            successful = {group.removeprefix(f"g2:{self.global_steps}:")
                          for group, flag in zip(all_groups, all_flags) if flag}
            prefix_targets = self._prefix_targets(original, selections, successful)
            if len(prefix_targets) != int(metrics["g2/prefix_nll_questions"]):
                raise RuntimeError("G2 Prefix NLL题目去重或正确性映射错误")
            return {
                "suffix_batches": guided_batches,
                "prefix_targets": prefix_targets,
                "policy_version": int(self.global_steps),
            }, metrics

        def _prefix_targets(self, original, selections, successful):
            prompt_width = original.batch["prompts"].shape[-1]
            targets = []
            for item in selections:
                if item.question_key not in successful:
                    continue
                row = item.source_row
                mask = original.batch["attention_mask"][row, :prompt_width].bool()
                prompt = original.batch["prompts"][row][mask].detach().cpu().tolist()
                prefix = list(item.history["prefix_token_ids"])
                if not prompt or not prefix:
                    raise RuntimeError("G2 Prefix NLL不接受空Prompt或空Prefix")
                targets.append({
                    "question_key": item.question_key,
                    "prompt_token_ids": prompt,
                    "response_token_ids": prefix,
                    "pad_token_id": int(self.tokenizer.pad_token_id),
                })
            if len({row["question_key"] for row in targets}) != len(targets):
                raise RuntimeError("G2同一道题在同一step重复计算Prefix NLL")
            return targets

        def _validate_source_identity(self, original, selection):
            from entropy_replay.fingerprint import digest
            row = selection.source_row
            prompt_width = original.batch["prompts"].shape[-1]
            mask = original.batch["attention_mask"][row, :prompt_width].bool()
            prompt_ids = original.batch["prompts"][row][mask].detach().cpu().tolist()
            if digest(prompt_ids) != selection.question_key:
                raise RuntimeError(
                    f"step={self.global_steps} question_key={selection.question_key} "
                    "stage=history_match error_type=prompt_hash_mismatch")
            index = original.non_tensor_batch.get("index")
            source_index = selection.history.get("source_index")
            if index is not None and source_index is not None and str(source_index) != str(index[row]):
                raise RuntimeError(
                    f"step={self.global_steps} question_key={selection.question_key} "
                    "stage=history_match error_type=question_id_mismatch")

        def _generate_bucket(self, original, selections, max_tokens):
            from entropy_replay.fingerprint import digest
            prompt_width = original.batch["prompts"].shape[-1]
            combined, source_rows = [], []
            for item in selections:
                row = item.source_row
                mask = original.batch["attention_mask"][row, :prompt_width].bool()
                prompt = original.batch["prompts"][row][mask].detach().cpu().tolist()
                prefix = list(item.history["prefix_token_ids"])
                if len(prefix) + max_tokens > int(self.config.data.max_response_length):
                    raise RuntimeError("G2 Prefix+Suffix超过Stage2 response预算")
                combined.append(prompt + prefix)
                source_rows.append(row)
            width = max(map(len, combined))
            pad_id = int(self.tokenizer.pad_token_id)
            input_ids = torch.full((len(combined), width), pad_id, dtype=torch.long)
            attention = torch.zeros((len(combined), width), dtype=torch.long)
            for index, values in enumerate(combined):
                input_ids[index, -len(values):] = torch.tensor(values, dtype=torch.long)
                attention[index, -len(values):] = 1
            position = compute_position_id_with_mask(attention)
            excluded = {"is_correct", "question_key", "question_group_id",
                        "response_token_length", "observed_eos", "at_response_limit",
                        "possibly_truncated", "training_observation_step"}
            non_tensors = {
                name: np.asarray([values[row] for row in source_rows], dtype=object)
                for name, values in original.non_tensor_batch.items() if name not in excluded
            }
            non_tensors.update({
                "raw_prompt_ids": np.asarray(combined, dtype=object),
                "g2_original_question_key": np.asarray(
                    [item.question_key for item in selections], dtype=object),
                "g2_prefix_hash": np.asarray(
                    [digest(item.history["prefix_token_ids"]) for item in selections], dtype=object),
                "g2_prefix_token_count": np.asarray(
                    [len(item.history["prefix_token_ids"]) for item in selections], dtype=object),
                "uid": np.asarray([
                    f"g2:{self.global_steps}:{item.question_key}" for item in selections
                ], dtype=object),
            })
            prompts = DataProto.from_dict(
                tensors={"input_ids": input_ids, "attention_mask": attention,
                         "position_ids": position}, non_tensors=non_tensors,
                meta_info={"global_steps": int(self.global_steps),
                           "g2_max_new_tokens": int(max_tokens)})
            prompts = prompts.repeat(self._guided_n, interleave=True)
            output = self.actor_rollout_wg.generate_sequences(prompts)
            output.meta_info.pop("timing", None)
            if int(output.meta_info.get("g2_policy_version", -1)) != int(self.global_steps):
                raise RuntimeError("G2引导Rollout返回了错误的策略step标记")
            if output.batch["responses"].shape[-1] != max_tokens:
                raise RuntimeError(
                    f"G2 worker未执行长度桶：{output.batch['responses'].shape[-1]} != {max_tokens}")
            return output

        def fit(self):
            return super().fit()

    PrefixGuidedRayPPOTrainer.__name__ = "PrefixGuidedRayPPOTrainer"
    return PrefixGuidedRayPPOTrainer
