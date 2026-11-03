"""G2三Loss同优化器更新；辅助数据每个全局step只消费一次。"""
from __future__ import annotations

from contextlib import contextmanager
import math
import time

import numpy as np
import torch
from verl.trainer.ppo.core_algos import compute_policy_loss
from verl.utils.device import get_device_id
from verl.utils.py_functional import append_to_dict
from verl.workers.actor.dp_actor import DataParallelPPOActor

from entropy_replay.losses import replay_microbatch, response_nll
from entropy_replay.stage2.g2_online import fixed_budget_contribution


def _finite_scalar(value, name: str):
    if not bool(torch.isfinite(value)):
        raise FloatingPointError(f"G2 {name}出现NaN/Inf")


def _local_gradient_square(parameters) -> torch.Tensor:
    result = None
    for parameter in parameters:
        if parameter.grad is None:
            continue
        value = parameter.grad.detach().float().square().sum()
        result = value if result is None else result + value
    if result is None:
        device = get_device_id()
        result = torch.zeros((), device=device, dtype=torch.float32)
    return result


def _global_norm_from_square(square: torch.Tensor) -> float:
    value = square.detach().double()
    if torch.distributed.is_initialized():
        torch.distributed.all_reduce(value, op=torch.distributed.ReduceOp.SUM)
    return float(value.sqrt().cpu())


@contextmanager
def _branch_gradient_probe(parameters):
    """用参数hook测当前分支梯度，不复制1.5B模型的已有梯度。"""
    parameters = [parameter for parameter in parameters if parameter.requires_grad]
    if parameters:
        square = torch.zeros((), device=parameters[0].device, dtype=torch.float64)
    else:
        square = torch.zeros((), device=get_device_id(), dtype=torch.float64)
    handles = []

    def capture(gradient):
        square.add_(gradient.detach().double().square().sum())
        return gradient

    for parameter in parameters:
        handles.append(parameter.register_hook(capture))
    try:
        yield square
    finally:
        for handle in handles:
            handle.remove()


class PrefixGuidedActor(DataParallelPPOActor):
    """保留标准PPO循环，仅在首个optimizer边界追加一次辅助反向传播。"""

    def configure_g2(self, config: dict):
        if self.config.policy_loss.loss_mode != "vanilla":
            raise ValueError("G2 Suffix GRPO当前只与标准vanilla PPO clipping语义一致")
        if int(self.config.ppo_epochs) != 1:
            raise ValueError("G2辅助样本每个全局step只消费一次，因此当前只支持ppo_epochs=1")
        self.g2_config = dict(config)
        self._g2_active = False
        self._g2_applied = False
        self._g2_auxiliary = None
        self._g2_metrics = {}
        self._g2_optimizer_steps = 0
        self._g2_injection_optimizer_step = 0

    def update_policy(self, data):
        auxiliary = data.meta_info.pop("g2_auxiliary", None)
        if auxiliary is None:
            return super().update_policy(data)
        if self._g2_active:
            raise RuntimeError("G2辅助更新发生嵌套")
        if int(auxiliary["policy_version"]) != int(auxiliary["global_step"]):
            raise RuntimeError("G2辅助数据策略版本标记不一致")
        self._g2_auxiliary = auxiliary
        self._g2_applied = False
        self._g2_active = True
        self._g2_metrics = {}
        self._g2_optimizer_steps = 0
        self._g2_injection_optimizer_step = 0
        try:
            metrics = super().update_policy(data)
            if not self._g2_applied:
                raise RuntimeError("G2辅助Loss没有进入任何optimizer step")
        finally:
            self._g2_active = False
            self._g2_auxiliary = None
        self._g2_metrics.update({
            "optimizer_steps_total": float(self._g2_optimizer_steps),
            "auxiliary_injection_optimizer_step": float(self._g2_injection_optimizer_step),
        })
        for name, value in self._g2_metrics.items():
            append_to_dict(metrics, {f"g2/{name}": value})
        return metrics

    def _optimizer_step(self):
        if self._g2_active:
            self._g2_optimizer_steps += 1
        if self._g2_active and not self._g2_applied:
            self._g2_injection_optimizer_step = self._g2_optimizer_steps
            self._apply_g2_auxiliary()
            self._g2_applied = True
        return super()._optimizer_step()

    def _apply_g2_auxiliary(self):
        started = time.perf_counter()
        payload = self._g2_auxiliary
        denominator = int(self.g2_config["auxiliary_normalization_budget"])
        suffix_weight = float(self.g2_config["suffix_grpo_weight"])
        prefix_weight = float(self.g2_config["prefix_nll_weight"])
        epsilon = float(self.g2_config["effective_advantage_epsilon"])
        parameters = list(self.actor_module.parameters())
        standard_square = _local_gradient_square(parameters)
        standard_grad_norm = _global_norm_from_square(standard_square)

        suffix_loss_value = 0.0
        suffix_groups = 0
        with _branch_gradient_probe(parameters) as suffix_square:
            if suffix_weight > 0:
                suffix_loss_value, suffix_groups = self._backward_suffix(
                    payload["suffix_batches"], denominator, suffix_weight,
                    float(payload["temperature"]), epsilon)
        suffix_grad_norm = _global_norm_from_square(suffix_square)
        after_suffix_grad_norm = _global_norm_from_square(_local_gradient_square(parameters))

        prefix_loss_value = 0.0
        prefix_questions = 0
        with _branch_gradient_probe(parameters) as prefix_square:
            if prefix_weight > 0:
                prefix_loss_value, prefix_questions = self._backward_prefix(
                    payload["prefix_targets"], denominator, prefix_weight)
        prefix_grad_norm = _global_norm_from_square(prefix_square)

        combined_square = _local_gradient_square(parameters)
        combined_grad_norm = _global_norm_from_square(combined_square)
        values = (standard_grad_norm, suffix_loss_value, suffix_grad_norm,
                  prefix_loss_value, prefix_grad_norm, combined_grad_norm)
        if any(not math.isfinite(value) for value in values):
            raise FloatingPointError("G2 Loss或梯度范数出现NaN/Inf")
        # 非零Advantage仍可能全部落入合法PPO clipping平坦区；记录而不误报实现错误。
        if prefix_questions and prefix_weight > 0 and prefix_grad_norm == 0:
            raise RuntimeError("G2 Prefix NLL有目标但没有产生梯度")
        suffix_gradient_nonzero = suffix_grad_norm > 0
        prefix_gradient_nonzero = prefix_grad_norm > 0
        effective_auxiliary_update = suffix_gradient_nonzero or prefix_gradient_nonzero
        self._g2_metrics = {
            "auxiliary_gradient_enabled": float(effective_auxiliary_update),
            "effective_auxiliary_update": float(effective_auxiliary_update),
            "standard_grad_norm_before_aux": standard_grad_norm,
            "suffix_loss_unweighted": suffix_loss_value,
            "suffix_loss_weighted": suffix_loss_value * suffix_weight,
            "suffix_backward_signal_norm_weighted": suffix_grad_norm,
            "accumulated_grad_norm_after_suffix": after_suffix_grad_norm,
            "suffix_groups_applied": float(suffix_groups),
            "suffix_gradient_nonzero": float(suffix_gradient_nonzero),
            "prefix_nll_unweighted": prefix_loss_value,
            "prefix_nll_weighted": prefix_loss_value * prefix_weight,
            "prefix_backward_signal_norm_weighted": prefix_grad_norm,
            "prefix_questions_applied": float(prefix_questions),
            "prefix_gradient_nonzero": float(prefix_gradient_nonzero),
            "combined_grad_norm_before_clip": combined_grad_norm,
            "auxiliary_injection_calls": 1.0,
            "auxiliary_injected_optimizer_steps": float(effective_auxiliary_update),
            "auxiliary_seconds": time.perf_counter() - started,
            "suffix_tokens": float(sum(int(batch.batch["response_mask"].sum().item())
                                       for batch in payload["suffix_batches"])),
            "prefix_tokens": float(sum(len(row["response_token_ids"])
                                       for row in payload["prefix_targets"])),
        }

    def _backward_suffix(self, batches, denominator, weight, temperature, epsilon):
        total_value, groups = 0.0, 0
        clip_ratio = self.config.clip_ratio
        clip_low = self.config.clip_ratio_low if self.config.clip_ratio_low is not None else clip_ratio
        clip_high = self.config.clip_ratio_high if self.config.clip_ratio_high is not None else clip_ratio
        clip_c = self.config.get("clip_ratio_c", 3.0)
        micro_size = max(1, int(self.config.ppo_micro_batch_size_per_gpu))
        for batch in batches:
            identities = np.asarray(batch.non_tensor_batch["uid"], dtype=object)
            for group in sorted(set(map(str, identities))):
                indices = np.flatnonzero(np.asarray([str(value) == group for value in identities]))
                grouped = batch.select_idxs(indices)
                mask = grouped.batch["response_mask"].bool()
                advantage = grouped.batch["advantages"]
                if not bool(torch.any(torch.abs(advantage[mask]) > epsilon)):
                    continue
                group_size = len(grouped)
                group_value = 0.0
                for start in range(0, group_size, micro_size):
                    part = grouped.slice(start, min(start + micro_size, group_size))
                    micro = {name: tensor.to(get_device_id()) for name, tensor in part.batch.items()
                             if name in {"responses", "response_mask", "input_ids", "attention_mask",
                                         "position_ids", "old_log_probs", "advantages"}}
                    _, log_prob = self._forward_micro_batch(
                        micro, temperature=temperature, calculate_entropy=False)
                    loss, _, _, _ = compute_policy_loss(
                        old_log_prob=micro["old_log_probs"], log_prob=log_prob,
                        advantages=micro["advantages"], response_mask=micro["response_mask"],
                        cliprange=clip_ratio, cliprange_low=clip_low,
                        cliprange_high=clip_high, clip_ratio_c=clip_c,
                        loss_agg_mode="seq-mean-token-mean")
                    _finite_scalar(loss, "Suffix GRPO")
                    fraction = len(part) / group_size
                    fixed_budget_contribution(loss, fraction, denominator, weight).backward()
                    group_value += float(loss.detach().cpu()) * fraction
                total_value += group_value / denominator
                groups += 1
        return total_value, groups

    def _backward_prefix(self, targets, denominator, weight):
        if not targets:
            return 0.0, 0
        micro_size = max(1, int(self.config.ppo_micro_batch_size_per_gpu))
        device = torch.device(self.device_name, torch.cuda.current_device()
                              if self.device_name == "cuda" else None)
        total = 0.0
        for start in range(0, len(targets), micro_size):
            rows = targets[start:start + micro_size]
            if len({int(row["pad_token_id"]) for row in rows}) != 1:
                raise ValueError("G2 Prefix NLL同一micro-batch混用了不同pad token")
            micro = replay_microbatch(rows, int(rows[0]["pad_token_id"]), device)
            _, log_probs = self._forward_micro_batch(
                micro, temperature=1.0, calculate_entropy=False)
            loss = response_nll(log_probs, micro["response_mask"])
            _finite_scalar(loss, "Prefix NLL")
            fixed_budget_contribution(loss, len(rows), denominator, weight).backward()
            total += float(loss.detach().cpu()) * len(rows) / denominator
        return total, len(targets)
