"""Add auxiliary gradients at the original optimizer-step boundary."""
# 【外部回放扩展】在线GRPO之外加入固定正确轨迹的监督损失；none基线不使用此Actor。
# 【2026-10-11修改】补充回放指标对应训练step；不改已有NLL或优化器逻辑。见ENTROPY_STAGE2_PIPELINE_GUIDE.md。
from __future__ import annotations

import json
from pathlib import Path

import torch
from verl.workers.actor.dp_actor import DataParallelPPOActor

from .fingerprint import digest
from .losses import replay_microbatch, response_nll
from .entropy_direction import token_weights, weighted_response_nll, signal_summary


class ReplayUpdateMixin:
    """Mixin is independently testable; original policy update is delegated intact."""

    def configure_replay(self, buffer, replay_config, update_index):
        self.replay_buffer = buffer
        self.replay_config = replay_config
        self.replay_update_index = update_index
        self._replay_active = False

    def update_policy(self, data):
        # 【新增观测】对应外部奖励计数；不改变用于选样的scheduler update_index。
        steps = getattr(data, "non_tensor_batch", {}).get("training_observation_step")
        self._replay_global_step = int(steps[0]) if steps is not None else None
        if steps is not None and any(int(step) != self._replay_global_step for step in steps):
            raise ValueError("同一在线更新包含不同训练步观测")
        self._replay_minibatch = 0
        self._replay_stats = []
        self._replay_update = int(self.replay_update_index())
        self._replay_active = True
        try:
            metrics = super().update_policy(data)
        finally:
            self._replay_active = False
        names = {key for s in self._replay_stats for key, value in s.items()
                 if isinstance(value, (int, float)) and key != "minibatch"}
        for name in names:
            metrics[f"replay/{name}"] = [s[name] for s in self._replay_stats]
        if self._replay_stats and self.replay_config.get("metrics_path"):
            rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
            if rank == 0:
                with Path(self.replay_config["metrics_path"]).open("a", encoding="utf-8") as out:
                    out.write(json.dumps({"update": self._replay_update,
                                          "training_global_step": self._replay_global_step,
                                          "update_index_kind": "original_lr_scheduler_last_epoch",
                                          "seed": self.replay_config["seed"],
                                          "mode": self.replay_config["mode"],
                                          "token_policy": self.replay_config.get("token_policy", "full"),
                                          "algorithm_version": self.replay_config.get("algorithm_version", "full-response-nll-v1"),
                                          "minibatches": self._replay_stats},
                                         allow_nan=False) + "\n")
        return metrics

    def _optimizer_step(self):
        if self._replay_active:
            import time
            start = time.perf_counter()
            cfg = self.replay_config
            rows = self.replay_buffer.draw(
                cfg["mode"], cfg["count"], cfg["seed"],
                self._replay_update, self._replay_minibatch, cfg["short_fraction"])
            # SP=world_size=N and DP=1: every rank must execute the same replay.
            device = torch.device(self.device_name,
                                  torch.cuda.current_device() if self.device_name == "cuda" else None)
            if torch.distributed.is_initialized():
                signature = int(digest([(r["question_key"], r["response_hash"]) for r in rows])[:15], 16)
                low = torch.tensor(signature, device=device, dtype=torch.long)
                high = low.clone()
                torch.distributed.all_reduce(low, op=torch.distributed.ReduceOp.MIN)
                torch.distributed.all_reduce(high, op=torch.distributed.ReduceOp.MAX)
                if low.item() != high.item():
                    raise RuntimeError("SP ranks selected different replay trajectories")
            total = None
            signal_stats = []
            policy = cfg.get("token_policy", "full")
            # 【梯度观测】非full才保留本rank原累积梯度，用差值度量真实辅助梯度。
            # FSDP SP=4/DP=1梯度为分片；分块归约得到全局范数，不改优化器。
            baseline = ([None if p.grad is None else p.grad.detach().clone()
                         for p in self.actor_module.parameters()] if policy != "full" else None)
            for row_index, row in enumerate(rows):
                micro = replay_microbatch([row], self.replay_buffer.manifest["pad_token_id"], device)
                if policy == "full":
                    # 【兼容路径】原普通回放不计算额外H/B，不改变原NLL。
                    _, log_probs = self._forward_micro_batch(micro, temperature=1.0, calculate_entropy=False)
                    nll = response_nll(log_probs, micro["response_mask"])
                else:
                    from .replay_signal import replay_forward_signals
                    log_probs, entropy, scores, direction_log_probs = replay_forward_signals(self, micro)
                    seed = int(digest([cfg["seed"], self._replay_update, self._replay_minibatch,
                                       row_index, row["response_hash"]])[:15], 16)
                    weights = token_weights(policy, scores, micro["response_mask"],
                                            cfg.get("direction_eps", 1e-6), seed)
                    nll = weighted_response_nll(log_probs, micro["response_mask"], weights)
                    signal_stats.append(signal_summary(direction_log_probs, entropy, scores,
                                                       micro["response_mask"], weights,
                                                       cfg.get("direction_eps", 1e-6)))
                # Do not zero gradients here: online gradients are already accumulated.
                (nll * cfg["alpha"] / len(rows)).backward()
                total = nll.detach() if total is None else total + nll.detach()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            lengths = [r["response_length"] for r in rows]
            extra = {}
            if signal_stats:
                summed = {"selected_tokens", "active_trajectories", "selected_count", "unselected_count"}
                for key in signal_stats[0]:
                    values = [s[key] for s in signal_stats]
                    extra[key] = sum(values) if key in summed else sum(values) / len(values)
                for label in ("selected","unselected"):
                    count=extra[f"{label}_count"]
                    for kind in ("probability","entropy"):
                        name=f"{label}_{kind}_mean"
                        extra[name]=(sum(s[name]*s[f"{label}_count"] for s in signal_stats)/count if count else 0.)
                extra["selected_ratio"] = extra["selected_tokens"] / sum(r["response_length"] for r in rows)
                # 分位数为每条回答分位数的均值，不冒充全batch分位数。
                extra = {("trajectory_mean_" + k if k.startswith("direction_q") else k): v for k,v in extra.items()}
                square = torch.zeros((), device=device, dtype=torch.float64)
                for parameter, before in zip(self.actor_module.parameters(), baseline):
                    if parameter.grad is not None:
                        delta = parameter.grad.detach() if before is None else parameter.grad.detach() - before
                        for part in delta.reshape(-1).split(1024*1024):
                            square += part.double().square().sum()
                # 当前支持的是FSDP分片梯度，必须各rank求和；CPU测试不模拟其语义。
                if torch.distributed.is_initialized():
                    torch.distributed.all_reduce(square, op=torch.distributed.ReduceOp.SUM)
                extra["aux_grad_norm_before_clip"] = float(square.sqrt())
                del baseline
            self._replay_stats.append({
                "minibatch": self._replay_minibatch,
                "nll": float((total / len(rows)).item()),
                "tokens": sum(lengths), "count": len(rows),
                "length_mean": sum(lengths) / len(rows),
                "seconds": time.perf_counter() - start,
                "question_keys": [r["question_key"] for r in rows],
                "response_hashes": [r["response_hash"] for r in rows],
                **extra,
            })
            self._replay_minibatch += 1
        # Includes original finite-gradient handling, clipping and optimizer.step().
        return super()._optimizer_step()


class ReplayActor(ReplayUpdateMixin, DataParallelPPOActor):
    pass
