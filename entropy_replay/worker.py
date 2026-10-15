"""Worker subclass registered externally; original sharding/offload/checkpoints stay."""
# 【外部回放扩展】继承原Worker，保留FSDP/优化器/检查点；仅在回放组初始化外部Actor和固定正确池。
# 【本轮修改】仅补充中文检查说明，不改变原有执行语句；详细改动见CODE_GUIDE_ZH.md。
from __future__ import annotations

import torch
from omegaconf import OmegaConf
from verl.single_controller.base.decorator import Dispatch, register
from verl.workers.fsdp_workers import ActorRolloutRefWorker

from .actor import ReplayActor
from .config import validate_parallel_layout
from .buffer import ReplayBuffer
from .fingerprint import verify_sources


class ReplayActorRolloutRefWorker(ActorRolloutRefWorker):
    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        verify_sources()
        validate_parallel_layout(torch.distributed.get_world_size(), self.ulysses_sequence_parallel_size)
        super().init_model()
        if self._is_actor:
            cfg = OmegaConf.to_container(self.config.actor.replay, resolve=True)
            buffer = ReplayBuffer(cfg["pool_dir"], cfg["expected_model"], cfg["training_sha256"])
            if buffer.manifest["fingerprint"] != cfg["pool_fingerprint"]:
                raise ValueError("Pool changed between preflight and Worker initialization")
            original = self.actor
            actor = ReplayActor(config=original.config, actor_module=original.actor_module,
                                actor_optimizer=original.actor_optimizer)
            actor.configure_replay(buffer, cfg, lambda: self.actor_lr_scheduler.last_epoch)
            if actor.actor_optimizer is not self.actor_optimizer:
                raise RuntimeError("Replay must share the original optimizer")
            self.actor = actor
