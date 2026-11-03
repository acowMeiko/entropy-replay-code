"""G2专用Rollout worker：只增加每个长度桶的生成上限，不修改Verl。"""
from __future__ import annotations

from verl.single_controller.base.decorator import Dispatch, register
from verl.utils.profiler import DistProfiler
from verl.workers import fsdp_workers as base
from omegaconf import OmegaConf
from entropy_replay.stage2.g2_online import trim_rollout_to_max_tokens


class PrefixGuidedActorRolloutRefWorker(base.ActorRolloutRefWorker):
    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        from entropy_replay.fingerprint import verify_sources
        from entropy_replay.common.verl_adapter import validate_parallel_layout
        from entropy_replay.stage2.g2_actor import PrefixGuidedActor
        verify_sources()
        validate_parallel_layout(
            base.torch.distributed.get_world_size(), self.ulysses_sequence_parallel_size)
        super().init_model()
        if self._is_actor:
            config = OmegaConf.to_container(self.config.actor.g2, resolve=True)
            original = self.actor
            actor = PrefixGuidedActor(
                config=original.config, actor_module=original.actor_module,
                actor_optimizer=original.actor_optimizer)
            actor.configure_g2(config)
            if actor.actor_optimizer is not self.actor_optimizer:
                raise RuntimeError("G2辅助Loss必须共享标准GRPO优化器")
            self.actor = actor

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    @DistProfiler.annotate(color="red")
    def generate_sequences(self, prompts):
        prompts = prompts.to(base.get_device_id())
        assert self._is_rollout
        meta = {
            "eos_token_id": (self.generation_config.eos_token_id if self.generation_config is not None
                             else self.tokenizer.eos_token_id),
            "pad_token_id": (self.generation_config.pad_token_id if self.generation_config is not None
                             else self.tokenizer.pad_token_id),
        }
        prompts.meta_info.update(meta)
        max_tokens = prompts.meta_info.get("g2_max_new_tokens")
        policy_version = prompts.meta_info.get("global_steps")
        if max_tokens is not None and (not isinstance(max_tokens, int) or max_tokens <= 0
                                       or max_tokens > int(self.config.rollout.response_length)):
            raise ValueError(f"非法G2生成长度上限：{max_tokens}")
        if max_tokens is not None and (not isinstance(policy_version, int) or policy_version < 1):
            raise ValueError("G2引导生成缺少有效策略step标记")
        timing = {}
        with self.rollout_sharding_manager:
            base.log_gpu_memory_usage("After entering rollout sharding manager", logger=base.logger)
            prompts = self.rollout_sharding_manager.preprocess_data(prompts)
            with base.simple_timer("generate_sequences", timing):
                kwargs = {"max_tokens": max_tokens} if max_tokens is not None else {}
                output = self.rollout.generate_sequences(prompts=prompts, **kwargs)
                if max_tokens is not None:
                    # Verl rollout按全局response_length补齐；在线G2必须裁掉桶外Padding，
                    # 才能让后续log-prob张量宽度与真实Prefix+Suffix预算一致。
                    output = trim_rollout_to_max_tokens(output, max_tokens)
            base.log_gpu_memory_usage("After rollout generation", logger=base.logger)
            output = self.rollout_sharding_manager.postprocess_data(output)
        timing.update(self.rollout_sharding_manager.timing)
        output.meta_info["timing"] = base.reduce_timing(timing)
        if max_tokens is not None:
            output.meta_info["g2_policy_version"] = policy_version
        output = output.to("cpu")
        base.get_torch_device().empty_cache()
        return output
