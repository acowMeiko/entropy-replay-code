"""G1：高温度、8 路采样的标准 GRPO；不导入任何旧回放模块。"""
from __future__ import annotations

from entropy_replay.common.config_schema import ExperimentConfig


def run(config: ExperimentConfig, preflight: bool = False, resume: bool = False) -> int:
    from .common import validate_shared
    validate_shared(config)
    if not config.g1["enabled"] or config.g1["method"] != "vanilla_grpo":
        raise ValueError("G1 必须启用 vanilla_grpo")
    if config.g1["replay_enabled"]:
        raise ValueError("G1 不允许启用 replay")
    from entropy_replay.common.runtime import run_training
    return run_training(config, phase="stage2", group="G1", preflight=preflight, resume=resume)
