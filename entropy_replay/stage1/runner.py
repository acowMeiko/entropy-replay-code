"""Stage1：保持原奖励定义的独立训练入口。"""
from __future__ import annotations

from entropy_replay.common.config_schema import ExperimentConfig


def run(config: ExperimentConfig, preflight: bool = False, resume: bool = False) -> int:
    from entropy_replay.common.runtime import run_training
    return run_training(config, phase="stage1", group=None, preflight=preflight, resume=resume)
