"""历史导入兼容层。

当前实验的所有可编辑数值均位于仓库根目录 ``config.py``。本模块不再保存
另一套参数，只转发到新适配器；旧回放命令不属于当前兼容性保证。
"""
from __future__ import annotations

from .common.config_schema import load_config
from .common.verl_adapter import MODES, profile_overrides, validate_args, validate_parallel_layout


DEFAULT_SAVE_FREQ = load_config().stage1["save_freq"]


__all__ = [
    "DEFAULT_SAVE_FREQ", "MODES", "profile_overrides", "validate_args",
    "validate_parallel_layout",
]
