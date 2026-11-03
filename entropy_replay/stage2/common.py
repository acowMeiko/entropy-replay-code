"""G1 与未来 G2 共享、且不得被方法分支改变的科学约束。"""
from __future__ import annotations

from entropy_replay.common.config_schema import ExperimentConfig
from entropy_replay.common.observations import ObservationContract


def validate_shared(config: ExperimentConfig) -> ObservationContract:
    values = config.stage2_shared
    if values["adv_isreward"] is not False:
        raise ValueError("Stage2 必须使用标准 GRPO 组内相对优势")
    if values["use_kl_loss"] or values["use_kl_in_reward"] or values["entropy_coeff"] != 0:
        raise ValueError("Stage2 的 KL/entropy 科学定义不能改变")
    return ObservationContract(values["train_batch_size"], values["rollout_n"])
