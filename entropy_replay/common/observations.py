"""G1 与未来 G2 共用的训练观测协议。"""
from __future__ import annotations

from dataclasses import dataclass


BASE_FIELDS = (
    "question_group_id", "response_token_length", "observed_eos",
    "at_response_limit", "possibly_truncated", "training_observation_step",
)


@dataclass(frozen=True)
class ObservationContract:
    train_batch_size: int
    rollout_n: int

    @property
    def rows_per_step(self) -> int:
        return self.train_batch_size * self.rollout_n

    @property
    def correct_count_range(self) -> tuple[int, ...]:
        return tuple(range(self.rollout_n + 1))

    def resolved(self) -> dict:
        return {
            "schema_version": 1,
            "base_fields": list(BASE_FIELDS),
            "train_batch_size": self.train_batch_size,
            "rollout_n": self.rollout_n,
            "rows_per_step": self.rows_per_step,
            "correct_count_range": list(self.correct_count_range),
        }
