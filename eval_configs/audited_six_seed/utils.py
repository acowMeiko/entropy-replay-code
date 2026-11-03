"""lm-eval adapter for the six audited project benchmarks.

The adapter deliberately reuses the same DeepScaler correctness judge used by
training and the existing evaluation pipeline.  It does not introduce a second
answer-normalisation rule for the seed comparison.
"""

from __future__ import annotations

from typing import Any

from deepscaler.rewards.l2s_reward import deepscaler_reward_fn


def doc_to_text(doc: dict[str, Any]) -> str:
    messages = doc["prompt"]
    if len(messages) != 1 or messages[0]["role"] != "user":
        raise ValueError("Audited benchmark row must contain exactly one user prompt")
    return messages[0]["content"]


def doc_to_target(doc: dict[str, Any]) -> str:
    ground_truths = doc["reward_model"]["ground_truth"]
    if not ground_truths:
        raise ValueError("Audited benchmark row is missing ground truth")
    return str(ground_truths[0])


def process_results(doc: dict[str, Any], results: list[str]) -> dict[str, float]:
    if len(results) != 1:
        raise ValueError(f"Expected one generation, received {len(results)}")
    response = results[0]
    # DeepSeek's chat template pre-fills <think> in the assistant prompt. lm-eval
    # returns only newly generated text, while the training judge receives the
    # complete decoded assistant exchange. Reattach that prefill for parity.
    scoring_text = response if "<think>" in response else "<think>\n" + response
    _, is_correct = deepscaler_reward_fn(
        scoring_text,
        doc["reward_model"]["ground_truth"],
    )
    return {"exact_match": float(bool(is_correct))}
