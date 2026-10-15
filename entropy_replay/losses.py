"""Response-only, per-sequence normalized supervised likelihood."""
# 【外部回放扩展】计算正确轨迹的token归一化监督损失；输入掩码限制为回答token。
# 【本轮修改】仅补充中文检查说明，不改变原有执行语句；详细改动见CODE_GUIDE_ZH.md。
from __future__ import annotations

import torch


def response_nll(log_probs, response_mask):
    if log_probs.ndim != 2 or response_mask.shape != log_probs.shape:
        raise ValueError("Expected matching [batch, response_length] tensors")
    mask = response_mask.bool()
    counts = mask.sum(dim=1)
    if (counts == 0).any():
        raise ValueError("Empty response cannot be replayed")
    if not torch.isfinite(log_probs[mask]).all():
        raise ValueError("Non-finite replay log probabilities")
    selected = torch.where(mask, log_probs.float(), torch.zeros_like(log_probs, dtype=torch.float32))
    return (-(selected.sum(dim=1)) / counts).mean()


def replay_microbatch(rows, pad_token_id, device):
    if not rows:
        raise ValueError("Empty replay microbatch")
    prompts = [r["prompt_token_ids"] for r in rows]
    responses = [r["response_token_ids"] for r in rows]
    if any(not p or not r for p, r in zip(prompts, responses)):
        raise ValueError("Prompt and response must both be non-empty")
    p_width, r_width = max(map(len, prompts)), max(map(len, responses))
    n = len(rows)
    input_ids = torch.full((n, p_width + r_width), int(pad_token_id),
                           dtype=torch.long, device=device)
    attention = torch.zeros_like(input_ids)
    response_mask = torch.zeros((n, r_width), dtype=torch.bool, device=device)
    for i, (prompt, response) in enumerate(zip(prompts, responses)):
        input_ids[i, p_width-len(prompt):p_width] = torch.tensor(prompt, device=device)
        input_ids[i, p_width:p_width+len(response)] = torch.tensor(response, device=device)
        attention[i, p_width-len(prompt):p_width+len(response)] = 1
        response_mask[i, :len(response)] = True
    position_ids = (attention.cumsum(dim=-1)-1).clamp_min(0)
    return {"input_ids": input_ids, "attention_mask": attention,
            "position_ids": position_ids, "responses": input_ids[:, p_width:],
            "response_mask": response_mask}
