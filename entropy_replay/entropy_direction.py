"""【EDCR公式】局部logits的NLL更新方向；门控只作常量，不对熵反传。"""
from __future__ import annotations

import math
import torch

TOKEN_POLICIES = ("full", "entropy_direction", "random_matched", "strength_matched")
EDCR_VERSION = "edcr-local-logit-v1"


@torch.no_grad()
def entropy_moments(logits, chunk_size=64, labels=None):
    """FP32按位置分块，返回H和B；不保存全词表概率或额外计算图。"""
    if logits.ndim != 2 or logits.shape[0]<1 or logits.shape[-1] < 2 or chunk_size < 1:
        raise ValueError("Expected [positions, vocabulary>=2] logits")
    if labels is not None and (labels.ndim != 1 or labels.numel()!=logits.shape[0]
            or labels.dtype!=torch.long or (labels<0).any() or (labels>=logits.shape[1]).any()):
        raise ValueError("Invalid FP32 direction target labels")
    hs, bs, targets = [], [], []
    for start in range(0,logits.shape[0],chunk_size):
        part=logits.detach()[start:start+chunk_size]
        z = part.float()
        if not torch.isfinite(z).all():
            raise ValueError("Non-finite EDCR logits")
        logp = torch.log_softmax(z, dim=-1)
        p = logp.exp()
        h = -(p * logp).sum(-1)
        b = (p.square() * (logp + h.unsqueeze(-1))).sum(-1)
        hs.append(h)
        bs.append(b)
        if labels is not None:
            targets.append(logp.gather(-1,labels[start:start+chunk_size,None]).squeeze(-1))
    values=(torch.cat(hs),torch.cat(bs))
    return (*values,torch.cat(targets)) if labels is not None else values


@torch.no_grad()
def direction_scores(log_probs, entropy, moment, response_mask):
    """D=B-p_a(log p_a+H)。无效位置固定0，EOS按有效回答token处理。"""
    mask = response_mask.bool()
    if log_probs.ndim != 2 or any(x.shape != log_probs.shape for x in (entropy, moment, mask)):
        raise ValueError("EDCR signal shape mismatch")
    if not mask.any() or (mask.sum(-1) == 0).any():
        raise ValueError("Empty response cannot be replayed")
    for x in (log_probs, entropy, moment):
        if not torch.isfinite(x[mask]).all():
            raise ValueError("Non-finite valid EDCR signal")
    lp = torch.where(mask, log_probs.detach().float(), 0.)
    h = torch.where(mask, entropy.detach().float(), 0.)
    b = torch.where(mask, moment.detach().float(), 0.)
    return torch.where(mask, b - lp.exp() * (lp + h), 0.).detach()


@torch.no_grad()
def token_weights(policy, scores, response_mask, eps=1e-6, random_seed=0):
    """随机等量与强度匹配均按每条原回答匹配，不改变轨迹抽样序列。"""
    if policy not in TOKEN_POLICIES or not math.isfinite(eps) or eps < 0:
        raise ValueError("Invalid token policy or direction threshold")
    mask = response_mask.bool()
    if scores.shape != mask.shape or (mask.sum(-1) == 0).any():
        raise ValueError("Invalid replay mask")
    if not torch.isfinite(scores[mask]).all():
        raise ValueError("Non-finite direction scores")
    selected = (scores.detach() > eps) & mask
    if policy == "full":
        return mask.float()
    if policy == "entropy_direction":
        return selected.float()
    if policy == "strength_matched":
        fraction = selected.sum(-1) / mask.sum(-1)
        return (mask.float() * fraction.unsqueeze(-1)).detach()
    # CPU Generator避免各SP rank因CUDA RNG状态不同而选到不同位置。
    generator = torch.Generator(device="cpu").manual_seed(int(random_seed) % (2**63-1))
    result = torch.zeros_like(scores, dtype=torch.float32)
    for i in range(mask.shape[0]):
        positions = mask[i].nonzero(as_tuple=False).flatten().cpu()
        count = int(selected[i].sum().item())
        choice = positions[torch.randperm(len(positions), generator=generator)[:count]]
        result[i, choice.to(result.device)] = 1.
    return result.detach()


def weighted_response_nll(log_probs, response_mask, weights):
    """分母永远是原回答长度，空门控得可反传的0，不放大入选梯度。"""
    mask = response_mask.bool()
    if log_probs.ndim != 2 or mask.shape != log_probs.shape or weights.shape != mask.shape:
        raise ValueError("Replay loss shape mismatch")
    counts = mask.sum(-1)
    if (counts == 0).any() or not torch.isfinite(log_probs[mask]).all():
        raise ValueError("Empty/non-finite replay response")
    w = weights.detach().float()
    if not torch.isfinite(w).all() or (w < 0).any() or (w > 1).any() or (w[~mask] != 0).any():
        raise ValueError("Invalid detached replay weights")
    lp = torch.where(mask, log_probs.float(), 0.)
    return (-(lp * w).sum(-1) / counts).mean()


@torch.no_grad()
def signal_summary(log_probs, entropy, scores, mask, weights, eps=1e-6):
    """本地及W&B只写聚合标量；不上传轨迹内容或全词表概率。"""
    valid = mask.bool()
    d, p, h = scores[valid].float(), log_probs[valid].float().exp(), entropy[valid].float()
    chosen = weights[valid] > 0
    stats = {
        "direction_positive_ratio": float((d > eps).float().mean()),
        "direction_negative_ratio": float((d < -eps).float().mean()),
        "direction_mean": float(d.mean()),
        "selected_tokens": float(weights[valid].sum()),
        "selected_ratio": float(weights[valid].sum() / valid.sum()),
        "active_trajectories": int((weights.sum(-1) > 0).sum()),
    }
    for q in (0.1, 0.5, 0.9):
        stats[f"direction_q{int(q*100)}"] = float(torch.quantile(d, q))
    for label, selector in (("selected", chosen), ("unselected", ~chosen)):
        # 0配合count=0明确表示空集合；不能解释为真实平均概率0。
        stats[f"{label}_count"] = int(selector.sum())
        stats[f"{label}_probability_mean"] = float(p[selector].mean()) if selector.any() else 0.
        stats[f"{label}_entropy_mean"] = float(h[selector].mean()) if selector.any() else 0.
    return stats
