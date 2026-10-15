"""【外部前向适配】只在回放期间接管实例熵回调，保留原verl前向。"""
from __future__ import annotations
import torch
from .entropy_direction import entropy_moments, direction_scores


def align_unpadded_signal(local, micro, sp_size, gather):
    """复用SP gather；非padding位置散回原序列，再沿原预测移位取回答。"""
    attention = micro["attention_mask"].bool()
    batch, length = attention.shape
    count = int(attention.sum().item())
    padding = (-count) % sp_size
    if local.ndim != 1 or local.numel() != (count + padding) // sp_size:
        raise ValueError("EDCR local SP positions differ from original unpadding")
    merged = gather(local, gather_dim=0, unpad_dim=0, padding_size=padding)
    if merged.ndim != 1 or merged.numel() != count:
        raise ValueError("EDCR SP gather size mismatch")
    full = merged.new_zeros(batch * length)
    indices = attention.reshape(-1).nonzero(as_tuple=False).flatten()
    full[indices] = merged
    width = micro["responses"].shape[-1]
    return full.reshape(batch, length)[:, -width-1:-1]


def validate_signal_actor(actor):
    cfg = actor.config
    if (not actor.use_remove_padding or actor.use_fused_kernels
            or actor.ulysses_sequence_parallel_size != 4
            or cfg.get("entropy_checkpointing", False)):
        raise ValueError("EDCR requires remove-padding, non-fused forward, SP4, no entropy checkpointing")
    if not torch.distributed.is_initialized() or torch.distributed.get_world_size() != 4:
        raise ValueError("EDCR requires initialized single-node four-rank layout")


def replay_forward_signals(actor, micro):
    """H/B均停止梯度，log-prob保留梯度；异常也恢复原实例回调。"""
    validate_signal_actor(actor)
    from verl.utils.ulysses import gather_outpus_and_unpad, ulysses_pad_and_slice_inputs
    original = actor.compute_entropy_from_logits
    moments = []
    # 精确沿用原unpad→roll(-1)→SP pad/slice标签顺序。
    labels=micro["input_ids"][micro["attention_mask"].bool()].reshape(1,-1)
    labels=torch.roll(labels,shifts=-1,dims=1)
    labels,_,_=ulysses_pad_and_slice_inputs(labels,position_ids_rmpad=None,sp_size=4)
    labels=labels.squeeze(0)

    def observe(logits):
        h, b, target_lp = entropy_moments(logits, chunk_size=64, labels=labels)
        moments.append((b,target_lp))
        return h

    try:
        actor.compute_entropy_from_logits = observe
        h, lp = actor._forward_micro_batch(micro, temperature=1., calculate_entropy=True)
    finally:
        actor.compute_entropy_from_logits = original
    if len(moments) != 1 or h is None:
        raise RuntimeError("Original forward did not invoke the EDCR entropy callback exactly once")
    b = align_unpadded_signal(moments[0][0], micro, 4, gather_outpus_and_unpad)
    target_lp = align_unpadded_signal(moments[0][1], micro, 4, gather_outpus_and_unpad)
    # NLL沿用原lp及原反传；D使用同一FP32分布的H/B/lp，避免BF16 fallback翻转符号。
    d = direction_scores(target_lp, h, b, micro["response_mask"])
    # 门控与D都在同一完整回答坐标系中；各rank都必须一致。
    low, high = d.clone(), d.clone()
    torch.distributed.all_reduce(low, op=torch.distributed.ReduceOp.MIN)
    torch.distributed.all_reduce(high, op=torch.distributed.ReduceOp.MAX)
    if not torch.equal(low, high):
        raise RuntimeError("EDCR SP ranks computed different direction scores")
    return lp, h.detach(), d, target_lp.detach()
