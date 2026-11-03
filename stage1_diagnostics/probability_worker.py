"""由check_model.py调用；仅做前向，严禁调用update_policy/optimizer.step/save_checkpoint。"""
from __future__ import annotations

import argparse
from datetime import timedelta
import os
from pathlib import Path

from common import batch_records, known_marker, read_json, valid_response_ids, write_json


def compare_distributions(actor_logp, hf_logp, target_ids, max_tv, max_target_diff):
    """全词表概率的TV距离；argmax不同只记录，不单独认定导出错误。"""
    import torch
    if actor_logp.shape != hf_logp.shape or actor_logp.ndim != 2:
        raise ValueError("Actor/HF词表或所选位置数量不一致")
    if not torch.isfinite(actor_logp).all() or not torch.isfinite(hf_logp).all():
        raise ValueError("概率含NaN/Inf，禁止给出通过结论")
    pa, ph = actor_logp.exp(), hf_logp.exp()
    if not torch.allclose(pa.sum(-1), torch.ones(pa.shape[0]), atol=1e-4, rtol=0):
        raise ValueError("Actor概率不归一")
    if not torch.allclose(ph.sum(-1), torch.ones(ph.shape[0]), atol=1e-4, rtol=0):
        raise ValueError("HF概率不归一")
    target = torch.tensor(target_ids, dtype=torch.long).unsqueeze(-1)
    da = actor_logp.gather(-1, target).squeeze(-1)
    dh = hf_logp.gather(-1, target).squeeze(-1)
    tv = (pa - ph).abs().sum(-1) * 0.5
    ha = -(pa * actor_logp).sum(-1)
    hh = -(ph * hf_logp).sum(-1)
    return {
        "tv_per_position": tv.tolist(), "max_tv": tv.max().item(),
        "target_logp_actor": da.tolist(), "target_logp_hf": dh.tolist(),
        "max_target_logp_diff": (da - dh).abs().max().item(),
        "entropy_actor": ha.tolist(), "entropy_hf": hh.tolist(),
        "argmax_disagreements": int((pa.argmax(-1) != ph.argmax(-1)).sum()),
        "within_tolerance": bool(tv.max() <= max_tv and (da - dh).abs().max() <= max_target_diff),
    }


def reward_mask_check(plan, tokenizer, output):
    """重放原奖励管理器，不生成回答；不是补造历史训练日志。"""
    import numpy as np
    import torch
    from verl import DataProto
    from verl.trainer.l2s import L2SRewardManager
    from verl.utils.torch_functional import get_response_mask

    candidates = []
    # 每套数据优先选一条“答案正确且带已知坏片段”，用于检验判分盲区。
    # 该选择有偏，只用于展示机制，不用于估计发生率。
    by_bench = {}
    for path, row in batch_records(plan["samples"]):
        bench = path.parent.name
        priority = int(row["correct"] and known_marker(row["response_text"]))
        if bench not in by_bench or priority > by_bench[bench][0]:
            by_bench[bench] = (priority, path, row)
    manager = L2SRewardManager(tokenizer)
    for bench, (_, path, row) in sorted(by_bench.items()):
        ids = valid_response_ids(row, plan["eos_ids"])
        ended = ids[-1] in plan["eos_ids"]
        # EOS后的padding明确为0；若样本是触顶未EOS，不人为增加一个“有效EOS”。
        padded = ids + ([plan["eos_ids"][0]] * 4 if ended else [])
        response = torch.tensor([padded])
        mask = get_response_mask(response, eos_token=plan["eos_ids"])
        if mask.sum().item() != len(ids):
            raise ValueError("原get_response_mask与保存的有效长度不一致")
        prompt = torch.tensor([row["prompt_token_ids"]])
        attention = torch.cat([torch.ones_like(prompt), mask], dim=-1)
        data = DataProto.from_dict(tensors={"prompts": prompt, "responses": response,
            "attention_mask": attention}, non_tensors={
                "reward_model": np.array([{"ground_truth": row["ground_truth"]}], dtype=object),
                "data_source": np.array([bench], dtype=object)})
        reward = manager(data)
        # 【重建而非历史值】复现已核对源码中的adv_isreward分支，无在线优化。
        advantage = reward.sum(-1).unsqueeze(-1) * mask
        decoded = tokenizer.decode(ids, skip_special_tokens=True)
        candidates.append({"benchmark": bench, "source_file": str(path), "index": row["index"],
            "known_marker_in_saved_text": known_marker(row["response_text"]),
            "known_marker_in_redecoded_tokens": known_marker(decoded),
            "redecoded_matches_saved_text": decoded == row["response_text"],
            "saved_eval_correct": row["correct"], "recomputed_stage1_reward": float(reward.sum()),
            "valid_response_tokens": len(ids), "masked_padding_tokens": len(padded) - len(ids),
            "positive_advantage_response_positions": int((advantage > 0).sum()),
            "positive_advantage_padding_positions": int(((advantage > 0) & (mask == 0)).sum()),
            "interpretation": "若原奖励为正，重建的直接奖励优势覆盖全部有效回答位置，包括无关开头；不代表各位置梯度相同。"})
    # 固定小例子专门检查EOS计入、EOS之后排除，避免真实样本恰好没padding而漏检。
    fixture = torch.tensor([[7, plan["eos_ids"][0], plan["eos_ids"][0], 9]])
    fixture_mask = get_response_mask(fixture, eos_token=plan["eos_ids"])
    if fixture_mask.tolist() != [[1, 1, 0, 0]]:
        raise ValueError("原EOS掩码行为与预期不符")
    write_json(output / "reward_mask_check.json", {"rows": candidates,
        "eos_fixture_mask": fixture_mask.tolist(),
        "scope": "当前原奖励管理器对已保存文本的重新评分与直接奖励优势重建；不是历史在线奖励/优势张量。",
        "limits": "未测量实际梯度归因；不能证明某奖励设置导致无关开头产生。"})


def actor_forward(plan, output):
    import torch
    import torch.distributed as dist
    from omegaconf import OmegaConf, open_dict
    from verl.workers.fsdp_workers import ActorRolloutRefWorker

    cfg = OmegaConf.create(read_json(Path(plan["stage1_run"]) / "resolved_config.json"))
    with open_dict(cfg):
        cfg.actor_rollout_ref.model.path = plan["base_model"]
        # 不构建rollout，不加载优化器/随机状态，不向源checkpoint写任何内容。
        cfg.actor_rollout_ref.actor.checkpoint.load_contents = ["model"]
        cfg.actor_rollout_ref.actor.checkpoint.save_contents = []
        cfg.actor_rollout_ref.actor.fsdp_config.param_offload = False
        cfg.actor_rollout_ref.actor.fsdp_config.optimizer_offload = False
        cfg.actor_rollout_ref.actor.use_torch_compile = False
    worker = ActorRolloutRefWorker(cfg.actor_rollout_ref, role="actor")
    worker.init_model()
    worker.load_checkpoint(plan["actor_checkpoint"], del_local_after_load=False)
    worker.actor.actor_module.eval()
    rank = dist.get_rank()
    with torch.inference_mode(), worker.ulysses_sharding_manager:
        for probe in plan["probes"]:
            prompt, answer = probe["prompt_ids"], probe["response_ids"]
            all_ids = prompt + answer
            device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
            ids = torch.tensor([all_ids], device=device)
            responses = torch.tensor([answer], device=device)
            positions = probe["positions"]
            # 自回归移位：回答位置t由“题目末尾+t”的logits预测。
            global_positions = torch.tensor([len(prompt) - 1 + t for t in positions], device=device)
            captured = []

            def capture(_module, _inputs, out):
                logits = out.logits
                expected_chunk = (len(all_ids) + 3) // 4
                if logits.ndim != 3 or logits.shape[0] != 1 or logits.shape[1] != expected_chunk:
                    raise ValueError("不支持的SP logits布局，禁止猜测位置对齐")
                local_positions = global_positions - rank * expected_chunk
                own = (local_positions >= 0) & (local_positions < expected_chunk)
                selected = torch.zeros((len(positions), logits.shape[-1]), device=device, dtype=torch.float32)
                selected[own] = logits[0, local_positions[own]].float()
                coverage = own.int()
                dist.all_reduce(coverage)
                dist.all_reduce(selected)
                if not torch.all(coverage == 1):
                    raise ValueError("SP位置必须恰好被一个rank覆盖")
                captured.append(selected.log_softmax(-1).cpu())

            hook = worker.actor.actor_module.register_forward_hook(capture)
            try:
                _, returned_logp = worker.actor._forward_micro_batch({
                    "input_ids": ids, "responses": responses,
                    "attention_mask": torch.ones_like(ids),
                    "position_ids": torch.arange(len(all_ids), device=device).unsqueeze(0)},
                    temperature=1.0, calculate_entropy=False)
            finally:
                hook.remove()
            if len(captured) != 1:
                raise ValueError("应当恰好捕获一次Actor前向")
            targets = torch.tensor([answer[t] for t in positions]).unsqueeze(-1)
            recomputed = captured[0].gather(-1, targets).squeeze(-1)
            alignment_error = float((recomputed - returned_logp[0, positions].float().cpu()).abs().max())
            if not torch.isfinite(torch.tensor(alignment_error)) or alignment_error > 0.02:
                raise ValueError(f"hook与原Actor返回的token logp未对齐：{alignment_error}")
            if rank == 0:
                torch.save({"logp": captured[0], "positions": positions,
                    "alignment_max_logp_diff": alignment_error}, output / f"actor_probe{probe['id']}.pt")
                print(f"Actor probe {probe['id']} 完成，SP对齐误差={alignment_error:.6g}", flush=True)
    dist.barrier()
    if rank == 0:
        reward_mask_check(plan, worker.tokenizer, output)
    dist.barrier()


def hf_forward(plan, output):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    rank = int(os.environ["RANK"])
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    # 独立进程，绝不导入verl模型补丁；排除“两边都走同一合并路径”的假验证。
    cfg = read_json(Path(plan["stage1_run"]) / "resolved_config.json")["actor_rollout_ref"]["model"]
    config = AutoConfig.from_pretrained(plan["hf_model"], local_files_only=True, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(plan["hf_model"], local_files_only=True, trust_remote_code=False)
    for key, value in cfg.get("override_config", {}).items():
        setattr(config, key, value)
    config.bos_token_id = tokenizer.bos_token_id
    config.eos_token_id = tokenizer.eos_token_id
    config.pad_token_id = tokenizer.pad_token_id
    # Actor参数FP32、计算BF16；这里保持相同设置，不用低精度量化。
    model = AutoModelForCausalLM.from_pretrained(plan["hf_model"], config=config,
        torch_dtype=torch.float32, attn_implementation="flash_attention_2", local_files_only=True,
        trust_remote_code=False).to(device).eval()
    rows = []
    with torch.inference_mode():
        for probe in plan["probes"]:
            if probe["id"] % 4 != rank:
                continue
            ids = probe["prompt_ids"] + probe["response_ids"]
            positions = [len(probe["prompt_ids"]) - 1 + t for t in probe["positions"]]
            inputs = torch.tensor([ids], device=device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                    position_ids=torch.arange(len(ids), device=device).unsqueeze(0), use_cache=False)
            logp = out.logits[0, positions].float().log_softmax(-1).cpu()
            del out
            actor = torch.load(output / f"actor_probe{probe['id']}.pt", map_location="cpu", weights_only=True)
            if actor["positions"] != probe["positions"]:
                raise ValueError("Actor与HF的采样位置不一致")
            comparison = compare_distributions(actor["logp"], logp,
                [probe["response_ids"][t] for t in probe["positions"]],
                plan["max_tv"], plan["max_target_logp_diff"])
            rows.append({"probe_id": probe["id"], "benchmark": probe["benchmark"], "index": probe["index"],
                "positions": probe["positions"], "actor_alignment_error": actor["alignment_max_logp_diff"],
                **comparison})
            print(f"HF probe {probe['id']} 完成，TV最大值={comparison['max_tv']:.6g}", flush=True)
    write_json(output / f"hf_rank{rank}.json", rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("actor", "hf"), required=True)
    p.add_argument("--output-dir", required=True)
    args = p.parse_args()
    import torch
    import torch.distributed as dist
    if os.environ.get("WORLD_SIZE") != "4" or os.environ.get("CUDA_VISIBLE_DEVICES") != "0,1,2,3":
        raise ValueError("只允许入口在四卡0,1,2,3上启动")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    torch.manual_seed(20261007)
    torch.backends.cuda.matmul.allow_tf32 = False
    output = Path(args.output_dir).resolve(strict=True)
    plan = read_json(output / "plan.json")
    try:
        if args.backend == "actor":
            # 与原Worker相同的CPU/GPU复合后端；无需Ray、无需短socket目录。
            dist.init_process_group(backend="cpu:gloo,cuda:nccl", timeout=timedelta(minutes=20))
            actor_forward(plan, output)
        else:
            hf_forward(plan, output)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
