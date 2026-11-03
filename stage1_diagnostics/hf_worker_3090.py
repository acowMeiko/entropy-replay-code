"""三张3090分题只读前向；没有TP3、FSDP3或Actor-SP4一致性结论。"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from common import read_json, write_json


def summarize_logits(logits, targets):
    import torch
    values = logits.float()
    if not torch.isfinite(values).all():
        raise ValueError("HF logits含NaN/Inf")
    logp = values.log_softmax(-1)
    if not torch.isfinite(logp).all():
        raise ValueError("HF log-prob含NaN/Inf")
    p = logp.exp()
    norm_error = (p.sum(-1) - 1).abs().max().item()
    if norm_error > 1e-4:
        raise ValueError("HF概率不归一")
    target = torch.tensor(targets, device=values.device).unsqueeze(-1)
    target_logp = logp.gather(-1, target).squeeze(-1)
    entropy = -(p * logp).sum(-1)
    if not torch.isfinite(entropy).all() or not torch.isfinite(target_logp).all():
        raise ValueError("HF目标概率或熵含NaN/Inf")
    return {"finite_and_normalized": True, "probability_sum_max_error": norm_error,
        "target_logp": target_logp.cpu().tolist(), "target_probability": target_logp.exp().cpu().tolist(),
        "entropy": entropy.cpu().tolist(), "top1_token_ids": p.argmax(-1).cpu().tolist()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", required=True)
    args = p.parse_args()
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from probability_worker import reward_mask_check
    if os.environ.get("WORLD_SIZE") != "3" or os.environ.get("CUDA_VISIBLE_DEVICES") != "5,6,7":
        raise ValueError("三卡入口只允许物理GPU 5,6,7")
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    torch.manual_seed(20261007)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(4)
    output = Path(args.output_dir).resolve(strict=True)
    plan = read_json(output / "plan.json")
    if read_json(output / "weights_check.json")["status"] != "all_weights_match_after_bf16_cast":
        raise ValueError("CPU权重检查未通过，不允许HF前向")
    device = torch.device("cuda", rank)
    tokenizer = AutoTokenizer.from_pretrained(plan["hf_model"], local_files_only=True, trust_remote_code=False)
    config = AutoConfig.from_pretrained(plan["hf_model"], local_files_only=True, trust_remote_code=False)
    cfg = read_json(Path(plan["stage1_run"]) / "resolved_config.json")["actor_rollout_ref"]["model"]
    for key, value in cfg.get("override_config", {}).items():
        setattr(config, key, value)
    config.bos_token_id, config.eos_token_id = tokenizer.bos_token_id, tokenizer.eos_token_id
    config.pad_token_id = tokenizer.pad_token_id
    model, loading_info = AutoModelForCausalLM.from_pretrained(plan["hf_model"], config=config,
        torch_dtype=torch.float32, attn_implementation="flash_attention_2", local_files_only=True,
        trust_remote_code=False, output_loading_info=True, low_cpu_mem_usage=True,
        device_map={"": str(device)})
    if any(loading_info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"HF权重加载不完整：{loading_info}")
    # accelerate直接加载到各自GPU，避免三个进程同时在CPU保留完整FP32模型。
    model.eval()
    rows = []
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for probe in plan["probes"]:
            if probe["id"] % 3 != rank:
                continue
            tokens = probe["prompt_ids"] + probe["response_ids"]
            positions = [len(probe["prompt_ids"]) - 1 + t for t in probe["positions"]]
            inputs = torch.tensor([tokens], device=device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                    position_ids=torch.arange(len(tokens), device=device).unsqueeze(0), use_cache=False)
            stats = summarize_logits(out.logits[0, positions],
                [probe["response_ids"][t] for t in probe["positions"]])
            del out
            rows.append({"probe_id": probe["id"], "benchmark": probe["benchmark"], "index": probe["index"],
                "response_positions": probe["positions"], "physical_gpu": rank + 5,
                "decoded_response_prefix": tokenizer.decode(probe["response_ids"], skip_special_tokens=True),
                "actor_sp4_comparison": "not_tested", **stats})
            print(f"3090 GPU {rank + 5}: probe {probe['id']} 完成", flush=True)
    write_json(output / f"hf3090_rank{rank}.json", {"rows": rows,
        "max_memory_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2,
        "max_memory_reserved_mib": torch.cuda.max_memory_reserved() / 1024**2})
    if rank == 0:
        # 只调用原奖励管理器，HF前向已结束；不会构建Actor或创建Ray集群。
        reward_mask_check(plan, tokenizer, output)


if __name__ == "__main__":
    main()
