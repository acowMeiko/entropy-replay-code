"""【固定前缀实验】先冻结前缀，再让各模型在完全相同位置计算全词表熵。"""
from __future__ import annotations
import json
import math
import random
import tempfile
from pathlib import Path
from .fingerprint import (digest, file_sha256, model_identity, read_signed, signed,
                          write_json_new, experiment_sources)
from .observations import atomic_rows


def freeze_prefixes(reference_rollout, output, count=128, positions=512, seed=20261008):
    from .evaluation import load_evaluation
    manifest, groups = load_evaluation(reference_rollout)
    if len(groups) != 500 or any(len(g) != 1 for g in groups.values()):
        raise ValueError("固定前缀来源必须是完整MATH-500，每题一条回答")
    if count > len(groups) or count < 1 or positions < 1:
        raise ValueError("前缀数量/位置数无效")
    selected = sorted(random.Random(seed).sample(sorted(groups), count))
    rows = []
    for key in selected:
        row = groups[key][0]
        response = row["response_token_ids"][:positions]
        if not response or not row["prompt_token_ids"]:
            raise ValueError("前缀token为空")
        rows.append({"question_key": key, "prompt_token_ids": row["prompt_token_ids"],
                     "response_token_ids": response})
    output = Path(output)
    final_output = output
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix=output.name+"-freeze-", dir=output.parent))
    atomic_rows(output / "prefixes.jsonl", rows)
    write_json_new(output / "prefix_manifest.json", signed({
        "reference_fingerprint": manifest["fingerprint"], "count": count, "positions": positions,
        "seed": seed, "prefixes_sha256": file_sha256(output / "prefixes.jsonl"),
        "tokenizer_sha256": {k: v for k, v in manifest["model_metadata_sha256"].items()
                             if "tokenizer" in k or k in ("special_tokens_map.json", "added_tokens.json")},
        "definition": "温度1，完整词表，回答位置平均token熵(nats)，不计算题目与padding"}))
    output.rename(final_output)


def read_prefixes(directory):
    directory = Path(directory).resolve(strict=True)
    manifest = read_signed(directory / "prefix_manifest.json")
    if file_sha256(directory / "prefixes.jsonl") != manifest["prefixes_sha256"]:
        raise ValueError("固定前缀被修改")
    rows = [json.loads(line) for line in (directory / "prefixes.jsonl").read_text().splitlines()]
    if len(rows) != manifest["count"] or len({r["question_key"] for r in rows}) != len(rows):
        raise ValueError("前缀数量或唯一性不符")
    return manifest, rows


def full_entropy(logits):
    import torch
    logp = torch.log_softmax(logits.float(), dim=-1)
    return -(logp.exp() * logp).sum(-1)


def probe_worker(rank, model_path, rows, output):
    """每卡一份只读模型、处理不同题目；四卡副本并行，不需要vLLM或策略更新。"""
    import torch
    from transformers import AutoModelForCausalLM
    torch.cuda.set_device(rank)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, local_files_only=True, trust_remote_code=False,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(f"cuda:{rank}").eval()
    result = []
    with torch.inference_mode():
        for row in rows[rank::4]:
            prompt, answer = row["prompt_token_ids"], row["response_token_ids"]
            tokens = torch.tensor([prompt + answer], device=f"cuda:{rank}", dtype=torch.long)
            # 位置p-1的logits预测第一个回答token；最后一个token不额外预测。
            logits = model(input_ids=tokens, attention_mask=torch.ones_like(tokens), use_cache=False).logits
            entropies = []
            for start in range(0, len(answer), 64):
                part = logits[0, len(prompt)-1+start:len(prompt)-1+min(start+64, len(answer))]
                entropies.extend(full_entropy(part).cpu().tolist())
            if len(entropies) != len(answer) or any(not math.isfinite(v) for v in entropies):
                raise ValueError("固定前缀熵位置数量或数值异常")
            result.append({"question_key": row["question_key"], "token_count": len(answer),
                           "entropy_nats_mean": sum(entropies)/len(entropies),
                           "token_entropy_nats": entropies})
    atomic_rows(Path(output) / f"rank_{rank}.jsonl", result)


def measure_prefixes(model_path, prefixes, output):
    manifest, rows = read_prefixes(prefixes)
    identity = model_identity(model_path)
    tokenizer = {k: v for k, v in identity["model_metadata_sha256"].items()
                 if "tokenizer" in k or k in ("special_tokens_map.json", "added_tokens.json")}
    if tokenizer != manifest["tokenizer_sha256"]:
        raise ValueError("模型tokenizer不一致，不能比较固定token前缀")
    cfg = json.loads((Path(model_path) / "config.json").read_text())
    if any(len(r["prompt_token_ids"])+len(r["response_token_ids"]) > cfg["max_position_embeddings"] for r in rows):
        raise ValueError("固定前缀超过模型上下文")
    output = Path(output)
    descriptor = signed({"model_identity": identity, "prefix_fingerprint": manifest["fingerprint"],
                         "temperature": 1, "dtype": "bfloat16", "sources": experiment_sources()})
    if output.exists():
        if read_signed(output / "probe_manifest.json") != descriptor:
            raise ValueError("固定前缀实验身份变化")
    else:
        output.mkdir(parents=True)
        write_json_new(output / "probe_manifest.json", descriptor)
    from .resources import gpu_lease
    from .costs import task_cost
    with gpu_lease():
        import torch.multiprocessing as mp
        with task_cost(output/"task_cost.jsonl","fixed_prefix_entropy"):
            mp.spawn(probe_worker, args=(str(model_path), rows, str(output)), nprocs=4, join=True)
    measured = [json.loads(line) for rank in range(4)
                for line in (output / f"rank_{rank}.jsonl").read_text().splitlines()]
    if {r["question_key"] for r in measured} != {r["question_key"] for r in rows} or len(measured) != len(rows):
        raise ValueError("固定前缀观测缺失/重复")
    atomic_rows(output / "per_question.jsonl", sorted(measured, key=lambda r: r["question_key"]))
    total = sum(r["token_count"] for r in measured)
    summary = {"fingerprint": descriptor["fingerprint"], "prefix_fingerprint": manifest["fingerprint"],
               "questions": len(measured), "tokens": total,
               "entropy_nats_mean": sum(sum(r["token_entropy_nats"]) for r in measured)/total}
    temporary = output / "summary.json.tmp"
    with temporary.open("w") as stream:
        json.dump(summary, stream, allow_nan=False, indent=2)
    temporary.replace(output / "summary.json")
