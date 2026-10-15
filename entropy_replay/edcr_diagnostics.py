"""【实验A】固定正确池的局部方向诊断，不训练、不修改权重。"""
from __future__ import annotations
import json
import random
from pathlib import Path
from .fingerprint import (digest, experiment_sources, model_identity, signed,
                          read_signed, write_json_new, file_sha256)
from .observations import atomic_rows


def select_pool_rows(pool, seed=20261008, questions=128, per_question=4):
    if questions < 1 or per_question < 1 or len(pool.index) < questions:
        raise ValueError("Correct pool has fewer than the declared diagnostic questions")
    rng = random.Random(seed)
    selected = sorted(rng.sample(sorted(pool.index), questions))
    result = []
    for key in selected:
        refs = sorted(pool.index[key], key=lambda r: r["response_hash"])
        for ref in rng.sample(refs, min(per_question, len(refs))):
            row = pool._reader.get_batch(ref["batch"]).slice(ref["offset"], 1).to_pylist()[0]
            if row["question_key"] != key or digest(row["response_token_ids"]) != ref["response_hash"]:
                raise ValueError("Diagnostic Arrow/index mismatch")
            result.append(row)
    return result


def uniform_positions(length, maximum=128):
    if length < 1 or maximum < 1:
        raise ValueError("Invalid position count")
    if length <= maximum:
        return list(range(length))
    if maximum == 1:
        return [length // 2]
    return [i * (length-1) // (maximum-1) for i in range(maximum)]


def diagnostic_worker(rank, model_path, rows, output, eps):
    import torch
    from transformers import AutoModelForCausalLM
    from .entropy_direction import entropy_moments, direction_scores
    torch.cuda.set_device(rank)
    model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True,
        trust_remote_code=False, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa").to(f"cuda:{rank}").eval()
    records, trajectories = [], []
    with torch.inference_mode():
        for row in rows[rank::4]:
            p, r = row["prompt_token_ids"], row["response_token_ids"]
            ids = torch.tensor([p+r], dtype=torch.long, device=f"cuda:{rank}")
            logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits
            # 前向包含完整回答，记录均匀抽样位置不等于截断上下文。
            direction, entropy, probability = [], [], []
            for start in range(0, len(r), 64):
                stop = min(start+64, len(r))
                part = logits[0, len(p)-1+start:len(p)-1+stop]
                h, b = entropy_moments(part)
                lp = torch.log_softmax(part.float(), -1).gather(-1, ids[0, len(p)+start:len(p)+stop, None]).squeeze(-1)
                d = direction_scores(lp[None], h[None], b[None], torch.ones_like(lp[None], dtype=torch.bool))
                direction.extend(d[0].cpu().tolist())
                entropy.extend(h.cpu().tolist())
                probability.extend(lp.exp().cpu().tolist())
            trajectories.append({"question_key": row["question_key"], "response_hash": row["response_hash"],
                "tokens": len(r), "positive_tokens": sum(d > eps for d in direction),
                "negative_tokens": sum(d < -eps for d in direction)})
            for pos in uniform_positions(len(r)):
                records.append({"question_key": row["question_key"], "response_hash": row["response_hash"],
                    "position": pos, "relative_position": pos/max(1,len(r)-1), "direction": direction[pos],
                    "probability": probability[pos], "entropy_nats": entropy[pos]})
            del logits
    atomic_rows(Path(output) / f"positions_rank{rank}.jsonl", records)
    atomic_rows(Path(output) / f"trajectories_rank{rank}.jsonl", trajectories)
    atomic_rows(Path(output) / f"rank_cost{rank}.jsonl",[{"rank":rank,
        "peak_allocated_gb":torch.cuda.max_memory_allocated(rank)/(1024**3),
        "peak_reserved_gb":torch.cuda.max_memory_reserved(rank)/(1024**3)}])


def run_diagnostic(model, pool_dir, output, preflight=False, seed=20261008, questions=128, eps=1e-6):
    from .buffer import ReplayBuffer
    pool = ReplayBuffer(pool_dir)
    identity = model_identity(model)
    # 不同checkpoint可比较；必须使用相同tokenizer。
    tokenizer = lambda x: {k:v for k,v in x["model_metadata_sha256"].items()
                           if "tokenizer" in k or k in ("added_tokens.json", "special_tokens_map.json")}
    if tokenizer(identity) != tokenizer(pool.manifest):
        raise ValueError("Diagnostic model/pool tokenizer mismatch")
    rows = select_pool_rows(pool, seed, questions)
    descriptor = signed({"model": identity, "pool": pool.manifest["fingerprint"],
        "rows": [[r["question_key"],r["response_hash"]] for r in rows],
        "seed":seed, "questions":questions, "eps":eps, "positions":128,
        "sources":experiment_sources(), "definition":"independent-logit first-order NLL direction; not global entropy guarantee"})
    pool.close()
    if preflight:
        print(json.dumps({"preflight":"passed", "fingerprint":descriptor["fingerprint"],
                          "trajectories":len(rows), "note":"No weights/GPU/W&B/output"}))
        return
    output = Path(output)
    if output.exists():
        if read_signed(output / "diagnostic_manifest.json") != descriptor:
            raise ValueError("Diagnostic model/pool/source identity changed")
    else:
        output.mkdir(parents=True)
        write_json_new(output / "diagnostic_manifest.json", descriptor)
    from .resources import gpu_lease
    from .costs import task_cost
    with gpu_lease():
        import torch.multiprocessing as mp
        with task_cost(output/"task_cost.jsonl","edcr_diagnostic"):
            mp.spawn(diagnostic_worker, args=(str(model), rows, str(output), eps), nprocs=4, join=True)
    positions = [json.loads(line) for rank in range(4)
                 for line in (output / f"positions_rank{rank}.jsonl").read_text().splitlines()]
    trajectory = [json.loads(line) for rank in range(4)
                  for line in (output / f"trajectories_rank{rank}.jsonl").read_text().splitlines()]
    if sorted([r["question_key"],r["response_hash"]] for r in trajectory) != sorted(descriptor["rows"]):
        raise ValueError("Diagnostic trajectories missing/duplicated")
    atomic_rows(output / "positions.jsonl", positions)
    atomic_rows(output / "trajectories.jsonl", trajectory)
    tokens = sum(r["tokens"] for r in trajectory)
    summary = {"fingerprint":descriptor["fingerprint"], "questions":questions, "trajectories":len(trajectory),
               "tokens":tokens, "positive_ratio":sum(r["positive_tokens"] for r in trajectory)/tokens,
               "negative_ratio":sum(r["negative_tokens"] for r in trajectory)/tokens,
               "positions_sha256":file_sha256(output / "positions.jsonl")}
    atomic_rows(output / "summary.jsonl", [summary])
    print(json.dumps(summary))
