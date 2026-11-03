"""四卡诊断入口：新建输出、等待空闲、原Actor与HF串行前向；不训练。"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from common import (batch_records, probe_positions, question_key, read_json,
                    sha256_file, valid_response_ids, write_json)


def source_check(project, run):
    """只核对本诊断依赖的原verl及判分源码；不放宽任何训练恢复校验。"""
    manifest = read_json(run / "run_manifest.json")
    expected = {str(project / "verl" / key): value
                for key, value in manifest["source_sha256"].items()}
    expected.update({str(project / key): value
                     for key, value in manifest["external_and_grading_source_sha256"].items()
                     if key.startswith("deepscaler/")})
    observed = {}
    for name, reference in expected.items():
        path = Path(name)
        # Windows工作副本可能是CRLF；与服务器源码按LF进行身份核对。
        value = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        if value != reference:
            raise ValueError(f"原源码身份与stage1运行不符，停止诊断：{name}")
        observed[name] = value
    return observed


def select_probes(samples, tokenizer_eos, count, answer_limit):
    per_benchmark = {}
    for path, row in batch_records(samples):
        tokens = row.get("prompt_token_ids")
        if not tokens or not all(type(t) is int and t >= 0 for t in tokens):
            raise ValueError(f"缺少真实prompt token，不能重建同一前缀：{path}")
        answer = valid_response_ids(row, tokenizer_eos)
        if any(type(t) is not int or t < 0 for t in answer):
            raise ValueError(f"非法回答token：{path}")
        per_benchmark.setdefault(path.parent.name, []).append((path, row, answer))
    if not per_benchmark:
        raise ValueError("样本目录内没有逐题评测batch")
    # 同一协议题目在不同模型之间用相同排序；与是否正确/是否命中异常无关。
    for bench in per_benchmark:
        per_benchmark[bench].sort(key=lambda item: question_key(item[1]))
    chosen = []
    offset = 0
    while len(chosen) < count:
        progress = False
        for bench in sorted(per_benchmark):
            if len(chosen) == count:
                break
            if offset >= len(per_benchmark[bench]):
                continue
            path, row, answer = per_benchmark[bench][offset]
            kept = answer[:answer_limit]
            chosen.append({"id": len(chosen), "benchmark": bench, "index": row["index"],
                "question_key": question_key(row), "source_file": str(path.resolve()),
                "prompt_ids": row["prompt_token_ids"], "response_ids": kept,
                "original_response_length": len(answer), "prefix_truncated_for_diagnostic": len(kept) < len(answer),
                "positions": probe_positions(len(kept)), "ground_truth": row.get("ground_truth"),
                "correct_in_saved_eval": row["correct"]})
            progress = True
        if not progress:
            break
        offset += 1
    return chosen


def prepare(project, run, step, hf_model, samples, count, answer_limit, base_model=None):
    cfg = read_json(run / "resolved_config.json")
    if cfg["algorithm"].get("adv_isreward") is not True:
        raise ValueError("要求stage1的原resolved_config，不能使用stage2配置")
    actor = run / f"global_step_{step}" / "actor"
    for rank in range(4):
        shard = actor / f"model_world_size_4_rank_{rank}.pt"
        if not shard.is_file() or not shard.stat().st_size:
            raise ValueError(f"缺少原始四卡模型分片：{shard}")
    layout = read_json(actor / "fsdp_config.json")
    if layout.get("world_size") != 4 or layout.get("FSDP_version") != 1:
        raise ValueError("首版只支持当前四卡FSDP1 checkpoint")
    ar = cfg["actor_rollout_ref"]
    if ar["actor"].get("ulysses_sequence_parallel_size") != 4:
        raise ValueError("要求原训练SP4配置")
    if (not ar["model"].get("use_remove_padding") or ar["model"].get("use_fused_kernels")
            or ar["model"].get("lora_rank", 0) or ar["model"].get("use_liger")
            or ar["model"].get("external_lib")):
        raise ValueError("首版仅支持当前Qwen2、remove_padding、无fused/LoRA/外部模型库配置")
    original_cfg = read_json(actor / "huggingface/config.json")
    exported_cfg = read_json(hf_model / "config.json")
    if original_cfg.get("model_type") != "qwen2":
        raise ValueError("当前检测适配Qwen2，其他架构需另行确认")
    for key in ("model_type", "architectures", "vocab_size", "hidden_size", "intermediate_size",
                "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "rope_theta"):
        if original_cfg.get(key) != exported_cfg.get(key):
            raise ValueError(f"导出配置不一致：{key}")
    weights = list(hf_model.glob("*.safetensors")) + list(hf_model.glob("pytorch_model*.bin"))
    if not weights:
        raise ValueError("HF目录没有模型权重，只有配置/tokenizer不算导出成功")
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        if sha256_file(actor / "huggingface" / name) != sha256_file(hf_model / name):
            raise ValueError(f"源checkpoint与HF的{name}不一致")
    eos = original_cfg.get("eos_token_id")
    eos_ids = eos if isinstance(eos, list) else [eos]
    if not all(type(t) is int and t >= 0 for t in eos_ids):
        raise ValueError("无法确定EOS ID")
    probes = select_probes(samples, eos_ids, count, answer_limit)
    source_hashes = source_check(project, run)
    base = Path(base_model or ar["model"]["path"]).resolve(strict=True)
    if not base.is_dir():
        raise ValueError("初始化用Base必须为已有本地模型目录，不允许自动下载")
    if base == hf_model:
        raise ValueError("Base不能指向待检HF模型：两边使用独立的权重加载路径")
    snapshot_paths = [actor / f"model_world_size_4_rank_{r}.pt" for r in range(4)] + weights
    snapshot_paths += [run / "resolved_config.json", run / "run_manifest.json"]
    stats = {str(path): {"bytes": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
             for path in snapshot_paths}
    return {"schema": 1, "project": str(project), "stage1_run": str(run), "step": step,
            "actor_checkpoint": str(actor), "hf_model": str(hf_model), "base_model": str(base),
            "source_hashes": source_hashes, "input_file_stats": stats,
            "resolved_config_sha256": sha256_file(run / "resolved_config.json"),
            "samples": str(samples), "probes": probes, "eos_ids": eos_ids,
            "response_prefix_limit": answer_limit, "temperature": 1.0,
            "scope": "固定前缀的Actor-SP4与HF全词表概率；不是随机生成文本比较，也不包含vLLM后端。"}


def check_inputs_unchanged(plan):
    for name, value in plan["input_file_stats"].items():
        stat = Path(name).stat()
        if stat.st_size != value["bytes"] or stat.st_mtime_ns != value["mtime_ns"]:
            raise ValueError(f"检测期间输入文件发生变化，结果不可信：{name}")


def export_receipt(hf_model, run, step):
    path = hf_model.with_name(hf_model.name + ".merge_manifest.json")
    if not path.is_file():
        return {"status": "not_available", "warning": "HF来源未知；本次比较不冒充来源认证。"}
    value = read_json(path)
    source = value.get("source", {})
    manifest = read_json(run / "run_manifest.json")
    if source.get("step") != step or source.get("run_fingerprint") != manifest.get("fingerprint"):
        raise ValueError("HF导出记录来自另一step或运行；请修正--hf-model，不能当作数值误差继续")
    return {"status": "step_and_run_match", "path": str(path), "sha256": sha256_file(path),
            "warning": "此处只核对receipt中的步数/运行，不冒充全权重哈希认证。"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", required=True)
    p.add_argument("--stage1-run", required=True)
    p.add_argument("--step", type=int, required=True)
    p.add_argument("--hf-model", required=True)
    p.add_argument("--samples", required=True, help="同一checkpoint的stepXXXX目录，含六套逐题batch")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--base-model", help="Base旧路径失效时显式指定本地副本；不下载")
    p.add_argument("--gpus", default="0,1,2,3", choices=["0,1,2,3"])
    p.add_argument("--probes", type=int, default=12)
    p.add_argument("--answer-prefix-tokens", type=int, default=256)
    p.add_argument("--max-tv", type=float, default=0.02)
    p.add_argument("--max-target-logp-diff", type=float, default=0.1)
    p.add_argument("--preflight", action="store_true", help="只读检查，不占卡、不创建输出")
    args = p.parse_args()
    if args.probes < 1 or args.answer_prefix_tokens < 2:
        p.error("probes必须为正，回答前缀长度至少为2")
    if not (0 < args.max_tv < 1 and 0 < args.max_target_logp_diff < 10):
        p.error("比较阈值必须为合理正数")
    project = Path(args.project_root).resolve(strict=True)
    run = Path(args.stage1_run).resolve(strict=True)
    hf = Path(args.hf_model).resolve(strict=True)
    samples = Path(args.samples).resolve(strict=True)
    plan = prepare(project, run, args.step, hf, samples, args.probes,
                   args.answer_prefix_tokens, args.base_model)
    plan["hf_export_receipt"] = export_receipt(hf, run, args.step)
    plan.update(max_tv=args.max_tv, max_target_logp_diff=args.max_target_logp_diff)
    output = Path(args.output_dir).resolve()
    if output.exists() or output.is_symlink():
        raise ValueError("输出目录已存在，请换v2/v3；不覆盖历史检测")
    if args.preflight:
        print(f"只读预检通过，准备{len(plan['probes'])}道题；未验证GPU前向。")
        return
    # 复用项目锁与显存检查，避免与训练/评测同时占卡。整段串行持锁。
    sys.path.insert(0, str(project))
    from entropy_replay.resources import gpu_lease
    with gpu_lease(args.gpus, threshold=1500, poll=100):
        snapshot = subprocess.run(["nvidia-smi", "--id=" + args.gpus,
            "--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits"],
            check=True, capture_output=True, text=True).stdout
        if len(snapshot.strip().splitlines()) != 4 or any("A6000" not in line for line in snapshot.strip().splitlines()):
            raise ValueError("要求物理0~3四张A6000；未启动检测")
        plan["gpu_inventory"] = snapshot
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / "plan.json", plan)
        worker = Path(__file__).with_name("probability_worker.py")
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1",
               "TRANSFORMERS_OFFLINE": "1", "WANDB_MODE": "disabled", "TOKENIZERS_PARALLELISM": "false"}
        env["PYTHONPATH"] = os.pathsep.join([str(project), str(project / "verl")])
        env.pop("WG_PREFIX", None)  # torchrun直连，不创建Ray训练集群。
        env.pop("DIST_INIT_METHOD", None)  # 不继承旧Ray会话的通信地址。
        for key in list(env):
            if key.startswith("RAY_EXPERIMENTAL_NOSET_"):
                env.pop(key)
        for backend in ("actor", "hf"):
            print(f"开始{backend}只读前向；不生成、不反传、不更新模型。", flush=True)
            command = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nnodes=1",
                       "--nproc-per-node=4", str(worker), "--backend", backend, "--output-dir", str(output)]
            with (output / f"{backend}.log").open("x", encoding="utf-8") as log:
                subprocess.run(command, cwd=project, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        check_inputs_unchanged(plan)
        rows = []
        for rank in range(4):
            rows.extend(read_json(output / f"hf_rank{rank}.json"))
        if len(rows) != len(plan["probes"]) or len({r["probe_id"] for r in rows}) != len(rows):
            raise ValueError("概率检查样本缺失/重复，不出通过结论")
        passed = all(row["within_tolerance"] for row in rows)
        result = {"status": "sampled_prefixes_within_tolerance" if passed else "discrepancy_needs_investigation",
            "rows": sorted(rows, key=lambda row: row["probe_id"]),
            "max_tv": args.max_tv, "max_target_logp_diff": args.max_target_logp_diff,
            "input_stats_unchanged": True,
            "limits": ["只验证所选题目/位置，不证明所有权重或所有上下文等价",
                       "差异可能来自数值精度/注意力后端，不自动等同于权重合并错误",
                       "未验证vLLM推理后端，也未证明压缩奖励是异常的原因"]}
        write_json(output / "comparison.json", result)
        with (output / "RESULT.md").open("x", encoding="utf-8") as handle:
            handle.write(f"# 概率一致性检查\n\n状态：{result['status']}\n\n"
                f"共{len(rows)}题。Actor直接加载原四卡分片（SP4），HF独立加载导出权重（四卡分题）。\n\n"
                "相同token输入、温度1，比较所选位置全词表分布、目标token概率及熵；不比较随机生成文本。\n\n"
                "详见comparison.json、reward_mask_check.json。通过仅支持所测前缀一致，不是全模型无故障证明。\n")
        print(f"检测完成：{result['status']}\n结果：{output / 'RESULT.md'}", flush=True)


if __name__ == "__main__":
    main()
