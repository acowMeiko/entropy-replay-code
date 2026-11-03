"""三张3090独立诊断入口；原check_model.py四卡行为完全不变。"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

from common import read_json, write_json
from check_model import check_inputs_unchanged, export_receipt, prepare


def worker_environment(project):
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1", "WANDB_MODE": "disabled", "TOKENIZERS_PARALLELISM": "false"}
    env["PYTHONPATH"] = os.pathsep.join([str(project), str(project / "verl")])
    for key in list(env):
        if key in ("WG_PREFIX", "DIST_INIT_METHOD") or key.startswith("RAY_EXPERIMENTAL_NOSET_"):
            env.pop(key)
    return env


def run_logged(command, path, project, env):
    with path.open("x", encoding="utf-8") as log:
        subprocess.run(command, cwd=project, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


def validate_rows(plan, workers):
    rows = [row for worker in workers for row in worker["rows"]]
    expected = {probe["id"]: probe for probe in plan["probes"]}
    if len(rows) != len(expected) or {r["probe_id"] for r in rows} != set(expected):
        raise ValueError("HF检查题目缺失、重复或与计划不符")
    for row in rows:
        probe = expected[row["probe_id"]]
        if (row["benchmark"] != probe["benchmark"] or row["index"] != probe["index"]
                or row["response_positions"] != probe["positions"]
                or row["physical_gpu"] != 5 + probe["id"] % 3
                or row["finite_and_normalized"] is not True
                or row["actor_sp4_comparison"] != "not_tested"):
            raise ValueError("HF检查元数据、设备映射或有限性标记异常")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", required=True)
    p.add_argument("--stage1-run", required=True)
    p.add_argument("--step", type=int, required=True)
    p.add_argument("--hf-model", required=True)
    p.add_argument("--samples", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--gpus", choices=["5,6,7"], default="5,6,7")
    p.add_argument("--base-model")
    p.add_argument("--probes", type=int, default=12)
    p.add_argument("--answer-prefix-tokens", type=int, default=256)
    p.add_argument("--preflight", action="store_true", help="只读预检，不占卡、不创建结果")
    p.add_argument("--weights-only", action="store_true", help="仅CPU权重核对，不查询/占用GPU")
    args = p.parse_args()
    if args.probes < 1 or not 2 <= args.answer_prefix_tokens <= 256:
        p.error("probes必须为正，三卡版回答前缀长度范围2~256")
    if args.preflight and args.weights_only:
        p.error("--preflight与--weights-only不能同时使用")
    project = Path(args.project_root).resolve(strict=True)
    run = Path(args.stage1_run).resolve(strict=True)
    hf = Path(args.hf_model).resolve(strict=True)
    samples = Path(args.samples).resolve(strict=True)
    plan = prepare(project, run, args.step, hf, samples, args.probes,
                   args.answer_prefix_tokens, args.base_model)
    config = read_json(hf / "config.json")
    # FP32独立模型需放进24GiB；首版仅开放当前1.5B，避免7B误占卡后OOM。
    if config.get("hidden_size") != 1536 or config.get("num_hidden_layers") != 28:
        raise ValueError("三卡轻量版当前仅适配Distill-Qwen-1.5B，7B不能沿用此显存预算")
    if any(len(r["prompt_ids"]) + len(r["response_ids"]) > 4352 for r in plan["probes"]):
        raise ValueError("诊断上下文超过4352；不静默截断题目或缩减预算")
    plan.update(mode="weights_cpu_hf_3090", physical_gpus=args.gpus, actor_sp4="not_tested",
        hf_export_receipt=export_receipt(hf, run, args.step),
        scope="CPU逐参数核对FP32→BF16导出，三卡HF分题前向与奖励/掩码；不验证原Actor/SP4或vLLM。")
    output = Path(args.output_dir).resolve()
    if output.exists() or output.is_symlink():
        raise ValueError("输出目录已存在，请改v2/v3；不覆盖旧结果")
    if args.preflight:
        print(f"三卡只读预检通过：{len(plan['probes'])}题，GPU=5,6,7；未运行权重或GPU检查。")
        return
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "plan.json", plan)
    env = worker_environment(project)
    cpu_env = {**env, "CUDA_VISIBLE_DEVICES": ""}
    print(f"CPU核对原四份分片；进度：{output / 'weights_cpu.log'}", flush=True)
    run_logged([sys.executable, str(Path(__file__).with_name("weights_cpu.py")),
        "--output-dir", str(output)], output / "weights_cpu.log", project, cpu_env)
    check_inputs_unchanged(plan)
    if args.weights_only:
        write_json(output / "status.json", {"weights": "checked", "hf_forward": "not_tested", "actor_sp4": "not_tested"})
        print("CPU权重核对结束，GPU前向与Actor/SP4均未检查。", flush=True)
        return
    sys.path.insert(0, str(project))
    from entropy_replay.resources import gpu_lease
    with gpu_lease(args.gpus, threshold=1500, poll=100):
        inventory = subprocess.run(["nvidia-smi", "--id=5,6,7", "--query-gpu=index,name,memory.total",
            "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True).stdout
        lines = [line.split(",") for line in inventory.strip().splitlines()]
        if (len(lines) != 3 or {line[0].strip() for line in lines} != {"5", "6", "7"}
                or any("3090" not in line[1] or int(line[2].strip()) < 23000 for line in lines)):
            raise ValueError("要求物理5,6,7三张24GiB的3090；不启动其他卡")
        env = worker_environment(project)  # 获取gpu_lease设置的CUDA_VISIBLE_DEVICES=5,6,7。
        write_json(output / "gpu_inventory.json", {"inventory": inventory})
        print(f"开始三卡HF分题前向；进度：{output / 'hf3090.log'}", flush=True)
        run_logged([sys.executable, "-m", "torch.distributed.run", "--standalone", "--nnodes=1",
            "--nproc-per-node=3", str(Path(__file__).with_name("hf_worker_3090.py")),
            "--output-dir", str(output)], output / "hf3090.log", project, env)
    check_inputs_unchanged(plan)
    workers = [read_json(output / f"hf3090_rank{rank}.json") for rank in range(3)]
    rows = validate_rows(plan, workers)
    if not (output / "reward_mask_check.json").is_file():
        raise ValueError("奖励/掩码报告缺失，不给完成结论")
    result = {"status": "weights_match_hf_forward_finite_actor_sp4_NOT_TESTED",
        "actor_sp4": "not_tested", "vllm": "not_tested", "input_stats_unchanged": True,
        "rows": sorted(rows, key=lambda r: r["probe_id"]), "worker_memory": [
            {k: v for k, v in worker.items() if k != "rows"} for worker in workers]}
    write_json(output / "comparison.json", result)
    with (output / "RESULT.md").open("x", encoding="utf-8") as handle:
        handle.write("# 三张3090诊断结果\n\n原Actor/SP4：**未检查**。vLLM：未检查。\n\n"
            "CPU逐参数核对已通过，原FP32权重经预期BF16转换后与HF逐元素一致。\n\n"
            f"HF在物理5、6、7卡分题，完成{len(rows)}个固定前缀前向，概率有限且归一。\n\n"
            "这不是原Actor与HF概率一致性的证明，不能据此排除原SP4运行问题。\n\n"
            "详见weights_check.json、comparison.json、reward_mask_check.json；后者是重评分而非历史训练张量。\n")
    print(f"三卡检查结束；Actor/SP4未检查。结果：{output / 'RESULT.md'}", flush=True)


if __name__ == "__main__":
    main()
