#!/usr/bin/env python3
"""【新增导出】验证四卡Actor分片，调用原model_merger；不移动或删除原checkpoint。"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from entropy_replay.fingerprint import file_sha256, model_identity, read_signed, signed, write_json_new, verify_sources
from entropy_replay.resources import parse_gpu_ids


def check_checkpoint(run, step):
    run = Path(run).resolve(strict=True)
    manifest = read_signed(run / "run_manifest.json")
    if step < 1:
        raise ValueError("checkpoint步数必须为正")
    actor = run / f"global_step_{step}" / "actor"
    paths = [actor / f"model_world_size_4_rank_{i}.pt" for i in range(4)]
    if any(not p.is_file() or p.stat().st_size == 0 for p in paths):
        raise ValueError("缺少四个非空Actor分片")
    if not (actor / "huggingface/config.json").is_file():
        raise ValueError("缺少checkpoint模型配置")
    layout = json.loads((actor / "fsdp_config.json").read_text())
    if layout.get("world_size", 4) != 4:
        raise ValueError("checkpoint不是四卡布局")
    return manifest, actor, paths


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--step", type=int, required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--gpus", default="0,1,2,3",
                   help="Physical GPUs used only while merging; training shards remain four-way")
    p.add_argument("--preflight", action="store_true")
    args = p.parse_args()
    verify_sources()
    parse_gpu_ids(args.gpus)
    manifest, actor, paths = check_checkpoint(args.run_dir, args.step)
    output = Path(args.output_dir).resolve()
    allowed = (ROOT / "outputs/entropy_replay").resolve()
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError("HF导出必须写入新项目outputs/entropy_replay子目录")
    if args.preflight:
        print("四卡checkpoint结构检查通过；未加载权重或创建目录")
        return
    from entropy_replay.resources import gpu_lease
    with gpu_lease(args.gpus):
        source = {"run_fingerprint": manifest["fingerprint"], "step": args.step,
                  "actor_sha256": {p.name: file_sha256(p) for p in paths}}
        marker = output.with_name(output.name + ".merge_manifest.json")
        if output.exists():
            if not marker.exists():
                # 原子发布后父进程中断：只接管有完整来源receipt、且权重匹配的目录。
                matches = []
                for receipt in output.parent.glob(output.name+"-merge-*.receipt.json"):
                    value = read_signed(receipt)
                    if value["source"] == source and value["model_identity"] == model_identity(output):
                        matches.append(receipt)
                if len(matches) != 1:
                    raise ValueError("目标存在但无法证明完整来源，保留文件并停止")
                matches[0].replace(marker)
            previous = read_signed(marker)
            if previous["source"] != source or previous["model_identity"] != model_identity(output):
                raise ValueError("已导出模型来源或内容变化")
            return
        output.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=output.name+"-merge-", dir=output.parent))
        receipt = staging.with_name(staging.name+".receipt.json")
        env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT), str(ROOT / "verl")])}
        subprocess.run([sys.executable, "-m", "verl.model_merger", "merge", "--backend", "fsdp",
                        "--local_dir", str(actor), "--target_dir", str(staging)], check=True, cwd=ROOT, env=env)
        write_json_new(receipt, signed({"source": source, "model_identity": model_identity(staging)}))
        staging.rename(output)
        receipt.replace(marker)
        print(f"HF模型导出完成：{output}")


if __name__ == "__main__":
    main()
