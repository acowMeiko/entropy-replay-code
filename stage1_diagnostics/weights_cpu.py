"""三卡诊断的CPU权重核对：不调用原合并器、不生成新模型、不接触CUDA。"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from common import read_json, write_json


def compare_piece(source, exported):
    """只允许已声明的FP32→BF16转换，转换后要求逐元素完全相等。"""
    import torch
    if source.dtype != torch.float32 or exported.dtype != torch.bfloat16:
        raise ValueError("本检查要求原分片FP32、HF权重BF16，不静默接受其他精度")
    if source.shape != exported.shape:
        raise ValueError("原分片切片与HF切片形状不一致")
    mismatch = 0
    max_error = 0.0
    for start in range(0, source.shape[0], 1024):
        a, b = source[start:start + 1024], exported[start:start + 1024]
        if not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise ValueError("权重中存在NaN/Inf，禁止给出通过结论")
        mismatch += int((a.to(torch.bfloat16) != b).sum())
        max_error = max(max_error, float((a - b.float()).abs().max()))
    return {"elements": source.numel(), "mismatch_after_bf16_cast": mismatch,
            "max_abs_error_before_cast": max_error}


def hf_index(hf):
    """明确检查全部HF参数，包括多safetensors分片，不忽略额外权重。"""
    from safetensors import safe_open
    mapping = {}
    for path in sorted(hf.glob("*.safetensors")):
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            for key in handle.keys():
                if key in mapping:
                    raise ValueError(f"HF出现重复参数：{key}")
                mapping[key] = path
    if not mapping:
        raise ValueError("三卡版目前只接受safetensors导出权重")
    return mapping


def check_weights(plan, output):
    import torch
    from safetensors import safe_open
    from torch.distributed.tensor import DTensor
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or torch.cuda.is_initialized():
        raise ValueError("权重核对必须在隐藏GPU的独立CPU进程运行")
    torch.set_num_threads(4)
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        available_kib = next((int(line.split()[1]) for line in meminfo.read_text().splitlines()
                              if line.startswith("MemAvailable:")), None)
        if available_kib is None or available_kib < 20 * 1024**2:
            raise ValueError("CPU核对需要至少20GiB可用主机内存；不占用GPU补偿内存不足")
    shards = []
    # 【只读】加载原分片，不恢复优化器，不调用原model_merger，避免同一错误路径自我验证。
    for rank in range(4):
        path = Path(plan["actor_checkpoint"]) / f"model_world_size_4_rank_{rank}.pt"
        shards.append(torch.load(path, map_location="cpu", weights_only=False))
        print(f"CPU已读取原分片 {rank + 1}/4", flush=True)
    mapping = hf_index(Path(plan["hf_model"]))
    keys = set(shards[0])
    if any(set(shard) != keys for shard in shards) or set(mapping) != keys:
        raise ValueError("四个原分片与HF的参数集合不一致")
    rows = []
    with torch.no_grad():
        for index, key in enumerate(sorted(keys)):
            tensors = [shard.pop(key) for shard in shards]
            if any(not isinstance(t, DTensor) for t in tensors):
                raise ValueError(f"不支持的非DTensor参数：{key}")
            shape = tuple(tensors[0].shape)
            placements = tensors[0].placements
            if len(placements) != 1 or not shape or shape[0] < 1:
                raise ValueError(f"不支持的分片布局：{key}")
            placement = placements[0]
            if not (placement.is_replicate() or (placement.is_shard() and placement.dim == 0)):
                raise ValueError(f"当前只支持沿维度0分片或复制参数：{key}")
            for t in tensors:
                if (tuple(t.shape) != shape or t.placements != placements
                        or t.device_mesh.mesh.tolist() != [0, 1, 2, 3]
                        or tuple(t.device_mesh.mesh_dim_names) != ("fsdp",)
                        or t._local_tensor.device.type != "cpu"):
                    raise ValueError(f"分片元数据不一致：{key}")
            with safe_open(str(mapping[key]), framework="pt", device="cpu") as handle:
                exported = handle.get_tensor(key)
            if tuple(exported.shape) != shape:
                raise ValueError(f"HF完整参数形状不一致：{key}")
            rank_results = []
            chunk = (shape[0] + 3) // 4
            for rank, t in enumerate(tensors):
                if placement.is_replicate():
                    reference = exported
                else:
                    start = min(rank * chunk, shape[0])
                    end = min(start + chunk, shape[0])
                    reference = exported[start:end]
                rank_results.append(compare_piece(t._local_tensor, reference))
            rows.append({"parameter": key, "shape": list(shape), "ranks": rank_results,
                "mismatched_elements": sum(r["mismatch_after_bf16_cast"] for r in rank_results)})
            if (index + 1) % 50 == 0:
                print(f"CPU参数核对 {index + 1}/{len(keys)}", flush=True)
            del exported, tensors
    if torch.cuda.is_initialized():
        raise ValueError("CPU检查意外初始化CUDA，停止")
    mismatch = sum(row["mismatched_elements"] for row in rows)
    result = {"status": "all_weights_match_after_bf16_cast" if mismatch == 0 else "weight_mismatch",
        "parameters": len(rows), "mismatched_elements": mismatch, "rows": rows,
        "cuda_initialized": False,
        "scope": "原四份FP32分片与HF逐元素核对；允许且仅允许预期BF16舍入，不验证Actor/SP4前向。"}
    write_json(output / "weights_check.json", result)
    return mismatch == 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", required=True)
    args = p.parse_args()
    output = Path(args.output_dir).resolve(strict=True)
    if not check_weights(read_json(output / "plan.json"), output):
        raise SystemExit("权重不一致，已保存weights_check.json；不启动GPU")


if __name__ == "__main__":
    main()
