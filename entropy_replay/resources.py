"""Project-local GPU leases; never reserve or terminate another user's work."""
from __future__ import annotations
from contextlib import contextmanager, ExitStack
import os
from pathlib import Path
import re
import subprocess
import time
from .fingerprint import PROJECT_ROOT

GPU_IDS = "0,1,2,3"


def parse_gpu_ids(gpu_ids=GPU_IDS):
    """Return canonical, distinct physical GPU indices without touching CUDA."""
    if not isinstance(gpu_ids, str) or not gpu_ids:
        raise ValueError("GPU IDs must be a non-empty comma-separated string")
    result = gpu_ids.split(",")
    if (any(not re.fullmatch(r"0|[1-9][0-9]*", value) for value in result)
            or len(set(result)) != len(result)):
        raise ValueError("GPU IDs must be distinct canonical non-negative integers")
    return tuple(result)


def validate_tensor_parallel_config(model_config, tensor_parallel_size):
    """Mirror vLLM's attention/KV-head divisibility rules before GPU startup."""
    if not isinstance(tensor_parallel_size, int) or tensor_parallel_size < 1:
        raise ValueError("Tensor parallel size must be positive")
    attention_heads = model_config.get("num_attention_heads")
    if not isinstance(attention_heads, int) or attention_heads < 1:
        raise ValueError("Model config must declare positive num_attention_heads")
    if attention_heads % tensor_parallel_size:
        raise ValueError("Model attention heads are not divisible by tensor parallel size")
    kv_heads = model_config.get("num_key_value_heads", attention_heads)
    if not isinstance(kv_heads, int) or kv_heads < 1:
        raise ValueError("Model config must declare positive num_key_value_heads")
    compatible = (kv_heads % tensor_parallel_size == 0 if kv_heads >= tensor_parallel_size
                  else tensor_parallel_size % kv_heads == 0)
    if not compatible:
        raise ValueError(
            f"vLLM cannot partition/replicate {kv_heads} KV heads across TP{tensor_parallel_size}")
    return {"num_attention_heads": attention_heads, "num_key_value_heads": kv_heads,
            "tensor_parallel_size": tensor_parallel_size}


def gpu_snapshot(gpu_ids=GPU_IDS):
    ids = parse_gpu_ids(gpu_ids)
    result = subprocess.run(
        ["nvidia-smi", "--id=" + ",".join(ids),
         "--query-gpu=index,uuid,memory.used", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True)
    rows = {}
    for line in result.stdout.splitlines():
        index, uuid, memory = [part.strip() for part in line.split(",")]
        if index in rows or not uuid.startswith("GPU-"):
            raise ValueError("GPU查询包含重复编号或无效UUID")
        rows[index] = (uuid, int(memory))
    if set(rows) != set(ids):
        raise ValueError("GPU query did not return every requested device")
    return rows


@contextmanager
def gpu_lease(gpu_ids=GPU_IDS, threshold=None, poll=None):
    """锁覆盖整个GPU子进程生命周期；帮助/预检不要调用此函数。"""
    import fcntl
    ids = parse_gpu_ids(gpu_ids)
    canonical = ",".join(ids)
    threshold = int(os.environ.get("GPU_MEMORY_THRESHOLD_MIB", "1500")) if threshold is None else threshold
    poll = int(os.environ.get("GPU_POLL_SECONDS", "100")) if poll is None else poll
    if threshold <= 0 or poll <= 0:
        raise ValueError("显存阈值和检查间隔必须为正")
    directory = PROJECT_ROOT / "outputs"
    directory.mkdir(exist_ok=True)
    # One lock per physical card prevents partially overlapping evaluation sets.
    # Any use of cards 0-3 normally also takes the historical aggregate lock so
    # older pool/training processes (which know only that lock) remain coordinated.
    # The audited parallel-evaluation launcher may explicitly opt into independent
    # single-card leases after it has verified that no aggregate 0-3 job is active.
    independent = os.environ.get("ENTROPY_INDEPENDENT_GPU_LEASES", "0")
    if independent not in ("0", "1"):
        raise ValueError("ENTROPY_INDEPENDENT_GPU_LEASES must be 0 or 1")
    lock_names = [f".gpu_{index}.lock" for index in sorted(ids, key=int)]
    if independent != "1" and set(ids) & set(GPU_IDS.split(",")):
        lock_names.insert(0, ".gpu_0_3.lock")
    with ExitStack() as stack:
        for lock_name in lock_names:
            lock = stack.enter_context((directory / lock_name).open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX)
        while True:
            rows = gpu_snapshot(canonical)
            if all(memory < threshold for _, memory in rows.values()):
                uuids = ",".join(rows[index][0] for index in ids)
                os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
                # 【vLLM 0.8.5兼容修正】其设备探测会int()解析可见设备，不能传GPU UUID。
                # UUID仍保留用于身份观测；不再作为CUDA可见设备列表。
                os.environ["CUDA_VISIBLE_DEVICES"] = canonical
                os.environ["ENTROPY_GPU_UUIDS"] = uuids
                break
            print("等待GPU空闲：" + ", ".join(
                f"{index}={rows[index][1]}MiB" for index in ids), flush=True)
            time.sleep(poll)
        yield


def run_gpu(command, gpu_ids=GPU_IDS, **kwargs):
    """用于没有自身锁的权重导出等工具；已持锁的训练/采样不要再嵌套调用。"""
    with gpu_lease(gpu_ids):
        return subprocess.run(command, check=True, **kwargs)
