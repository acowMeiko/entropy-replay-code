"""【新增资源入口】本项目GPU任务共用前四卡锁；不预约或终止其他用户任务。"""
from __future__ import annotations
from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
import time
from .fingerprint import PROJECT_ROOT

GPU_IDS = "0,1,2,3"


def gpu_snapshot():
    result = subprocess.run(
        ["nvidia-smi", "--id=" + GPU_IDS,
         "--query-gpu=index,uuid,memory.used", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True)
    rows = {}
    for line in result.stdout.splitlines():
        index, uuid, memory = [part.strip() for part in line.split(",")]
        if index in rows or not uuid.startswith("GPU-"):
            raise ValueError("GPU查询包含重复编号或无效UUID")
        rows[index] = (uuid, int(memory))
    if set(rows) != set(GPU_IDS.split(",")):
        raise ValueError("GPU查询未完整返回0～3，不推断空闲状态")
    return rows


@contextmanager
def gpu_lease(threshold=None, poll=None):
    """锁覆盖整个GPU子进程生命周期；帮助/预检不要调用此函数。"""
    import fcntl
    threshold = int(os.environ.get("GPU_MEMORY_THRESHOLD_MIB", "1500")) if threshold is None else threshold
    poll = int(os.environ.get("GPU_POLL_SECONDS", "100")) if poll is None else poll
    if threshold <= 0 or poll <= 0:
        raise ValueError("显存阈值和检查间隔必须为正")
    directory = PROJECT_ROOT / "outputs"
    directory.mkdir(exist_ok=True)
    with (directory / ".gpu_0_3.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        while True:
            rows = gpu_snapshot()
            if all(memory < threshold for _, memory in rows.values()):
                uuids = ",".join(rows[index][0] for index in GPU_IDS.split(","))
                os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
                # 【vLLM 0.8.5兼容修正】其设备探测会int()解析可见设备，不能传GPU UUID。
                # UUID仍保留用于身份观测；不再作为CUDA可见设备列表。
                os.environ["CUDA_VISIBLE_DEVICES"] = GPU_IDS
                os.environ["ENTROPY_GPU_UUIDS"] = uuids
                break
            print("等待GPU 0～3空闲：" + ", ".join(
                f"{index}={rows[index][1]}MiB" for index in GPU_IDS.split(",")), flush=True)
            time.sleep(poll)
        yield


def run_gpu(command, **kwargs):
    """用于没有自身锁的权重导出等工具；已持锁的训练/采样不要再嵌套调用。"""
    with gpu_lease():
        return subprocess.run(command, check=True, **kwargs)
