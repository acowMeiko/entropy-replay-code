"""【成本口径】租卡后的任务墙钟×4，不等于GPU kernel忙碌时间。"""
from __future__ import annotations
from contextlib import contextmanager
from datetime import datetime,timezone
import time
import json
from pathlib import Path
from .observations import atomic_rows


@contextmanager
def task_cost(path, label, gpu_count=4):
    started=datetime.now(timezone.utc).isoformat()
    begin=time.monotonic()
    status="failed"
    try:
        yield
        status="completed"
    finally:
        elapsed=time.monotonic()-begin
        target=Path(path)
        previous=[json.loads(line) for line in target.read_text().splitlines()] if target.exists() else []
        atomic_rows(target,[*previous,{"task":label,"started_utc":started,
            "finished_utc":datetime.now(timezone.utc).isoformat(),"status":status,
            "elapsed_seconds":elapsed,"gpu_count":gpu_count,
            "allocated_gpu_hours":gpu_count*elapsed/3600,
            "definition":"wall time after project GPU lease; includes init/validation/IO, not kernel busy time"}])
