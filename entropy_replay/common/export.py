"""训练 checkpoint 到 Hugging Face 目录的显式导出。"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def export_hf(project_root: Path, run_dir: str, step: int, target_dir: str) -> None:
    source = Path(run_dir) / f"global_step_{step}" / "actor"
    target = Path(target_dir)
    if not source.is_dir():
        raise FileNotFoundError(f"训练完成但缺少 actor checkpoint：{source}")
    if target.exists():
        raise FileExistsError(f"HF 导出目录已存在：{target}")
    subprocess.run([
        sys.executable, "-B", "-m", "verl.model_merger", "merge",
        "--backend", "fsdp", "--local_dir", str(source), "--target_dir", str(target),
    ], check=True, cwd=project_root)
