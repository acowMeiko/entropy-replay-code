#!/usr/bin/env python3
"""实验A：重新计算固定正确池的熵方向，预检不加载GPU框架。"""
import argparse
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path", required=True)
    p.add_argument("--pool-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--questions", type=int, default=128)
    p.add_argument("--seed", type=int, default=20261008)
    p.add_argument("--direction-eps", type=float, default=1e-6)
    p.add_argument("--preflight", action="store_true")
    a = p.parse_args()
    output = Path(a.output_dir).resolve()
    if not output.is_relative_to(ROOT / "outputs/entropy_replay") or output == ROOT / "outputs/entropy_replay":
        raise ValueError("诊断输出必须在新项目outputs/entropy_replay子目录")
    from entropy_replay.edcr_diagnostics import run_diagnostic
    run_diagnostic(a.model_path, a.pool_dir, output, a.preflight, a.seed, a.questions, a.direction_eps)

if __name__ == "__main__":
    main()
