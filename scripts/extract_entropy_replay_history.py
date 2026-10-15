#!/usr/bin/env python3
"""【历史数据】从原stage1 .wandb文件离线导出，不联系W&B，不改旧运行。"""
import argparse
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from entropy_replay.observations import extract_wandb_history


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    output = Path(args.output).resolve()
    if not output.is_relative_to((ROOT / "outputs/entropy_replay").resolve()):
        raise ValueError("历史导出仅写入新项目输出目录")
    output.parent.mkdir(parents=True, exist_ok=True)
    extract_wandb_history(args.source, output)
    print(f"已导出历史标量：{output}")


if __name__ == "__main__":
    main()
