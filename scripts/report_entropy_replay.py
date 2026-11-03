#!/usr/bin/env python3
"""【图表入口】根据pipeline生成的report_spec.json更新Excel及PNG/SVG，不做推理。"""
import argparse
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from entropy_replay.reporting import build_report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--spec", required=True)
    p.add_argument("--output-dir", required=True)
    args = p.parse_args()
    output = Path(args.output_dir).resolve()
    if not output.is_relative_to((ROOT / "outputs/entropy_replay").resolve()):
        raise ValueError("报告必须写入新项目输出目录")
    build_report(args.spec, output)


if __name__ == "__main__":
    main()
