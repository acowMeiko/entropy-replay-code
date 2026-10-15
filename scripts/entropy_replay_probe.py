#!/usr/bin/env python3
"""【熵分析入口】freeze固定128题前缀；measure在前四卡上只读推理。"""
import argparse
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from entropy_replay.entropy_probe import freeze_prefixes, measure_prefixes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    freeze = sub.add_parser("freeze")
    freeze.add_argument("--reference-rollout", required=True)
    measure = sub.add_parser("measure")
    measure.add_argument("--model-path", required=True)
    measure.add_argument("--prefix-dir", required=True)
    for parser in (freeze, measure):
        parser.add_argument("--output-dir", required=True)
    args = p.parse_args()
    output = Path(args.output_dir).resolve()
    if not output.is_relative_to((ROOT / "outputs/entropy_replay").resolve()):
        raise ValueError("实验输出必须在新项目输出目录")
    if args.action == "freeze":
        freeze_prefixes(args.reference_rollout, output)
    else:
        measure_prefixes(args.model_path, args.prefix_dir, output)


if __name__ == "__main__":
    main()
