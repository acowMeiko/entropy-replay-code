#!/usr/bin/env python3
# 【数据准备】读取本机原始测试数据并生成parquet/清单；输出目录必须全新。
# 【2026-10-11修改】增加AIME24、Minerva、Olympiad，多参考和三套兼容。见ENTROPY_STAGE2_PIPELINE_GUIDE.md。
"""Prepare MATH-500/AMC/GSM8K full and fixed smoke test inputs outside verl."""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from entropy_replay.benchmarks import prepare_suite


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--math-file", default=str(ROOT / "data/deepscaler/math.parquet"))
    parser.add_argument("--amc-file", default=str(ROOT / "data/deepscaler/amc.parquet"))
    parser.add_argument("--aime-file")
    parser.add_argument("--minerva-file")
    parser.add_argument("--olympiad-file")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--gsm8k-file", help="Official raw test split: local JSONL or parquet with question/answer")
    source.add_argument("--download-gsm8k", action="store_true", help="Explicitly download openai/gsm8k main test")
    parser.add_argument("--gsm8k-revision", default="main", help="Dataset revision; pinned commit preferred")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--smoke-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261008)
    args = parser.parse_args()
    extra = {"aime24": args.aime_file, "minerva": args.minerva_file, "olympiad": args.olympiad_file}
    if any(extra.values()) and not all(extra.values()):
        parser.error("六套评测需要同时提供aime/minerva/olympiad三个文件")
    inputs = {"math500": args.math_file, "amc": args.amc_file}
    if all(extra.values()):
        inputs.update(extra)
    output = Path(args.output_dir).resolve()
    if output.exists() or output.is_relative_to((ROOT / "verl").resolve()):
        raise ValueError("Choose a fresh output directory outside verl")
    provenance = {"gsm8k_dataset": "openai/gsm8k", "configuration": "main", "split": "test"}
    if args.download_gsm8k:
        from datasets import load_dataset
        import tempfile
        provenance["revision_requested"] = args.gsm8k_revision
        dataset = load_dataset("openai/gsm8k", "main", split="test", revision=args.gsm8k_revision)
        provenance["hf_dataset_fingerprint"] = dataset._fingerprint
        with tempfile.TemporaryDirectory(prefix="entropy-gsm8k-") as temporary:
            raw = Path(temporary) / "gsm8k_test.parquet"
            dataset.to_parquet(str(raw))
            result = prepare_suite({**inputs, "gsm8k": raw},
                                   output, args.smoke_size, args.seed, provenance=provenance)
    else:
        provenance["source"] = "user-provided raw test file; verify official test provenance"
        result = prepare_suite({**inputs, "gsm8k": args.gsm8k_file},
                               output, args.smoke_size, args.seed, provenance=provenance)
    print(f"Prepared test suite: {output}; fingerprint={result['fingerprint']}")
    print("Full rows: " + ", ".join(f"{k}={v['rows']}" for k, v in result["sources"].items()))
    print("Smoke subsets are NOT paper results.")


if __name__ == "__main__":
    main()
