#!/usr/bin/env python3
# 【模型清单】登记/检查模型来源身份；不负责训练或合并权重。
# 【本轮修改】仅补充中文检查说明，不改变原有执行语句；详细改动见CODE_GUIDE_ZH.md。
"""Export/verify portable HF identities without copying weights or optimizer states."""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from entropy_replay.fingerprint import model_identity, read_signed, signed, write_json_new


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    export = sub.add_parser("export")
    export.add_argument("--model-dir", required=True)
    export.add_argument("--run-dir", required=True)
    export.add_argument("--step", required=True, type=int)
    export.add_argument("--output", required=True)
    verify = sub.add_parser("verify")
    verify.add_argument("--model-dir", required=True)
    verify.add_argument("--manifest", required=True)
    args = p.parse_args()
    model = Path(args.model_dir).resolve(strict=True)
    if args.command == "verify":
        expected = read_signed(args.manifest)
        if expected["model_identity"] != model_identity(model):
            raise ValueError("Returned HF model files do not match the export manifest")
        print("HF model identity verified; safe to use as a read-only inference input")
        return
    output = Path(args.output).resolve()
    if output.is_relative_to(model) or output.is_relative_to((ROOT / "verl").resolve()):
        raise ValueError("Save artifact manifests outside the model and verl directories")
    if args.step < 1:
        raise ValueError("Specify an actual checkpoint step")
    run = Path(args.run_dir).resolve(strict=True)
    run_manifest = read_signed(run / "run_manifest.json")
    checkpoint = run / f"global_step_{args.step}" / "actor"
    if not checkpoint.is_dir():
        raise ValueError("Corresponding original Actor checkpoint directory is missing")
    output.parent.mkdir(parents=True, exist_ok=True)
    identity = model_identity(model)
    write_json_new(output, signed({
        "schema_version": 1, "model_identity": identity,
        "checkpoint_step": args.step, "source_run": run_manifest,
        "warning": "Caller declares HF/checkpoint pairing; export hashing does not prove a correct FSDP merge"}))
    print(f"Saved {output}; weight bytes: {sum(w['size'] for w in identity['weight_file_sha256'])}")


if __name__ == "__main__":
    main()
