#!/usr/bin/env python3
"""【固定诊断集】256训练内题、128 MATH题及50条人工核查材料，不划分训练集。"""
from __future__ import annotations
import argparse
import json
import random
import sys
import tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from entropy_replay.fingerprint import question_key, file_sha256, signed, write_json_new
from entropy_replay.observations import atomic_rows


def choose_rows(rows, count, seed, excluded=()):
    keyed = {}
    for row in rows:
        key = question_key(row["prompt"])
        if key not in excluded:
            keyed.setdefault(key,row)
    if len(keyed) < count:
        raise ValueError("Not enough unique eligible diagnostic questions")
    return [keyed[k] for k in sorted(random.Random(seed).sample(sorted(keyed), count))]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-file",required=True)
    p.add_argument("--math500-file",required=True)
    p.add_argument("--pool-dir",required=True)
    p.add_argument("--output-dir",required=True)
    p.add_argument("--seed",type=int,default=20261008)
    p.add_argument("--preflight",action="store_true")
    a=p.parse_args()
    import pyarrow as pa
    import pyarrow.parquet as pq
    from entropy_replay.buffer import ReplayBuffer
    pool=ReplayBuffer(a.pool_dir)
    if file_sha256(a.train_file) != pool.manifest["training_data_sha256"]:
        raise ValueError("Development dataset must use the pool's full training dataset")
    origin=json.loads((Path(a.pool_dir)/"source_rollout_manifest.json").read_text())
    excluded={question_key(row["messages"]) for row in origin["selected_questions"]}
    train=pq.read_table(a.train_file).to_pylist()
    math=pq.read_table(a.math500_file).to_pylist()
    if len(train)!=40315 or len(math)!=500:
        raise ValueError("Require full 40315 DeepScaleR and 500 MATH questions")
    dev=choose_rows(train,256,a.seed,excluded)
    mechanism=choose_rows(math,128,a.seed)
    refs=[(key,ref) for key in sorted(pool.index) for ref in pool.index[key]]
    if len(refs)<50:
        raise ValueError("Pool has fewer than 50 audit trajectories")
    audit=[]
    for key,ref in random.Random(a.seed).sample(refs,50):
        row=pool._reader.get_batch(ref["batch"]).slice(ref["offset"],1).to_pylist()[0]
        audit.append({"question_key":key,"response_hash":ref["response_hash"],
            "question":json.loads(row["messages_json"]), "ground_truth":json.loads(row["ground_truth_json"]),
            "response":row["scoring_text"], "reasoning_issue":None,"grading_issue":None,"notes":""})
    pool.close()
    output=Path(a.output_dir).resolve()
    allowed=ROOT/"data/entropy_replay"
    if not output.is_relative_to(allowed) or output==allowed:
        raise ValueError("Probe output must be a new data/entropy_replay subdirectory")
    if a.preflight:
        print("Preflight passed: 256 training-internal, 128 MATH, 50 audit; no files/GPU/W&B")
        return
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    staging=Path(tempfile.mkdtemp(prefix=output.name+"-",dir=output.parent))
    pq.write_table(pa.Table.from_pylist(dev),staging/"development256.parquet")
    pq.write_table(pa.Table.from_pylist(mechanism),staging/"math128.parquet")
    atomic_rows(staging/"manual_audit50.jsonl",audit)
    write_json_new(staging/"probes_manifest.json",signed({"seed":a.seed,
        "train_sha256":file_sha256(a.train_file),"math_sha256":file_sha256(a.math500_file),
        "pool_fingerprint":pool.manifest["fingerprint"],"excluded_pool_questions":len(excluded),
        "development_keys":[question_key(r["prompt"]) for r in dev],
        "math_keys":[question_key(r["prompt"]) for r in mechanism],
        "file_sha256":{f:file_sha256(staging/f) for f in ("development256.parquet","math128.parquet","manual_audit50.jsonl")},
        "warning":"development remains in full training data; not held-out generalization; manual audit initially unreviewed"}))
    staging.rename(output)
    print(output)

if __name__ == "__main__":
    main()
