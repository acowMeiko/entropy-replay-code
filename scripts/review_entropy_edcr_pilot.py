#!/usr/bin/env python3
"""【人工止损记录】先读100步G1/G2开发诊断，再显式允许400步；默认拒绝。"""
import argparse
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from entropy_replay.edcr_protocol import coverage_review, completed_run, paired_scientific_config
from entropy_replay.fingerprint import read_signed, signed, write_json_new, model_identity, file_sha256
from entropy_replay.evaluation import load_evaluation, summarize, verify_evaluation_protocol

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--g1-run",required=True)
    p.add_argument("--g2-run",required=True)
    p.add_argument("--g1-development",required=True)
    p.add_argument("--g2-development",required=True)
    p.add_argument("--probes-dir",required=True)
    p.add_argument("--notes",required=True,help="人工检查稳定性和趋势后的结论，不填测试集调参结论")
    p.add_argument("--allow-formal",action="store_true")
    p.add_argument("--output",required=True)
    a=p.parse_args()
    if not completed_run(a.g1_run,100) or not completed_run(a.g2_run,100):
        raise ValueError("G1/G2 must have completed 100-step pilots")
    coverage=coverage_review(a.g2_run)
    probes=read_signed(Path(a.probes_dir)/"probes_manifest.json")
    m1,g1=load_evaluation(a.g1_development)
    m2,g2=load_evaluation(a.g2_development)
    verify_evaluation_protocol(m2,m1)
    if (set(g1)!=set(probes["development_keys"]) or set(g2)!=set(g1)
            or m1["data_sha256"]!=probes["file_sha256"]["development256.parquet"]
            or m2["data_sha256"]!=m1["data_sha256"]):
        raise ValueError("Review must use the frozen 256 training-internal questions")
    for label,run,manifest in (("G1",a.g1_run,m1),("G2",a.g2_run,m2)):
        marker=Path(run).parent/"edcr_models"/f"{label}_100.merge_manifest.json"
        receipt=read_signed(marker)
        original=read_signed(Path(run)/"run_manifest.json")
        replay=original["resolved_config"]["actor_rollout_ref"]["actor"].get("replay",{})
        if replay.get("mode")!="short_correct" or replay.get("token_policy") != ("full" if label=="G1" else "entropy_direction"):
            raise ValueError("Pilot groups are not the declared G1 full / G2 EDCR controls")
        if receipt["source"]["step"]!=100 or receipt["source"]["run_fingerprint"]!=original["fingerprint"]:
            raise ValueError("Development model export does not belong to the corresponding 100-step pilot")
        for field in ("model_metadata_sha256","weight_file_sha256"):
            if manifest[field]!=receipt["model_identity"][field]:
                raise ValueError("Development rollout model differs from the corresponding pilot checkpoint")
        if receipt["model_identity"] != model_identity(Path(run).parent/"edcr_models"/f"{label}_100"):
            raise ValueError("Pilot exported model changed after development evaluation")
    run1=read_signed(Path(a.g1_run)/"run_manifest.json")
    run2=read_signed(Path(a.g2_run)/"run_manifest.json")
    if any(run1[k]!=run2[k] for k in ("seed","train_sha256","val_sha256","model_identity","pool_fingerprint","external_and_grading_source_sha256")):
        raise ValueError("G1/G2 pilots do not share model, data, pool, seed and source identity")
    if paired_scientific_config(run1["resolved_config"]) != paired_scientific_config(run2["resolved_config"]):
        raise ValueError("G1/G2 scientific parameters differ beyond the allowed token policy")
    if probes["train_sha256"]!=run2["train_sha256"] or probes["pool_fingerprint"]!=run2["pool_fingerprint"]:
        raise ValueError("Development probes belong to another training dataset or replay pool")
    if coverage["coverage_stop"] and a.allow_formal:
        raise ValueError("Coverage below 5%; stop and discuss instead of formal expansion")
    output=Path(a.output).resolve()
    if not output.is_relative_to(ROOT/"outputs/entropy_replay"):
        raise ValueError("Review must be saved in new-project outputs")
    output.parent.mkdir(parents=True,exist_ok=True)
    development={"G1_accuracy":summarize(g1)["accuracy"],"G2_accuracy":summarize(g2)["accuracy"],
                 "G1_fingerprint":m1["fingerprint"],"G2_fingerprint":m2["fingerprint"],"notes":a.notes}
    write_json_new(output,signed({"g1_run":str(Path(a.g1_run).resolve()),"g2_run":str(Path(a.g2_run).resolve()),
        "coverage":coverage,"development_review":development,"allow_formal":a.allow_formal,
        "warning":"Human pilot decision, not a statistical guarantee or automatic test-set selection"}))
    print(json.dumps({"coverage":coverage,"development":development,"allow_formal":a.allow_formal},indent=2))

if __name__ == "__main__":
    main()
