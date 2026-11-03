#!/usr/bin/env python3
"""【串行评测与报告】训练后显式执行；三套主表/开发诊断/Pass@8/固定前缀分开保存。"""
from __future__ import annotations
import argparse
import json
import subprocess
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from entropy_replay.edcr_protocol import GROUPS,completed_run
from entropy_replay.fingerprint import read_signed, write_json_new


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir",required=True,help="新EDCR队列根目录")
    p.add_argument("--suite-dir",required=True,help="已准备的三/六套完整测试目录")
    p.add_argument("--probes-dir",required=True)
    p.add_argument("--base-model",help="给出后评测Base；不提供则主表Base/LAC保持未测")
    p.add_argument("--groups",nargs="+",choices=tuple(GROUPS),default=["G1","G2"])
    p.add_argument("--checkpoint-steps",nargs="+",type=int,help="例如100 200 300 400；默认最终一步")
    p.add_argument("--development-only",action="store_true",help="100步阶段只跑训练内256题，避免测试集调参")
    p.add_argument("--mechanism",action="store_true",help="参数冻结后跑128题x8及固定前缀熵")
    p.add_argument("--diagnostic",action="append",default=[],help="动机诊断：label=directory，可重复")
    p.add_argument("--wandb-mode",choices=("online","offline","disabled"),default="online")
    p.add_argument("--wandb-project",default="entropy-replay")
    p.add_argument("--execute",action="store_true",help="不加只打印计划，不建目录或加载模型")
    return p


def main(argv=None):
    a=parser().parse_args(argv)
    run=Path(a.run_dir).resolve()
    if run==ROOT/"outputs/entropy_replay" or not run.is_relative_to(ROOT/"outputs/entropy_replay"):
        raise ValueError("Evaluation must use the new project queue directory")
    if len(set(a.groups))!=len(a.groups):raise ValueError("Duplicate group")
    descriptor=read_signed(run/"edcr_suite_manifest.json")
    steps=descriptor["arguments"]["steps"]
    checkpoints=a.checkpoint_steps or [steps]
    if (len(set(checkpoints))!=len(checkpoints) or any(s<1 or s>steps or s%50 for s in checkpoints)):
        raise ValueError("Use distinct saved checkpoints divisible by50, within this run")
    probes=Path(a.probes_dir).resolve()
    probe=read_signed(probes/"probes_manifest.json")
    if probe["train_sha256"]!=descriptor["train"] or probe["pool_fingerprint"]!=descriptor["pool"]:
        raise ValueError("Frozen probes belong to a different training dataset or replay pool")
    from entropy_replay.fingerprint import file_sha256
    for name in ("development256.parquet","math128.parquet"):
        if file_sha256(probes/name)!=probe["file_sha256"][name]:raise ValueError("Frozen probe data changed")
    active=[g for g in a.groups if completed_run(run/g,steps)]
    if not a.execute:
        print(json.dumps({"dry_run":True,"completed_groups":active,"checkpoint_steps":checkpoints,
            "development_only":a.development_only,"mechanism":a.mechanism,
            "note":"No GPU, W&B, directories, export or evaluation"},indent=2));return
    tracking=["--wandb-mode",a.wandb_mode,"--wandb-project",a.wandb_project,
              "--wandb-group",f"edcr-eval-{run.name}","--terminal-progress","auto"]

    def call(script,flags):
        subprocess.run([sys.executable,"-u",str(ROOT/"scripts"/script),*map(str,flags)],cwd=ROOT,check=True)

    def collect(model,data,output,samples=1):
        flags=["collect","--model-path",model,"--data-path",data,"--output-dir",output,
               "--samples",samples,"--seed",20261008,"--prompt-length",4096,"--response-length",32768,
               "--batch-size",16,"--gpus","0,1,2,3",*tracking]
        if (Path(output)/"manifest.json").exists():flags.append("--resume")
        call("eval_entropy_replay.py",flags)

    def final_eval(model,output):
        flags=["--model-path",model,"--suite-dir",a.suite_dir,"--output-dir",output,
               "--subset","full","--benchmarks","math500","gsm8k","amc",*tracking]
        if (Path(output)/"evaluation_suite_manifest.json").exists():flags.append("--resume")
        call("eval_entropy_replay_suite.py",flags)

    models={}
    curve=[]
    for g in active:
        for step in checkpoints:
            model=run/"edcr_models"/f"{g}_{step}"
            call("export_entropy_replay_checkpoint.py",["--run-dir",run/g,"--step",step,"--output-dir",model])
            models[(g,step)]=model
            if a.development_only:
                collect(model,probes/"development256.parquet",run/"development"/f"{g}_{step}")
            else:
                evaluation=run/"edcr_eval"/f"{g}_{step}"
                final_eval(model,evaluation)
                curve.append({"model":g,"global_step":400+step,"evaluation":str(evaluation)})
    if a.development_only:return
    stage1=descriptor["arguments"]["stage1_model"]
    final_eval(stage1,run/"edcr_eval"/"stage1")
    curve.append({"model":"stage1","global_step":400,"evaluation":str(run/"edcr_eval/stage1")})
    if a.base_model:
        final_eval(a.base_model,run/"edcr_eval"/"base")
        curve.append({"model":"base","global_step":0,"evaluation":str(run/"edcr_eval/base")})
    mechanism=[];fixed=[]
    if a.mechanism:
        starts=[("stage1",0,stage1)]
        if a.base_model:starts.insert(0,("base",0,a.base_model))
        for g,step,model in starts:
            target=run/"mechanism"/f"{g}_{step}"
            collect(model,probes/"math128.parquet",target,8)
            mechanism.append({"model":g,"step":step,"rollout":str(target)})
        for (g,step),model in models.items():
            target=run/"mechanism"/f"{g}_{step}"
            collect(model,probes/"math128.parquet",target,8)
            mechanism.append({"model":g,"step":step,"rollout":str(target)})
        base_rollout=run/"edcr_eval/base/math500"
        prefix=run/"edcr_prefixes"
        if not (prefix/"prefix_manifest.json").exists():
            if not (base_rollout/"manifest.json").exists():
                raise ValueError("Fixed-prefix freeze requires complete Base MATH evaluation; supply --base-model")
            call("entropy_replay_probe.py",["freeze","--reference-rollout",base_rollout,"--output-dir",prefix])
        if a.base_model:
            fixed_models=[("base",0,a.base_model),("stage1",400,stage1)]
        else:fixed_models=[("stage1",400,stage1)]
        fixed_models += [(g,400+step,model) for (g,step),model in models.items()]
        for g,step,model in fixed_models:
            target=run/"edcr_fixed_entropy"/f"{g}_{step}"
            call("entropy_replay_probe.py",["measure","--model-path",model,"--prefix-dir",prefix,"--output-dir",target])
            fixed.append({"model":g,"global_step":step,"path":str(target)})
    diagnostics=[]
    for value in a.diagnostic:
        label,sep,path=value.partition("=")
        if not label or not sep or not path:raise ValueError("Use label=diagnostic_directory")
        diagnostic=read_signed(Path(path)/"diagnostic_manifest.json")
        if diagnostic["pool"]!=descriptor["pool"]:raise ValueError("Diagnostic uses a different replay pool")
        diagnostics.append({"label":label,"path":str(Path(path).resolve())})
    spec={"models":[{"key":"base","label":"Base","evaluation":str(run/"edcr_eval/base")},
                    {"key":"stage1","label":"Stage1","evaluation":str(run/"edcr_eval/stage1")}] +
                    [{"key":g,"label":GROUPS[g]["label"],"evaluation":str(run/"edcr_eval"/f"{g}_{steps}")} for g in a.groups],
          "curve":curve,"training":[{"model":g,"offset":400,"path":str(run/g/"training_metrics.jsonl")} for g in a.groups],
          "fixed_entropy":fixed,"edcr":{"probes_dir":str(probes),"mechanism":mechanism,"diagnostic":diagnostics}}
    specpath=run/"edcr_report_spec.json"
    if specpath.exists():
        spec=merge_report_spec(json.loads(specpath.read_text()),spec)
        # 报告输入允许随真实结果补齐而更新；实验清单与原始数据不覆写。
        from entropy_replay.observations import atomic_rows
        atomic_rows(specpath,[spec])
    else:write_json_new(specpath,spec)
    call("report_entropy_replay.py",["--spec",specpath,"--output-dir",run/"edcr_report"])


def merge_report_spec(previous, current):
    """逐组/历史分批评测可补齐报告，不丢失已完成曲线或动机输入。"""
    if previous.get("edcr",{}).get("probes_dir")!=current["edcr"]["probes_dir"]:
        raise ValueError("Cannot mix report specs with different frozen probe sets")
    def merge(a,b,key):
        rows={tuple(item[k] for k in key):item for item in a}
        rows.update({tuple(item[k] for k in key):item for item in b})
        return list(rows.values())
    result=dict(current)
    for name,key in (("models",("key",)),("curve",("model","global_step")),
                     ("training",("model",)),("fixed_entropy",("model","global_step"))):
        result[name]=merge(previous.get(name,[]),current.get(name,[]),key)
    for name,key in (("mechanism",("model","step")),("diagnostic",("label",))):
        result["edcr"][name]=merge(previous.get("edcr",{}).get(name,[]),current["edcr"].get(name,[]),key)
    return result

if __name__=="__main__":main()
