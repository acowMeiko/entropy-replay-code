"""【新报告扩展】机制、配对bootstrap、辅助token成本；不制造缺失结果。"""
from __future__ import annotations
import json
import math
from pathlib import Path
import statistics
from .evaluation import bootstrap_mean_ci, load_evaluation, summarize, verify_evaluation_protocol
from .fingerprint import file_sha256, read_signed
from .observations import atomic_rows


def paired_accuracy(reference, candidate, seed=20261008):
    if not reference or not candidate:
        return None
    if set(reference) != set(candidate):
        raise ValueError("Paired accuracy requires the same question identities")
    difference=[candidate[k]["accuracy"]-reference[k]["accuracy"] for k in sorted(reference)]
    return {"difference_pp":100*statistics.mean(difference),
            "ci95_pp":[100*v for v in bootstrap_mean_ci(difference,seed=seed)],
            "questions":len(difference), "definition":"paired question bootstrap; not training-seed uncertainty"}


def mechanism_stats(directory, expected_keys=None):
    manifest,groups=load_evaluation(directory)
    if len(groups)!=128 or any(len(g)!=8 for g in groups.values()):
        raise ValueError("Mechanism evaluation requires fixed 128 questions, 8 responses each")
    if expected_keys is not None and set(groups)!=set(expected_keys):
        raise ValueError("Mechanism question set differs from frozen probes")
    result=summarize(groups)
    duplicate=statistics.mean(1-len({r["scoring_text"] for r in g})/8 for g in groups.values())
    return manifest, {"accuracy":result["accuracy"],"pass_at_8":result["pass_at_k_observed"],
                      "text_duplicate_ratio":duplicate,"length_mean":result["length_mean"],
                      "at_limit_rate":result["at_limit_rate"],"questions":128,"samples":8}


def extend_report(spec, output, measured):
    import matplotlib.pyplot as plt
    from openpyxl import load_workbook
    from openpyxl.styles import Font, Alignment
    from .reporting import save_figure, metric_rows
    edcr=spec["edcr"]
    workbook=load_workbook(output/"results.xlsx")
    ci=workbook.create_sheet("Paired accuracy")
    ci.append(["Reference","Method","Benchmark","Delta ACC (pp)","CI low (pp)","CI high (pp)","Questions"])
    comparison=[]
    for reference in ("base","G0","G1"):
        for method,reports in measured.items():
            if method in ("base","stage1",reference):
                continue
            for name,row in reports.items():
                baseline=measured.get(reference,{}).get(name)
                value=paired_accuracy(baseline["per_question"],row["per_question"]) if baseline else None
                if value:
                    comparison.append({"reference":reference,"method":method,"benchmark":name,**value})
                    ci.append([reference,method,name,value["difference_pp"],*value["ci95_pp"],value["questions"]])
    auxiliary=workbook.create_sheet("Replay and cost")
    auxiliary.append(["Method","Steps","Mean coverage","Last20 coverage","Mean aux NLL",
                      "Mean aux grad norm","Mean step seconds","Replay seconds","Online tokens",
                      "Step GPU hours (4 GPUs)","Peak allocated GB","Allocated train GPU hours"])
    costs=[]
    for item in spec.get("training",[]):
        if item["model"]=="stage1":
            continue
        rows=metric_rows(item["path"])
        if not rows:
            continue
        metrics=[r["metrics"] for r in rows]
        mean=lambda k: statistics.mean(v[k] for v in metrics if k in v) if any(k in v for v in metrics) else None
        coverage=[v["replay/selected_ratio"] for v in metrics if "replay/selected_ratio" in v]
        token_count=sum(v["online/response_length_mean"]*256 for v in metrics if "online/response_length_mean" in v)
        seconds=sum(v["timing_s/step"] for v in metrics if "timing_s/step" in v)
        complete_time=all("timing_s/step" in v for v in metrics)
        row={"method":item["model"],"steps":len(rows),"coverage":mean("replay/selected_ratio"),
             "last20_coverage":statistics.mean(coverage[-20:]) if coverage else None,
             "aux_nll":mean("replay/nll"),"aux_grad_norm":mean("replay/aux_grad_norm_before_clip"),
             "step_seconds":mean("timing_s/step"),"replay_seconds":mean("replay/seconds"),
             "online_tokens":token_count if all("online/response_length_mean" in v for v in metrics) else None,
             "training_gpu_hours":4*seconds/3600 if complete_time else None,
             "peak_allocated_gb":max(v.get("perf/max_memory_allocated_gb",0) for v in metrics) or None}
        run=Path(item["path"]).parent
        cost_paths=[p for p in (run/"task_cost.jsonl",run/"task_cost_resume.jsonl") if p.exists()]
        row["allocated_train_gpu_hours"]=(sum(json.loads(line)["allocated_gpu_hours"]
            for path in cost_paths for line in path.read_text().splitlines()) if cost_paths else None)
        costs.append(row)
        auxiliary.append(list(row.values()))
    mechanism=[]
    probe=read_signed(Path(edcr["probes_dir"])/"probes_manifest.json") if edcr.get("probes_dir") else None
    reference_manifest=None
    for item in edcr.get("mechanism",[]):
        path=Path(item["rollout"])
        if not (path/"manifest.json").exists():
            continue
        m,result=mechanism_stats(path,probe["math_keys"] if probe else None)
        if reference_manifest is not None:
            verify_evaluation_protocol(m,reference_manifest)
        reference_manifest=m
        mechanism.append({**item,**result,"source_sha256":file_sha256(path/"manifest.json")})
    sheet=workbook.create_sheet("Mechanism")
    sheet.append(["Method","Step","ACC","Pass@8","Text duplicate","LEN tokens","At limit"])
    for row in mechanism:
        sheet.append([row["model"],row["step"],row["accuracy"],row["pass_at_8"],
                      row["text_duplicate_ratio"],row["length_mean"],row["at_limit_rate"]])
    for s in (ci,auxiliary,sheet):
        s.freeze_panes="A2"
        s.sheet_view.showGridLines=False
        for column in s.columns:
            s.column_dimensions[column[0].column_letter].width=max(18,min(30,len(str(column[0].value))+2))
            for cell in column:
                cell.font=Font(name="Arial",size=10,bold=cell.row==1)
                cell.alignment=Alignment(horizontal="left" if cell.column==1 else "right")
                if cell.row==1:
                    cell.alignment=Alignment(horizontal="center",vertical="center",wrap_text=True)
                if isinstance(cell.value,float):
                    cell.number_format="0.000"
        s.row_dimensions[1].height=34
    workbook.save(output/"results.xlsx")
    workbook.close()
    # Windows openpyxl的读取句柄可能等待GC；再写公式缓存前释放它。
    import gc
    gc.collect()
    # openpyxl再保存会清空既有公式缓存；用同一真实结果重新填缓存。
    from .reporting import cache_formulas, lac
    from openpyxl.utils import get_column_letter
    cache={}
    from .benchmarks import SIX_BENCHMARKS
    for i,model in enumerate(spec["models"],3):
        if model["key"]=="base":
            continue
        for j,name in enumerate(SIX_BENCHMARKS):
            r=measured[model["key"]].get(name)
            b=measured["base"].get(name)
            value=lac(r["accuracy"]*100,r["length_mean"],b["length_mean"]) if r and b else None
            cache[f"{get_column_letter(4+3*j)}{i}"]=value if value is not None else "不适用" if r and b else "未测"
    cache_formulas(output/"results.xlsx",cache)
    # 动机图：每轨迹最多128均匀位置的D分布；准确覆盖率来自全位置summary。
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    provenance=[]
    def source(path):
        p=Path(path)
        if p.exists():provenance.append({"path":str(p.resolve()),"sha256":file_sha256(p)})
    for item in spec.get("training",[]):
        source(item["path"])
        for name in ("task_cost.jsonl","task_cost_resume.jsonl"):
            source(Path(item["path"]).parent/name)
    for item in edcr.get("diagnostic",[]):
        path=Path(item["path"])/"positions.jsonl"
        if not path.exists():
            continue
        descriptor=read_signed(path.parent/"diagnostic_manifest.json")
        summary=json.loads((path.parent/"summary.jsonl").read_text().strip())
        if summary["fingerprint"]!=descriptor["fingerprint"] or summary["positions_sha256"]!=file_sha256(path):
            raise ValueError("Diagnostic report inputs changed or belong to another run")
        for name in ("positions.jsonl","trajectories.jsonl","diagnostic_manifest.json","summary.jsonl","task_cost.jsonl"):
            source(path.parent/name)
        rows=[json.loads(line) for line in path.read_text().splitlines()]
        axes[0].hist([r["direction"] for r in rows],bins=50,alpha=.4,label=item["label"])
        axes[1].scatter([r["probability"] for r in rows],[r["direction"] for r in rows],s=2,alpha=.1,label=item["label"])
    axes[0].set(xlabel="Local NLL entropy direction D",ylabel="Recorded positions")
    axes[1].set(xlabel="Target token probability",ylabel="Local direction D")
    for ax in axes:
        ax.axhline(0,color="gray",linewidth=.5)
        if ax.get_legend_handles_labels()[0]: ax.legend()
        else: ax.text(.5,.5,"Not measured",ha="center",transform=ax.transAxes)
    save_figure(fig,output/"edcr_motivation")
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    for model in sorted({r["model"] for r in mechanism}):
        values=sorted([r for r in mechanism if r["model"]==model],key=lambda r:r["step"])
        axes[0].plot([r["step"] for r in values],[r["pass_at_8"] for r in values],"o-",label=model)
        axes[1].plot([r["step"] for r in values],[r["accuracy"] for r in values],"o-",label=model)
    for item in spec.get("training",[]):
        if item["model"]=="stage1":continue
        rows=metric_rows(item["path"])
        points=[(r["step"],r["metrics"]["online/all_wrong_group_ratio"]) for r in rows
                if "online/all_wrong_group_ratio" in r["metrics"]]
        if points:
            axes[2].plot(*zip(*points),label=item["model"])
    for ax,title in zip(axes,("Observed Pass@8","Mean sampled accuracy","Online all-wrong group ratio")):
        ax.set(xlabel="Stage2 step",ylabel=title,ylim=(0,1))
        if ax.get_legend_handles_labels()[0]:ax.legend(fontsize=8)
        else:ax.text(.5,.5,"Not measured",ha="center",transform=ax.transAxes)
    save_figure(fig,output/"edcr_coverage")
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    labels=[r["method"] for r in costs]
    values=[measured.get(label,{}).get("math500",{}).get("accuracy",math.nan)*100 for label in labels]
    axes[0].bar(labels,values)
    axes[0].set(ylabel="MATH-500 accuracy (%)")
    axes[1].bar(labels,[r["step_seconds"] if r["step_seconds"] is not None else math.nan for r in costs])
    axes[1].set(ylabel="Measured mean training step (s)")
    save_figure(fig,output/"edcr_ablation_cost")
    atomic_rows(output/"paired_accuracy.jsonl",comparison)
    atomic_rows(output/"edcr_costs.jsonl",costs)
    atomic_rows(output/"edcr_mechanism.jsonl",mechanism)
    for item in edcr.get("mechanism",[]):source(Path(item["rollout"])/"manifest.json")
    if edcr.get("probes_dir"):source(Path(edcr["probes_dir"])/"probes_manifest.json")
    atomic_rows(output/"edcr_sources.jsonl",provenance)
