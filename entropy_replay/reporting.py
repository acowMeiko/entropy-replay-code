"""【自动报告】只读取真实本地结果；缺失项不填零；图表与源文件可追溯。"""
from __future__ import annotations
import csv
import json
import math
from pathlib import Path
import statistics
import zipfile
import xml.etree.ElementTree as ET
from .benchmarks import SIX_BENCHMARKS, EXPECTED_ROWS
from .fingerprint import file_sha256, read_signed

DISPLAY = {"aime24": "AIME24", "minerva": "Minerva", "math500": "MATH-500",
           "gsm8k": "GSM8K", "amc": "AMC", "olympiad": "OlympiadBench"}


def lac(accuracy_percent, length, base_length):
    if accuracy_percent is None or length is None or base_length is None:
        return None
    if not all(math.isfinite(v) for v in (accuracy_percent, length, base_length)):
        raise ValueError("LAC输入不是有限数")
    if not 0 <= accuracy_percent <= 100 or length < 0 or base_length <= 0:
        raise ValueError("LAC输入超出定义范围")
    if length > base_length:
        return None
    return accuracy_percent * math.sqrt(1 - length / base_length)


def read_results(directory):
    path = Path(directory) / "benchmark_results.json"
    if not path.exists():
        return {}, None
    result = json.loads(path.read_text())
    manifest = read_signed(path.parent / "evaluation_suite_manifest.json")
    expected = {"seed": 20261008, "samples": 1, "batch_size": 16, "prompt_length": 4096,
                "response_length": 32768, "gpus": "0,1,2,3"}
    protocol = result["protocol"]
    core_fields = {key: value for key, value in expected.items() if key != "gpus"}
    is_legacy = "gpus" in protocol
    resources = manifest.get("resources")
    protocol_ok = ({key: protocol.get(key) for key in expected} == expected
                   and set(protocol).issubset(set(expected) | {"tensor_parallel_size"})
                   and protocol.get("tensor_parallel_size", 4) == 4) if is_legacy else (
                       protocol == core_fields
                       and resources == {"physical_gpus": "0,1,2,3",
                                         "cuda_local_devices": "0,1,2,3",
                                         "tensor_parallel_size": 4}
                       and result.get("resources") == resources)
    if (result["subset"] != "full" or not protocol_ok
            or result["evaluation_suite_fingerprint"] != manifest["fingerprint"]
            or protocol != manifest["protocol"]):
        raise ValueError(f"不是统一正式评测协议：{path}")
    for name, row in result["reports"].items():
        if (row["questions"] != EXPECTED_ROWS[name] or row["trajectories"] != EXPECTED_ROWS[name]
                or row["prompt_truncated_rate"] != 0):
            raise ValueError(f"测试集规模或截断情况异常：{name}")
        if not 0 <= row["accuracy"] <= 1 or not math.isfinite(row["length_mean"]) or row["length_mean"] < 0:
            raise ValueError("评测数值无效")
        if "per_question" in row:
            questions=row["per_question"]
            if (len(questions)!=EXPECTED_ROWS[name] or any(q["n"]!=1 or q["accuracy"] not in (0,1)
                    for q in questions.values())
                    or abs(statistics.mean(q["accuracy"] for q in questions.values())-row["accuracy"])>1e-9):
                raise ValueError("正式逐题结果与主表准确率/规模不一致")
    return result["reports"], {"file": str(path.resolve()), "sha256": file_sha256(path),
                               "suite_fingerprint": manifest["fingerprint"]}


def metric_rows(path):
    path = Path(path)
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    steps = [row["step"] for row in rows]
    if len(steps) != len(set(steps)):
        raise ValueError(f"训练记录步数重复：{path}")
    return sorted(rows, key=lambda row: row["step"])


def cache_formulas(path, cache):
    """openpyxl不提供计算引擎：保存Python独立计算缓存，Excel打开时仍重算公式。"""
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    with zipfile.ZipFile(path) as source:
        contents = {name: source.read(name) for name in source.namelist()}
    sheet = ET.fromstring(contents["xl/worksheets/sheet1.xml"])
    for cell in sheet.iter(ns + "c"):
        if cell.attrib.get("r") not in cache:
            continue
        value = cache[cell.attrib["r"]]
        v = cell.find(ns + "v")
        if v is None:
            v = ET.SubElement(cell, ns + "v")
        if isinstance(value, str):
            cell.set("t", "str")
        else:
            cell.attrib.pop("t", None)
        v.text = str(value)
    contents["xl/worksheets/sheet1.xml"] = ET.tostring(sheet, encoding="utf-8", xml_declaration=True)
    temporary = Path(path).with_suffix(".cache.tmp")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as target:
        for name, content in contents.items():
            target.writestr(name, content)
    # Windows文件索引/杀毒可能短暂持有刚保存的xlsx；有限重试，不绕过长期占用。
    for attempt in range(5):
        try:
            temporary.replace(path)
            break
        except PermissionError:
            if attempt == 4:
                raise
            __import__("time").sleep(.2)


def build_report(spec_path, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.formatting.rule import FormulaRule
    from openpyxl.utils import get_column_letter
    from openpyxl.workbook.properties import CalcProperties

    spec = json.loads(Path(spec_path).read_text())
    models = spec["models"]
    keys = [m["key"] for m in models]
    if (len(keys) < 3 or keys[:2] != ["base", "stage1"] or len(set(keys)) != len(keys)
            or any(not isinstance(k,str) or not k for k in keys)):
        raise ValueError("主表须以base/stage1开始，方法键唯一；允许G0～G5")
    measured, sources = {}, {}
    for model in models:
        measured[model["key"]], sources[model["key"]] = read_results(model["evaluation"])
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Results"
    sheet.sheet_view.showGridLines = False
    sheet.cell(1, 1, "Model")
    sheet.merge_cells("A1:A2")
    raw = workbook.create_sheet("Sources")
    raw.append(["model", "benchmark", "ACC_percent", "LEN_tokens", "LAC_python",
                "source_file", "source_sha256", "evaluation_fingerprint"])
    raw.sheet_view.showGridLines = False
    raw.freeze_panes = "C2"
    for letter, width in {"A":28,"B":18,"C":16,"D":16,"E":18,"F":110,"G":68,"H":68}.items():
        raw.column_dimensions[letter].width = width
    cache, table_values = {}, []
    fill = {"none": "E7EDF8", "short_correct": "E5F2E8", "random_correct": "F0E7F7",
            "G0":"E7EDF8", "G1":"F0E7F7", "G2":"E5F2E8", "G3":"FFF0DD",
            "G4":"E9F1EF", "G5":"F0EDED"}
    for j, name in enumerate(SIX_BENCHMARKS):
        start = 2 + j * 3
        sheet.merge_cells(start_row=1, start_column=start, end_row=1, end_column=start+2)
        sheet.cell(1, start, DISPLAY[name])
        for k, metric in enumerate(("ACC", "LEN", "LAC")):
            sheet.cell(2, start+k, metric)
    for i, model in enumerate(models, 3):
        sheet.cell(i, 1, model["label"])
        preview = [model["label"]]
        for j, name in enumerate(SIX_BENCHMARKS):
            col = 2+j*3
            report = measured[model["key"]].get(name)
            base = measured["base"].get(name)
            acc = report["accuracy"]*100 if report else None
            length = report["length_mean"] if report else None
            calculated = lac(acc, length, base["length_mean"] if base else None)
            status = "未测" if not report or not base else "不适用" if calculated is None else calculated
            if model["key"] == "base":
                status = "-"
            sheet.cell(i, col, acc if acc is not None else "未测").number_format = "0.0"
            sheet.cell(i, col+1, length if length is not None else "未测").number_format = "0"
            cell = sheet.cell(i, col+2)
            if model["key"] == "base":
                cell.value = "-"
            else:
                a, b, ref = (f"{get_column_letter(col)}{i}", f"{get_column_letter(col+1)}{i}",
                             f"{get_column_letter(col+1)}$3")
                cell.value = (f'=IF(OR(NOT(ISNUMBER({a})),NOT(ISNUMBER({b})),'
                              f'NOT(ISNUMBER({ref}))),"未测",IF({b}>{ref},"不适用",'
                              f'{a}*SQRT(1-{b}/{ref})))')
                cache[cell.coordinate] = status
            cell.number_format = "0.0"
            preview += [acc, length, status]
            source = sources[model["key"]] or {}
            raw.append([model["key"], name, acc, length, calculated, source.get("file"),
                        source.get("sha256"), source.get("suite_fingerprint")])
        table_values.append(preview)
        if model["key"] in fill:
            for cell in sheet[i]:
                cell.fill = PatternFill("solid", fgColor=fill[model["key"]])
    for row in raw.iter_rows():
        for cell in row:
            cell.font = Font(name="Arial", size=10, bold=cell.row == 1)
            cell.alignment = Alignment(horizontal="right" if cell.column in (3,4,5) else "left",
                                       vertical="center", wrap_text=cell.column == 6)
            if cell.column in (3,5):
                cell.number_format = "0.0"
            elif cell.column == 4:
                cell.number_format = "0"
        raw.row_dimensions[row[0].row].height = 34 if row[0].row > 1 else 24
    for col in range(2, 20):
        letter = get_column_letter(col)
        metric = (col-2) % 3
        operation = "MIN" if metric == 1 else "MAX"
        sheet.conditional_formatting.add(
            f"{letter}3:{letter}{len(models)+2}",
            FormulaRule(formula=[f"AND(ISNUMBER({letter}3),{letter}3={operation}({letter}$3:{letter}${len(models)+2}))"],
                        font=Font(bold=True)))
    for cell in sheet[1] + sheet[2]:
        cell.font = Font(name="Arial", size=11, bold=True)
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = Border(bottom=Side(style="thin", color="333333"))
    for row in sheet.iter_rows(min_row=3):
        for cell in row:
            cell.font = Font(name="Arial", size=11)
            cell.alignment = Alignment(horizontal="left" if cell.column == 1 else "right", vertical="center")
    sheet.column_dimensions["A"].width = 26
    for col in range(2, 20):
        sheet.column_dimensions[get_column_letter(col)].width = 12
    for row in range(1, len(models)+3):
        sheet.row_dimensions[row].height = 26
    sheet.print_options.horizontalCentered = True
    sheet.page_setup.orientation = "landscape"
    sheet.page_setup.paperSize = sheet.PAPERSIZE_A3
    sheet.page_setup.fitToWidth = 1
    workbook.calculation = CalcProperties(fullCalcOnLoad=True)
    workbook.save(output / "results.xlsx")
    cache_formulas(output / "results.xlsx", cache)

    # 【参考样式预览】数值来自同一真实数据，不把论文截图里的结果复制为我们的结果。
    fig, ax = plt.subplots(figsize=(21, max(3, .4*len(models)+1)))
    ax.axis("off")
    labels = ["Model"] + ["ACC", "LEN", "LAC"]*6
    formatted = []
    for row in table_values:
        formatted.append([row[0]] + [
            ("N/T" if v is None else f"{v:.0f}" if (j-1)%3 == 1 else f"{v:.1f}")
            if isinstance(v, (int, float)) or v is None else {"未测":"N/T", "不适用":"N/A"}.get(v,v)
            for j, v in enumerate(row[1:], 1)])
    table = ax.table(cellText=formatted, colLabels=labels, bbox=[0,0,.988,.76],
                     colWidths=[.16]+[.046]*18, cellLoc="right")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.8)
    for j, name in enumerate(SIX_BENCHMARKS):
        start = .16 + j*.138
        ax.text(start+.069, .88, DISPLAY[name], ha="center", va="center",
                fontsize=12, transform=ax.transAxes)
        ax.plot([start,start], [.80,.96], color="#444444", linewidth=.5, transform=ax.transAxes)
    for y in (.96,.80):
        ax.plot([0,.988], [y,y], color="#444444", linewidth=.8, transform=ax.transAxes)
    for (row, col), cell in table.get_celld().items():
        cell.set_linewidth(.3 if row == 0 else 0)
        if row >= 1 and models[row-1]["key"] in fill:
            cell.set_facecolor("#"+fill[models[row-1]["key"]])
        if row >= 1 and col == 0:
            cell.get_text().set_ha("left")
        if row >= 1 and col > 0:
            numbers = [values[col] for values in table_values if isinstance(values[col], (int,float))]
            best = (min(numbers) if (col-1)%3 == 1 else max(numbers)) if numbers else None
            if best is not None and table_values[row-1][col] == best:
                cell.get_text().set_fontweight("bold")
    ax.text(0,-.10,"ACC/LAC: percent; LEN: tokens; N/T: not measured; N/A: outside LAC definition.",
            fontsize=9, transform=ax.transAxes)
    save_figure(fig, output / "main_table")

    curve_data = []
    for point in spec.get("curve", []):
        reports, source = read_results(point["evaluation"])
        row = reports.get("math500")
        curve_data.append({**point, "accuracy_percent": row["accuracy"]*100 if row else None,
                           "length_tokens": row["length_mean"] if row else None, "source": source})
    fig, left = plt.subplots(figsize=(9, 5))
    right = left.twinx()
    colors = {"base":"#333333", "stage1": "#777777", "none": "#d62728", "short_correct": "#2ca02c", "random_correct": "#1f77b4"}
    colors.update({"G0":"#d62728","G1":"#1f77b4","G2":"#2ca02c",
                   "G3":"#ff7f0e","G4":"#9467bd","G5":"#8c564b"})
    for label, color in colors.items():
        points = sorted([p for p in curve_data if p["model"] == label], key=lambda p:p["global_step"])
        if not any(p["accuracy_percent"] is not None for p in points):
            continue
        x = [p["global_step"] for p in points]
        left.plot(x, [p["accuracy_percent"] if p["accuracy_percent"] is not None else math.nan for p in points],
                  "o-", color=color, label=f"{label} ACC")
        right.plot(x, [p["length_tokens"] if p["length_tokens"] is not None else math.nan for p in points],
                   "s--", color=color, label=f"{label} LEN")
    left.axvline(400, color="orange", linestyle="--", label="stage boundary")
    left.set(xlabel="Training step (stage1 + stage2)", ylabel="Accuracy (%)", xlim=(0, 800))
    right.set_ylabel("Response length (tokens)")
    left.grid(alpha=.2)
    handles, labels = left.get_legend_handles_labels()
    other, names = right.get_legend_handles_labels()
    left.legend(handles+other, labels+names, fontsize=8, loc="best")
    save_figure(fig, output / "accuracy_length")
    plot_entropies(spec, output, colors)
    if spec.get("edcr"):
        from .edcr_reporting import extend_report
        extend_report(spec, output, measured)
    payload = {"models": models, "sources": sources, "curve": curve_data,
               "missing_benchmarks": {k:[n for n in SIX_BENCHMARKS if n not in v] for k,v in measured.items()},
               "warning": "缺失值不插补；在线熵与固定前缀熵不是同一统计；Excel公式缓存由Python独立计算，打开时重算"}
    with (output / "report_sources.json").open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)


def save_figure(fig, stem):
    import matplotlib.pyplot as plt
    fig.tight_layout()
    for suffix in ("png", "svg"):
        fig.savefig(str(stem)+"."+suffix, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_entropies(spec, output, colors):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4))
    for item in spec.get("training", []):
        rows = metric_rows(item["path"])
        points = [(r["step"]+item["offset"], r["metrics"]["actor/entropy"])
                  for r in rows if "actor/entropy" in r["metrics"]]
        if not points:
            continue
        x, y = zip(*points)
        color = colors[item["model"]]
        ax.plot(x, y, color=color, alpha=.25, linewidth=.6)
        smooth = [statistics.mean(y[max(0,i-19):i+1]) for i in range(len(y))]
        ax.plot(x, smooth, color=color, label=item["model"])
    ax.axvline(400, color="orange", linestyle="--")
    ax.set(xlabel="Training step", ylabel="Online token entropy (nats)",
           title="Raw values + trailing mean (window=20)")
    if ax.get_legend_handles_labels()[0]:
        ax.legend()
    save_figure(fig, output / "online_entropy")
    fig, ax = plt.subplots(figsize=(9, 4))
    values = []
    reference = None
    for item in spec.get("fixed_entropy", []):
        path = Path(item["path"]) / "summary.json"
        if not path.exists():
            continue
        row = json.loads(path.read_text())
        if reference is not None and reference != row["prefix_fingerprint"]:
            raise ValueError("固定前缀图混用了不同前缀集合")
        reference = row["prefix_fingerprint"]
        values.append({**item, **row})
    for model, color in colors.items():
        rows = sorted([r for r in values if r["model"] == model], key=lambda r:r["global_step"])
        if rows:
            ax.plot([r["global_step"] for r in rows], [r["entropy_nats_mean"] for r in rows],
                    "o-", color=color, label=model)
    ax.axvline(400, color="orange", linestyle="--")
    ax.set(xlabel="Training step", ylabel="Fixed-prefix token entropy (nats)")
    if ax.get_legend_handles_labels()[0]:
        ax.legend()
    save_figure(fig, output / "fixed_prefix_entropy")
