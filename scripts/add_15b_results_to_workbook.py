#!/usr/bin/env python3
"""将正式 1.5B 六数据集评测补入已经包含 7B 结果的工作簿。"""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

from openpyxl import load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.workbook.properties import CalcProperties


BENCHMARKS = ("AIME24", "Minerva", "MATH500", "GSM8K", "AMC", "Olympiad")
CSV_NAMES = ("aime24", "minerva", "math500", "gsm8k", "amc", "olympiad")

# 用户截图中的 1.5B 比较结果；每项依次为 ACC、LEN、LAC。
REFERENCE_ROWS = (
    ("Qwen2.5-1.5B-Ins", ((0.0, 1300, None), (77.7, 993, None), (51.7, 855, None),
                            (70.2, 466, None), (0.0, 730, None), (7.3, 682, None))),
    ("Qwen2.5-1.5B-Math-Ins", ((10.0, 1128, None), (91.8, 586, None), (76.0, 721, None),
                                 (85.7, 447, None), (0.0, 823, None), (21.4, 774, None))),
    ("R1-Distill-Qwen2.5-1.5B", ((33.3, 16927, None), (96.4, 3054, None), (87.2, 5485, None),
                                   (84.6, 1909, None), (61.4, 11157, None), (44.7, 11236, None))),
    ("AutoThink", ((30.0, 7016, 23.0), (95.5, 959, 79.1), (87.0, 1851, 70.8),
                    (86.4, 743, 67.5), (66.3, 4656, 50.6), (45.2, 5296, 32.8))),
    ("AdaptThink", ((33.3, 8492, 23.5), (96.3, 1267, 73.7), (82.0, 2158, 63.9),
                     (83.1, 971, 58.3), (62.6, 4194, 49.5), (44.5, 5291, 32.4))),
    ("Thinkless", ((36.7, 8848, 25.3), (95.3, 1178, 74.7), (84.6, 2623, 61.1),
                    (84.5, 637, 69.0), (57.8, 6861, 35.9), (42.5, 6625, 27.2))),
    ("ThinkPrune", ((26.7, 8175, 19.2), (96.0, 1403, 70.6), (85.8, 2321, 65.2),
                     (85.0, 907, 61.6), (63.9, 4354, 49.9), (43.0, 4401, 33.5))),
    ("Laser", ((40.0, 5635, 32.7), (96.6, 1323, 72.7), (87.0, 2073, 68.6),
                (86.2, 996, 59.6), (65.1, 4963, 48.5), (45.8, 5512, 32.7))),
    ("LC-R1", ((23.3, 11124, 13.7), (94.4, 1374, 70.0), (83.6, 2921, 57.2),
                (80.1, 789, 61.3), (60.2, 4778, 45.5), (39.3, 4639, 30.1))),
    ("DLER", ((36.7, 3365, 32.8), (97.3, 1457, 70.4), (85.4, 1960, 68.5),
               (87.5, 1165, 54.6), (69.7, 3403, 58.1), (47.3, 3893, 38.2))),
    ("TokenSqueeze", ((36.7, 11199, 21.3), (94.4, 1436, 68.7), (84.8, 3036, 56.7),
                       (83.8, 517, 71.5), (65.9, 6356, 43.3), (44.8, 5902, 30.9))),
    # 截图原标注“ours”，按当前项目的原压缩方法命名为 L2S。
    ("L2S", ((36.7, 3634, 32.5), (97.1, 671, 85.7), (87.4, 1180, 77.4),
              (87.2, 586, 72.6), (66.3, 2083, 59.8), (45.3, 2275, 40.5))),
)


THIN_GRAY = Side(style="thin", color="9E9E9E")
MEDIUM_DARK = Side(style="medium", color="4A4A4A")
PURPLE = PatternFill("solid", fgColor="EADCF5")
GREEN = PatternFill("solid", fgColor="E2F0D9")
OURS_GREEN = PatternFill("solid", fgColor="C6E0B4")
HEADER = PatternFill("solid", fgColor="D9EAF7")
WARNING = PatternFill("solid", fgColor="FFF2CC")


def read_results(path: Path) -> dict[str, dict[str, object]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    mapped = {str(row["benchmark"]): row for row in rows}
    missing = sorted(set(CSV_NAMES) - set(mapped))
    if missing:
        raise ValueError(f"1.5B结果缺少数据集: {missing}")
    for name in CSV_NAMES:
        row = mapped[name]
        questions = int(row["questions"])
        trajectories = int(row["trajectories"])
        if questions <= 0 or trajectories != questions * 8:
            raise ValueError(f"{name} 的8次采样不完整: {questions=}, {trajectories=}")
        if float(row["judge_error_rate"]) != 0.0:
            raise ValueError(f"{name} 存在判分错误")
    return mapped


def remove_sheet(workbook, title: str) -> None:
    if title in workbook.sheetnames:
        del workbook[title]


def style_cell(cell, *, bold: bool = False, fill=None, center: bool = True) -> None:
    cell.font = Font(name="Times New Roman", size=10.5, bold=bold)
    cell.alignment = Alignment(horizontal="center" if center else "left", vertical="center")
    cell.border = Border(bottom=THIN_GRAY)
    if fill is not None:
        cell.fill = fill


def percent(row: dict[str, object], key: str) -> float:
    return float(row[key]) * 100.0


def display_rounds(raw: str) -> str:
    values = [part.strip() for part in raw.replace("[", "").replace("]", "").replace(",", ";").split(";") if part.strip()]
    return "第" + "、".join(values) + "轮"


def build_main_sheet(workbook, results: dict[str, dict[str, object]]) -> None:
    title = "1.5B主结果"
    remove_sheet(workbook, title)
    ws = workbook.create_sheet(title, 1)
    ws.sheet_view.showGridLines = False
    ws.freeze_panes = "B6"

    ws.merge_cells("A1:S1")
    ws["A1"] = "1.5B 六数据集主结果（ACC 为8次采样的平均 Pass@1）"
    ws["A1"].font = Font(name="Times New Roman", size=15, bold=True)
    ws["A1"].alignment = Alignment(horizontal="center")

    ws.merge_cells("A2:S2")
    ws["A2"] = (
        "可比性警告：新 Ours 使用本地 audited 数据与统一数学判分器；截图基线的题集版本、Prompt、"
        "采样及判分协议尚未核对。Minerva差异尤其明显，不能直接宣称优劣。"
    )
    ws["A2"].fill = WARNING
    ws["A2"].font = Font(name="Microsoft YaHei", size=10, bold=True, color="9C6500")
    ws["A2"].alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
    ws.row_dimensions[2].height = 34

    header_row, metric_row = 4, 5
    ws.merge_cells(start_row=header_row, start_column=1, end_row=metric_row, end_column=1)
    ws.cell(header_row, 1, "Model Name")
    style_cell(ws.cell(header_row, 1), bold=True, fill=HEADER, center=False)
    for index, benchmark in enumerate(BENCHMARKS):
        start = 2 + index * 3
        ws.merge_cells(start_row=header_row, start_column=start, end_row=header_row, end_column=start + 2)
        ws.cell(header_row, start, benchmark)
        style_cell(ws.cell(header_row, start), bold=True, fill=HEADER)
        for offset, metric in enumerate(("ACC", "LEN", "LAC")):
            ws.cell(metric_row, start + offset, metric)
            style_cell(ws.cell(metric_row, start + offset), bold=True, fill=HEADER)

    first_row = 6
    for offset, (method, values) in enumerate(REFERENCE_ROWS):
        row = first_row + offset
        if method in {"AutoThink", "AdaptThink", "Thinkless"}:
            fill = PURPLE
        elif method in {"ThinkPrune", "Laser", "LC-R1", "DLER", "TokenSqueeze", "L2S"}:
            fill = GREEN
        else:
            fill = None
        ws.cell(row, 1, method)
        style_cell(ws.cell(row, 1), fill=fill, center=False)
        for group_index, triple in enumerate(values):
            for metric_index, value in enumerate(triple):
                col = 2 + group_index * 3 + metric_index
                ws.cell(row, col, "-" if value is None else value)
                style_cell(ws.cell(row, col), fill=fill)

    ours_row = first_row + len(REFERENCE_ROWS)
    base_row = first_row + 2
    ws.cell(ours_row, 1, "Ours")
    style_cell(ws.cell(ours_row, 1), bold=True, fill=OURS_GREEN, center=False)
    for group_index, csv_name in enumerate(CSV_NAMES):
        result = results[csv_name]
        acc_col = 2 + group_index * 3
        len_col = acc_col + 1
        lac_col = acc_col + 2
        ws.cell(ours_row, acc_col, percent(result, "accuracy"))
        ws.cell(ours_row, len_col, float(result["length_mean"]))
        acc_ref = f"{get_column_letter(acc_col)}{ours_row}"
        len_ref = f"{get_column_letter(len_col)}{ours_row}"
        base_len_ref = f"{get_column_letter(len_col)}${base_row}"
        ws.cell(
            ours_row,
            lac_col,
            f'=IF(AND({acc_ref}<>"",{len_ref}<>"",{base_len_ref}>0,{len_ref}<={base_len_ref}),'
            f'{acc_ref}*SQRT(1-{len_ref}/{base_len_ref}),"n.a.")',
        )
        for col in (acc_col, len_col, lac_col):
            style_cell(ws.cell(ours_row, col), bold=True, fill=OURS_GREEN)

    for row in range(first_row, ours_row + 1):
        for group_index in range(6):
            ws.cell(row, 2 + group_index * 3).number_format = "0.00"
            ws.cell(row, 3 + group_index * 3).number_format = "0.00"
            ws.cell(row, 4 + group_index * 3).number_format = "0.00"
        ws.row_dimensions[row].height = 20

    # 非Base方法中每列最优值：ACC/LAC越高越好，LEN越低越好。
    comparison_rows = list(range(first_row + 3, ours_row + 1))
    for group_index, csv_name in enumerate(CSV_NAMES):
        for metric_offset in range(3):
            col = 2 + group_index * 3 + metric_offset
            numeric = []
            for row in comparison_rows:
                value = ws.cell(row, col).value
                if isinstance(value, (int, float)):
                    numeric.append((row, float(value)))
            if metric_offset == 2:
                acc = percent(results[csv_name], "accuracy")
                length = float(results[csv_name]["length_mean"])
                base_len = float(REFERENCE_ROWS[2][1][group_index][1])
                if length <= base_len:
                    numeric.append((ours_row, acc * (1.0 - length / base_len) ** 0.5))
            best = min(value for _, value in numeric) if metric_offset == 1 else max(value for _, value in numeric)
            for row, value in numeric:
                if abs(value - best) < 1e-9:
                    ws.cell(row, col).font = Font(name="Times New Roman", size=10.5, bold=True)

    for col in range(1, 20):
        ws.cell(metric_row, col).border = Border(bottom=MEDIUM_DARK)
        ws.cell(base_row, col).border = Border(bottom=MEDIUM_DARK)
        ws.cell(ours_row, col).border = Border(bottom=MEDIUM_DARK)
    ws.column_dimensions["A"].width = 31
    for col in range(2, 20):
        ws.column_dimensions[get_column_letter(col)].width = 10.5

    note_row = ours_row + 2
    notes = (
        "Ours来源：outputs/evaluations/1.5B/G2/full/benchmark_results.csv；六集均完成，每题8条，判分错误率为0。",
        "ACC为所有采样回答的平均正确率（平均Pass@1）；最高单轮与Observed Pass@8见“1.5B单轮统计”。",
        "LAC=ACC×sqrt(1−LEN/LEN_Base)，Base取同表R1-Distill-Qwen2.5-1.5B；Minerva的Ours长度超过截图Base，故LAC为n.a.。",
        "截图原“ours”行标为L2S；该名称依据当前项目的原压缩阶段命名，投稿前仍需与原表论文核对。",
    )
    for offset, note in enumerate(notes):
        ws.merge_cells(start_row=note_row + offset, start_column=1, end_row=note_row + offset, end_column=19)
        cell = ws.cell(note_row + offset, 1, note)
        cell.font = Font(name="Microsoft YaHei", size=9, color="595959")
        cell.alignment = Alignment(wrap_text=True, vertical="center")
        ws.row_dimensions[note_row + offset].height = 25


def build_round_sheet(workbook, results: dict[str, dict[str, object]]) -> None:
    title = "1.5B单轮统计"
    remove_sheet(workbook, title)
    ws = workbook.create_sheet(title, 2)
    ws.sheet_view.showGridLines = False
    ws.freeze_panes = "A4"
    ws.merge_cells("A1:H1")
    ws["A1"] = "Ours 1.5B：平均 Pass@1、最高单轮与 Observed Pass@8"
    ws["A1"].font = Font(name="Microsoft YaHei", size=15, bold=True)
    ws["A1"].alignment = Alignment(horizontal="center")

    headers = ("数据集", "题数", "平均 Pass@1", "最高单轮正确率", "最高轮答对题数", "对应轮次", "Observed Pass@8", "平均 tokens")
    for col, value in enumerate(headers, 1):
        ws.cell(3, col, value)
        style_cell(ws.cell(3, col), bold=True, fill=HEADER)

    question_counts = []
    for group_index, (benchmark, csv_name) in enumerate(zip(BENCHMARKS, CSV_NAMES), 4):
        result = results[csv_name]
        questions = int(result["questions"])
        question_counts.append(questions)
        values = (
            benchmark,
            questions,
            percent(result, "accuracy"),
            percent(result, "best_single_round_accuracy"),
            f'{int(result["best_single_round_correct"])}/{questions}',
            display_rounds(str(result["best_single_rounds"])),
            percent(result, "pass_at_k_observed"),
            float(result["length_mean"]),
        )
        for col, value in enumerate(values, 1):
            ws.cell(group_index, col, value)
            style_cell(ws.cell(group_index, col), fill=OURS_GREEN if group_index % 2 == 0 else GREEN)
        for col in (3, 4, 7):
            ws.cell(group_index, col).number_format = '0.00"%"'
        ws.cell(group_index, 8).number_format = "#,##0.00"

    rows = [results[name] for name in CSV_NAMES]
    total_questions = sum(question_counts)
    equal = (
        "六集等权平均", "-",
        sum(percent(row, "accuracy") for row in rows) / 6,
        sum(percent(row, "best_single_round_accuracy") for row in rows) / 6,
        "-", "各集分别取最高",
        sum(percent(row, "pass_at_k_observed") for row in rows) / 6,
        sum(float(row["length_mean"]) for row in rows) / 6,
    )
    weighted = (
        "按题数加权", total_questions,
        sum(percent(row, "accuracy") * int(row["questions"]) for row in rows) / total_questions,
        sum(percent(row, "best_single_round_accuracy") * int(row["questions"]) for row in rows) / total_questions,
        f'{sum(int(row["best_single_round_correct"]) for row in rows)}/{total_questions}',
        "各集分别取最高",
        sum(percent(row, "pass_at_k_observed") * int(row["questions"]) for row in rows) / total_questions,
        sum(float(row["length_mean"]) * int(row["questions"]) for row in rows) / total_questions,
    )
    for row_index, values in ((10, equal), (11, weighted)):
        for col, value in enumerate(values, 1):
            ws.cell(row_index, col, value)
            style_cell(ws.cell(row_index, col), bold=True, fill=HEADER)
        for col in (3, 4, 7):
            ws.cell(row_index, col).number_format = '0.00"%"'
        ws.cell(row_index, 8).number_format = "#,##0.00"

    ws.merge_cells("A13:H13")
    ws["A13"] = (
        "平均Pass@1是主结果；最高单轮为8轮中事后挑出的最好一轮，只作诊断；"
        "Observed Pass@8表示8次采样中至少一次正确的问题比例。"
    )
    ws["A13"].fill = WARNING
    ws["A13"].alignment = Alignment(wrap_text=True, vertical="center")
    ws["A13"].font = Font(name="Microsoft YaHei", size=9, color="7F6000")
    ws.row_dimensions[13].height = 38
    for col, width in enumerate((17, 10, 16, 19, 18, 18, 19, 16), 1):
        ws.column_dimensions[get_column_letter(col)].width = width


def build_source_sheet(workbook) -> None:
    title = "1.5B来源说明"
    remove_sheet(workbook, title)
    ws = workbook.create_sheet(title, 3)
    ws.sheet_view.showGridLines = False
    rows = (
        ("项目", "内容"),
        ("模型", "/home/czhu/workplace/entropy-replay-code/models/hcz_paper/1.5B"),
        ("汇总数据", "/home/czhu/workplace/entropy-replay-code/outputs/evaluations/1.5B/G2/full/benchmark_results.csv"),
        ("完整记录", "/home/czhu/workplace/entropy-replay-code/outputs/evaluations/1.5B/G2/full/benchmark_results.json"),
        ("协议", "每题8次；temperature=1.0；top_p=1.0；top_k=-1；prompt=4096；response=32768；seed=20261008。"),
        ("完整性", "六个数据集全部完成，共2878题、23024条轨迹；judge_error_rate均为0。"),
        ("主表ACC", "所有回答的平均正确率，即平均Pass@1。"),
        ("最高单轮", "8轮中事后选择的最高一轮，只作诊断，不替代主表ACC。"),
        ("Observed Pass@8", "问题级8次采样至少一次正确的比例。"),
        ("截图基线", "用户提供的1.5B比较表截图；按截图逐项录入ACC/LEN/LAC。"),
        ("截图原ours", "标为L2S；依据当前项目原压缩阶段命名，最终投稿前需与原表论文核对。"),
        ("可比性", "截图基线与本地结果的题集版本、Prompt、采样和判分器未确认一致；Minerva尤其不可直接横比。"),
    )
    for values in rows:
        ws.append(values)
    for cell in ws[1]:
        style_cell(cell, bold=True, fill=HEADER)
    for row in range(2, ws.max_row + 1):
        style_cell(ws.cell(row, 1), bold=True, fill=GREEN, center=False)
        style_cell(ws.cell(row, 2), center=False)
        ws.cell(row, 2).alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
        ws.row_dimensions[row].height = 32
    ws.column_dimensions["A"].width = 22
    ws.column_dimensions["B"].width = 110


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-workbook", type=Path, required=True)
    parser.add_argument("--results-csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = read_results(args.results_csv)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.source_workbook, args.output)
    workbook = load_workbook(args.output)
    build_main_sheet(workbook, results)
    build_round_sheet(workbook, results)
    build_source_sheet(workbook)
    if workbook.calculation is None:
        workbook.calculation = CalcProperties()
    workbook.calculation.fullCalcOnLoad = True
    workbook.calculation.forceFullCalc = True
    workbook.calculation.calcMode = "auto"
    workbook.save(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
