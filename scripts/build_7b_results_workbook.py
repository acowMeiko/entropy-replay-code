#!/usr/bin/env python3
"""在既有论文结果工作簿中补充 7B 主结果与逐轮统计。"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from openpyxl import load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.workbook.properties import CalcProperties


BENCHMARKS = ("AIME24", "Minerva", "MATH500", "GSM8K", "AMC", "Olympiad")

# 截图表格中的 7B 数据。数值口径为 ACC(%)、LEN(tokens)、LAC。
REFERENCE_ROWS = (
    ("Qwen2.5-7B-Ins", ((13.3, 1016, None), (91.2, 649, None), (74.2, 567, None),
                          (90.9, 279, None), (47.5, 801, None), (39.2, 827, None))),
    ("Qwen2.5-7B-Math", ((20.0, 1429, None), (93.1, 761, None), (63.4, 740, None),
                           (93.2, 439, None), (62.5, 1022, None), (31.5, 1037, None))),
    ("Qwen2.5-7B-Math-Ins", ((13.3, 1363, None), (94.2, 730, None), (81.4, 670, None),
                               (95.2, 323, None), (60.0, 1029, None), (38.9, 1027, None))),
    ("R1-Distill-Qwen2.5-7B", ((56.7, 14108, None), (98.7, 2435, None), (93.4, 4181, None),
                                 (92.8, 1700, None), (81.9, 7630, None), (56.2, 9031, None))),
    ("AutoThink", ((56.7, 6611, 41.3), (98.6, 944, 77.2), (92.6, 1808, 69.8),
                    (93.4, 695, 71.8), (84.3, 3638, 60.7), (55.0, 4415, 42.9))),
    ("AdaptThink", ((53.3, 8023, 35.0), (98.1, 1139, 71.6), (92.0, 1902, 67.9),
                     (91.0, 812, 65.8), (83.1, 3891, 58.2), (52.8, 3782, 43.0))),
    ("Laser", ((50.0, 6054, 37.8), (98.3, 1276, 67.8), (93.0, 1762, 70.7),
                (93.0, 965, 61.2), (81.9, 3437, 60.7), (54.3, 3365, 45.5))),
    ("LC-R1", ((46.7, 7384, 32.2), (97.1, 850, 78.4), (92.4, 1653, 71.8),
                (90.2, 507, 75.6), (80.7, 3418, 60.0), (53.0, 4093, 42.3))),
    ("DLER", ((50.0, 3248, 43.9), (98.4, 1150, 71.5), (94.2, 1518, 75.2),
               (93.6, 934, 62.8), (82.8, 2267, 69.4), (56.2, 3025, 45.8))),
    ("TokenSqueeze", ((53.3, 9361, 30.9), (96.3, 1027, 73.2), (90.0, 2427, 58.3),
                       (89.5, 429, 77.4), (83.2, 5434, 44.6), (54.3, 4793, 37.2))),
    # 截图原标注为“ours”。按当前项目对原压缩方法的命名改为 L2S。
    ("L2S", ((53.3, 4094, 44.9), (98.0, 651, 83.9), (92.4, 1078, 79.6),
              (93.6, 428, 81.0), (83.1, 1838, 72.4), (53.5, 1911, 48.6))),
)

# 用户提供的新方法 7B 结果。ACC 为 8 轮的平均 Pass@1，而不是逐数据集最高单轮正确率。
OURS = (
    (47.92, 5316.93),
    (43.29, 1786.08),
    (91.03, 1438.31),
    (93.07, 597.00),
    (82.23, 2903.74),
    (57.40, 3038.81),
)

ROUND_STATS = (
    ("AIME24", 30, 47.92, 56.67, "17/30", "第2轮", 73.33, 5316.93),
    ("Minerva", 272, 43.29, 44.49, "121/272", "第4、6轮", 58.82, 1786.08),
    ("MATH500", 500, 91.03, 92.40, "462/500", "第8轮", 96.40, 1438.31),
    ("GSM8K", 1319, 93.07, 93.40, "1232/1319", "第2轮", 96.89, 597.00),
    ("AMC", 83, 82.23, 85.54, "71/83", "第1、2轮", 92.77, 2903.74),
    ("Olympiad", 674, 57.40, 59.20, "399/674", "第2轮", 69.44, 3038.81),
)


THIN_GRAY = Side(style="thin", color="9E9E9E")
MEDIUM_DARK = Side(style="medium", color="4A4A4A")
PURPLE = PatternFill("solid", fgColor="EADCF5")
GREEN = PatternFill("solid", fgColor="E2F0D9")
OURS_GREEN = PatternFill("solid", fgColor="C6E0B4")
HEADER = PatternFill("solid", fgColor="D9EAF7")
WARNING = PatternFill("solid", fgColor="FFF2CC")


def _remove_sheet_if_present(workbook, title: str) -> None:
    if title in workbook.sheetnames:
        del workbook[title]


def _style_table_cell(cell, *, bold: bool = False, fill=None, center: bool = True) -> None:
    cell.font = Font(name="Times New Roman", size=10.5, bold=bold)
    cell.alignment = Alignment(horizontal="center" if center else "left", vertical="center")
    cell.border = Border(bottom=THIN_GRAY)
    if fill is not None:
        cell.fill = fill


def build_main_sheet(workbook) -> None:
    title = "7B主结果"
    _remove_sheet_if_present(workbook, title)
    ws = workbook.create_sheet(title, 1)
    ws.sheet_view.showGridLines = False
    ws.freeze_panes = "B6"

    ws.merge_cells("A1:S1")
    ws["A1"] = "7B 六数据集主结果（ACC 为平均 Pass@1）"
    ws["A1"].font = Font(name="Times New Roman", size=15, bold=True)
    ws["A1"].alignment = Alignment(horizontal="center")

    ws.merge_cells("A2:S2")
    ws["A2"] = (
        "注意：新 Ours 的 Minerva=43.29%，与截图基线约96%–99%差异异常大；"
        "在核对数据版本、Prompt和判分器前，不应直接作横向优劣结论。"
    )
    ws["A2"].fill = WARNING
    ws["A2"].font = Font(name="Microsoft YaHei", size=10, bold=True, color="9C6500")
    ws["A2"].alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
    ws.row_dimensions[2].height = 34

    header_row, metric_row = 4, 5
    ws.merge_cells(start_row=header_row, start_column=1, end_row=metric_row, end_column=1)
    ws.cell(header_row, 1, "Model Name")
    _style_table_cell(ws.cell(header_row, 1), bold=True, fill=HEADER, center=False)

    for index, benchmark in enumerate(BENCHMARKS):
        start = 2 + index * 3
        ws.merge_cells(start_row=header_row, start_column=start, end_row=header_row, end_column=start + 2)
        cell = ws.cell(header_row, start, benchmark)
        _style_table_cell(cell, bold=True, fill=HEADER)
        for offset, metric in enumerate(("ACC", "LEN", "LAC")):
            metric_cell = ws.cell(metric_row, start + offset, metric)
            _style_table_cell(metric_cell, bold=True, fill=HEADER)

    first_data_row = 6
    for row_offset, (method, values) in enumerate(REFERENCE_ROWS):
        row = first_data_row + row_offset
        fill = None
        if method in {"AutoThink", "AdaptThink"}:
            fill = PURPLE
        elif method in {"Laser", "LC-R1", "DLER", "TokenSqueeze", "L2S"}:
            fill = GREEN
        ws.cell(row, 1, method)
        _style_table_cell(ws.cell(row, 1), fill=fill, center=False)
        for group_index, triple in enumerate(values):
            for metric_index, value in enumerate(triple):
                col = 2 + group_index * 3 + metric_index
                ws.cell(row, col, "-" if value is None else value)
                _style_table_cell(ws.cell(row, col), fill=fill)

    ours_row = first_data_row + len(REFERENCE_ROWS)
    base_row = first_data_row + 3
    ws.cell(ours_row, 1, "Ours")
    _style_table_cell(ws.cell(ours_row, 1), bold=True, fill=OURS_GREEN, center=False)
    for group_index, (acc, length) in enumerate(OURS):
        acc_col = 2 + group_index * 3
        len_col = acc_col + 1
        lac_col = acc_col + 2
        ws.cell(ours_row, acc_col, acc)
        ws.cell(ours_row, len_col, length)
        acc_ref = f"{get_column_letter(acc_col)}{ours_row}"
        len_ref = f"{get_column_letter(len_col)}{ours_row}"
        base_len_ref = f"{get_column_letter(len_col)}${base_row}"
        ws.cell(
            ours_row,
            lac_col,
            f'=IF(AND({acc_ref}<>"",{len_ref}<>"",{base_len_ref}>0,{len_ref}<={base_len_ref}),'
            f'{acc_ref}*SQRT(1-{len_ref}/{base_len_ref}),NA())',
        )
        for col in (acc_col, len_col, lac_col):
            _style_table_cell(ws.cell(ours_row, col), bold=True, fill=OURS_GREEN)

    for row in range(first_data_row, ours_row + 1):
        for group_index in range(6):
            ws.cell(row, 2 + group_index * 3).number_format = "0.00"
            ws.cell(row, 3 + group_index * 3).number_format = "0.00"
            ws.cell(row, 4 + group_index * 3).number_format = "0.00"
        ws.row_dimensions[row].height = 20

    # 将非Base方法中的各列最优值加粗：ACC/LAC 越高越好，LEN 越低越好。
    comparison_rows = list(range(first_data_row + 4, ours_row + 1))
    for group_index in range(6):
        for metric_offset in range(3):
            col = 2 + group_index * 3 + metric_offset
            numeric = []
            for row in comparison_rows:
                value = ws.cell(row, col).value
                if isinstance(value, (int, float)):
                    numeric.append((row, float(value)))
            # Ours 的 LAC 是公式，按Python等价式加入最优值判断。
            if metric_offset == 2:
                acc, length = OURS[group_index]
                base_len = REFERENCE_ROWS[3][1][group_index][1]
                ours_lac = acc * (1.0 - length / base_len) ** 0.5
                numeric.append((ours_row, ours_lac))
            best = min(value for _, value in numeric) if metric_offset == 1 else max(value for _, value in numeric)
            for row, value in numeric:
                if abs(value - best) < 1e-9:
                    ws.cell(row, col).font = Font(name="Times New Roman", size=10.5, bold=True)

    # 分组边框。
    for col in range(1, 20):
        ws.cell(metric_row, col).border = Border(bottom=MEDIUM_DARK)
        ws.cell(base_row, col).border = Border(bottom=MEDIUM_DARK)
        ws.cell(ours_row, col).border = Border(bottom=MEDIUM_DARK)
    ws.column_dimensions["A"].width = 29
    for col in range(2, 20):
        ws.column_dimensions[get_column_letter(col)].width = 10.5

    note_row = ours_row + 2
    notes = (
        "口径：ACC=8次独立采样的平均 Pass@1；LEN=全部输出平均 token 数；"
        "LAC=ACC×sqrt(1−LEN/LEN_Base)，LEN_Base 取同表 R1-Distill-Qwen2.5-7B。",
        "截图原“ours”行已改名为 L2S；该名称依据当前项目对原压缩阶段的命名，投稿前请再与原表论文核对。",
        "新 Ours 的最高单轮正确率和 Observed Pass@8 不写入主表 ACC，见“7B单轮统计”。",
    )
    for offset, note in enumerate(notes):
        ws.merge_cells(start_row=note_row + offset, start_column=1, end_row=note_row + offset, end_column=19)
        cell = ws.cell(note_row + offset, 1, note)
        cell.font = Font(name="Microsoft YaHei", size=9, color="595959")
        cell.alignment = Alignment(wrap_text=True, vertical="center")
        ws.row_dimensions[note_row + offset].height = 25


def build_round_sheet(workbook) -> None:
    title = "7B单轮统计"
    _remove_sheet_if_present(workbook, title)
    ws = workbook.create_sheet(title, 2)
    ws.sheet_view.showGridLines = False
    ws.freeze_panes = "A4"

    ws.merge_cells("A1:H1")
    ws["A1"] = "Ours 7B：平均 Pass@1、最高单轮与 Pass@8"
    ws["A1"].font = Font(name="Microsoft YaHei", size=15, bold=True)
    ws["A1"].alignment = Alignment(horizontal="center")

    headers = ("数据集", "题数", "平均 Pass@1", "最高单轮正确率", "最高轮答对题数", "对应轮次", "Observed Pass@8", "平均 tokens")
    for col, value in enumerate(headers, 1):
        cell = ws.cell(3, col, value)
        _style_table_cell(cell, bold=True, fill=HEADER)

    for row_index, values in enumerate(ROUND_STATS, 4):
        for col, value in enumerate(values, 1):
            cell = ws.cell(row_index, col, value)
            _style_table_cell(cell, fill=OURS_GREEN if row_index % 2 == 0 else GREEN)
        for col in (3, 4, 7):
            ws.cell(row_index, col).number_format = '0.00"%"'
        ws.cell(row_index, 8).number_format = "#,##0.00"

    equal_row = 10
    weighted_row = 11
    equal_values = ("六集等权平均", "-", 69.16, 71.95, "-", "各集分别取最高", 81.28, 2513.48)
    weighted_values = ("按题数加权", 2878, 78.87, 79.99, "2302/2878", "各集分别取最高", 86.41, 1543.12)
    for row_index, values in ((equal_row, equal_values), (weighted_row, weighted_values)):
        for col, value in enumerate(values, 1):
            cell = ws.cell(row_index, col, value)
            _style_table_cell(cell, bold=True, fill=HEADER)
        for col in (3, 4, 7):
            ws.cell(row_index, col).number_format = '0.00"%"'
        ws.cell(row_index, 8).number_format = "#,##0.00"

    ws.merge_cells("A13:H13")
    ws["A13"] = (
        "统计解释：平均 Pass@1 是主结果；最高单轮正确率用于描述8轮中的最好一次，存在选择偏差；"
        "Observed Pass@8 表示8次采样至少一次答对的问题比例。"
    )
    ws["A13"].fill = WARNING
    ws["A13"].alignment = Alignment(wrap_text=True, vertical="center")
    ws["A13"].font = Font(name="Microsoft YaHei", size=9, color="7F6000")
    ws.row_dimensions[13].height = 38

    widths = (17, 10, 16, 19, 18, 18, 19, 16)
    for col, width in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(col)].width = width


def build_source_sheet(workbook) -> None:
    title = "7B来源说明"
    _remove_sheet_if_present(workbook, title)
    ws = workbook.create_sheet(title, 3)
    ws.sheet_view.showGridLines = False
    ws.append(("项目", "内容"))
    rows = (
        ("截图基线", "用户提供的比较表截图；按截图逐项录入7B ACC/LEN/LAC。"),
        ("截图原 ours", "在新工作簿中标记为 L2S；这是基于本项目原压缩阶段命名的识别，投稿前需与原表论文再次核对。"),
        ("新 Ours ACC", "用户提供的7B六数据集8轮平均 Pass@1。"),
        ("新 Ours LEN", "用户提供的7B六数据集全输出平均token数。"),
        ("新 Ours LAC", "工作簿公式：ACC×sqrt(1−LEN/LEN_Base)，Base取R1-Distill-Qwen2.5-7B。"),
        ("最高单轮", "用户提供的每个数据集8轮中的最高一轮；不替代主表平均Pass@1。"),
        ("Observed Pass@8", "用户提供的8次采样至少一次正确的问题比例。"),
        ("Checkpoint", "https://huggingface.co/Juhywcy/hcz_paper/tree/main"),
        ("可比性警告", "Minerva的新Ours结果与截图基线差异异常大，必须核对数据版本、Prompt、采样和数学判分器。"),
    )
    for row in rows:
        ws.append(row)
    for cell in ws[1]:
        _style_table_cell(cell, bold=True, fill=HEADER)
    for row in range(2, ws.max_row + 1):
        _style_table_cell(ws.cell(row, 1), bold=True, fill=GREEN, center=False)
        _style_table_cell(ws.cell(row, 2), center=False)
        ws.cell(row, 2).alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
        ws.row_dimensions[row].height = 32
    ws.column_dimensions["A"].width = 22
    ws.column_dimensions["B"].width = 105


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.source, args.output)
    workbook = load_workbook(args.output)
    build_main_sheet(workbook)
    build_round_sheet(workbook)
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
