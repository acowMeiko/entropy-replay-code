"""独立检测工具的只读输入与新目录输出；不导入训练框架。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    # 【不覆盖】所有检测产物只能新建，不能修改历史报告。
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def question_key(record):
    # 优先按真实输入token识别题目，而不是按回答或文件中的行号。
    tokens = record.get("prompt_token_ids")
    if tokens:
        text = json.dumps(tokens, separators=(",", ":"))
    else:
        text = record.get("scoring_text", "").split("<｜Assistant｜>")[0]
        if not text:
            raise ValueError("缺少题目token和可识别题目文本，不能统计跨题重复")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def known_marker(text, window=350):
    """只检测已知坏片段，不把未命中解释为干净，也不把固定前缀解释为错误。"""
    head = text[:window]
    return "history" in head and "年前" in head


def prompt_text(record):
    return record.get("scoring_text", "").split("<｜Assistant｜>")[0]


def batch_records(directory):
    """只接受真实逐题batch，不重复读report.json、汇总或模型缓存。"""
    for path in sorted(Path(directory).glob("*/rank*_batch*.json")):
        obj = read_json(path)
        if not isinstance(obj.get("records"), list):
            raise ValueError(f"评测batch缺少records：{path}")
        for record in obj["records"]:
            yield path, record


def valid_response_ids(record, eos_ids):
    """第一个EOS计入有效回答；后面的padding不计。不能仅按PAD的ID过滤。"""
    tokens = list(record["response_token_ids"])
    for index, token in enumerate(tokens):
        if token in eos_ids:
            tokens = tokens[:index + 1]
            break
    declared = record.get("response_length")
    if declared is not None and int(declared) != len(tokens):
        raise ValueError(f"回答长度与首个EOS掩码不一致：记录{declared}，实际{len(tokens)}")
    if not tokens:
        raise ValueError("空回答不能用于概率一致性检查")
    return tokens


def probe_positions(length):
    # 前几步覆盖异常开头，后续位置覆盖实际回答前缀；不只比较首token。
    return sorted({i for i in (0, 1, 2, 3, 7, 15, 31, 63, 127, length // 2, length - 1)
                   if 0 <= i < length})
