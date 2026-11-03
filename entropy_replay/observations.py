"""【新增只读观测】原奖励原样返回；完整步指标保存在本地，不重复写W&B。"""
from __future__ import annotations
from collections import defaultdict
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import threading
import time
from .fingerprint import write_json_new


class ObservedReward:
    def __init__(self, original, eos_ids, first_step=1):
        self.original = original
        self.eos_ids = set(eos_ids)
        self.next_step = first_step

    def __call__(self, data, return_dict=False):
        result = self.original(data, return_dict=return_dict)
        if not return_dict:
            return result
        # 【不改变奖励】直接复用原张量；只追加长度为batch行数的标量元数据。
        response = data.batch["responses"]
        width = response.shape[-1]
        masks = data.batch["attention_mask"][:, -width:]
        lengths = masks.sum(-1).cpu().tolist()
        uids = data.non_tensor_batch.get("uid")
        if uids is None:
            raise ValueError("缺少原GRPO题目组uid，不能记录不可靠分组")
        eos = [any(int(token) in self.eos_ids for token in
                   response[i, :int(length)].cpu().tolist())
               for i, length in enumerate(lengths)]
        extras = dict(result.get("reward_extra_info", {}))
        extras.update({
            "question_group_id": [str(uid) for uid in uids],
            "response_token_length": [int(n) for n in lengths],
            "observed_eos": eos,
            "at_response_limit": [int(n) == width for n in lengths],
            "possibly_truncated": [int(n) == width and not end for n, end in zip(lengths, eos)],
            "training_observation_step": [self.next_step] * len(lengths),
        })
        self.next_step += 1
        return {**result, "reward_extra_info": extras}


def parse_metric_line(line):
    line = re.sub(r"\x1b\[[0-9;]*m", "", line)
    match = re.search(r"\bstep:(\d+)\s+-\s+", line)
    if not match:
        return None
    values = {}
    for part in line[match.end():].strip().split(" - "):
        key, sep, raw = part.partition(":")
        if not sep:
            continue
        # NumPy 2的pprint会产生np.float64(...)/np.int64(...)；仅解包白名单，禁止eval。
        wrapped = re.fullmatch(r"(?:np|numpy)\.(?:float(?:16|32|64)|int(?:8|16|32|64)|uint(?:8|16|32|64))\(([^()]*)\)", raw.strip())
        if wrapped:
            raw = wrapped.group(1)
        try:
            number = float(raw.strip())
        except ValueError:
            continue
        if not math.isfinite(number):
            raise ValueError(f"非有限训练指标：{key}")
        values[key.strip()] = number
    step = int(match.group(1))
    # 验证前置step0日志不冒充完整训练步。
    if step <= 0 or values.get("training/global_step") != step:
        return None
    return {"step": step, "metrics": values}


def trajectory_metrics(path, expected=None, group_size=None):
    rows = [json.loads(line) for line in Path(path).read_text("utf-8").splitlines() if line]
    if expected is not None and len(rows) != expected:
        raise ValueError(f"在线轨迹行数不完整：{len(rows)} != {expected}")
    groups = defaultdict(list)
    for row in rows:
        if not {"question_group_id", "response_token_length", "observed_eos",
                "at_response_limit", "possibly_truncated"}.issubset(row):
            raise ValueError("在线轨迹缺少观测元数据")
        groups[row["question_group_id"]].append(row)
        if "training_observation_step" in row and row["training_observation_step"] != row["step"]:
            raise ValueError("观测计数与原训练器global_step不一致")
    observed_sizes = {len(group) for group in groups.values()}
    if not observed_sizes:
        raise ValueError("在线轨迹没有可用的GRPO题目组")
    if group_size is None:
        if len(observed_sizes) != 1:
            raise ValueError("GRPO题目组大小不一致")
        group_size = next(iter(observed_sizes))
    if any(len(group) != group_size for group in groups.values()):
        raise ValueError(f"GRPO题目组不是每题{group_size}条回答")
    variances, all_right, all_wrong, duplicates, correct_counts = [], [], [], [], []
    for group in groups.values():
        scores = [float(row["score"]) for row in group]
        variances.append(statistics.pvariance(scores))
        all_right.append(all(score > 0 for score in scores))
        all_wrong.append(all(score <= 0 for score in scores))
        correct_counts.append(sum(score > 0 for score in scores))
        hashes = [hashlib.sha256(row["output"].encode()).hexdigest() for row in group]
        duplicates.append(1 - len(set(hashes)) / len(hashes))
    return {
        **{f"online/correct_{n}_of_{group_size}_group_ratio": correct_counts.count(n) / len(correct_counts)
           for n in range(group_size + 1)},
        "online/accuracy": sum(float(r["score"]) > 0 for r in rows) / len(rows),
        "online/group_reward_variance_mean": statistics.mean(variances),
        "online/zero_variance_group_ratio": sum(v == 0 for v in variances) / len(variances),
        "online/all_correct_group_ratio": statistics.mean(all_right),
        "online/all_wrong_group_ratio": statistics.mean(all_wrong),
        "online/text_duplicate_ratio": statistics.mean(duplicates),
        "online/response_length_mean": statistics.mean(r["response_token_length"] for r in rows),
        "online/at_response_limit_ratio": statistics.mean(r["at_response_limit"] for r in rows),
    }


def attach_entropy_observer(worker_group, group_size=None):
    """【只读外部观测】Worker和fit仍为原类；仅拦截返回值追加标量。"""
    original_compute = worker_group.compute_log_prob
    original_update = worker_group.update_actor
    pending = []

    def compute(data, *args, **kwargs):
        result = original_compute(data, *args, **kwargs)
        if pending:
            raise RuntimeError("Previous online entropy observation was not consumed")
        import torch
        h = result.batch["entropys"]
        mask = data.batch["response_mask"].bool()
        counts = mask.sum(-1)
        if h.shape != mask.shape or (counts == 0).any() or not torch.isfinite(h[mask]).all():
            raise ValueError("Invalid online entropy/mask alignment")
        valid = torch.where(mask, h.detach().float(), 0.)
        pending.append({"online/entropy_token_mean": float(valid.sum() / counts.sum()),
                        "online/entropy_response_mean": float((valid.sum(-1) / counts).mean())})
        return result

    def update(data, *args, **kwargs):
        result = original_update(data, *args, **kwargs)
        if len(pending) != 1:
            raise RuntimeError("Missing online entropy observation")
        result.meta_info["metrics"].update(pending.pop())
        scores = data.batch["token_level_scores"].sum(-1).detach().cpu().tolist()
        grouped = defaultdict(list)
        for uid, score in zip(data.non_tensor_batch["uid"], scores):
            grouped[str(uid)].append(score)
        sizes = {len(values) for values in grouped.values()}
        current_group_size = group_size
        if current_group_size is None:
            if len(sizes) != 1:
                raise ValueError("Online entropy observer found inconsistent question groups")
            current_group_size = next(iter(sizes))
        if not grouped or any(len(v) != current_group_size for v in grouped.values()):
            raise ValueError(f"Online entropy observer requires K={current_group_size} question groups")
        correct = [sum(s > 0 for s in values) for values in grouped.values()]
        result.meta_info["metrics"].update({f"online/correct_{n}_of_{current_group_size}_group_ratio":
                                         correct.count(n)/len(correct) for n in range(current_group_size + 1)})
        return result

    worker_group.compute_log_prob = compute
    worker_group.update_actor = update


def atomic_rows(path, rows):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        import os
        os.fsync(stream.fileno())
    temporary.replace(path)


@contextmanager
def record_training(run, resume=False, phase="stage2", expected_steps=None,
                    expected_rows=None, group_size=None, final_timeout=30):
    """每秒读取新增的完整日志行；checkpoint之后被重跑的旧指标不混入当前曲线。"""
    run = Path(run)
    target = run / "training_metrics.jsonl"
    log = run / "driver.log"
    rows = {}
    cutoff = int((run / "latest_checkpointed_iteration.txt").read_text()) if resume else 0
    if resume and target.exists():
        for line in target.read_text("utf-8").splitlines():
            row = json.loads(line)
            if row["step"] <= cutoff:
                rows[row["step"]] = row
        atomic_rows(target, [rows[s] for s in sorted(rows)])
    if resume and sorted(rows) != list(range(1, cutoff+1)):
        raise ValueError("checkpoint之前的完整步观测缺失；不能补造，先检查driver.log或选择更早完整checkpoint")
    offset = log.stat().st_size if resume and log.exists() else 0
    stop = threading.Event()
    errors = []

    def follow():
        position, pending = offset, ""
        try:
            while True:
                if log.exists():
                    with log.open("r", encoding="utf-8", errors="replace") as stream:
                        stream.seek(position)
                        pending += stream.read()
                        position = stream.tell()
                    lines = pending.split("\n")
                    pending = lines.pop()
                    dirty = False
                    for line in lines:
                        row = parse_metric_line(line)
                        if row is None or row["step"] <= cutoff:
                            continue
                        if phase == "stage2":
                            row["metrics"].update(trajectory_metrics(
                                run / "online_rollouts" / f"{row['step']}.jsonl",
                                expected=expected_rows, group_size=group_size))
                        rows[row["step"]] = row
                        dirty = True
                    if dirty:
                        atomic_rows(target, [rows[s] for s in sorted(rows)])
                if stop.is_set():
                    break
                stop.wait(1)
        except BaseException as error:
            errors.append(error)
    thread = threading.Thread(target=follow, daemon=True)
    thread.start()
    success = False
    try:
        yield
        success = True
    finally:
        # Ray console转发与RPC异步：任务返回后仍等末步日志抵达，再声明完成。
        if success and expected_steps is not None:
            deadline = time.monotonic() + final_timeout
            while sorted(rows) != list(range(1, expected_steps+1)) and not errors:
                if time.monotonic() >= deadline:
                    errors.append(ValueError("最终完整步日志未在限定时间抵达，不能标记训练完成"))
                    break
                time.sleep(.05)
        stop.set()
        thread.join()
        if errors:
            raise RuntimeError("本地训练观测失败，检查原driver.log") from errors[0]


def extract_wandb_history(source, output):
    """离线读取历史.wandb文件，不创建run或联系网络；需要服务器已有wandb包。"""
    from wandb.sdk.internal.datastore import DataStore
    from wandb.proto.wandb_internal_pb2 import Record
    ds = DataStore()
    ds.open_for_scan(str(source))
    rows = {}
    while True:
        content = ds.scan_data()
        if content is None:
            break
        record = Record()
        record.ParseFromString(content)
        if not record.HasField("history"):
            continue
        values = {"/".join(item.nested_key) if item.nested_key else item.key:
                  json.loads(item.value_json) for item in record.history.item}
        step = values.get("training/global_step")
        if step is not None and step > 0:
            metrics = {k: v for k, v in values.items() if isinstance(v, (int, float))}
            if any(not math.isfinite(v) for v in metrics.values()):
                raise ValueError("历史W&B包含非有限指标")
            rows[int(step)] = {"step": int(step), "metrics": metrics}
    if not rows:
        raise ValueError("历史文件没有完整训练步")
    expected = [rows[s] for s in sorted(rows)]
    if Path(output).exists():
        previous = [json.loads(line) for line in Path(output).read_text().splitlines() if line]
        if previous != expected:
            raise ValueError("已有历史导出与原.wandb文件不一致")
        return
    atomic_rows(output, expected)
