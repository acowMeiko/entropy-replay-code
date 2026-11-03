"""G2阶段5 GPU验收与正式训练门；模块本身不导入GPU框架。"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import secrets
from typing import Any

from entropy_replay.fingerprint import (
    digest, experiment_sources, file_sha256, model_identity, read_signed, signed,
)


REQUIRED_METRICS = (
    "g2/auxiliary_path_enabled",
    "g2/auxiliary_gradient_enabled",
    "g2/effective_auxiliary_update",
    "g2/original_zero_group_ratio",
    "g2/original_mixed_group_ratio",
    "g2/original_all_correct_group_ratio",
    "g2/history_match_rate",
    "g2/history_missing_questions",
    "g2/prefix_too_long_questions",
    "g2/guidance_overflow_questions",
    "g2/guided_questions",
    "g2/guided_accuracy",
    "g2/mixed_correctness_groups",
    "g2/prefix_nll_questions",
    "g2/standard_grad_norm_before_aux",
    "g2/suffix_loss_unweighted",
    "g2/suffix_loss_weighted",
    "g2/suffix_groups_applied",
    "g2/suffix_backward_signal_norm_weighted",
    "g2/prefix_nll_unweighted",
    "g2/prefix_nll_weighted",
    "g2/prefix_questions_applied",
    "g2/prefix_backward_signal_norm_weighted",
    "g2/combined_grad_norm_before_clip",
    "g2/auxiliary_injected_optimizer_steps",
    "g2/auxiliary_injection_calls",
    "g2/optimizer_steps_total",
    "g2/auxiliary_injection_optimizer_step",
    "g2/auxiliary_seconds",
    "g2/suffix_tokens",
    "g2/prefix_tokens",
    "g2/actual_guided_questions",
    "g2/effective_suffix_groups",
)


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"验收文件不是JSON对象：{path}")
    return value


def acceptance_identity(config) -> dict[str, Any]:
    """绑定源码、模型、训练数据、历史池和验收配置，防止旧凭证误用。"""
    history_dir = Path(config.paths["g2_history_pool_dir"]).expanduser().resolve()
    manifest = read_signed(history_dir / "manifest.json")
    selected = history_dir / "selected_prefixes.jsonl"
    expected_selected = manifest.get("files", {}).get(selected.name, {}).get("sha256")
    if not selected.is_file() or expected_selected != file_sha256(selected):
        raise ValueError("G2验收身份检查发现历史池selected_prefixes缺失或改变")
    sources = experiment_sources()
    return {
        "schema_version": 1,
        "artifact": "g2_phase5_acceptance",
        "method": config.g2["method"],
        "implementation_phase": config.g2["implementation_phase"],
        "stage2_config_fingerprint": digest(config.stage2_shared),
        "g2_config_fingerprint": digest(config.g2),
        "acceptance_config": dict(config.g2["acceptance"]),
        "gpu_ids": config.runtime["gpu_ids"],
        "hardware_profile": config.runtime["hardware_profile"],
        "stage2_initial_model": model_identity(config.paths["stage2_input_model"]),
        "train_sha256": file_sha256(config.paths["train_file"]),
        "history_manifest_fingerprint": manifest["fingerprint"],
        "selected_prefixes_sha256": expected_selected,
        "source_tree_fingerprint": digest(sources),
    }


def _metric_rows(run: Path, expected_steps: int) -> list[dict[str, Any]]:
    path = run / "g2_guidance_metrics.jsonl"
    if not path.is_file():
        raise ValueError("阶段5验收缺少g2_guidance_metrics.jsonl")
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        step = row.get("step")
        metrics = row.get("metrics")
        if not isinstance(step, int) or not isinstance(metrics, dict):
            raise ValueError(f"G2验收指标第{line_number}行结构错误")
        missing = set(REQUIRED_METRICS) - metrics.keys()
        if missing:
            raise ValueError(f"G2验收step={step}缺少指标：{sorted(missing)}")
        for name in REQUIRED_METRICS:
            value = metrics[name]
            if (not isinstance(value, (int, float)) or isinstance(value, bool)
                    or not math.isfinite(value)):
                raise ValueError(f"G2验收step={step}指标{name}不是有限数")
        rows.append(row)
    observed = [row["step"] for row in rows]
    required = list(range(1, expected_steps + 1))
    if observed != required:
        raise ValueError(f"G2验收指标step不完整或重复：expected={required}, observed={observed}")
    return rows


def audit_acceptance_run(run_dir: str | Path, acceptance: dict[str, Any]) -> dict[str, Any]:
    """只读审核一个已结束的验收运行；失败时绝不签发凭证。"""
    run = Path(run_dir).expanduser().resolve()
    status = _read_json(run / "execution_status.json")
    if status.get("status") != "completed":
        raise ValueError(f"G2验收运行没有完成：{status.get('status')!r}")
    manifest = read_signed(run / "run_manifest.json")
    if manifest.get("phase") != "stage2" or manifest.get("experiment_group") != "G2":
        raise ValueError("G2验收运行清单的阶段或分组错误")
    if manifest.get("g2_acceptance_mode") is not True:
        raise ValueError("运行清单不是阶段5独立验收模式")
    expected_steps = int(acceptance["steps"])
    resolved_trainer = manifest.get("resolved_config", {}).get("trainer", {})
    if int(resolved_trainer.get("total_training_steps", -1)) != expected_steps:
        raise ValueError("G2验收运行步数与config.py不一致")
    if int(resolved_trainer.get("save_freq", -1)) != 1:
        raise ValueError("G2验收必须每步保存checkpoint")
    latest_path = run / "latest_checkpointed_iteration.txt"
    if not latest_path.is_file() or int(latest_path.read_text().strip()) != expected_steps:
        raise ValueError("G2验收最终checkpoint步数不完整")
    checkpoint = run / f"global_step_{expected_steps}"
    actor = checkpoint / "actor"
    if not actor.is_dir() or not any(path.is_file() for path in actor.rglob("*")):
        raise ValueError("G2验收最终Actor checkpoint缺失或为空")
    if not (checkpoint / "data.pt").is_file():
        raise ValueError("G2验收最终dataloader checkpoint缺失")

    tracking = _read_json(run / "tracking.json")
    if acceptance["require_online_wandb"]:
        if tracking.get("options", {}).get("mode") != "online":
            raise ValueError("G2阶段5验收要求在线W&B")
        if tracking.get("run_id") != manifest.get("wandb_run_id"):
            raise ValueError("G2验收W&B身份与签名运行清单不一致")

    rows = _metric_rows(run, expected_steps)
    metrics = [row["metrics"] for row in rows]

    def maximum(name: str) -> float:
        return max(float(row[name]) for row in metrics)

    failures = []
    if maximum("g2/auxiliary_path_enabled") != 1.0:
        failures.append("辅助训练路径没有启用")
    if maximum("g2/effective_auxiliary_update") != 1.0:
        failures.append("没有观测到实际有效的辅助梯度更新")
    if acceptance["require_standard_gradient"] and maximum(
            "g2/standard_grad_norm_before_aux") <= 0:
        failures.append("标准GRPO分支没有观测到非零梯度")
    if acceptance["require_suffix_gradient"] and (
            maximum("g2/suffix_groups_applied") <= 0
            or maximum("g2/suffix_backward_signal_norm_weighted") <= 0):
        failures.append("Suffix GRPO没有同时观测到有效组和非零梯度")
    if acceptance["require_prefix_gradient"] and (
            maximum("g2/prefix_questions_applied") <= 0
            or maximum("g2/prefix_backward_signal_norm_weighted") <= 0):
        failures.append("Prefix NLL没有同时观测到有效题和非零梯度")
    if maximum("g2/combined_grad_norm_before_clip") <= 0:
        failures.append("联合更新前总梯度为零")
    if maximum("g2/auxiliary_injected_optimizer_steps") != 1.0:
        failures.append("辅助Loss没有且仅以单次注入语义进入optimizer边界")
    if failures:
        raise ValueError("；".join(failures))

    return {
        "status": "passed",
        "run_dir": str(run),
        "steps": expected_steps,
        "run_manifest_fingerprint": manifest["fingerprint"],
        "checkpoint": str(checkpoint),
        "wandb_run_id": tracking["run_id"],
        "resume_observed": (run / "task_cost_resume.jsonl").is_file(),
        "metric_maxima": {name: maximum(name) for name in REQUIRED_METRICS},
    }


def issue_acceptance_receipt(config) -> dict[str, Any]:
    audit = audit_acceptance_run(
        config.paths["g2_acceptance_run_dir"], config.g2["acceptance"])
    body = {**acceptance_identity(config), "audit": audit}
    receipt = signed(body)
    path = Path(config.paths["g2_acceptance_receipt"]).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        existing = read_signed(path)
        if existing != receipt:
            raise ValueError(f"已有不同的G2验收凭证；请人工归档后重试：{path}")
        return existing
    temporary = path.parent / f".{path.name}-{secrets.token_hex(6)}.tmp"
    with temporary.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(receipt, stream, ensure_ascii=False, sort_keys=True, indent=2,
                  allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    return receipt


def verify_acceptance_receipt(config) -> dict[str, Any]:
    path = Path(config.paths["g2_acceptance_receipt"]).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(
            "正式G2训练缺少阶段5验收凭证；先运行 "
            "python main.py --task stage2 --group G2 --acceptance")
    receipt = read_signed(path)
    expected = acceptance_identity(config)
    observed = {name: receipt.get(name) for name in expected}
    if observed != expected:
        raise ValueError("G2验收凭证与当前源码、模型、数据、历史池或config.py不一致")
    audit = audit_acceptance_run(
        config.paths["g2_acceptance_run_dir"], config.g2["acceptance"])
    if receipt.get("audit") != audit:
        raise ValueError("G2验收运行在凭证签发后发生改变")
    return receipt


def receipt_status(config) -> dict[str, Any]:
    path = Path(config.paths["g2_acceptance_receipt"]).expanduser().resolve()
    if not path.is_file():
        return {"passed": False, "receipt": str(path), "reason": "missing"}
    try:
        receipt = verify_acceptance_receipt(config)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as error:
        return {"passed": False, "receipt": str(path), "reason": str(error)}
    return {"passed": True, "receipt": str(path),
            "fingerprint": receipt["fingerprint"],
            "resume_observed": receipt["audit"]["resume_observed"]}
