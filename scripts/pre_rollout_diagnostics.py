#!/usr/bin/env python3
# 【离线采样】加载指定模型生成轨迹并保存标签/统计；状态回调供终端和W&B监控，不执行训练。
# 【评测资源扩展】池采集仍固定前四卡；显式evaluation-mode可使用独立物理卡组并拒绝prompt静默截断。
"""Offline rollout diagnostics; reuse verl workers and the original L2S scorer.

No policy update, optimizer, offline-GRPO injection, or changes to training code.
--preflight checks inputs without loading model weights or starting Ray.
--summarize-only rebuilds reports without importing GPU libraries.
"""

import argparse
import contextlib
import csv
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import signal
import socket
import subprocess
import sys
import tempfile
import time
import traceback
import uuid
from datetime import datetime, timezone


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_VERSION = 1
for _path in (PROJECT_ROOT / "scripts", PROJECT_ROOT / "verl", PROJECT_ROOT):
    if str(_path) in sys.path:
        sys.path.remove(str(_path))
    sys.path.insert(0, str(_path))


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def json_value(value):
    """Normalize parquet/numpy containers without importing numpy in --help."""
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    if hasattr(value, "tolist"):
        return json_value(value.tolist())
    if hasattr(value, "item"):
        return json_value(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Unsupported metadata type: {type(value).__name__}")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode("utf-8")).hexdigest()


def file_sha256(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                         dir=path.parent, suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def atomic_json(path, value):
    atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def atomic_parquet(path, frame):
    path = Path(path)
    descriptor, name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    os.close(descriptor)
    temporary = Path(name)
    try:
        frame.to_parquet(temporary, index=False)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


@contextlib.contextmanager
def output_lock(directory):
    """Never remove another run's lock; an interrupted hard-kill needs inspection."""
    directory.mkdir(parents=True, exist_ok=True)
    lock = directory / ".run.lock"
    token = uuid.uuid4().hex
    try:
        handle = lock.open("x", encoding="utf-8")
    except FileExistsError as error:
        raise RuntimeError(f"Run lock exists: {lock}. Check that its PID is not running; "
                           "preserve/rename a stale lock manually before resuming.") from error
    with handle:
        json.dump({"pid": os.getpid(), "host": socket.gethostname(),
                   "created_utc": utc_now(), "token": token}, handle)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        yield
    finally:
        if lock.exists() and json.loads(lock.read_text(encoding="utf-8")).get("token") == token:
            lock.unlink()


def selected_indices(total, count, seed):
    if not 1 <= count <= total:
        raise ValueError(f"Requested {count} questions from {total} rows")
    indices = list(range(total))
    random.Random(seed).shuffle(indices)
    return indices[:count]


def sampling_seed(seed, question_ids, sample_id):
    # Fixed for each call, different across calls, and stable after resume.
    return int(digest([seed, question_ids, sample_id])[:8], 16) % (2**31 - 1)


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--model-path", help="Existing local HF-format model directory")
    result.add_argument("--data-path", default=str(PROJECT_ROOT / "data/deepscaler/train.parquet"))
    result.add_argument("--output-dir", default=str(PROJECT_ROOT / "outputs/pre_rollout_smoke"))
    result.add_argument("--num-questions", type=int, default=16)
    result.add_argument("--samples-per-question", type=int, default=2)
    result.add_argument("--seed", type=int, default=20261007)
    result.add_argument("--batch-size", type=int, default=16)
    result.add_argument("--gpus", default="0,1,2,3")
    result.add_argument("--tensor-parallel-size", type=int, default=4)
    result.add_argument("--evaluation-mode", action="store_true",
                        help="Allow an explicit non-canonical inference-only GPU/TP layout")
    result.add_argument("--prompt-length", type=int, default=1024)
    result.add_argument("--response-length", type=int, default=4096)
    result.add_argument("--temperature", type=float, default=1.0)
    result.add_argument("--top-p", type=float, default=1.0)
    result.add_argument("--top-k", type=int, default=-1)
    result.add_argument("--gpu-memory-utilization", type=float, default=0.6)
    result.add_argument("--ray-cpus", type=int, default=8)
    result.add_argument("--report-every", type=int, default=32, help="Write lightweight reports every N committed calls")
    result.add_argument("--refresh-seconds", type=float, default=1.0, help="In-place terminal refresh interval")
    result.add_argument("--gpu-poll-seconds", type=float, default=5.0, help="Read-only GPU sampling interval")
    result.add_argument("--resume", action="store_true")
    result.add_argument("--preflight", action="store_true")
    result.add_argument("--reject-prompt-truncation", action="store_true",
                        help="正式评测必须开启：任一选中题目超预算即停止，禁止静默截断")
    result.add_argument("--summarize-only", action="store_true")
    from entropy_replay.tracking import add_tracking_arguments
    add_tracking_arguments(result)
    return result


def validate_args(args):
    from entropy_replay.tracking import tracking_options, terminal_enabled
    tracking_options(args)
    terminal_enabled(args)
    for name in ("refresh_seconds", "gpu_poll_seconds"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            raise ValueError(f"{name} must be finite and positive")
    from entropy_replay.resources import parse_gpu_ids
    gpu_ids = parse_gpu_ids(args.gpus)
    if args.evaluation_mode:
        if len(gpu_ids) not in (1, 2, 3, 4) or args.tensor_parallel_size != len(gpu_ids):
            raise ValueError("Evaluation requires TP size equal to the 1-4 selected GPUs")
    elif args.gpus != "0,1,2,3" or args.tensor_parallel_size != 4:
        raise ValueError("Pool collection remains fixed to physical GPUs 0,1,2,3 with TP4")
    for name in ("num_questions", "samples_per_question", "batch_size", "tensor_parallel_size",
                 "prompt_length", "response_length", "report_every"):
        if getattr(args, name) < 1:
            raise ValueError(f"{name} must be positive")
    if len(gpu_ids) % args.tensor_parallel_size:
        raise ValueError("GPU count must be divisible by tensor parallel size")
    if args.ray_cpus < len(gpu_ids):
        raise ValueError("--ray-cpus must cover at least one CPU per GPU worker")
    if not 0 < args.gpu_memory_utilization < 1 or not 0 < args.top_p <= 1:
        raise ValueError("Invalid GPU memory utilization or top-p")
    if args.temperature < 0 or (args.temperature == 0 and args.samples_per_question != 1):
        raise ValueError("Greedy generation requires exactly one sample per question")
    if args.top_k != -1 and args.top_k < 1:
        raise ValueError("top-k must be -1 or a positive integer")
    if not args.model_path:
        raise ValueError("--model-path is required for generation/preflight")
    model = Path(args.model_path).expanduser().resolve()
    data = Path(args.data_path).expanduser().resolve()
    output = Path(args.output_dir).expanduser().resolve()
    if not model.is_dir() or not data.is_file():
        raise FileNotFoundError(f"Missing model directory or dataset: {model}, {data}")
    if (output == PROJECT_ROOT or output in PROJECT_ROOT.parents or output == data.parent
            or output in data.parents or output == model or output in model.parents
            or model in output.parents):
        raise ValueError("Output directory must not be the project root or overlap model/data inputs")
    return model, data, output


def prepare_inputs(args):
    """Read data and tokenizer only; do not initialize Ray or load model weights."""
    import pandas as pd
    from verl.utils import hf_tokenizer

    model, data, output = validate_args(args)
    for filename in ("config.json", "tokenizer_config.json", "tokenizer.json"):
        if not (model / filename).is_file():
            raise FileNotFoundError(model / filename)
    weights = sorted(model.glob("*.safetensors"))
    if not weights:
        raise FileNotFoundError("Expected safetensors model weights")
    index_file = model / "model.safetensors.index.json"
    if index_file.exists():
        index = json.loads(index_file.read_text(encoding="utf-8"))
        for filename in set(index["weight_map"].values()):
            if not (model / filename).is_file():
                raise FileNotFoundError(model / filename)
    frame = pd.read_parquet(data)
    required = {"prompt", "reward_model", "extra_info", "data_source"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Missing dataset columns: {required - set(frame.columns)}")
    positions = selected_indices(len(frame), args.num_questions, args.seed)
    selected = frame.iloc[positions].copy()
    questions = []
    for position, (_, row) in zip(positions, selected.iterrows()):
        messages = json_value(row["prompt"])
        reward = json_value(row["reward_model"])
        if not isinstance(messages, list) or not messages:
            raise ValueError(f"Invalid chat prompt at row {position}")
        if any(not isinstance(m, dict) or not isinstance(m.get("content"), str)
               or m.get("role") not in {"user", "assistant", "system"} for m in messages):
            raise ValueError(f"Invalid text-only messages at row {position}")
        if not isinstance(reward, dict) or reward.get("ground_truth") is None:
            raise ValueError(f"Missing ground truth at row {position}")
        extra = json_value(row["extra_info"])
        questions.append({"question_id": f"row-{position}", "row_position": position,
                          "source_index": extra.get("index") if isinstance(extra, dict) else None,
                          "data_source": json_value(row["data_source"]),
                          "messages": messages, "ground_truth": reward["ground_truth"]})
    selected["diagnostic_question_id"] = [q["question_id"] for q in questions]
    tokenizer = hf_tokenizer(str(model), local_files_only=True, trust_remote_code=False)
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"
    if args.reject_prompt_truncation:
        too_long = [q["question_id"] for q in questions if len(tokenizer.apply_chat_template(
            q["messages"], tokenize=True, add_generation_prompt=True)) > args.prompt_length]
        if too_long:
            raise ValueError(f"题目超出prompt预算，统一调整协议后重新预检：{too_long[:10]}")
    if tokenizer.eos_token_id is None or tokenizer.pad_token_id is None:
        raise ValueError("Tokenizer must define EOS and padding token IDs")
    model_config = json.loads((model / "config.json").read_text(encoding="utf-8"))
    from entropy_replay.resources import validate_tensor_parallel_config
    validate_tensor_parallel_config(model_config, args.tensor_parallel_size)
    context_limit = model_config.get("max_position_embeddings")
    if context_limit is None or context_limit < args.prompt_length + args.response_length:
        raise ValueError("Requested context exceeds model configuration")
    generation_file = model / "generation_config.json"
    generation = json.loads(generation_file.read_text(encoding="utf-8")) if generation_file.exists() else {}
    eos = generation.get("eos_token_id", tokenizer.eos_token_id)
    if eos is None:
        eos = tokenizer.eos_token_id
    eos_ids = eos if isinstance(eos, list) else [eos]
    versions = {}
    for name in ("torch", "vllm", "ray", "transformers", "flash-attn", "pandas", "pyarrow", "tensordict", "wandb", "tqdm"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    sources = [Path(__file__).resolve(), PROJECT_ROOT / "scripts/rollout_progress.py",
               PROJECT_ROOT / "entropy_replay/tracking.py",
               PROJECT_ROOT / "verl/verl/trainer/config/generation.yaml",
               PROJECT_ROOT / "verl/verl/utils/dataset/rl_dataset.py",
               PROJECT_ROOT / "verl/verl/utils/torch_functional.py",
               PROJECT_ROOT / "verl/verl/workers/fsdp_workers.py",
               PROJECT_ROOT / "verl/verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py",
               PROJECT_ROOT / "verl/verl/workers/sharding_manager/fsdp_vllm.py",
               PROJECT_ROOT / "deepscaler/rewards/l2s_reward.py",
               PROJECT_ROOT / "deepscaler/rewards/math_utils/utils.py",
               PROJECT_ROOT / "deepscaler/rewards/reward_types.py"]
    parameters = {name: getattr(args, name) for name in (
        "num_questions", "samples_per_question", "seed", "batch_size", "gpus", "tensor_parallel_size",
        "prompt_length", "response_length", "temperature", "top_p", "top_k", "gpu_memory_utilization", "ray_cpus")}
    parameters["reject_prompt_truncation"] = args.reject_prompt_truncation
    parameters["evaluation_mode"] = args.evaluation_mode
    identity = {
        "schema_version": SCHEMA_VERSION, "parameters": parameters,
        "model_path": str(model), "data_path": str(data), "data_sha256": file_sha256(data),
        "selected_questions": questions, "versions": versions, "python": sys.version.split()[0],
        "source_sha256": {str(p.relative_to(PROJECT_ROOT)): file_sha256(p) for p in sources},
        "model_metadata_sha256": {p.name: file_sha256(p) for p in model.glob("*.json")},
        "weight_file_sha256": [{"name": p.name, "size": p.stat().st_size,
                                "sha256": file_sha256(p)} for p in weights],
        "eos_token_ids": eos_ids, "pad_token_id": tokenizer.pad_token_id,
    }
    manifest = {**identity, "fingerprint": digest(identity), "created_utc": utc_now(),
                "notes": ["Model weights and metadata are content-hashed for resume validation.",
                          "Seeds do not guarantee bitwise reproducibility across software/hardware.",
                          "Response lengths match training masks and can include an EOS padding token.",
                          "Backend finish reasons are not exposed; termination fields are observations.",
                          "No entropy estimates or policy updates are performed."]}
    return tokenizer, selected, questions, manifest, output


def expected_shards(manifest):
    parameters = manifest["parameters"]
    questions = manifest["selected_questions"]
    for start in range(0, len(questions), parameters["batch_size"]):
        batch_id = start // parameters["batch_size"]
        batch = questions[start:start + parameters["batch_size"]]
        for sample_id in range(parameters["samples_per_question"]):
            yield f"batch_{batch_id:05d}_sample_{sample_id:02d}.jsonl", batch, sample_id


def validate_manifest(manifest):
    informational = {"fingerprint", "created_utc", "notes", "selected_questions_sha256"}
    identity = {key: value for key, value in manifest.items() if key not in informational}
    if manifest.get("schema_version") != SCHEMA_VERSION or digest(identity) != manifest.get("fingerprint"):
        raise ValueError("Manifest is corrupt or its identity fields were modified")
    questions = manifest["selected_questions"]
    if (len(questions) != manifest["parameters"]["num_questions"]
            or len({q["question_id"] for q in questions}) != len(questions)):
        raise ValueError("Manifest question count/IDs are inconsistent")


def validate_shard(rows, questions, sample_id, manifest):
    expected = [q["question_id"] for q in questions]
    if len(rows) != len(expected) or [r.get("question_id") for r in rows] != expected:
        raise ValueError("Shard question IDs/count/order do not match the manifest")
    all_ids = [q["question_id"] for q in manifest["selected_questions"]]
    batch_id = all_ids.index(expected[0]) // manifest["parameters"]["batch_size"]
    for row in rows:
        if row.get("sample_id") != sample_id or row.get("fingerprint") != manifest["fingerprint"]:
            raise ValueError("Shard sample/configuration mismatch")
        if row.get("batch_id") != batch_id:
            raise ValueError("Shard batch ID mismatch")
        seconds = row.get("generation_seconds")
        if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0:
            raise ValueError("Invalid generation duration")
        for flag in ("prompt_truncated", "format_valid", "at_response_limit", "possibly_truncated"):
            if type(row.get(flag)) is not bool:
                raise ValueError(f"Invalid report flag: {flag}")
        ids = row.get("response_token_ids")
        if not isinstance(ids, list) or not ids or not all(type(t) is int and t >= 0 for t in ids):
            raise ValueError("Invalid response token IDs")
        if row.get("response_length") != len(ids) or len(ids) > manifest["parameters"]["response_length"]:
            raise ValueError("Invalid response length")
        if row.get("judge_error") is None and type(row.get("is_correct")) is not bool:
            raise ValueError("Missing correctness label")


def load_shards(directory, manifest):
    specs = list(expected_shards(manifest))
    expected_names = {name for name, _, _ in specs}
    extra = {p.name for p in (directory / "batches").glob("*.jsonl")} - expected_names
    if extra:
        raise ValueError(f"Unexpected shard files: {sorted(extra)}")
    rows, completed = [], set()
    for name, questions, sample_id in specs:
        path = directory / "batches" / name
        if path.exists():
            shard = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
            validate_shard(shard, questions, sample_id, manifest)
            rows.extend(lightweight_record(row) for row in shard)
            completed.add(name)
    return rows, completed


def lightweight_record(row):
    """Keep raw tokens/text on disk; reports only retain scalar fields and a token hash."""
    fields = ("fingerprint", "question_id", "sample_id", "batch_id", "is_correct", "judge_error",
              "prompt_length", "prompt_truncated", "response_length", "raw_score", "stage1_length_reward",
              "format_valid", "at_response_limit", "possibly_truncated", "observed_eos",
              "generation_seconds", "sampling_seed")
    result = {key: row.get(key) for key in fields}
    result["response_sha256"] = digest(row["response_token_ids"])
    return result


def average(values):
    return sum(values) / len(values) if values else None


def make_summary(rows, manifest):
    parameters = manifest["parameters"]
    groups = {q["question_id"]: [] for q in manifest["selected_questions"]}
    for row in rows:
        groups[row["question_id"]].append(row)
    judged = [r for r in rows if r["judge_error"] is None]
    correct = [r for r in judged if r["is_correct"]]
    incorrect = [r for r in judged if not r["is_correct"]]
    distribution = {str(k): 0 for k in range(parameters["samples_per_question"] + 1)}
    question_rows, duplicate_count, prompt_truncated = [], 0, 0
    for qid, group in groups.items():
        k = sum(r["is_correct"] is True for r in group)
        all_judged = len(group) == parameters["samples_per_question"] and all(r["judge_error"] is None for r in group)
        if all_judged:
            distribution[str(k)] += 1
        duplicates = len(group) - len({r["response_sha256"] if "response_sha256" in r
                                      else digest(r["response_token_ids"]) for r in group})
        duplicate_count += duplicates
        prompt_truncated += int(any(r["prompt_truncated"] for r in group))
        question_rows.append({"question_id": qid, "saved_samples": len(group),
                              "correct_samples": k, "all_samples_judged": all_judged,
                              "duplicate_samples": duplicates,
                              "mean_response_length": average([r["response_length"] for r in group])})
    complete_questions = sum(q["all_samples_judged"] for q in question_rows)
    calls = {(r["batch_id"], r["sample_id"]): r["generation_seconds"] for r in rows}
    seconds = sum(calls.values())
    summary = {
        "fingerprint": manifest["fingerprint"], "updated_utc": utc_now(),
        "requested_questions": parameters["num_questions"],
        "expected_trajectories": parameters["num_questions"] * parameters["samples_per_question"],
        "saved_trajectories": len(rows), "judged_trajectories": len(judged),
        "judge_errors": len(rows) - len(judged), "complete_questions": complete_questions,
        "complete": complete_questions == parameters["num_questions"],
        "accuracy_over_judged": len(correct) / len(judged) if judged else None,
        "mean_response_length": average([r["response_length"] for r in rows]),
        "mean_correct_response_length": average([r["response_length"] for r in correct]),
        "mean_incorrect_response_length": average([r["response_length"] for r in incorrect]),
        "response_limit_reached": sum(r["at_response_limit"] for r in rows),
        "possible_truncations": sum(r["possibly_truncated"] for r in rows),
        "format_valid_count": sum(r["format_valid"] for r in rows),
        "prompt_truncated_questions": prompt_truncated,
        "duplicate_samples_within_question": duplicate_count,
        "question_correct_count_distribution": distribution,
        "at_least_one_correct_rate_over_complete_questions": (
            sum(q["correct_samples"] > 0 for q in question_rows if q["all_samples_judged"]) / complete_questions
            if complete_questions else None),
        "generation_call_seconds_total": seconds,
        "mask_tokens_per_generation_second": sum(r["response_length"] for r in rows) / seconds if seconds else None,
        "notes": manifest["notes"],
    }
    return summary, question_rows


def atomic_csv(path, rows, fields):
    import io
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(path, stream.getvalue())


def write_reports(directory, manifest, rows=None):
    if rows is None:
        rows, completed = load_shards(directory, manifest)
    else:
        completed = {f"batch_{r['batch_id']:05d}_sample_{r['sample_id']:02d}.jsonl" for r in rows}
    summary, question_rows = make_summary(rows, manifest)
    atomic_json(directory / "summary.json", summary)
    atomic_csv(directory / "question_stats.csv", question_rows,
               ["question_id", "saved_samples", "correct_samples", "all_samples_judged",
                "duplicate_samples", "mean_response_length"])
    atomic_csv(directory / "trajectory_stats.csv", rows,
               ["question_id", "sample_id", "is_correct", "raw_score", "stage1_length_reward",
                "prompt_length", "prompt_truncated", "response_length", "format_valid",
                "at_response_limit", "possibly_truncated", "observed_eos", "judge_error", "sampling_seed"])
    return summary, completed


def build_generation_config(args):
    from omegaconf import OmegaConf
    config = OmegaConf.load(PROJECT_ROOT / "verl/verl/trainer/config/generation.yaml")
    config.trainer.n_gpus_per_node = len(args.gpus.split(","))
    config.model.path = str(Path(args.model_path).expanduser().resolve())
    config.model.trust_remote_code = False
    config.data.path = str(Path(args.data_path).expanduser().resolve())
    config.data.batch_size = args.batch_size
    config.data.n_samples = args.samples_per_question
    for key in ("temperature", "top_p", "top_k", "prompt_length", "response_length",
                "gpu_memory_utilization", "tensor_parallel_size"):
        target = "tensor_model_parallel_size" if key == "tensor_parallel_size" else key
        config.rollout[target] = getattr(args, key)
    config.rollout.dtype = "bfloat16"
    config.rollout.n = 1  # samples are generated by separate, independently seeded calls
    config.rollout.seed = args.seed  # overridden per call by the adapter below
    config.rollout.max_model_len = args.prompt_length + args.response_length
    config.rollout.max_num_batched_tokens = max(8192, config.rollout.max_model_len)
    config.rollout.max_num_seqs = max(32, args.batch_size, config.trainer.n_gpus_per_node)
    config.rollout.enforce_eager = True
    config.rollout.ignore_eos = False
    config.ray_init.num_cpus = args.ray_cpus
    return config


def make_worker_class():
    from verl.single_controller.base.decorator import Dispatch, register
    from verl.workers.fsdp_workers import ActorRolloutRefWorker

    class DiagnosticRolloutWorker(ActorRolloutRefWorker):
        @register(dispatch_mode=Dispatch.ONE_TO_ALL)
        def resource_probe(self):
            """Return the physical CUDA identity observed inside this Ray actor."""
            import ctypes
            import ctypes.util
            import re
            import torch

            device = int(torch.cuda.current_device())
            candidates = [ctypes.util.find_library("cudart"), "libcudart.so", "libcudart.so.12"]
            runtime = None
            for candidate in candidates:
                if not candidate:
                    continue
                try:
                    runtime = ctypes.CDLL(candidate)
                    break
                except OSError:
                    continue
            if runtime is None:
                raise RuntimeError("Ray worker cannot load CUDA runtime for PCI identity probe")
            bus_buffer = ctypes.create_string_buffer(32)
            status = runtime.cudaDeviceGetPCIBusId(bus_buffer, len(bus_buffer), device)
            if status != 0:
                raise RuntimeError(f"cudaDeviceGetPCIBusId failed with status {status}")
            pci_bus_id = bus_buffer.value.decode("ascii").lower()
            suffix = re.search(r"([0-9a-f]{2}:[0-9a-f]{2}\.[0-9a-f])$", pci_bus_id)
            if suffix is None:
                raise RuntimeError(f"Unexpected CUDA PCI bus id: {pci_bus_id}")
            query = subprocess.run(
                ["nvidia-smi", "--query-gpu=uuid,pci.bus_id", "--format=csv,noheader,nounits"],
                check=True, capture_output=True, text=True)
            matches = []
            for line in query.stdout.splitlines():
                fields = [value.strip() for value in line.split(",")]
                if len(fields) == 2 and fields[1].lower().endswith(suffix.group(1)):
                    matches.append(fields[0])
            if len(matches) != 1 or not matches[0].startswith("GPU-"):
                raise RuntimeError(f"Cannot uniquely map Ray worker CUDA PCI device {pci_bus_id}")
            properties = torch.cuda.get_device_properties(device)
            return {
                "pid": os.getpid(),
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "torch_visible_gpu_count": torch.cuda.device_count(),
                "torch_current_device": device,
                "cuda_pci_bus_id": pci_bus_id,
                "physical_gpu_uuid": matches[0],
                "device_name": properties.name,
                "total_memory": int(properties.total_memory),
            }

        @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
        def generate_sequences(self, prompts):
            # Only adapt the sampling seed; reuse the entire original generation path.
            with self.rollout.update_sampling_params(seed=int(prompts.meta_info["diagnostic_seed"])):
                return super().generate_sequences(prompts)

    return DiagnosticRolloutWorker


def build_prompt_batch(questions, tokenizer, prompt_length, seed):
    import numpy as np
    import torch
    from verl import DataProto
    from verl.utils.model import compute_position_id_with_mask
    from verl.utils.torch_functional import postprocess_data

    ids, masks, raw_ids, raw_prompts, original_lengths = [], [], [], [], []
    for question in questions:
        # Match RLHFDataset: render first, then encode with add_special_tokens=False.
        text = tokenizer.apply_chat_template(question["messages"], add_generation_prompt=True, tokenize=False)
        encoded = tokenizer(text, return_tensors="pt", add_special_tokens=False)
        original_lengths.append(encoded["input_ids"].shape[-1])
        input_ids, attention_mask = postprocess_data(
            input_ids=encoded["input_ids"], attention_mask=encoded["attention_mask"],
            max_length=prompt_length, pad_token_id=tokenizer.pad_token_id,
            left_pad=True, truncation="left")
        ids.append(input_ids[0])
        masks.append(attention_mask[0])
        raw_ids.append(input_ids[0][attention_mask[0].bool()].tolist())
        raw_prompts.append(text)
    ids, masks = torch.stack(ids), torch.stack(masks)
    objects = np.empty(len(raw_ids), dtype=object)
    for i, value in enumerate(raw_ids):
        objects[i] = value
    batch = DataProto.from_dict(
        tensors={"input_ids": ids, "attention_mask": masks,
                 "position_ids": compute_position_id_with_mask(masks)},
        non_tensors={"raw_prompt_ids": objects}, meta_info={"diagnostic_seed": seed})
    return batch, raw_prompts, original_lengths


def records_from_output(output, questions, sample_id, batch_id, seed, seconds,
                        tokenizer, raw_prompts, original_lengths, manifest):
    from deepscaler.rewards.l2s_reward import Exponential_Decay, deepscaler_reward_fn
    from deepscaler.rewards.math_utils.utils import extract_answer
    parameters = manifest["parameters"]
    eos = set(manifest["eos_token_ids"])
    records = []
    if len(output) != len(questions):
        raise ValueError("Generated output count does not match the question batch")
    for i, question in enumerate(questions):
        item = output[i]
        width = item.batch["prompts"].shape[-1]
        prompt_mask = item.batch["attention_mask"][:width].bool()
        prompt_ids = item.batch["prompts"][prompt_mask].tolist()
        valid_length = int(item.batch["attention_mask"][width:].sum().item())
        if not valid_length:
            raise ValueError(f"Empty response for {question['question_id']}")
        response_ids = item.batch["responses"][:valid_length].tolist()
        # Same concatenation and special-token behavior as L2SRewardManager.
        scoring_text = tokenizer.decode(prompt_ids + response_ids, skip_special_tokens=False)
        raw_response = tokenizer.decode(response_ids, skip_special_tokens=False)
        boxed = extract_answer(scoring_text.split("</think>")[1]) if "</think>" in scoring_text else None
        format_valid = "<think>" in scoring_text and "</think>" in scoring_text and boxed is not None
        judge_error, score, correct, shaped = None, None, None, None
        try:
            score, correct = deepscaler_reward_fn(scoring_text, question["ground_truth"])
            score, correct = float(score), bool(correct)
            shaped = float(Exponential_Decay(score, valid_length, beta=2, is_correct=correct))
        except Exception as error:
            judge_error = f"{type(error).__name__}: {error}"
        observed_eos = any(token in eos for token in response_ids)
        at_limit = valid_length == parameters["response_length"]
        records.append({
            "fingerprint": manifest["fingerprint"], "question_id": question["question_id"],
            "row_position": question["row_position"], "source_index": question["source_index"],
            "sample_id": sample_id, "batch_id": batch_id, "sampling_seed": seed,
            "data_source": question["data_source"], "ground_truth": question["ground_truth"],
            "messages": question["messages"], "rendered_prompt": raw_prompts[i],
            "prompt_token_ids": prompt_ids, "response_token_ids": response_ids,
            "prompt_original_length": original_lengths[i], "prompt_length": len(prompt_ids),
            "prompt_truncated": original_lengths[i] > parameters["prompt_length"],
            "response_length": valid_length, "response_text_raw": raw_response,
            "response_text": tokenizer.decode(response_ids, skip_special_tokens=True),
            "scoring_text": scoring_text, "extracted_answer": boxed,
            "raw_score": score, "is_correct": correct, "stage1_length_reward": shaped,
            "format_valid": format_valid, "judge_error": judge_error,
            "observed_eos": observed_eos, "at_response_limit": at_limit,
            "possibly_truncated": at_limit and not observed_eos,
            "backend_finish_reason": None, "generation_seconds": seconds,
        })
    return records


def run_generation(args, tokenizer, questions, manifest, directory, accumulated, completed, dashboard=None):
    import ray
    import torch
    from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
    from verl.single_controller.ray import RayClassWithInitArgs, RayResourcePool, RayWorkerGroup

    config = build_generation_config(args)
    visible = len(args.gpus.split(","))
    if not torch.cuda.is_available() or torch.cuda.device_count() != visible:
        raise RuntimeError(f"Expected {visible} visible CUDA devices")
    # This script owns its Ray cluster; it must never attach to/stop another job's cluster.
    if dashboard:
        dashboard.set_phase("初始化 Ray / FSDP / vLLM")
    ray.init(address="local", num_cpus=args.ray_cpus, num_gpus=visible,
             runtime_env={"env_vars": {"PYTHONPATH": os.environ["PYTHONPATH"],
                                       "TOKENIZERS_PARALLELISM": "false", "NCCL_DEBUG": "WARN"}})
    uuid_text = os.environ.get("ENTROPY_GPU_UUIDS", "")
    gpu_uuids = uuid_text.split(",") if uuid_text else []
    driver_identity = {
        "requested_physical_gpus": args.gpus,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "physical_gpu_uuids": gpu_uuids,
        "torch_visible_gpu_count": torch.cuda.device_count(),
        "ray_cluster_gpu_capacity": ray.cluster_resources().get("GPU", 0),
        "tensor_parallel_size": args.tensor_parallel_size,
    }
    if (len(gpu_uuids) != visible or any(not value.startswith("GPU-") for value in gpu_uuids)
            or driver_identity["cuda_visible_devices"] != args.gpus
            or driver_identity["torch_visible_gpu_count"] != visible
            or driver_identity["ray_cluster_gpu_capacity"] != visible):
        raise RuntimeError("Runtime GPU/Ray visibility does not match the requested physical devices")
    group = None
    try:
        resource_pool = RayResourcePool(process_on_nodes=[visible], max_colocate_count=1)
        group = RayWorkerGroup(resource_pool=resource_pool,
                              ray_cls_with_init=RayClassWithInitArgs(
                                  cls=ray.remote(make_worker_class()), config=config, role="rollout"),
                              device_name="cuda")
        group.init_model()
        worker_probes = group.resource_probe()
        if isinstance(worker_probes, dict):
            worker_probes = [worker_probes]
        if (not isinstance(worker_probes, (list, tuple)) or len(worker_probes) != visible
                or any(not isinstance(probe, dict) for probe in worker_probes)
                or {probe.get("physical_gpu_uuid") for probe in worker_probes} != set(gpu_uuids)
                or any(probe.get("torch_visible_gpu_count") != 1
                       or probe.get("torch_current_device") != 0
                       or not probe.get("cuda_visible_devices")
                       for probe in worker_probes)):
            raise RuntimeError("Ray rollout workers do not map exactly to the requested physical GPUs")
        runtime_identity = {
            "schema_version": 2,
            "rollout_fingerprint": manifest["fingerprint"],
            **driver_identity,
            "tensor_parallel_size": args.tensor_parallel_size,
            "ray_worker_probes": sorted(worker_probes,
                                        key=lambda probe: probe["physical_gpu_uuid"]),
        }
        runtime_receipt = {**runtime_identity, "fingerprint": digest(runtime_identity)}
        runtime_path = directory / "runtime_resources.json"
        if runtime_path.exists():
            if json.loads(runtime_path.read_text("utf-8")) != runtime_receipt:
                raise RuntimeError("Runtime GPU/Ray resource identity changed during resume")
        else:
            atomic_json(runtime_path, runtime_receipt)
        atomic_text(directory / "generation_config.yaml", __import__("omegaconf").OmegaConf.to_yaml(config))
        for number, (name, batch_questions, sample_id) in enumerate(expected_shards(manifest), 1):
            if name in completed:
                continue
            if dashboard:
                dashboard.begin_call(number, name)
            batch_id = int(name.split("_")[1])
            seed = sampling_seed(args.seed, [q["question_id"] for q in batch_questions], sample_id)
            batch, raw_prompts, original_lengths = build_prompt_batch(
                batch_questions, tokenizer, args.prompt_length, seed)
            padded, pad_count = pad_dataproto_to_divisor(batch, group.world_size)
            start = time.monotonic()
            output = unpad_dataproto(group.generate_sequences(padded), pad_size=pad_count)
            seconds = time.monotonic() - start
            if dashboard:
                dashboard.set_phase("判分与原子保存")
            rows = records_from_output(output, batch_questions, sample_id, batch_id, seed, seconds,
                                       tokenizer, raw_prompts, original_lengths, manifest)
            validate_shard(rows, batch_questions, sample_id, manifest)
            path = directory / "batches" / name
            if path.exists():
                raise RuntimeError(f"Refusing to overwrite shard: {path}")
            atomic_text(path, "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows))
            accumulated.extend(lightweight_record(row) for row in rows)
            completed.add(name)
            if dashboard:
                dashboard.commit(rows)
            if len(completed) % args.report_every == 0:
                write_reports(directory, manifest, rows=accumulated)
    finally:
        if dashboard:
            dashboard.set_phase("清理本次工作进程")
        if group is not None:
            for worker in group.workers:
                try:
                    ray.kill(worker, no_restart=True)
                except Exception:
                    pass
        ray.shutdown()


def main(argv=None):
    args = parser().parse_args(argv)
    if args.preflight or args.summarize_only:
        return run_main(args)
    from entropy_replay.resources import gpu_lease
    with gpu_lease(args.gpus):
        return run_main(args)


def run_main(args):
    if args.summarize_only:
        directory = Path(args.output_dir).expanduser().resolve()
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        validate_manifest(manifest)
        with output_lock(directory):
            summary, _ = write_reports(directory, manifest)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0 if summary["complete"] else 2
    # Set visibility before any import that might initialize CUDA.
    # 【vLLM 0.8.5兼容修正】不要把身份观测用的UUID重新写进CUDA设备列表。
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["PYTHONPATH"] = os.pathsep.join(
        [str(PROJECT_ROOT), str(PROJECT_ROOT / "verl"), os.environ.get("PYTHONPATH", "")])
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if args.preflight:
        tokenizer, selected, questions, manifest, directory = prepare_inputs(args)
        config = build_generation_config(args)
        batch, _, lengths = build_prompt_batch(questions[:args.batch_size], tokenizer, args.prompt_length, args.seed)
        print(json.dumps({"preflight": "passed", "model_path": manifest["model_path"],
                          "data_path": manifest["data_path"], "output_dir": str(directory),
                          "selected_questions": len(questions), "versions": manifest["versions"],
                          "first_batch_prompt_lengths": lengths,
                          "batch_tensor_shape": list(batch.batch["input_ids"].shape),
                          "max_model_len": config.rollout.max_model_len,
                          "fingerprint": manifest["fingerprint"],
                          "note": "No weights loaded, no Ray started, no output files written."}, indent=2))
        return 0
    if hasattr(signal, "SIGTERM"):
        def interrupt(signum, frame):
            raise KeyboardInterrupt("Termination requested")
        signal.signal(signal.SIGTERM, interrupt)
    from rollout_progress import RolloutDashboard, backend_log
    from entropy_replay.tracking import RolloutTracking, require_tracking_runtime, terminal_enabled
    _, _, directory = validate_args(args)
    require_tracking_runtime(args, probe=True)
    with output_lock(directory):
        manifest_path = directory / "manifest.json"
        if not manifest_path.exists():
            existing = [p.name for p in directory.iterdir() if p.name not in {".run.lock", "driver.log"}]
            if existing:
                raise RuntimeError(f"Refusing to use a nonempty unrecognized output directory: {existing}")
        with backend_log(directory / "driver.log") as console, RolloutDashboard(
                args, stream=console, display=terminal_enabled(args)) as dashboard:
            try:
                tokenizer, selected, questions, manifest, prepared_directory = prepare_inputs(args)
                if prepared_directory != directory:
                    raise RuntimeError("Output directory changed during input preparation")
                if manifest_path.exists():
                    if not args.resume:
                        raise RuntimeError("Output exists. Use --resume with identical parameters or choose a new directory.")
                    previous = json.loads(manifest_path.read_text(encoding="utf-8"))
                    validate_manifest(previous)
                    if previous["fingerprint"] != manifest["fingerprint"]:
                        raise RuntimeError("Resume refused: data/model metadata/source/dependencies/parameters changed.")
                    manifest = previous
                    snapshot = directory / "selected_questions.parquet"
                    if not snapshot.exists():
                        atomic_parquet(snapshot, selected)
                    if file_sha256(snapshot) != manifest["selected_questions_sha256"]:
                        raise RuntimeError("Selected question snapshot content changed or is corrupt")
                else:
                    if args.resume:
                        raise RuntimeError("Cannot resume without manifest.json")
                    snapshot = directory / "selected_questions.parquet"
                    atomic_parquet(snapshot, selected)
                    manifest["selected_questions_sha256"] = file_sha256(snapshot)
                    atomic_json(manifest_path, manifest)
                dashboard.set_phase("检查已有轨迹")
                accumulated, completed = load_shards(directory, manifest)
                dashboard.restore(accumulated)
                dashboard.attach_tracker(RolloutTracking(args, directory, manifest, resume=args.resume))
                write_reports(directory, manifest, rows=accumulated)
                if len(completed) != len(list(expected_shards(manifest))):
                    try:
                        run_generation(args, tokenizer, questions, manifest, directory, accumulated, completed,
                                       dashboard=dashboard)
                    finally:
                        write_reports(directory, manifest, rows=accumulated)
                summary, _ = write_reports(directory, manifest, rows=accumulated)
                dashboard.finish("完成" if summary["complete"] else "完成：存在判分异常")
                return 0 if summary["complete"] else 2
            except BaseException as error:
                dashboard.finish("已中断" if isinstance(error, KeyboardInterrupt) else f"失败：{type(error).__name__}")
                traceback.print_exc()  # Full diagnostic detail is retained in driver.log.
                raise


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("Interrupted. Committed shards are preserved; resume with the same arguments.", file=sys.stderr)
        sys.exit(130)
    except Exception as error:
        print(f"ERROR: {type(error).__name__}: {error}", file=sys.stderr)
        print("Details: output directory/driver.log", file=sys.stderr)
        sys.exit(1)
