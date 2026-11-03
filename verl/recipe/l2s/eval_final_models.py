"""Queue four final models through the existing verl.trainer.l2s_eval entry.

No inference, reward, or optimizer implementation is duplicated here. Intermediate
checkpoints are never evaluated. This is a new, explicitly named native-window
protocol, not a continuation of the older 32K checkpoint evaluation.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parents[3]
VERL = PROJECT / "verl"
BASE_MODEL = Path("/home/share/hcz/DeepSeek-R1-Distill-Qwen-1.5B")
GROUP = "final4-native128k-T09-P095-GPU0123-TP4-20261023"
COUNTS = {"aime24": 30, "minerva": 272, "math500": 500, "gsm8k": 1319, "amc": 83, "olympiad": 675}
FINAL_ACTORS = {
    "NONE150_final550": PROJECT / "outputs/entropy_replay/train_none_from_stage1_step150_prompt1536_seed20261007_v1/global_step_400/actor",
    "G1_final800": PROJECT / "outputs/entropy_replay/stage2_short_edcr_400step_prompt1536_v1/G1/global_step_400/actor",
    "G2_final800": PROJECT / "outputs/entropy_replay/stage2_short_edcr_400step_prompt1536_v1/G2/global_step_400/actor",
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "outputs/entropy_replay/final4_native128k_T09_P095_GPU0123_TP4_20261023_v1")
    parser.add_argument("--suite-dir", type=Path, default=PROJECT / "outputs/entropy_replay/stage2_four_gpu_seed20261007_v2/eval_suite")
    parser.add_argument("--group", default=GROUP)
    parser.add_argument("--reuse-exports-from", type=Path, help="Read-only final model exports from an explicitly identified earlier queue")
    parser.add_argument("--single-model", choices=["BASE_native", *FINAL_ACTORS])
    parser.add_argument("--gpu", type=int, choices=[0, 1, 2, 3, 5, 6, 7], help="One independent evaluation worker; GPU4 is excluded")
    parser.add_argument("--seed", type=int, default=20261008)
    parser.add_argument("--max-num-seqs", type=int, default=4)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Reuse this exact protocol; never overwrite saved answer batches")
    args = parser.parse_args()
    if (args.gpu is None) != (args.single_model is None):
        raise ValueError("--gpu and --single-model must be specified together")
    if args.seed < 0 or args.max_num_seqs < 1:
        raise ValueError("Invalid inference seed/concurrency")
    gpus = [args.gpu] if args.gpu is not None else [0, 1, 2, 3]
    tp = len(gpus)
    output = args.output_dir.resolve()
    suite = args.suite_dir.resolve(strict=True)
    group = args.group
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", group):
        raise ValueError("Invalid experiment group")
    manifest = read(suite / "suite_manifest.json")
    declared = manifest["datasets"]["full"]
    if set(declared) != set(COUNTS):
        raise ValueError("Exactly the six declared benchmarks are required")
    counts = {name: int(declared[name]["rows"]) for name in COUNTS}
    if any(counts[name] != COUNTS[name] for name in COUNTS if name != "olympiad") or counts["olympiad"] not in (674, 675):
        raise ValueError("Unexpected benchmark sizes")
    data_files = []
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=True)
    max_prompt = 0
    for name, expected in counts.items():
        item = manifest["datasets"]["full"][name]
        path = suite / item["file"]
        if sha(path) != item["sha256"]:
            raise ValueError(f"Dataset fingerprint changed: {name}")
        rows = pq.read_table(path).to_pylist()
        if len(rows) != expected or item["rows"] != expected:
            raise ValueError(f"Wrong full dataset size: {name}")
        for row in rows:
            text = tokenizer.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=True)
            max_prompt = max(max_prompt, len(tokenizer.encode(text, add_special_tokens=False)))
        data_files.append(str(path))
    window = int(read(BASE_MODEL / "config.json")["max_position_embeddings"])
    if not 0 < max_prompt < window:
        raise ValueError("Inputs exceed the original model's native context window")
    # Native verl uses fixed-width padded tensors. Allocate only as much prompt
    # space as the longest actual question; all remaining native window is response.
    response = window - max_prompt
    for label, actor in FINAL_ACTORS.items():
        if read(actor / "fsdp_config.json")["world_size"] != 4:
            raise ValueError(f"Expected four-rank final checkpoint: {label}")
        for rank in range(4):
            if not (actor / f"model_world_size_4_rank_{rank}.pt").is_file():
                raise FileNotFoundError(f"Missing final model shard: {label}/{rank}")
        config = read(actor / "huggingface/config.json")
        if int(config["max_position_embeddings"]) != window:
            raise ValueError(f"Model native context differs: {label}")
    identity = {
        "models": {"BASE_native": str(BASE_MODEL), **{k: str(v) for k, v in FINAL_ACTORS.items()}},
        "suite": str(suite), "datasets": manifest["datasets"]["full"],
        "protocol": {"temperature": 0.9, "top_p": 0.95, "top_k": -1, "samples": 1,
                     "seed": args.seed, "seed_strategy": "native verl/vLLM engine seed; not the older per-question hashed seed",
                     "native_window": window, "max_actual_prompt": max_prompt,
                     "response_tensor_budget": response, "prompt_truncation": "error; never truncate",
                     "batch_size": 16, "physical_gpus": gpus, "tp": tp},
        "entry": "verl.trainer.l2s_eval", "training": False,
        "source_sha256": {rel: sha(VERL / rel) for rel in ["verl/trainer/l2s_eval.py", "verl/trainer/ppo/l2s_eval_trainer.py", "recipe/l2s/eval_final_models.py"]},
        "limitation": "Native model window is finite. Budget differs from the older 32K protocol; do not mix the results as identical-protocol comparisons.",
    }
    # Preserve legacy identity for existing default queues. New protocols record
    # the explicit group and the complete signed provenance manifest.
    if group != GROUP or args.suite_dir.resolve() != (PROJECT / "outputs/entropy_replay/stage2_four_gpu_seed20261007_v2/eval_suite").resolve():
        identity.update(group=group, suite_manifest_sha256=sha(suite / "suite_manifest.json"),
                        reuse_exports_from=str(args.reuse_exports_from.resolve()) if args.reuse_exports_from else None)
    if args.single_model:
        identity.update(selected_model=args.single_model, max_num_seqs=args.max_num_seqs)
        identity["source_sha256"]["verl/trainer/ppo/eval_result_metrics.py"] = sha(VERL / "verl/trainer/ppo/eval_result_metrics.py")
    print(json.dumps(identity, ensure_ascii=False, indent=2), flush=True)
    if not args.execute:
        return
    if output.exists() and not args.resume:
        raise FileExistsError(f"Refusing to overwrite existing evaluation: {output}")
    if args.resume:
        old = read(output / "run_manifest.json")
        old_core = {k: v for k, v in old.items() if k != "source_sha256"}
        new_core = {k: v for k, v in identity.items() if k != "source_sha256"}
        if old_core != new_core or any(old["source_sha256"][key] != value for key, value in identity["source_sha256"].items() if key != "recipe/l2s/eval_final_models.py"):
            raise ValueError("Resume protocol/datasets/evaluator changed; refusing")
        number = len(list(output.glob("resume_receipt_*.json"))) + 1
        write(output / f"resume_receipt_{number:04d}.json", {
            "previous_sources": old["source_sha256"], "current_sources": identity["source_sha256"],
            "reason": "Same generation/scoring protocol; shorter Ray runtime path and safe launcher recovery",
        })
    else:
        output.mkdir(parents=True)
        write(output / "run_manifest.json", identity)
    # The native dataset loader concatenates Arrow datasets and requires identical
    # column types. Existing suites legitimately mix scalar and list answers.
    # Store all answer candidates as lists in NEW copies; the original reward
    # function already treats a scalar answer as a one-element candidate list.
    prepared = output / "prepared_inputs"
    receipt_path = prepared / "preparation_receipt.json"
    if receipt_path.exists():
        receipt = read(receipt_path)
        if receipt["source_datasets"] != manifest["datasets"]["full"]:
            raise ValueError("Prepared dataset source changed")
        for name, expected in receipt["prepared_sha256"].items():
            if sha(prepared / f"{name}_full.parquet") != expected:
                raise ValueError(f"Prepared dataset changed: {name}")
    else:
        import pyarrow as pa
        prepared.mkdir(exist_ok=True)
        prepared_hashes = {}
        for name in counts:
            original = pq.read_table(suite / manifest["datasets"]["full"][name]["file"]).to_pylist()
            compatible = []
            for index, row in enumerate(original):
                truth = row["reward_model"]["ground_truth"]
                candidates = truth if isinstance(truth, list) else [truth]
                compatible.append({"prompt": row["prompt"], "data_source": name,
                                   "reward_model": {"style": row["reward_model"].get("style", "rule"),
                                                    "ground_truth": [str(answer) for answer in candidates]},
                                   "extra_info": {"index": index, "benchmark": name}})
            target = prepared / f"{name}_full.parquet"
            if target.exists():
                raise FileExistsError(f"Unreceipted prepared data exists: {target}")
            pq.write_table(pa.Table.from_pylist(compatible), str(target) + ".tmp")
            os.replace(str(target) + ".tmp", target)
            prepared_hashes[name] = sha(target)
        write(receipt_path, {"source_datasets": manifest["datasets"]["full"],
                             "prepared_sha256": prepared_hashes,
                             "transformation": "Identical prompts; scalar ground truth becomes a one-element list; no answer candidate added or removed. Common storage columns only."})
    data_files = [str(prepared / f"{name}_full.parquet") for name in counts]
    env = dict(os.environ)
    env.pop("RAY_ADDRESS", None)
    env.update(CUDA_VISIBLE_DEVICES=",".join(map(str, gpus)), CUDA_DEVICE_ORDER="PCI_BUS_ID",
               PYTHONPATH=os.pathsep.join([str(VERL), str(PROJECT)]), HF_HUB_OFFLINE="1",
               TOKENIZERS_PARALLELISM="false", RAY_DEDUP_LOGS="0", PYTHONUNBUFFERED="1",
               WANDB_RUN_GROUP=group, WANDB_MODE="online")
    locks = []
    try:
        for gpu in gpus:
            stream = open(f"/tmp/checkpoint_eval50_gpu{gpu}.lock", "a+")
            locks.append(stream)
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"], text=True)
        memory = {int(a): int(b) for a, b in (line.split(",") for line in status.splitlines())}
        if any(memory[gpu] > 2048 for gpu in gpus):
            raise RuntimeError(f"Requested GPUs {gpus} busy; refusing to kill jobs or switch GPUs")
        models = {"BASE_native": BASE_MODEL} if args.single_model in (None, "BASE_native") else {}
        export_references = {}
        if args.reuse_exports_from:
            previous_root = args.reuse_exports_from.resolve(strict=True)
            previous = read(previous_root / "run_manifest.json")
            if previous["models"] != identity["models"]:
                raise ValueError("Requested export source belongs to different checkpoints")
        for label, actor in FINAL_ACTORS.items():
            if args.single_model not in (None, label):
                continue
            if args.reuse_exports_from:
                target = previous_root / "models" / label
                files = sorted(target.glob("*.safetensors"))
                if not files or not (target / "config.json").is_file() or not (target / "tokenizer_config.json").is_file():
                    raise ValueError(f"Incomplete reusable export: {label}")
                # Native model_merger saves bfloat16 weights and removes this
                # transient AutoConfig flag. All architectural fields must match.
                export_config = read(target / "config.json")
                actor_config = read(actor / "huggingface/config.json")
                if export_config.get("torch_dtype") not in (actor_config.get("torch_dtype"), "bfloat16"):
                    raise ValueError(f"Unexpected exported weight dtype: {label}")
                normalized_config = lambda config: {key: value for key, value in config.items()
                                                     if key not in ("torch_dtype", "_attn_implementation_autoset")}
                if normalized_config(export_config) != normalized_config(actor_config):
                    raise ValueError(f"Export config differs from final actor: {label}")
                export_references[label] = {"path": str(target), "actor": str(actor),
                                            "files_sha256": {file.name: sha(file) for file in sorted(target.iterdir()) if file.is_file()}}
                models[label] = target
                print(f"Use read-only final export: {label}: {target}", flush=True)
                continue
            target = output / "models" / label
            target.parent.mkdir(exist_ok=True)
            if args.resume and (target / "config.json").is_file() and list(target.glob("*.safetensors")):
                print(f"Reuse completed final export: {label}", flush=True)
                models[label] = target
                continue
            merge_env = {**env, "CUDA_VISIBLE_DEVICES": "", "WANDB_MODE": "disabled"}
            print(f"Export final checkpoint only: {label}", flush=True)
            with (output / f"merge_{label}.log").open("w") as log:
                subprocess.run([sys.executable, "-m", "verl.model_merger", "merge", "--backend", "fsdp",
                                "--local_dir", str(actor), "--target_dir", str(target)],
                               cwd=PROJECT, env=merge_env, stdout=log, stderr=subprocess.STDOUT, check=True)
            if not list(target.glob("*.safetensors")):
                raise RuntimeError(f"Incomplete final export: {label}")
            models[label] = target
        if export_references:
            reference_path = output / "model_export_references.json"
            if reference_path.exists() and read(reference_path) != export_references:
                raise ValueError("Referenced model files changed")
            write(reference_path, export_references)
        for model_number, (label, model) in enumerate(models.items(), 1):
            directory = output / label
            if args.resume and (directory / "evaluation/benchmark_results.json").exists():
                reports = read(directory / "evaluation/benchmark_results.json")
                if {r["benchmark"]: r["questions"] for r in reports} != counts:
                    raise RuntimeError(f"Incomplete existing reports: {label}")
                print(f"Reuse completed evaluation: {label}", flush=True)
                continue
            if args.resume and list((directory / "evaluation").glob("step*_batch*.jsonl")):
                raise RuntimeError(f"Partial answers exist for {label}; native batch resume is not implemented, refusing overwrite")
            directory.mkdir(exist_ok=args.resume)
            # AF_UNIX sockets are limited to 107 bytes. Keep Ray's runtime root
            # short and on /home, not inside the long experiment output path.
            runtime_key = f"{group}/{label}/{gpus}/{args.seed}"
            runtime_name = "f4" if group == GROUP and not args.single_model else hashlib.sha256(runtime_key.encode()).hexdigest()[:8]
            runtime_dir = Path.home() / ".r" / runtime_name / str(model_number)
            runtime_dir.mkdir(parents=True, exist_ok=True)
            model_env = {**env, "RAY_TMPDIR": str(runtime_dir), "WANDB_NAME": f"{group}-{label}"}
            overrides = {
                "data.train_files": str(PROJECT / "../verl-train-main/data/deepscaler/train.parquet"),
                "data.val_files": "[" + ",".join(data_files) + "]", "data.prompt_key": "prompt",
                "data.truncation": "error", "data.max_prompt_length": max_prompt,
                "data.max_response_length": response, "data.train_batch_size": 64,
                "data.val_batch_size": 16, "data.validation_shuffle": False,
                "data.filter_overlong_prompts": False, "data.dataloader_num_workers": 2,
                "actor_rollout_ref.model.path": str(model), "actor_rollout_ref.model.use_remove_padding": True,
                "actor_rollout_ref.actor.strategy": "fsdp2", "actor_rollout_ref.actor.use_kl_loss": False,
                "actor_rollout_ref.actor.ppo_mini_batch_size": 16, "actor_rollout_ref.actor.ppo_micro_batch_size": 1,
                "actor_rollout_ref.actor.ulysses_sequence_parallel_size": tp,
                "actor_rollout_ref.actor.fsdp_config.param_offload": True,
                "actor_rollout_ref.actor.fsdp_config.optimizer_offload": True,
                "actor_rollout_ref.actor.optim.lr_warmup_steps": 10,
                "algorithm.adv_estimator": "grpo", "algorithm.use_kl_in_reward": False,
                "+algorithm.adv_isreward": False,
                "actor_rollout_ref.rollout.n": 4, "actor_rollout_ref.rollout.temperature": 0.9,
                "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu": 1,
                "actor_rollout_ref.rollout.top_p": 0.95, "actor_rollout_ref.rollout.top_k": -1,
                "actor_rollout_ref.rollout.val_kwargs.temperature": 0.9,
                "actor_rollout_ref.rollout.val_kwargs.top_p": 0.95,
                "actor_rollout_ref.rollout.val_kwargs.top_k": -1,
                "actor_rollout_ref.rollout.val_kwargs.n": 1,
                "actor_rollout_ref.rollout.val_kwargs.do_sample": True,
                "+actor_rollout_ref.rollout.seed": args.seed,
                "actor_rollout_ref.rollout.tensor_model_parallel_size": tp,
                "actor_rollout_ref.rollout.gpu_memory_utilization": 0.80,
                "actor_rollout_ref.rollout.max_num_batched_tokens": window,
                "actor_rollout_ref.rollout.max_num_seqs": args.max_num_seqs,
                "actor_rollout_ref.rollout.max_model_len": window,
                "actor_rollout_ref.rollout.enable_chunked_prefill": True,
                "trainer.logger": "[console,wandb]", "trainer.project_name": "entropy-replay-checkpoint50",
                "trainer.experiment_name": f"{group}-{label}-seed{args.seed}-GPU{args.gpu}" if args.single_model else f"{group}-{label}", "trainer.n_gpus_per_node": tp,
                "trainer.nnodes": 1, "trainer.val_only": True, "trainer.val_before_train": True,
                "trainer.total_epochs": 0, "trainer.total_training_steps": 0,
                "trainer.resume_mode": "disable", "trainer.default_local_dir": str(directory / "unused_training_output"),
                "trainer.validation_data_dir": str(directory / "evaluation"), "trainer.log_val_generations": 0,
                "ray_init.num_cpus": 8, "hydra.run.dir": str(directory / "hydra"),
            }
            if args.single_model:
                overrides["+ray_init.address"] = "local"
            command = [sys.executable, "-u", "-m", "verl.trainer.l2s_eval"]
            command += [f"{key}={str(value).lower() if isinstance(value, bool) else value}" for key, value in overrides.items()]
            if (directory / "command.json").exists():
                if read(directory / "command.json") != command:
                    before = read(directory / "command.json")
                    without_data = lambda args: [arg for arg in args if not arg.startswith("data.val_files=")]
                    if without_data(before) != without_data(command) or list((directory / "evaluation").glob("step*_batch*.jsonl")):
                        raise ValueError(f"Native evaluation command changed: {label}")
                    backup = directory / "command_before_input_alignment.json"
                    if backup.exists():
                        raise FileExistsError(f"Command backup already exists: {backup}")
                    (directory / "command.json").rename(backup)
                    write(directory / "command.json", command)
            else:
                write(directory / "command.json", command)
            write(output / "state.json", {"state": "running", "model": label, "model_number": model_number, "models_total": len(models)})
            print(f"MODEL {model_number}/{len(models)}: {label}; {sum(counts.values())} questions; native context {window}", flush=True)
            with (directory / "evaluation.log").open("a") as log:
                log.write(f"\nLAUNCH: Ray runtime {runtime_dir}\n")
                process = subprocess.Popen(command, cwd=PROJECT, env=model_env,
                                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                           text=True, bufsize=1, start_new_session=True)
                try:
                    for line in process.stdout:
                        log.write(line)
                        log.flush()
                        print(line, end="", flush=True)
                    code = process.wait()
                    if code:
                        raise subprocess.CalledProcessError(code, command)
                finally:
                    if process.poll() is None:
                        os.killpg(process.pid, signal.SIGTERM)
                        try:
                            process.wait(timeout=15)
                        except subprocess.TimeoutExpired:
                            os.killpg(process.pid, signal.SIGKILL)
                            process.wait()
            reports = read(directory / "evaluation/benchmark_results.json")
            if {r["benchmark"]: r["questions"] for r in reports} != counts:
                raise RuntimeError(f"Incomplete six-dataset evaluation: {label}")
            print(f"MODEL {model_number}/{len(models)} COMPLETE: {label}", flush=True)
        write(output / "state.json", {"state": "finished", "models": list(models), "reports": 6 * len(models), "answers": len(models) * sum(counts.values())})
    except BaseException as exc:
        write(output / "state.json", {"state": "failed", "error": f"{type(exc).__name__}: {exc}"})
        raise
    finally:
        for stream in locks:
            stream.close()


if __name__ == "__main__":
    main()
