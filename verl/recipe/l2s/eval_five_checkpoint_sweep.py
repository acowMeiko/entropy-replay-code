"""Frozen five-benchmark sweep: 60 Stage2 checkpoints + BASE, seven TP1 GPUs.

Worker uses vLLM's incremental engine and persists each completed answer. No
training/Ray/FSDP initialization during inference. Never evaluates GSM8K/train.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
import hashlib
import importlib.util
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
GPUS = (0, 1, 2, 3, 5, 6, 7)
COUNTS = {"aime24": 30, "minerva": 272, "math500": 500, "amc": 83, "olympiad": 674}
GROUP = "five-ckpt20-TP1-GPU0123567-pass1pass3-20261023-v4"
EXPORT_PROCESSES = {}
BASE = Path("/home/share/hcz/DeepSeek-R1-Distill-Qwen-1.5B")
RUNS = {
    "NONE150": ROOT / "outputs/entropy_replay/train_none_from_stage1_step150_prompt1536_seed20261007_v1",
    "G1": ROOT / "outputs/entropy_replay/stage2_short_edcr_400step_prompt1536_v1/G1",
    "G2": ROOT / "outputs/entropy_replay/stage2_short_edcr_400step_prompt1536_v1/G2",
}


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for data in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def write(p, value):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    temporary = p.with_name(p.name + ".tmp")
    with temporary.open("w") as f:
        json.dump(value, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    temporary.replace(p)


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def scorer(output):
    sys.path.insert(0, str(ROOT))
    import deepscaler.rewards.l2s_reward as reward
    fixed = load_module(output / "grader/utils_fixed.py", "isolated_fixed_math_grader")
    reward.grade_answer_mathd = fixed.grade_answer_mathd
    reward.grade_answer_sympy = fixed.grade_answer_sympy
    return reward.deepscaler_reward_fn


def grade_server(output, connection):
    grade = scorer(Path(output))
    while True:
        try:
            text, truth = connection.recv()
        except EOFError:
            return
        try:
            connection.send((grade(text, truth), None))
        except Exception as exc:
            connection.send(((None, False), repr(exc)))


def start_grader(output):
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe()
    process = context.Process(target=grade_server, args=(str(output), child), daemon=True)
    process.start()
    child.close()
    return process, parent


def dataset(output):
    import pyarrow.parquet as pq
    manifest = read(output / "suite/suite_manifest.json")
    rows = {}
    for name, item in manifest["datasets"]["full"].items():
        path = output / "suite" / item["file"]
        if sha(path) != item["sha256"]:
            raise ValueError(f"Dataset changed: {name}")
        rows[name] = pq.read_table(path).to_pylist()
        if len(rows[name]) != COUNTS[name]:
            raise ValueError(f"Wrong benchmark size: {name}")
    if set(rows) != set(COUNTS):
        raise ValueError("Only the declared five test datasets are allowed")
    return rows


def prepare(output, source):
    import pyarrow as pa
    import pyarrow.parquet as pq
    old = read(source / "suite_manifest.json")
    suite = output / "suite"
    suite.mkdir()
    (suite / "raw").mkdir()
    manifest = {"dataset_version": "five-known-error-audit-v4", "parent": str(source),
                "parent_manifest_sha256": sha(source / "suite_manifest.json"),
                "datasets": {"full": {}}, "provenance": {}, "questions": 1559,
                "limitations": old["limitations"] + ["MATH-500 rows 80/285/412 exactly match questions in the local 40315-row training file; actual optimizer exposure not verified."]}
    for name in COUNTS:
        item = old["datasets"]["full"][name]
        path = source / item["file"]
        if sha(path) != item["sha256"]:
            raise ValueError(f"Source dataset changed: {name}")
        shutil.copy2(path, suite / path.name)
        provenance = old["provenance"][name]
        raw = source / provenance["raw_file"]
        if sha(raw) != provenance["raw_sha256"]:
            raise ValueError("Raw download changed")
        shutil.copy2(raw, suite / provenance["raw_file"])
        manifest["provenance"][name] = provenance
    rows = pq.read_table(suite / "minerva_full.parquet").to_pylist()
    raw = [json.loads(x) for x in (suite / "raw/minerva.jsonl").read_text().splitlines() if x.strip()]
    index = next(i for i, row in enumerate(raw) if row["idx"] == 262)
    if rows[index]["reward_model"]["ground_truth"] != ["7.6 Z"]:
        raise ValueError("Unexpected source for newly confirmed Minerva correction")
    rows[index]["reward_model"]["ground_truth"] = ["8.4 Z", "8.4Z"]
    pq.write_table(pa.Table.from_pylist(rows), suite / "minerva_full.parquet")
    corrections = read(source / "known_error_corrections.json")
    corrections.append({"upstream_idx": 262, "row": index, "old_reference": ["7.6 Z"],
                        "new_reference": ["8.4 Z", "8.4Z"], "question_unchanged": True,
                        "reason": "4*(6.6-4.8)+(3.9-3.5)-2*(0.5-0.9)=8.4; source changed the second plus to minus"})
    write(suite / "known_error_corrections.json", corrections)
    for name in COUNTS:
        path = suite / old["datasets"]["full"][name]["file"]
        manifest["datasets"]["full"][name] = {"file": path.name, "rows": COUNTS[name], "sha256": sha(path)}
    manifest["corrections_sha256"] = sha(suite / "known_error_corrections.json")
    write(suite / "suite_manifest.json", manifest)
    original = ROOT / "deepscaler/rewards/math_utils/utils.py"
    text = original.read_text()
    before = "return abs(x - int(round(x))) <= 1e-7"
    if text.count(before) != 2:
        raise ValueError("Grader source changed; refuse an unaudited patch")
    (output / "grader").mkdir()
    shutil.copy2(original, output / "grader/utils_original.py")
    (output / "grader/utils_fixed.py").write_text(text.replace(before, "return float(x).is_integer()"))
    grade = scorer(output)
    failures = []
    checks = 0
    for name, rows in dataset(output).items():
        for i, row in enumerate(rows):
            refs = row["reward_model"]["ground_truth"]
            for value in refs:
                checks += 1
                if not grade('<think>audit</think>' + chr(92) + 'boxed{' + value + '}', refs)[1]:
                    failures.append([name, i, "gold rejected"])
            numeric = []
            for value in refs:
                try:
                    numeric.append(float(value))
                except ValueError:
                    pass
            if numeric and all(x != 0 for x in numeric):
                checks += 1
                if grade('<think>audit</think>' + chr(92) + 'boxed{0}', refs)[1]:
                    failures.append([name, i, "false zero accepted"])
    write(output / "data_grader_gate.json", {"checks": checks, "failures": failures,
                                              "fixed_grader_sha256": sha(output / "grader/utils_fixed.py")})
    if failures:
        raise ValueError(f"Data/grader validation failed: {failures}")


def export(output, task):
    if task["method"] == "BASE":
        return str(BASE)
    target = output / "model_cache" / task["key"]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(ROOT / "verl") + ":" + str(ROOT)}
    target.parent.mkdir(exist_ok=True)
    with (output / (task["key"] + "_merge.log")).open("x") as log:
        process = subprocess.Popen([sys.executable, "-m", "verl.model_merger", "merge", "--backend", "fsdp",
                        "--local_dir", task["actor"], "--target_dir", str(target)],
                       cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        EXPORT_PROCESSES[process.pid] = process
        try:
            if process.wait() != 0:
                raise RuntimeError(f"Checkpoint export failed: {task['key']}")
        finally:
            EXPORT_PROCESSES.pop(process.pid, None)
    weights = sorted(target.glob("*.safetensors"))
    if not weights:
        raise ValueError("No exported weights")
    write(output / "export_receipts" / (task["key"] + ".json"),
          {"actor": task["actor"], "files": {p.name: sha(p) for p in target.iterdir() if p.is_file()}})
    return str(target)


def saved_key(row):
    return f"{row['data_source']}:{row['question_index']}:{row['sample_index']}"


def load_saved(path):
    """Reject damaged or duplicate records; never silently discard GPU work."""
    rows = {}
    if path.exists():
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                key = saved_key(row)
                if key in rows:
                    raise ValueError(f"Duplicate saved sampling identity: {key}")
                rows[key] = row
    return rows


def recover_saved(directory, requests, tokenizer, grade):
    expected = {item[0]: item for item in requests}
    saved = load_saved(directory / 'trajectories.jsonl')
    raw = load_saved(directory / 'raw_completions.jsonl')
    for key, row in saved.items():
        if key not in expected or key not in raw or row.get('judge_error'):
            raise ValueError(f"Saved trajectory cannot be reused: {key}")
        item = expected[key]
        if (row['sampling_seed'] != item[6] or row['prompt_tokens'] != len(item[4])
                or row['output'] != raw[key]['response']
                or row['input'] != tokenizer.decode(item[4])
                or row['response_tokens'] != raw[key]['response_tokens']
                or row['total_tokens'] != row['prompt_tokens'] + row['response_tokens']):
            raise ValueError(f"Saved trajectory identity changed: {key}")
    recovered = []
    for key, row in raw.items():
        if key not in expected:
            raise ValueError(f"Unexpected raw sampling identity: {key}")
        _, name, i, sample, ids, truth, seed = expected[key]
        if row['seed'] != seed or row['truth'] != truth or row['prompt_tokens'] != len(ids):
            raise ValueError(f"Raw sampling protocol changed: {key}")
        if not row['text'].startswith(tokenizer.decode(ids, skip_special_tokens=False)):
            raise ValueError(f"Raw prompt changed: {key}")
        if key in saved:
            continue
        (score, correct), error = grade(row['text'], truth)
        if error:
            raise ValueError(f"Cannot recover raw score {key}: {error}")
        limit = row['response_tokens'] == 131072 - len(ids)
        recovered.append({'data_source': name, 'question_index': i, 'sample_index': sample,
            'input': tokenizer.decode(ids), 'output': row['response'], 'sampling_seed': seed,
            'correct': bool(correct), 'score': score, 'judge_error': None,
            'prompt_tokens': len(ids), 'response_tokens': row['response_tokens'],
            'total_tokens': len(ids) + row['response_tokens'], 'at_response_limit': limit,
            'finish_reason': row.get('finish_reason', 'length' if limit else 'stop')})
    # Validate the complete inventory before appending any recovered scores.
    with (directory / 'trajectories.jsonl').open('a') as stream:
        for row in recovered:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
            saved[saved_key(row)] = row
    return saved


def worker(job_path):
    job = read(job_path)
    output = Path(job["output"])
    task = job["task"]
    directory = output / "evaluations" / task["key"]
    resume = job.get('resume', False)
    directory.mkdir(parents=True, exist_ok=resume)
    gpu = job["gpu"]
    if gpu not in GPUS or os.environ.get("CUDA_VISIBLE_DEVICES") != str(gpu):
        raise ValueError("Wrong physical GPU isolation")
    lock = open(f"/tmp/checkpoint_eval50_gpu{gpu}.lock", "a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if sha(output / "grader/utils_fixed.py") != job["grader_sha256"] or sha(output / "suite/suite_manifest.json") != job["suite_sha256"]:
        raise ValueError("Frozen protocol changed")
    grader_process, grader_pipe = start_grader(output)
    from transformers import AutoTokenizer
    from vllm import LLMEngine, EngineArgs, SamplingParams
    import torch
    import wandb
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Each worker must see exactly one GPU")
    tokenizer = AutoTokenizer.from_pretrained(job["model"], local_files_only=True)
    window = int(read(Path(job["model"]) / "config.json")["max_position_embeddings"])
    if window != 131072:
        raise ValueError("Native model context differs")
    requests = []
    for name, rows in dataset(output).items():
        for i, row in enumerate(rows):
            ids = tokenizer.apply_chat_template(row["prompt"], tokenize=True, add_generation_prompt=True)
            if not 0 < len(ids) < window:
                raise ValueError("Input would be truncated")
            for sample in range(task["samples"]):
                key = f"{name}:{i}:{sample}"
                seed = int(hashlib.sha256(f"20261008:{name}:{i}:{sample}".encode()).hexdigest()[:8], 16) % (2**31)
                requests.append((key, name, i, sample, ids, row["reward_model"]["ground_truth"], seed))
    def grade_recovered(text, truth):
        grader_pipe.send((text, truth))
        if not grader_pipe.poll(8):
            raise RuntimeError('Recovery grader timeout; raw answer preserved')
        return grader_pipe.recv()
    previous = recover_saved(directory, requests, tokenizer, grade_recovered) if resume else {}
    requests = [item for item in requests if item[0] not in previous]
    expected_answers = sum(COUNTS.values()) * task['samples']
    seqs = 24 if gpu < 4 else 8
    engine = LLMEngine.from_engine_args(EngineArgs(model=job["model"], dtype="bfloat16",
        tensor_parallel_size=1, distributed_executor_backend="uni", max_model_len=window,
        gpu_memory_utilization=0.85, max_num_seqs=seqs, max_num_batched_tokens=4096,
        enable_chunked_prefill=True, enable_prefix_caching=False, enforce_eager=True,
        seed=20261008, generation_config="vllm", disable_log_stats=False))
    run = wandb.init(project="entropy-replay-checkpoint50", group=GROUP + "-" + task["method"],
                     name=f"{task['key']}-GPU{gpu}-TP1", mode="online", config=job,
                     id=('recovery-' + hashlib.sha256((str(output)+task['key']).encode()).hexdigest()[:20]) if resume else None,
                     resume='allow' if resume else None)
    active = {}
    cursor = 0
    saved = list(previous.values())
    judge_errors = []
    start = time.monotonic()
    last_progress = 0
    with (directory / "trajectories.jsonl").open("a" if resume else "x") as stream:
        while cursor < len(requests) or active:
            while cursor < len(requests) and len(active) < seqs:
                item = requests[cursor]
                cursor += 1
                key, name, i, sample, ids, truth, seed = item
                engine.add_request(key, {"prompt_token_ids": ids}, SamplingParams(n=1,
                    temperature=0.9, top_p=0.95, top_k=-1, max_tokens=window-len(ids),
                    ignore_eos=False, seed=seed))
                active[key] = item
            for result in engine.step():
                if not result.finished:
                    continue
                key, name, i, sample, ids, truth, seed = active.pop(result.request_id)
                if list(result.prompt_token_ids) != ids or len(result.outputs) != 1:
                    raise ValueError("Response does not match the submitted question")
                response = result.outputs[0]
                if response.finish_reason not in ("stop", "length"):
                    raise ValueError("Unexpected completion reason")
                text = tokenizer.decode(ids + list(response.token_ids), skip_special_tokens=False)
                # Preserve generated text before invoking potentially expensive
                # symbolic grading. A failed scorer never loses GPU work.
                raw_path = directory / "raw_completions.jsonl"
                with raw_path.open("a") as raw_stream:
                    raw_stream.write(json.dumps({"data_source": name, "question_index": i,
                        "sample_index": sample, "text": text, "response": response.text,
                        "truth": truth, "seed": seed, "prompt_tokens": len(ids),
                        "response_tokens": len(response.token_ids), "finish_reason": response.finish_reason}, ensure_ascii=False) + "\n")
                    raw_stream.flush()
                    os.fsync(raw_stream.fileno())
                grader_pipe.send((text, truth))
                if grader_pipe.poll(8):
                    (score, correct), judge_error = grader_pipe.recv()
                else:
                    score, correct, judge_error = None, False, "symbolic grader timeout after 8 seconds"
                    grader_process.terminate()
                    grader_process.join(timeout=3)
                    if grader_process.is_alive():
                        grader_process.kill()
                        grader_process.join()
                    grader_pipe.close()
                    grader_process, grader_pipe = start_grader(output)
                if judge_error:
                    judge_errors.append({"request": result.request_id, "error": judge_error})
                row = {"data_source": name, "question_index": i, "sample_index": sample,
                       "input": tokenizer.decode(ids), "output": response.text, "sampling_seed": seed,
                       "correct": bool(correct), "score": score, "judge_error": judge_error, "prompt_tokens": len(ids),
                       "response_tokens": len(response.token_ids), "total_tokens": len(ids)+len(response.token_ids),
                       "at_response_limit": response.finish_reason == "length", "finish_reason": response.finish_reason}
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
                saved.append(row)
            if time.monotonic() - last_progress > 15 or len(saved) == expected_answers:
                progress = {"state": "running", "saved_answers": len(saved), "expected_answers": expected_answers,
                            "active_requests": len(active), "elapsed_seconds": time.monotonic()-start,
                            "response_tokens": sum(x["response_tokens"] for x in saved)}
                write(directory / "progress.json", progress)
                run.log({"progress/"+k: v for k, v in progress.items() if isinstance(v, (int,float))})
                print(f"GPU{gpu} {task['key']} saved={len(saved)}/{expected_answers} active={len(active)}", flush=True)
                last_progress = time.monotonic()
    sys.path.insert(0, str(ROOT / "verl"))
    grader_process.terminate()
    grader_process.join(timeout=3)
    grader_pipe.close()
    write(directory / "judge_errors.json", judge_errors)
    if judge_errors:
        raise RuntimeError("Generated answers preserved, but scoring needs repair; do not publish incomplete scores")
    from verl.trainer.ppo.eval_result_metrics import summarize_rows
    reports = summarize_rows(saved, task["samples"])
    if {x["benchmark"]: x["questions"] for x in reports} != COUNTS:
        raise ValueError("Incomplete benchmark coverage")
    write(directory / "metrics.json", reports)
    payload = {f"{x['benchmark']}/{k}": v for x in reports for k,v in x.items() if isinstance(v,(float,int))}
    run.log(payload)
    run.summary.update(payload)
    run.finish()
    write(directory / "progress.json", {"state": "finished", "saved_answers": len(saved),
                                        "expected_answers": expected_answers, "wandb_url": run.url})


def aggregate(output, completed):
    rows = []
    for task in completed:
        for row in read(output / "evaluations" / task["key"] / "metrics.json"):
            rows.append({"method": task["method"], "stage2_step": task["step"], "global_step": task["global_step"], **row})
    rows.sort(key=lambda x: (x["method"],x["stage2_step"],x["benchmark"]))
    write(output / "aggregate/metrics.json", rows)
    if rows:
        path = output / "aggregate/metrics.csv"
        with path.with_suffix(".csv.tmp").open("w",newline="") as stream:
            writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        path.with_suffix(".csv.tmp").replace(path)
    return rows


def supervise(output, source):
    tasks = [{"key":"BASE", "method":"BASE", "step":0, "global_step":0, "samples":1}]
    for step in range(20,401,20):
        for method, run in RUNS.items():
            actor = run / f"global_step_{step}/actor"
            if read(actor / "fsdp_config.json")["world_size"] != 4:
                raise ValueError("Wrong training checkpoint world size")
            for rank in range(4):
                if not (actor / f"model_world_size_4_rank_{rank}.pt").is_file():
                    raise FileNotFoundError(actor)
            tasks.append({"key":f"{method}_s{step:03d}", "method":method,"step":step,
                          "global_step":step+(150 if method=="NONE150" else 400), "samples":3,"actor":str(actor)})
    if output.exists():
        raise FileExistsError("Output must be a fresh directory")
    gpu_memory = subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits'],text=True)
    memory = {int(a):int(b) for a,b in (line.split(',') for line in gpu_memory.splitlines())}
    if any(memory[gpu]>2048 for gpu in GPUS):
        raise RuntimeError("Requested GPU is busy; no jobs will be killed")
    output.mkdir(parents=True)
    prepare(output, source)
    identity = {"group":GROUP,"tasks":tasks,"gpus":list(GPUS),"tp":1,"counts":COUNTS,
                "expected_answers":282179,"temperature":0.9,"top_p":0.95,"top_k":-1,
                "native_window":131072,"concurrency_A6000":24,"concurrency_3090":8,
                "generation":"incremental vLLM V0; per-question/sample deterministic seed",
                "suite_sha256":sha(output/'suite/suite_manifest.json'),"grader_sha256":sha(output/'grader/utils_fixed.py'),
                "source_sha256":sha(Path(__file__)),"old_results_reused":False,"no_training":True}
    write(output/'sweep_manifest.json',identity)
    pending=list(tasks)
    exporting={}
    ready=[]
    active={}
    completed=[]
    failed=[]
    pool=ThreadPoolExecutor(max_workers=2)
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"Signal {signum}")
    signal.signal(signal.SIGTERM, interrupted)
    try:
        while pending or exporting or ready or active:
            while pending and len(exporting)+len(ready)<3:
                task=pending.pop(0)
                exporting[task['key']]=(task,pool.submit(export,output,task))
            for key,(task,future) in list(exporting.items()):
                if future.done():
                    ready.append((task,future.result()))
                    del exporting[key]
            for gpu in GPUS:
                if gpu in active or not ready:
                    continue
                task,model=ready.pop(0)
                job={"task":task,"model":model,"gpu":gpu,"output":str(output),
                     "suite_sha256":identity['suite_sha256'],"grader_sha256":identity['grader_sha256']}
                path=output/'jobs'/f"{task['key']}.json"
                write(path,job)
                log=(output/f"{task['key']}.log").open('x')
                env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'CUDA_DEVICE_ORDER':'PCI_BUS_ID',
                     'VLLM_USE_V1':'0','VLLM_WORKER_MULTIPROC_METHOD':'spawn','HF_HUB_OFFLINE':'1',
                     'TOKENIZERS_PARALLELISM':'false','PYTHONPATH':str(ROOT)+':'+str(ROOT/'verl')}
                process=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--worker',str(path)],
                                         cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                active[gpu]=(task,process,log,model)
                print(f"START GPU{gpu} {task['key']} samples={task['samples']} TP1",flush=True)
            for gpu,(task,process,log,model) in list(active.items()):
                if process.poll() is None:
                    continue
                log.close()
                p=output/'evaluations'/task['key']/'progress.json'
                if process.returncode==0 and p.exists() and read(p).get('state')=='finished':
                    completed.append(task)
                    aggregate(output,completed)
                    cache=output/'model_cache'/task['key']
                    if cache.exists():
                        if cache.is_symlink() or cache.resolve().parent != (output/'model_cache').resolve():
                            raise ValueError('Unsafe temporary model cache path')
                        shutil.rmtree(cache)  # only newly generated, receipted inference exports
                else:
                    failed.append({"task":task,"exit_code":process.returncode,"log":str(output/f"{task['key']}.log")})
                del active[gpu]
            write(output/'state.json',{"state":"running","completed":len(completed),"total":61,
                                       "active":{str(g):x[0]['key'] for g,x in active.items()},
                                       "pending":len(pending)+len(exporting)+len(ready),"failures":failed})
            time.sleep(3)
        if failed:
            write(output/'state.json',{'state':'failed','failures':failed,'completed':len(completed)})
            raise RuntimeError('Failed tasks saved; no automatic duplicate round')
        rows=aggregate(output,completed)
        import wandb
        run=wandb.init(project='entropy-replay-checkpoint50',group=GROUP,name=GROUP+'-summary',
                       id='summary-'+sha(output/'sweep_manifest.json')[:16],resume='allow',mode='online',config=identity)
        for task in sorted(completed,key=lambda x:(x['method'],x['step'])):
            payload={'stage2_step':task['step'],'global_step':task['global_step']}
            for row in rows:
                if row['method']==task['method'] and row['stage2_step']==task['step']:
                    for key in ['pass_at_1','pass_at_3','prompt_tokens_mean','response_tokens_mean','total_tokens_mean']:
                        if row[key] is not None:payload[f"{task['method']}/{row['benchmark']}/{key}"]=row[key]
            run.log(payload)
        url=run.url
        run.finish()
        write(output/'wandb_summary_receipt.json',{'url':url,'metrics_sha256':sha(output/'aggregate/metrics.json')})
        write(output/'state.json',{'state':'finished','completed':61,'answers':282179})
    except BaseException:
        for task,process,log,model in active.values():
            if process.poll() is None:
                os.killpg(process.pid,signal.SIGTERM)
            log.close()
        for process in list(EXPORT_PROCESSES.values()):
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
        raise
    finally:
        pool.shutdown(wait=False,cancel_futures=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--source',type=Path)
    args=parser.parse_args()
    if args.worker:
        worker(args.worker)
    else:
        if not args.output or not args.source:parser.error('--output and --source required')
        supervise(args.output.resolve(),args.source.resolve(strict=True))
