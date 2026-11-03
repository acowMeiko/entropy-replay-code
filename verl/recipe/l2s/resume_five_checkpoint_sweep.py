"""Resume the frozen sweep on GPUs 0-3; adopt existing workers without restarting them."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import time

import eval_five_checkpoint_sweep as core

GPUS = (0, 1, 2, 3)


def process_identity(pid):
    try:
        text = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return text[0], text[19]  # state and starttime; protects against PID reuse
    except FileNotFoundError:
        return None


class Adopted:
    def __init__(self, pid):
        self.pid = pid
        identity = process_identity(pid)
        if identity is None:
            raise RuntimeError('Worker exited during inventory; retry preflight')
        self.started = identity[1]

    def poll(self):
        identity = process_identity(self.pid)
        return None if identity and identity[1] == self.started and identity[0] != 'Z' else 0


def live_workers(output):
    found = {}
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():
            continue
        try:
            args = [x.decode() for x in (proc / 'cmdline').read_bytes().split(b'\0') if x]
            if '--worker' not in args or not any(x.endswith('/eval_five_checkpoint_sweep.py') for x in args):
                continue
            path = Path(args[args.index('--worker') + 1])
            if path.parent != output / 'jobs':
                continue
            job = core.read(path)
            gpu = job['gpu']
            if gpu not in GPUS or gpu in found:
                raise ValueError('Unexpected live GPU or duplicate worker; refusing takeover')
            if proc.stat().st_uid != os.getuid():
                raise ValueError('Worker belongs to another user')
            pid = int(proc.name)
            if os.getpgid(pid) != pid:
                raise ValueError('Worker process group changed')
            env = (proc / 'environ').read_bytes().split(b'\0')
            if f'CUDA_VISIBLE_DEVICES={gpu}'.encode() not in env:
                raise ValueError('Worker GPU isolation changed')
            found[gpu] = (job['task'], Adopted(pid), None)
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    return found


def complete(output, task):
    directory = output / 'evaluations' / task['key']
    progress = directory / 'progress.json'
    if not progress.exists() or core.read(progress).get('state') != 'finished':
        return False
    if core.read(progress)['saved_answers'] != sum(core.COUNTS.values()) * task['samples']:
        raise ValueError('Finished task has wrong answer count')
    reports = core.read(directory / 'metrics.json')
    if {r['benchmark']: r['questions'] for r in reports} != core.COUNTS:
        raise ValueError('Finished task has incomplete benchmarks')
    if len(reports) != len(core.COUNTS):
        raise ValueError('Duplicate benchmark reports')
    rows = list(core.load_saved(directory / 'trajectories.jsonl').values())
    if len(rows) != sum(core.COUNTS.values()) * task['samples'] or any(r.get('judge_error') for r in rows):
        raise ValueError('Finished trajectories incomplete or scoring failed')
    for row in rows:
        name, index, sample = row['data_source'], row['question_index'], row['sample_index']
        if name not in core.COUNTS or not 0 <= index < core.COUNTS[name] or not 0 <= sample < task['samples']:
            raise ValueError('Unexpected finished sampling identity')
    metrics = core.load_module(core.ROOT/'verl/verl/trainer/ppo/eval_result_metrics.py', 'resume_verified_metrics')
    if metrics.summarize_rows(rows, task['samples']) != reports:
        raise ValueError('Finished metrics differ from saved trajectories')
    return True


def inventory(output):
    manifest = core.read(output / 'sweep_manifest.json')
    if (manifest['counts'] != core.COUNTS or manifest['expected_answers'] != 282179
            or manifest['temperature'] != .9 or manifest['top_p'] != .95
            or manifest['top_k'] != -1 or manifest['tp'] != 1):
        raise ValueError('Frozen protocol is not the expected sweep')
    for name, path in [('suite_sha256', 'suite/suite_manifest.json'),
                       ('grader_sha256', 'grader/utils_fixed.py')]:
        if core.sha(output / path) != manifest[name]:
            raise ValueError('Frozen data/grader changed')
    core.dataset(output)  # also verifies every parquet fingerprint and row count
    tasks = manifest['tasks']
    if len(tasks) != 61 or len({t['key'] for t in tasks}) != 61:
        raise ValueError('Unexpected checkpoint task inventory')
    active = live_workers(output)
    by_key = {t['key']: t for t in tasks}
    for gpu, (task, _, _) in active.items():
        if task != by_key.get(task['key']):
            raise ValueError('Live task differs from frozen manifest')
    completed = {t['key']: t for t in tasks if complete(output, t)}
    occupied = {item[0]['key'] for item in active.values()}
    if len(occupied) != len(active):
        raise ValueError('One task is running on multiple GPUs')
    pending = [t for t in tasks if t['key'] not in completed and t['key'] not in occupied]
    return manifest, completed, active, pending


def model_for(output, task):
    if task['method'] == 'BASE':
        return str(core.BASE)
    cache = output / 'model_cache' / task['key']
    receipt = output / 'export_receipts' / (task['key'] + '.json')
    if receipt.exists() and cache.exists():
        info = core.read(receipt)
        if info['actor'] != task['actor'] or not info['files']:
            raise ValueError('Export receipt identity changed')
        for name, digest in info['files'].items():
            if Path(name).name != name or core.sha(cache / name) != digest:
                raise ValueError('Exported model fingerprint changed')
        return str(cache)
    if cache.exists() or (output / (task['key'] + '_merge.log')).exists():
        raise ValueError(f"Unreceipted partial export preserved; manual recovery needed: {task['key']}")
    return core.export(output, task)


def cleanup_completed_cache(output, task):
    """Only remove this sweep's receipted, completed inference export."""
    cache = output / 'model_cache' / task['key']
    if not cache.exists() and not cache.is_symlink():
        return
    receipt = output / 'export_receipts' / (task['key'] + '.json')
    if (cache.is_symlink() or cache.resolve().parent != (output/'model_cache').resolve()
            or not receipt.is_file() or core.read(receipt)['actor'] != task.get('actor')):
        raise ValueError('Unsafe completed cache cleanup refused')
    shutil.rmtree(cache)


def retire_paused(pid, output):
    if pid is None:
        return
    proc = Path(f'/proc/{pid}')
    args = [x.decode() for x in (proc / 'cmdline').read_bytes().split(b'\0') if x]
    identity = process_identity(pid)
    if (not identity or identity[0] != 'T' or '--output' not in args
            or args[args.index('--output') + 1] != str(output) or '--worker' in args
            or not any(x.endswith('/eval_five_checkpoint_sweep.py') for x in args)
            or proc.stat().st_uid != os.getuid()):
        raise ValueError('Only the exact paused legacy supervisor may be retired')
    # Kill just this paused PID: never its group, live GPU workers, or other jobs.
    os.kill(pid, signal.SIGKILL)


def progress_count(output, task):
    p = output / 'evaluations' / task['key'] / 'progress.json'
    return core.read(p).get('saved_answers', 0) if p.exists() else 0


def resume(output, paused_pid=None, preflight=False):
    from tqdm import tqdm
    lock = (output / 'gpu0123_resume.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest, completed, active, pending = inventory(output)
    print(json.dumps({'completed': len(completed), 'adopt': {g: t[0]['key'] for g,t in active.items()},
                      'pending': [t['key'] for t in pending], 'gpus': GPUS}), flush=True)
    if preflight:
        return
    retire_paused(paused_pid, output)
    receipt = {'gpus': list(GPUS), 'original_manifest_sha256': core.sha(output/'sweep_manifest.json'),
               'resume_source_sha256': core.sha(Path(__file__)),
               'worker_source_sha256': core.sha(Path(core.__file__)),
               'adopted': {str(g): {'pid': p.pid, 'task': t['key']} for g,(t,p,_) in active.items()},
               'retired_paused_pid': paused_pid, 'time': time.time()}
    core.write(output / f'gpu0123_resume_receipt_{time.time_ns()}.json', receipt)
    core.aggregate(output, list(completed.values()))
    exporting = {}
    ready = []
    failures = []
    pool = ThreadPoolExecutor(max_workers=2)
    # Restored answers predate this controller: do not present them as new
    # throughput or infer an ETA from its short uptime.
    display = '{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt}{postfix}'
    bars = [tqdm(total=manifest['expected_answers'], desc='ALL answers', position=0,
                 dynamic_ncols=True, bar_format=display)]
    bars += [tqdm(total=4677, desc=f'GPU{g} waiting', position=g+1,
                  dynamic_ncols=True, bar_format=display) for g in GPUS]
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f'Signal {signum}')
    signal.signal(signal.SIGTERM, interrupted)
    try:
        while pending or exporting or ready or active:
            while pending and len(exporting) + len(ready) < 2:
                task = pending.pop(0)
                exporting[task['key']] = (task, pool.submit(model_for, output, task))
            for key, (task, future) in list(exporting.items()):
                if future.done():
                    ready.append((task, future.result()))
                    del exporting[key]
            for gpu in GPUS:
                if gpu in active or not ready:
                    continue
                # No query or scheduling of GPU 4-7. A new foreign occupant is not killed.
                used = int(subprocess.check_output(['nvidia-smi', '-i', str(gpu),
                    '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True).strip())
                if used > 2048:
                    continue
                task, model = ready.pop(0)
                job = {'task': task, 'model': model, 'gpu': gpu, 'output': str(output),
                       'suite_sha256': manifest['suite_sha256'], 'grader_sha256': manifest['grader_sha256'],
                       'resume': (output/'evaluations'/task['key']).exists()}
                path = output/'jobs'/f"{task['key']}_resume0123.json"
                core.write(path, job)
                log = (output/f"{task['key']}_resume0123_{time.time_ns()}.log").open('x')
                env = {**os.environ, 'CUDA_VISIBLE_DEVICES': str(gpu), 'CUDA_DEVICE_ORDER':'PCI_BUS_ID',
                       'VLLM_USE_V1':'0', 'VLLM_WORKER_MULTIPROC_METHOD':'spawn', 'HF_HUB_OFFLINE':'1',
                       'TOKENIZERS_PARALLELISM':'false', 'PYTHONPATH':str(core.ROOT)+':'+str(core.ROOT/'verl')}
                process = subprocess.Popen([sys.executable, '-u', str(Path(core.__file__).resolve()),
                    '--worker', str(path)], cwd=core.ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                    start_new_session=True)
                active[gpu] = (task, process, log)
            for gpu, (task, process, log) in list(active.items()):
                result = process.poll()
                if result is None:
                    continue
                if log:
                    log.close()
                if result == 0 and complete(output, task):
                    completed[task['key']] = task
                    core.aggregate(output, list(completed.values()))
                    cleanup_completed_cache(output, task)
                else:
                    failures.append({'task': task['key'],
                                     'exit_code': None if isinstance(process, Adopted) else result})
                del active[gpu]
            counts = {t['key']: progress_count(output, t) for t in manifest['tasks']}
            bars[0].n = sum(counts.values())
            bars[0].set_postfix(models=f'{len(completed)}/61', pending=len(pending)+len(exporting)+len(ready))
            bars[0].refresh()
            for gpu in GPUS:
                task = active.get(gpu, (None,))[0]
                bars[gpu+1].set_description(f"GPU{gpu} {task['key'] if task else 'waiting'}")
                bars[gpu+1].n = counts[task['key']] if task else 0
                bars[gpu+1].refresh()
            core.write(output/'state.json', {'state':'running', 'completed':len(completed), 'total':61,
                'active':{str(g):v[0]['key'] for g,v in active.items()}, 'gpus':list(GPUS),
                'pending':len(pending)+len(exporting)+len(ready), 'failures':failures,
                'saved_answers':sum(counts.values()), 'expected_answers':manifest['expected_answers']})
            time.sleep(15)
        if failures:
            core.write(output/'state.json', {'state':'failed', 'completed':len(completed), 'failures':failures})
            raise RuntimeError(f'Incomplete jobs preserved: {failures}')
        rows = core.aggregate(output, list(completed.values()))
        import wandb
        run = wandb.init(project='entropy-replay-checkpoint50', group=core.GROUP,
            name=core.GROUP+'-summary', id='summary-'+core.sha(output/'sweep_manifest.json')[:16],
            resume='allow', mode='online', config=manifest)
        for task in sorted(completed.values(), key=lambda t:(t['method'], t['step'])):
            payload = {'stage2_step':task['step'], 'global_step':task['global_step']}
            for row in rows:
                if row['method'] == task['method'] and row['stage2_step'] == task['step']:
                    for key in ['pass_at_1','pass_at_3','prompt_tokens_mean','response_tokens_mean','total_tokens_mean']:
                        if row[key] is not None:
                            payload[f"{task['method']}/{row['benchmark']}/{key}"] = row[key]
            run.log(payload)
        url = run.url
        run.finish()
        core.write(output/'wandb_summary_receipt.json', {'url':url,
                   'metrics_sha256':core.sha(output/'aggregate/metrics.json')})
        core.write(output/'state.json', {'state':'finished', 'completed':61, 'answers':282179, 'gpus':list(GPUS)})
    finally:
        # Keep adopted workers alive on controller failure; fresh workers are also
        # recoverable by the next invocation, with their process identities verified.
        for bar in bars:
            bar.close()
        for _, _, log in active.values():
            if log:
                log.close()
        pool.shutdown(wait=False, cancel_futures=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--retire-paused-pid', type=int)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    resume(args.output.resolve(strict=True), args.retire_paused_pid, args.preflight)
