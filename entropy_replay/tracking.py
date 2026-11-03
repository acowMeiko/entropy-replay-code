"""External-only W&B setup. Importing this module never imports wandb or torch."""
# 【监控配置】集中处理W&B模式、身份、Ray环境与终端日志；不在此写入API密钥。
# 【本轮修改】仅补充中文检查说明，不改变原有执行语句；详细改动见CODE_GUIDE_ZH.md。
from __future__ import annotations
import argparse
import contextlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import secrets
import sys
import time

ENV_KEYS = ("WANDB_API_KEY", "WANDB_BASE_URL", "WANDB_CONFIG_DIR", "WANDB_NETRC")
PUBLIC_FIELDS = ("mode", "project", "entity", "group")
PHASE_CODES = {"校验数据与模型": 0, "初始化 Ray / FSDP / vLLM": 1,
               "生成：等待本批返回": 2, "判分与原子保存": 3,
               "已保存：准备下一批": 4, "检查已有轨迹": 5,
               "清理本次工作进程": 6, "完成": 7,
               "完成：存在判分异常": 8, "已中断": 9}
SAFE_METRIC = re.compile(r"^[A-Za-z0-9_/-]+$")


def add_tracking_arguments(parser):
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="online")
    parser.add_argument("--wandb-project", default="entropy-replay")
    parser.add_argument("--wandb-entity", default=os.environ.get("WANDB_ENTITY"))
    parser.add_argument("--wandb-group")
    parser.add_argument("--terminal-progress", choices=("auto", "on", "off"), default="auto")


def tracking_options(args):
    mode = getattr(args, "wandb_mode", "online")
    project = getattr(args, "wandb_project", "entropy-replay")
    entity = getattr(args, "wandb_entity", None)
    group = getattr(args, "wandb_group", None) or f"entropy-replay-1p5b-seed{getattr(args, 'seed', 20261007)}"
    if mode not in ("online", "offline", "disabled"):
        raise ValueError("Invalid W&B mode")
    for name, value in (("project", project), ("group", group)):
        if not isinstance(value, str) or not value.strip() or any(ord(c) < 32 for c in value):
            raise ValueError(f"Invalid W&B {name}")
    if entity is not None and (not entity.strip() or "/" in entity or any(ord(c) < 32 for c in entity)):
        raise ValueError("Invalid W&B entity")
    return {"mode": mode, "project": project, "entity": entity, "group": group}


def terminal_enabled(args):
    choice = getattr(args, "terminal_progress", "auto")
    if choice not in ("auto", "on", "off"):
        raise ValueError("Invalid terminal progress mode")
    return choice == "on" or (choice == "auto" and tracking_options(args)["mode"] != "online")


def logger_backends(args):
    backends = [] if tracking_options(args)["mode"] == "disabled" else ["wandb"]
    if terminal_enabled(args):
        backends.append("console")
    return backends


def require_tracking_runtime(args, probe=False):
    options = tracking_options(args)
    if options["mode"] != "disabled":
        try:
            importlib.metadata.version("wandb")
        except importlib.metadata.PackageNotFoundError as error:
            raise ValueError("wandb is missing; install it manually in your existing environment") from error
    if not terminal_enabled(args):
        # Older tqdm cannot honor TQDM_DISABLE; never silently leave noisy bars.
        version = importlib.metadata.version("tqdm")
        parts = tuple(int(p) for p in re.findall(r"\d+", version)[:2])
        if parts < (4, 66):
            raise ValueError("Quiet mode requires tqdm>=4.66; do not modify verl to hide its bar")
    if probe and options["mode"] == "online":
        configure_environment(args)
        import wandb
        try:
            api = wandb.Api(timeout=20)
            if not api.viewer:
                raise RuntimeError("No authenticated W&B viewer")
        except Exception as error:
            raise RuntimeError("W&B online authentication/connectivity failed. Check login or explicitly use "
                               "--wandb-mode offline (no automatic fallback).") from error


def configure_environment(args, directory=None, record=None):
    options = tracking_options(args)
    env = {
        "WANDB_MODE": options["mode"],
        "WANDB_PROJECT": options["project"], "WANDB_RUN_GROUP": options["group"],
        "WANDB_SILENT": "true", "WANDB_CONSOLE": "off",
        "WANDB_DISABLE_CODE": "true", "WANDB_DISABLE_GIT": "true",
        "WANDB_ANONYMOUS": "never",
        "TQDM_DISABLE": "" if terminal_enabled(args) else "1",
    }
    if options["entity"]:
        env["WANDB_ENTITY"] = options["entity"]
    else:
        os.environ.pop("WANDB_ENTITY", None)
    if directory is not None:
        env["WANDB_DIR"] = str(Path(directory) / "wandb")
    if record is not None:
        env["WANDB_RUN_ID"] = record["run_id"]
        env["WANDB_RESUME"] = "allow" if record["resume_online"] else "never"
    else:
        # Do not attach unrelated shell run IDs to this job.
        os.environ.pop("WANDB_RUN_ID", None)
        os.environ.pop("WANDB_RESUME", None)
    os.environ.update(env)
    return env


def ray_logging_environment(args, directory, record):
    env = configure_environment(args, directory, record)
    # Credentials travel only in the Ray runtime env; never in manifests/config/logging.
    return {**env, **{k: os.environ[k] for k in ENV_KEYS if k in os.environ}}


def tracking_record(directory, args, resume=False):
    """Call under the existing run lock, only after the scientific manifest is valid."""
    directory = Path(directory)
    options = tracking_options(args)
    path = directory / "tracking.json"
    previous = None
    planned_run_id = getattr(args, "wandb_run_id", None)
    if path.exists():
        if not resume:
            raise ValueError("Tracking identity already exists; choose a new run directory")
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous["options"] != options:
            raise ValueError("W&B project/entity/group/mode changed during resume")
        if planned_run_id is not None and previous["run_id"] != planned_run_id:
            raise ValueError("W&B run ID 与签名 run_manifest 不一致")
    if options["mode"] == "online" and previous:
        record = {**previous, "resume_online": True}
    else:
        record = {
            "schema_version": 1, "options": options,
            "run_id": planned_run_id or secrets.token_hex(8),
            "attempt": previous["attempt"] + 1 if previous else 1,
            "parent_run_id": previous["run_id"] if previous else None,
            "resume_online": False,
        }
    if previous is None:
        with path.open("x", encoding="utf-8") as stream:
            json.dump(record, stream, ensure_ascii=False, indent=2)
    elif options["mode"] != "online":
        # Preserve every offline session; canonical identity points to the newest one.
        backup = directory / f"tracking_attempt_{previous['attempt']}.json"
        if backup.exists():
            raise ValueError("Offline tracking attempt already archived")
        with backup.open("x", encoding="utf-8") as stream:
            json.dump(previous, stream, ensure_ascii=False, indent=2)
        temp = directory / f".tracking-{secrets.token_hex(6)}.tmp"
        with temp.open("x", encoding="utf-8") as stream:
            json.dump(record, stream, ensure_ascii=False, indent=2)
        os.replace(temp, path)
    if options["mode"] != "disabled":
        (directory / "wandb").mkdir(exist_ok=True)
    return record


def tracking_banner(record):
    options = record["options"]
    return (f"W&B {options['mode']}: project={options['project']} "
            f"entity={options['entity'] or '(login default)'} run={record['run_id']}")


def safe_scalars(metrics):
    """No prompt, phase text, file path, token arrays, exceptions or credentials."""
    return {key: float(value) for key, value in metrics.items()
            if isinstance(key, str) and SAFE_METRIC.fullmatch(key)
            and isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value)}


def report_metrics(result):
    """Flatten aggregate evaluation fields, never per-question results or probe data."""
    def aggregate(prefix, value):
        return {prefix + key: scalar for key, scalar in value.items()
                if isinstance(scalar, (int, float)) and not isinstance(scalar, bool)}
    if "reports" not in result:
        return safe_scalars(aggregate("eval/", result))
    metrics = {}
    for label, value in result["reports"].items():
        metrics.update(aggregate(f"eval/{label}/", value))
        for category, subset in value.get("by_stage1_screen_category", {}).items():
            if subset is not None:
                metrics.update(aggregate(f"eval/{label}/{category}/", subset))
    return safe_scalars(metrics)


def log_evaluation_report(args, output, result):
    if tracking_options(args)["mode"] == "disabled":
        return
    require_tracking_runtime(args, probe=True)
    directory = Path(output).parent / (Path(output).stem + "_tracking")
    directory.mkdir(exist_ok=False)
    from .fingerprint import digest
    tracker = RolloutTracking(args, directory, {
        "parameters": {"report_kind": args.command},
        "fingerprint": digest(result)})
    tracker.start()
    try:
        print(tracking_banner(tracker.record))
        tracker.emit(report_metrics(result), force=True)
    except BaseException:
        tracker.finish({}, failed=True)
        raise
    else:
        tracker.finish({})


class RolloutTracking:
    """One driver run; shared monitor lock serializes commits and heartbeat logs."""
    def __init__(self, args, directory, manifest, resume=False, wandb_module=None):
        self.args, self.directory = args, Path(directory)
        self.manifest, self.resume = manifest, resume
        self.module, self.run = wandb_module, None
        self.record, self.pending = None, False
        self.last_emit = float("-inf")
        self.status = "running"

    def start(self):
        require_tracking_runtime(self.args, probe=False)
        self.record = tracking_record(self.directory, self.args, self.resume)
        configure_environment(self.args, self.directory, self.record)
        if tracking_options(self.args)["mode"] == "disabled":
            return
        if self.module is None:
            import wandb
            self.module = wandb
        try:
            # Deliberately do not pass the manifest: it contains complete questions.
            self.run = self.module.init(
                project=self.record["options"]["project"],
                entity=self.record["options"]["entity"],
                group=self.record["options"]["group"],
                name=(f"{self.record['options']['group']}-{self.directory.name}"
                      f"-attempt{self.record['attempt']}"),
                id=self.record["run_id"],
                resume="allow" if self.record["resume_online"] else "never",
                mode=self.record["options"]["mode"], dir=str(self.directory / "wandb"),
                config={"sampling": self.manifest["parameters"],
                        "rollout_fingerprint": self.manifest["fingerprint"],
                        "attempt": self.record["attempt"],
                        "parent_run_id": self.record["parent_run_id"]})
            if self.run is None:
                raise RuntimeError("wandb.init returned no run")
        except Exception as error:
            raise RuntimeError("W&B initialization failed; explicitly select --wandb-mode offline "
                               "or fix authentication. No model generation started.") from error

    def committed(self):
        self.pending = True

    def emit(self, metrics, force=False, now=None):
        now = time.monotonic() if now is None else now
        if not force and not self.pending and now - self.last_emit < 10:
            return
        if self.run is not None:
            self.run.log(safe_scalars(metrics))
        self.last_emit, self.pending = now, False

    def finish(self, metrics, failed=False):
        self.status = "failed" if failed else "finished"
        if self.run is not None:
            try:
                self.emit(metrics, force=True)
            except BaseException:
                failed = True
                self.status = "failed"
                raise
            finally:
                try:
                    self.run.finish(exit_code=1 if failed else 0)
                finally:
                    self.run = None


@contextlib.contextmanager
def driver_log(path, display=False):
    """Reuse external FD capture; in visible mode preserve the original terminal."""
    if display:
        # Keep console behavior, and retain Python output in the local log.
        class Tee:
            def __init__(self, source, log):
                self.source, self.log = source, log
            def write(self, data):
                self.log.write(data)
                return self.source.write(data)
            def flush(self):
                self.source.flush()
                self.log.flush()
            def __getattr__(self, name):
                return getattr(self.source, name)
        with Path(path).open("a", encoding="utf-8", buffering=1) as stream:
            with contextlib.redirect_stdout(Tee(sys.stdout, stream)), contextlib.redirect_stderr(Tee(sys.stderr, stream)):
                yield sys.stdout
    else:
        from scripts.rollout_progress import backend_log
        with backend_log(path) as console:
            yield console
