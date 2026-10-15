"""Dependency-free fixed-position rollout dashboard; never invent token progress."""
# 【采样监控】消费状态回调显示进度与设备信息；完成计数以保存成功的轨迹为准。
# 【本轮修改】仅补充中文检查说明，不改变原有执行语句；详细改动见CODE_GUIDE_ZH.md。
import contextlib
from datetime import datetime, timezone
import io
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import unicodedata


def duration(seconds):
    if seconds is None:
        return '--'
    seconds = max(0, int(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, seconds = divmod(rest, 60)
    return f'{hours:02d}:{minutes:02d}:{seconds:02d}'


def cell(text, width):
    """Fit CJK text to terminal columns; strip controls and never wrap the panel."""
    result, used = [], 0
    for char in str(text):
        if unicodedata.category(char).startswith('C') or char in '\r\n\t':
            char = ' '
        size = 0 if unicodedata.combining(char) else (2 if unicodedata.east_asian_width(char) in 'WF' else 1)
        if used + size > width:
            break
        result.append(char)
        used += size
    return ''.join(result) + ' ' * (width - used)


def query_gpus(gpu_ids):
    result = subprocess.run(
        ['nvidia-smi', '--id=' + ','.join(gpu_ids),
         '--query-gpu=index,memory.used,memory.total,utilization.gpu',
         '--format=csv,noheader,nounits'],
        capture_output=True, text=True, timeout=2, check=True)
    rows = {}
    for line in result.stdout.splitlines():
        index, used, total, util = [part.strip() for part in line.split(',')]
        rows[index] = (float(used), float(total), float(util))
    if set(rows) != set(gpu_ids):
        raise ValueError('GPU query returned unexpected devices')
    return rows


@contextlib.contextmanager
def backend_log(path):
    """Capture Python and native stdout/stderr; keep a private terminal for UI."""
    path = Path(path)
    if path.is_symlink():
        raise ValueError('Refusing a symlink for driver.log')
    original_stdout, original_stderr = sys.stdout, sys.stderr
    saved, console = {}, original_stdout
    with path.open('a', encoding='utf-8', buffering=1) as log:
        log.write(f'\n--- run {datetime.now(timezone.utc).isoformat()} pid={os.getpid()} ---\n')
        try:
            for stream in (original_stdout, original_stderr):
                stream.flush()
                try:
                    fd = stream.fileno()
                except (AttributeError, io.UnsupportedOperation):
                    continue
                if fd not in saved:
                    saved[fd] = os.dup(fd)
            try:
                fd = original_stdout.fileno()
            except (AttributeError, io.UnsupportedOperation):
                fd = None
            if fd in saved:
                console = os.fdopen(os.dup(saved[fd]), 'w', buffering=1,
                                    encoding=original_stdout.encoding or 'utf-8', errors='replace')
            for fd in saved:
                os.dup2(log.fileno(), fd)
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                yield console
        finally:
            for fd, backup in saved.items():
                os.dup2(backup, fd)
                os.close(backup)
            if console is not original_stdout:
                try:
                    console.close()
                except (OSError, ValueError):
                    pass  # A disconnected display must not mask the model result.


class RolloutDashboard:
    def __init__(self, args, stream=None, clock=time.monotonic, gpu_reader=query_gpus,
                 display=True):
        self.args = args
        self.stream = stream if stream is not None else sys.stdout
        self.clock, self.gpu_reader = clock, gpu_reader
        self.display = display
        self.live = display and bool(getattr(self.stream, 'isatty', lambda: False)()) and os.environ.get('TERM') != 'dumb'
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.thread = None
        self.start = clock()
        self.phase, self.call_start, self.call_label = '校验数据与模型', None, '--'
        self.total = args.num_questions * args.samples_per_question
        self.total_calls = math.ceil(args.num_questions / args.batch_size) * args.samples_per_question
        self.saved = self.judged = self.correct = self.valid = self.capped = self.errors = self.tokens = 0
        self.question_counts, self.saved_calls = {}, set()
        self.new_tokens = self.new_generation_seconds = self.new_cycle_seconds = 0
        self.new_calls = 0
        self.gpus, self.gpu_peaks, self.gpu_time, self.gpu_error = {}, {}, None, None
        self.last_poll = float('-inf')
        self.lines = 0
        self.ui_error = None
        self.disk_free = None
        self.cursor_hidden = False
        self.tracker = None
        self.tracking_error = None

    def attach_tracker(self, tracker):
        # Only called after manifest/resume/shards have been validated.
        with self.lock:
            tracker.start()
            self.tracker = tracker
            from entropy_replay.tracking import tracking_banner
            self.stream.write(tracking_banner(tracker.record) + '\n')
            self.stream.flush()
            self.poll_gpus()
            tracker.emit(self.metric_snapshot(), force=True, now=self.clock())
            if self.thread is None and (tracker.run is not None or self.live):
                self.thread = threading.Thread(target=self._refresh, name='rollout-monitor', daemon=True)
                self.thread.start()

    def raise_tracking_error(self):
        if self.tracking_error is not None:
            raise RuntimeError("W&B monitor failed; committed shards are preserved. "
                               "See driver.log or explicitly choose offline in a new run.") from self.tracking_error

    def metric_snapshot(self):
        from entropy_replay.tracking import PHASE_CODES
        with self.lock:
            now = self.clock()
            metrics = {
                "progress/saved_trajectories": self.saved,
                "progress/total_trajectories": self.total,
                "progress/percent": 100 * self.saved / self.total,
                "progress/committed_calls": len(self.saved_calls),
                "progress/total_calls": self.total_calls,
                "progress/completed_questions": sum(n == self.args.samples_per_question
                                                    for n in self.question_counts.values()),
                "progress/elapsed_seconds": now - self.start,
                "progress/call_elapsed_seconds": now - self.call_start if self.call_start is not None else 0,
                "progress/phase_code": PHASE_CODES.get(self.phase, -1),
                "progress/heartbeat_unix": time.time(),
                "sampling/valid_response_tokens": self.tokens,
                "sampling/judge_errors": self.errors,
            }
            if self.saved:
                metrics.update({"sampling/format_rate": self.valid / self.saved,
                                "sampling/at_limit_rate": self.capped / self.saved,
                                "sampling/response_length_mean": self.tokens / self.saved})
            if self.judged:
                metrics["sampling/accuracy_judged"] = self.correct / self.judged
            if self.new_generation_seconds:
                metrics["sampling/new_tokens_per_generation_second"] = self.new_tokens / self.new_generation_seconds
            if self.new_calls:
                remaining = self.total_calls - len(self.saved_calls)
                metrics["progress/eta_seconds_estimate"] = max(
                    0, self.new_cycle_seconds / self.new_calls * remaining
                    - (now - self.call_start if self.call_start is not None else 0))
            if self.disk_free is not None:
                metrics["system/output_disk_free_gib"] = self.disk_free / 1024**3
            for index, (used, total, util) in self.gpus.items():
                metrics.update({f"gpu/{index}/memory_used_gib": used / 1024,
                                f"gpu/{index}/memory_total_gib": total / 1024,
                                f"gpu/{index}/utilization_percent": util})
            return metrics

    def set_phase(self, phase):
        with self.lock:
            self.phase = phase

    def _add(self, rows):
        for row in rows:
            self.saved += 1
            self.tokens += row['response_length']
            self.errors += int(row.get('judge_error') is not None)
            self.judged += int(row.get('judge_error') is None)
            self.correct += int(row.get('judge_error') is None and row.get('is_correct') is True)
            self.valid += int(row.get('format_valid', False))
            self.capped += int(row.get('at_response_limit', False))
            qid = row['question_id']
            self.question_counts[qid] = self.question_counts.get(qid, 0) + 1
            self.saved_calls.add((row['batch_id'], row['sample_id']))

    def restore(self, rows):
        with self.lock:
            self._add(rows)

    def begin_call(self, number, name):
        self.raise_tracking_error()
        with self.lock:
            self.call_start = self.clock()
            self.call_label = f'{number}/{self.total_calls} ({name})'
            self.phase = '生成：等待本批返回'

    def commit(self, rows):
        # Called only AFTER the atomic shard commit succeeded.
        with self.lock:
            self._add(rows)
            self.new_tokens += sum(row['response_length'] for row in rows)
            self.new_generation_seconds += rows[0]['generation_seconds'] if rows else 0
            if self.call_start is not None:
                self.new_cycle_seconds += self.clock() - self.call_start
                self.new_calls += 1
            self.call_start = None
            self.phase = '已保存：准备下一批'
            if self.tracker is not None:
                self.raise_tracking_error()
                self.tracker.committed()
                self.tracker.emit(self.metric_snapshot(), now=self.clock())

    def finish(self, status):
        self.set_phase(status)

    def poll_gpus(self):
        now = self.clock()
        if now - self.last_poll < self.args.gpu_poll_seconds:
            return
        self.last_poll = now
        try:
            free = shutil.disk_usage(self.args.output_dir).free
        except OSError:
            free = None
        with self.lock:
            self.disk_free = free
        try:
            rows = self.gpu_reader(self.args.gpus.split(','))
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            with self.lock:
                self.gpus = {}
                self.gpu_error = type(error).__name__
            return
        with self.lock:
            self.gpus, self.gpu_time, self.gpu_error = rows, now, None
            for index, (used, _, _) in rows.items():
                self.gpu_peaks[index] = max(used, self.gpu_peaks.get(index, 0))

    def frame(self, width=None):
        # Fixed line count. Counts are committed results, never an interpolation.
        try:
            size = os.get_terminal_size(self.stream.fileno())
        except (AttributeError, OSError, io.UnsupportedOperation):
            size = shutil.get_terminal_size((100, 24))
        width = max(1, width if width is not None else min(100, size.columns - 1))
        with self.lock:
            now = self.clock()
            ratio = self.saved / self.total
            bar_width = max(8, min(32, width - 40))
            filled = min(bar_width, int(ratio * bar_width))
            bar = '[' + '#' * filled + '-' * (bar_width - filled) + ']'
            header = f'{bar} {ratio:6.2%}  已保存 {self.saved}/{self.total}'
            if width < 24 or size.lines <= 5:
                return [cell(f'{ratio:.1%} {self.saved}/{self.total}', width),
                        cell(self.phase, width), cell(duration(now-self.start), width)][:max(1,size.lines-1)]
            remaining_calls = self.total_calls - len(self.saved_calls)
            eta = None
            if self.new_calls:
                eta = self.new_cycle_seconds / self.new_calls * remaining_calls
                if self.call_start is not None:
                    eta = max(0, eta - (now - self.call_start))
            complete_questions = sum(n == self.args.samples_per_question for n in self.question_counts.values())
            accuracy = f'{self.correct}/{self.judged} ({self.correct/self.judged:.1%})' if self.judged else '--'
            valid = f'{self.valid/self.saved:.1%}' if self.saved else '--'
            cap = f'{self.capped}/{self.saved} ({self.capped/self.saved:.1%})' if self.saved else '--'
            mean = f'{self.tokens/self.saved:.0f} token' if self.saved else '--'
            speed = (f'{self.new_tokens/self.new_generation_seconds:.1f} token/s'
                     if self.new_generation_seconds else '--')
            values = [
                ('阶段 / 调用', f'{self.phase} | {self.call_label}'),
                ('题目轨迹齐全', f'{complete_questions}/{self.args.num_questions}'),
                ('本次总耗时 / 调用', duration(now-self.start) + ' / ' + duration(now-self.call_start if self.call_start is not None else None)),
                ('预计剩余（估计）', duration(eta)),
                ('本次生成吞吐', speed),
                ('正确 / 格式有效', accuracy + ' / ' + valid),
                (f'{self.args.response_length}触顶', cap),
                ('平均长度 / 判分异常', mean + f' / {self.errors}'),
                ('输出磁盘可用', f'{self.disk_free/1024**3:.1f} GiB' if self.disk_free is not None else '--'),
            ]
            for index in self.args.gpus.split(','):
                data = self.gpus.get(index)
                if data is None:
                    value = '采集不可用' if self.gpu_error else '等待采样'
                else:
                    used, total, util = data
                    age = max(0, int(now-self.gpu_time))
                    value = (f'{used/1024:.1f}/{total/1024:.1f} GiB | GPU {util:.0f}% | '
                             f'采样峰值 {self.gpu_peaks[index]/1024:.1f} GiB ({age}s前)')
                values.append((f'GPU {index} 显存/利用率', value))
            hidden = len(values) > max(1, size.lines-5)
            if hidden:
                values = values[:max(1, size.lines-5)]
            key_width = min(23, max(10, (width-7)//3))
            value_width = width-key_width-7
            border = '+' + '-'*(key_width+2) + '+' + '-'*(value_width+2) + '+'
            table = [border] + ['| ' + cell(key, key_width) + ' | ' + cell(value, value_width) + ' |'
                                for key, value in values] + [border]
            footer = ('终端过小：部分指标隐藏，请扩大窗口' if hidden else
                      '详细日志：输出目录/driver.log；进度仅计已落盘轨迹')
            return [cell(header, width)] + table + [cell(footer, width)]

    def draw(self):
        if not self.display:
            return
        lines = self.frame()
        if self.live:
            self.stream.write(f'\x1b[{self.lines}A' if self.lines else '')
            padded = lines + [''] * max(0, self.lines-len(lines))
            self.stream.write(''.join('\r\x1b[2K' + line + '\n' for line in padded))
            if self.lines > len(lines):
                self.stream.write(f'\x1b[{self.lines-len(lines)}A')
            self.lines = len(lines)
        else:
            self.stream.write('\n'.join(lines) + '\n')
        self.stream.flush()

    def _refresh(self):
        while not self.stop.wait(min(self.args.refresh_seconds, 1.0)
                                 if self.tracker is not None else self.args.refresh_seconds):
            try:
                self.poll_gpus()
                if self.live:
                    self.draw()
            except Exception as error:
                self.ui_error = type(error).__name__
            if self.tracker is not None and self.tracking_error is None:
                try:
                    with self.lock:
                        self.tracker.emit(self.metric_snapshot(), now=self.clock())
                except Exception as error:
                    self.tracking_error = error
                    print("W&B monitoring failed; generation will stop at the next committed boundary.")

    def __enter__(self):
        if self.live:
            try:
                self.stream.write('\x1b[?25l')
                self.cursor_hidden = True
                self.draw()
                thread = threading.Thread(target=self._refresh, name='rollout-dashboard', daemon=True)
                thread.start()
                self.thread = thread  # Do not retain an unstarted thread for join().
            except Exception as error:
                self.ui_error = type(error).__name__
                self.live = False  # A display failure must not prevent generation.
        return self

    def __exit__(self, exc_type, exc, tb):
        self.stop.set()
        if self.thread is not None:
            try:
                self.thread.join()  # GPU queries have a bounded timeout.
            except (RuntimeError, OSError) as error:
                self.ui_error = type(error).__name__
        try:
            if self.tracker is not None:
                with self.lock:
                    try:
                        self.tracker.finish(self.metric_snapshot(),
                                            failed=exc_type is not None or self.tracking_error is not None
                                            or self.phase == "完成：存在判分异常")
                    except Exception as error:
                        self.tracking_error = error
                        if exc_type is None:
                            raise
            self.draw()  # Non-TTY writes exactly one final table, no ANSI spam.
        except Exception as error:
            self.ui_error = type(error).__name__
        finally:
            if self.cursor_hidden:
                try:
                    self.stream.write('\x1b[?25h')
                    self.stream.flush()
                except Exception:
                    pass
        if exc_type is None:
            self.raise_tracking_error()
