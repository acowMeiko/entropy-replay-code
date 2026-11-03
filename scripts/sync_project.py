#!/usr/bin/env python3
"""【本轮新增】新版本独立同步：源码单向上传，结果下载到新快照。仅依赖标准库。"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shlex
import subprocess
import sys
from datetime import datetime, timezone
import uuid

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_LOCAL = Path('/home/czhu/workplace/entropy-replay-code')
REMOTE = '/home/czhu/workplace/entropy-replay-code'
HOST = 'czhu@10.108.16.237'
BACKUPS = '/home/czhu/workplace/entropy-replay-sync-backups'
RESULTS = Path('/home/czhu/workplace/entropy-replay-results/node237')
SSH = ['/mnt/c/Windows/System32/OpenSSH/ssh.exe', '-T', '-o', 'BatchMode=yes',
       '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=10',
       '-i', 'C:/Users/Administrator/.ssh/id_ed25519_server237']

# 【安全检查】与.rsyncignore保持一致；先放行完整verl，再过滤项目数据与权重。
FILTERS = ['- .git/', '- __pycache__/', '- *.pyc', '- *.pyo', '+ /verl/***',
           '- /data/', '- /models/', '- /outputs/', '- /checkpoints/', '- /ckpts/',
           '- /logs/', '- /wandb/', '- /.venv/', '- /.idea/', '- /.vscode/',
           '- /out/', '- /swanlog/', '+ /checkpoint_eval_50/',
           '+ /checkpoint_eval_50/*.py', '+ /checkpoint_eval_50/*.sh',
           '+ /checkpoint_eval_50/*.md', '- /checkpoint_eval_50/***',
           '- *.egg-info/', '- .DS_Store',
           '- .env', '- .env.*', '- .netrc', '- credentials*', '- id_rsa*', '- id_ed25519*',
           '- *.safetensors', '- *.bin', '- *.pt', '- *.pth', '- *.log']
LIGHT_FILTERS = ['- .run.lock', '- *.tmp', '- global_step_*/', '- checkpoints/',
                 '- ckpts/', '- actor_hf/', '- *.safetensors', '- *.bin', '- *.pt', '- *.pth']

# 【安全检查】清单和rsync采用相同过滤原则，保留所有verl非缓存文件。
INVENTORY = r'''
import os,sys,json,fnmatch
from pathlib import Path
r=Path(sys.argv[1]); out={}
# 【评测产物】仅排除已确认的顶层目录；不泛化为checkpoint*，不放宽源码链接检查。
excluded={'data','models','outputs','checkpoints','ckpts','logs','wandb','.venv','.idea','.vscode','out','swanlog'}
def skip(rel):
 parts=rel.parts; name=parts[-1]
 if any(p in ('.git','__pycache__') for p in parts) or name.endswith(('.pyc','.pyo')): return True
 if parts[0]=='verl': return False
 if parts[0]=='checkpoint_eval_50':
  if len(parts)==1: return False
  return len(parts)!=2 or Path(name).suffix not in ('.py','.sh','.md')
 return (parts[0] in excluded or any(p.endswith('.egg-info') for p in parts)
   or name in ('.DS_Store','.env','.netrc') or name.startswith(('.env.','credentials','id_rsa','id_ed25519'))
   or name.endswith(('.safetensors','.bin','.pt','.pth','.log')))
for base,dirs,files in os.walk(r,followlinks=False):
 for name in list(dirs)+files:
  p=Path(base)/name; rel=p.relative_to(r)
  if skip(rel):
   if name in dirs: dirs.remove(name)
   continue
  if p.is_symlink(): raise RuntimeError('拒绝源码符号链接: '+str(rel))
  out[str(rel)]='d' if p.is_dir() else 'f'
print(json.dumps(out))
'''

def run(args, capture=False):
    return subprocess.run(args, check=True, text=True,
                          stdout=subprocess.PIPE if capture else None)

def remote_python(code, *args):
    command = shlex.join(['python3', '-c', code, *map(str, args)])
    return run([*SSH, HOST, command], capture=True).stdout.strip()

def safe_remote(path, must_exist=False):
    """【安全检查】拒绝路径及任意父目录符号链接，不自动重构目录。"""
    code = 'from pathlib import Path; import sys; p=Path(sys.argv[1]); ' \
           'assert str(p.resolve())==str(p), "远端路径解析到其他目录"; ' \
           'assert p.is_dir() or (not p.exists() and p.parent.is_dir()), "远端目录结构异常"; ' \
           'print("exists" if p.is_dir() else "missing")'
    state = remote_python(code, path)
    if must_exist and state != 'exists':
        raise ValueError(f'远端目录不存在：{path}')
    return state == 'exists'

def preflight():
    if ROOT != EXPECTED_LOCAL or ROOT.resolve() != ROOT:
        raise ValueError(f'只能在新项目运行：{EXPECTED_LOCAL}')
    if run([*SSH, HOST, 'whoami'], capture=True).stdout.strip() != 'czhu':
        raise ValueError('远端用户不是czhu')
    if (ROOT / '.rsyncignore').read_text().splitlines() != FILTERS:
        raise ValueError('.rsyncignore与安全过滤规则不一致，请先审查')
    verify_verl()
    return safe_remote(REMOTE)

def verify_verl(remote=False):
    """【版本保留】核对完整verl清单，不仅检查训练会调用的少数接口。"""
    expected = json.loads((ROOT / 'VERL_FULL_SHA256.json').read_text())
    code = '''from pathlib import Path
import hashlib,json,sys
r=Path(sys.argv[1]); result={}
for p in r.rglob('*'):
 if p.is_file() and not {'.git','__pycache__'}.intersection(p.relative_to(r).parts) and p.suffix not in ('.pyc','.pyo'):
  result[str(p.relative_to(r))]=hashlib.sha256(p.read_bytes()).hexdigest()
print(json.dumps(result))'''
    if remote:
        actual = json.loads(remote_python(code, REMOTE + '/verl'))
    else:
        actual = json.loads(run([sys.executable, '-c', code, str(ROOT / 'verl')], capture=True).stdout)
    if actual != expected:
        raise ValueError('完整verl文件集合或哈希不匹配；停止同步，不自动修复')

def rsync(source, target, filters, dry=False, extra=()):
    options = ['rsync', '-rlvc', '--blocking-io', '--protect-args', '--itemize-changes',
               '--safe-links', '-e', shlex.join(SSH)]
    if dry:
        options.append('--dry-run')
    for rule in filters:
        options += ['--filter', rule]
    run([*options, *extra, source, *([target] if target is not None else [])])

def push(apply=False):
    exists = preflight()
    # 【安全检查】服务器独有源码或类型冲突必须人工处理，不遗漏、不删除。
    if exists:
        local = json.loads(run([sys.executable, '-c', INVENTORY, str(ROOT)], capture=True).stdout)
        remote = json.loads(remote_python(INVENTORY, REMOTE))
        conflicts = [p for p in local.keys() & remote.keys() if local[p] != remote[p]]
        extra = sorted(remote.keys() - local.keys())
        if conflicts or extra:
            raise ValueError(f'目录类型冲突={conflicts}；服务器独有源码={extra}')
    else:
        # 即使第一次同步也检查本机源目录，拒绝未经审查的符号链接。
        run([sys.executable, '-c', INVENTORY, str(ROOT)], capture=True)
    backup = BACKUPS + '/' + stamp()
    # 【安全检查】备份根也不能通过符号链接写到旧项目或其他位置。
    backup_exists = safe_remote(BACKUPS)
    print(f'源码：{ROOT}/\n目标：{HOST}:{REMOTE}/\n模式：' + ('正式上传' if apply else '只读预览'), flush=True)
    if apply:
        if not backup_exists:
            remote_python('from pathlib import Path; import sys; Path(sys.argv[1]).mkdir()', BACKUPS)
        safe_remote(backup)
    if apply and not exists:
        remote_python('from pathlib import Path; import sys; Path(sys.argv[1]).mkdir()', REMOTE)
    # 【可恢复】仅覆盖文件做远端备份；没有任何删除参数。
    rsync(str(ROOT) + '/', HOST + ':' + REMOTE + '/', FILTERS, dry=not apply,
          extra=['--backup', '--backup-dir=' + backup])
    if apply:
        verify_verl(remote=True)
        print(f'上传完成，完整verl核验通过；覆盖备份：{backup}')

def stamp():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8]

def pull(name, apply=False, include_models=False):
    preflight()
    # 【安全检查】接受嵌套运行名，但拒绝绝对路径、..、空段和shell字符。
    import re
    if not name or any(not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', p)
                       or p in ('.', '..') for p in name.split('/')):
        raise ValueError('运行名只能包含安全的相对路径段，例如entropy_replay/stage2/none')
    source = REMOTE + '/outputs/' + name
    safe_remote(source, must_exist=True)
    snapshot = RESULTS / PurePosixPath(name) / stamp()
    if snapshot.resolve() != snapshot or snapshot.exists():
        raise ValueError('本机快照路径异常或已存在')
    filters = ['- .run.lock', '- *.tmp'] if include_models else LIGHT_FILTERS
    print(f'结果：{HOST}:{source}/\n新快照：{snapshot}/\n包含模型：{include_models}', flush=True)
    if apply:
        snapshot.mkdir(parents=True, exist_ok=False)
    elif not snapshot.parent.exists():
        # 不创建快照目录：只列出符合过滤规则的远端文件。
        rsync(HOST + ':' + source + '/', None, filters, dry=True, extra=['--list-only'])
        return
    rsync(HOST + ':' + source + '/', str(snapshot) + '/', filters, dry=not apply,
          extra=['--ignore-existing'])
    if apply:
        # 同一次回传后的只读checksum审计；运行中变化明确报告，不把快照当原子状态。
        options = ['rsync', '-rlcn', '--blocking-io', '--protect-args', '--itemize-changes',
                   '--safe-links', '-e', shlex.join(SSH)]
        for rule in filters:
            options += ['--filter', rule]
        changed = run([*options, HOST + ':' + source + '/', str(snapshot) + '/'], capture=True).stdout
        # 只读反向审计可检测下载后远端删除的文件，不实际上传任何结果。
        changed += run([*options, str(snapshot) + '/', HOST + ':' + source + '/'], capture=True).stdout
        if changed.strip():
            raise ValueError('回传期间远端结果有变化，快照已保留，请稍后重新回传：\n' + changed)
        print(f'结果快照已保存：{snapshot}；不代表W&B云端历史已自动导出。')

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['push', 'pull'])
    p.add_argument('run_name', nargs='?')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--apply', action='store_true', help='正式执行；不删除任何文件')
    mode.add_argument('--dry-run', action='store_true', help='只读预览（默认）')
    p.add_argument('--include-models', action='store_true', help='结果回传显式包含checkpoint/HF权重')
    a = p.parse_args(argv)
    if a.action == 'push':
        if a.run_name or a.include_models:
            p.error('上传源码不接受运行名或模型选项')
        push(a.apply)
    else:
        if not a.run_name:
            p.error('请指定要回传的运行相对路径')
        pull(a.run_name, a.apply, a.include_models)

if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as e:
        raise SystemExit(f'同步停止：{e}') from None
