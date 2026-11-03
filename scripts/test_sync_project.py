"""【本轮新增】用本机临时目录模拟服务器；不连接真实SSH，不启动训练。"""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('sync_project', Path(__file__).with_name('sync_project.py'))
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)

class SyncTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.local = root / 'local'; self.remote = root / 'remote'
        self.local.mkdir(); (self.local / 'verl/docs').mkdir(parents=True)
        (self.local / 'verl/docs/reference.log').write_text('bundled source')
        (self.local / 'code.py').write_text('new')
        import hashlib
        manifest = {'docs/reference.log': hashlib.sha256(b'bundled source').hexdigest()}
        (self.local / 'VERL_FULL_SHA256.json').write_text(json.dumps(manifest))
        (self.local / '.rsyncignore').write_text('\n'.join(S.FILTERS)+'\n')
        self.calls = []
        self.stack = []
        for key, value in {'ROOT':self.local,'EXPECTED_LOCAL':self.local,'REMOTE':str(self.remote),
                           'RESULTS':root/'results','BACKUPS':str(root/'backups')}.items():
            p = patch.object(S,key,value); p.start(); self.stack.append(p)
        self.real_run = S.run
        def remote_python(code, *args):
            return subprocess.check_output([sys.executable,'-c',code,*map(str,args)], text=True).strip()
        p=patch.object(S,'remote_python',remote_python); p.start(); self.stack.append(p)
        def fake_run(args,capture=False):
            self.calls.append(list(args))
            if args[0] == 'rsync':
                mapped=[]; i=0
                while i < len(args):
                    if args[i]=='-e': i+=2; continue
                    mapped.append(args[i].removeprefix(S.HOST+':')); i+=1
                return self.real_run(mapped,capture)
            if args[-1]=='whoami':
                return subprocess.CompletedProcess(args,0,stdout='czhu\n')
            return self.real_run(args,capture)
        p=patch.object(S,'run',fake_run); p.start(); self.stack.append(p)
    def tearDown(self):
        for p in reversed(self.stack): p.stop()
        self.temp.cleanup()
    def setup_remote(self):
        S.push(True)
        self.calls.clear()
    def setup_results(self):
        self.setup_remote()
        self.result=self.remote/'outputs/entropy_replay/run/none'
        (self.result/'global_step_50/actor').mkdir(parents=True)
        (self.result/'summary.json').write_text('{}')
        (self.result/'global_step_50/actor/model.pt').write_text('weights')
        (self.result/'actor_hf').mkdir()
        (self.result/'actor_hf/model.safetensors').write_text('weights')
    def test_first_dry_run_no_directory(self):
        S.push(False); self.assertFalse(self.remote.exists())
    def test_first_apply_complete_verl(self):
        S.push(True); S.verify_verl(remote=True)
        self.assertTrue((self.remote/'verl/docs/reference.log').exists())
        self.assertTrue(all('--delete' not in x for c in self.calls for x in c))
    def test_overwrite_backed_up_no_delete(self):
        self.setup_remote(); (self.remote/'code.py').write_text('old')
        (self.remote/'outputs').mkdir(); (self.remote/'outputs/result').write_text('keep')
        S.push(True)
        self.assertEqual((self.remote/'code.py').read_text(),'new')
        saved=list(Path(S.BACKUPS).rglob('code.py'))
        self.assertTrue(any(p.read_text()=='old' for p in saved))
        self.assertEqual((self.remote/'outputs/result').read_text(),'keep')
    def test_remote_only_refused(self):
        self.setup_remote(); (self.remote/'important.py').write_text('keep')
        with self.assertRaises(ValueError): S.push(True)
    def test_confirmed_eval_artifacts_ignored_without_delete(self):
        self.setup_remote()
        result = self.remote/'checkpoint_eval_50/results/wandb'
        result.mkdir(parents=True)
        (result/'run-1').mkdir()
        (result/'latest-run').symlink_to('run-1', target_is_directory=True)
        (result/'score.json').write_text('{"keep": true}')
        (self.local/'checkpoint_eval_50').mkdir()
        (self.local/'checkpoint_eval_50/private.json').write_text('local-only')
        (self.local/'checkpoint_eval_50/run.sh').write_text('#!/bin/sh\n')
        (self.local/'checkpoint_eval_50/evaluate.py').write_text('print("source")\n')
        S.push(False); S.push(True)
        self.assertTrue((result/'latest-run').is_symlink())
        self.assertEqual((result/'score.json').read_text(), '{"keep": true}')
        self.assertFalse((self.remote/'checkpoint_eval_50/private.json').exists())
        self.assertTrue((self.remote/'checkpoint_eval_50/run.sh').is_file())
        self.assertTrue((self.remote/'checkpoint_eval_50/evaluate.py').is_file())
    def test_similarly_named_source_not_excluded(self):
        self.setup_remote()
        (self.remote/'checkpoint_eval_50.py').write_text('server source')
        with self.assertRaises(ValueError): S.push(False)
    def test_eval_filter_never_trims_verl(self):
        import hashlib
        extra = self.local/'verl/checkpoint_eval_50/source.py'
        extra.parent.mkdir()
        extra.write_text('bundled source')
        manifest_path = self.local/'VERL_FULL_SHA256.json'
        manifest = json.loads(manifest_path.read_text())
        manifest['checkpoint_eval_50/source.py'] = hashlib.sha256(extra.read_bytes()).hexdigest()
        manifest_path.write_text(json.dumps(manifest))
        S.push(True)
        self.assertEqual((self.remote/'verl/checkpoint_eval_50/source.py').read_text(), 'bundled source')
    def test_type_conflict_refused(self):
        self.setup_remote(); (self.remote/'code.py').unlink(); (self.remote/'code.py').mkdir()
        with self.assertRaises(ValueError): S.push(True)
    def test_light_nested_pull(self):
        self.setup_results(); S.pull('entropy_replay/run/none',True)
        snapshots=list(S.RESULTS.rglob('summary.json')); self.assertEqual(len(snapshots),1)
        self.assertFalse(list(S.RESULTS.rglob('model.pt')))
        self.assertFalse(list(S.RESULTS.rglob('model.safetensors')))
    def test_models_explicit(self):
        self.setup_results(); S.pull('entropy_replay/run/none',True,True)
        self.assertEqual(len(list(S.RESULTS.rglob('model.pt'))),1)
    def test_pull_dry_run_no_snapshot(self):
        self.setup_results(); S.pull('entropy_replay/run/none',False)
        self.assertFalse(S.RESULTS.exists())
    def test_remote_removal_during_pull_detected(self):
        self.setup_results()
        current=S.run; removed=False
        def changing_run(args,capture=False):
            nonlocal removed
            if args[0]=='rsync' and '-rlcn' in args and not removed:
                (self.result/'summary.json').unlink(); removed=True
            return current(args,capture)
        with patch.object(S,'run',changing_run):
            with self.assertRaises(ValueError): S.pull('entropy_replay/run/none',True)
        self.assertEqual(len(list(S.RESULTS.rglob('summary.json'))),1)
    def test_traversal_refused(self):
        self.setup_remote()
        for name in ('../old','/absolute','a//b','a/../../b','a;echo','a/..'):
            with self.assertRaises(ValueError): S.pull(name)
    def test_symlink_remote_refused(self):
        self.remote.symlink_to(self.local,target_is_directory=True)
        with self.assertRaises(subprocess.CalledProcessError): S.push(True)
    def test_full_verl_mismatch_refused(self):
        (self.local/'verl/missing.py').write_text('unexpected')
        with self.assertRaises(ValueError): S.push(True)
    def test_backup_symlink_refused(self):
        Path(S.BACKUPS).symlink_to(self.local,target_is_directory=True)
        with self.assertRaises(subprocess.CalledProcessError): S.push(True)
        self.assertFalse(self.remote.exists())
    def test_data_credentials_excluded(self):
        for folder in ('data','outputs','models'):
            (self.local/folder).mkdir(); (self.local/folder/'x').write_text('private')
        (self.local/'.env').write_text('secret')
        (self.local/'model.bin').write_text('weights')
        S.push(True)
        self.assertFalse((self.remote/'data').exists())
        self.assertFalse((self.remote/'.env').exists())
        self.assertFalse((self.remote/'model.bin').exists())

if __name__=='__main__': unittest.main()
