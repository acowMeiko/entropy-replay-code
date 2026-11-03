"""CPU-only regression tests for interruption-safe sampling recovery."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import eval_five_checkpoint_sweep as core
import resume_five_checkpoint_sweep as resume


class Tokenizer:
    def decode(self, ids, **kwargs):
        return 'PROMPT'


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.directory = Path(self.tmp.name)
        self.request = ('gsm8k:0:0', 'gsm8k', 0, 0, [1, 2], '18', 42)
        self.raw = {'data_source': 'gsm8k', 'question_index': 0, 'sample_index': 0,
                    'seed': 42, 'truth': '18', 'prompt_tokens': 2, 'response_tokens': 4,
                    'text': 'PROMPT18', 'response': '18'}
        self.row = {'data_source': 'gsm8k', 'question_index': 0, 'sample_index': 0,
                    'sampling_seed': 42, 'input': 'PROMPT', 'output': '18',
                    'prompt_tokens': 2, 'response_tokens': 4, 'total_tokens': 6,
                    'correct': True, 'score': 1, 'judge_error': None,
                    'at_response_limit': False, 'finish_reason': 'stop'}

    def tearDown(self):
        self.tmp.cleanup()

    def put(self, name, rows):
        (self.directory/name).write_text(''.join(json.dumps(r)+'\n' for r in rows))

    def recover(self, grade=lambda t,g: ((1, True), None)):
        return core.recover_saved(self.directory, [self.request], Tokenizer(), grade)

    def test_raw_only_is_regraded_without_generation(self):
        self.put('raw_completions.jsonl', [self.raw])
        rows = self.recover()
        self.assertEqual(rows[self.request[0]], self.row)
        before = (self.directory/'trajectories.jsonl').read_bytes()
        self.recover(lambda *_: self.fail('Already scored answer was graded again'))
        self.assertEqual(before, (self.directory/'trajectories.jsonl').read_bytes())

    def test_scored_answer_not_recomputed(self):
        self.put('raw_completions.jsonl', [self.raw])
        self.put('trajectories.jsonl', [self.row])
        self.assertEqual(len(self.recover(lambda *_: self.fail('Recomputed'))), 1)

    def test_changed_seed_rejected(self):
        self.raw['seed'] = 43
        self.put('raw_completions.jsonl', [self.raw])
        with self.assertRaises(ValueError):
            self.recover()

    def test_changed_gold_rejected(self):
        self.raw['truth'] = '19'
        self.put('raw_completions.jsonl', [self.raw])
        with self.assertRaises(ValueError):
            self.recover()

    def test_duplicate_rejected(self):
        self.put('raw_completions.jsonl', [self.raw, self.raw])
        with self.assertRaises(ValueError):
            self.recover()

    def test_partial_json_fails_without_overwrite(self):
        p = self.directory/'raw_completions.jsonl'
        p.write_text('{"data_source":')
        before = p.read_bytes()
        with self.assertRaises(ValueError):
            self.recover()
        self.assertEqual(p.read_bytes(), before)

    def test_scoring_error_preserves_raw(self):
        self.put('raw_completions.jsonl', [self.raw])
        with self.assertRaises(ValueError):
            self.recover(lambda *_: ((None, False), 'timeout'))
        self.assertFalse((self.directory/'trajectories.jsonl').exists())

    def test_empty_resume(self):
        self.assertEqual(self.recover(), {})

    def test_only_four_gpus_scheduled(self):
        self.assertEqual(resume.GPUS, (0, 1, 2, 3))

    def test_pid_reuse_is_not_adopted(self):
        with patch.object(resume, 'process_identity', side_effect=[('R', '100'), ('R', '101')]):
            p = resume.Adopted(123)
            self.assertEqual(p.poll(), 0)

    def test_only_receipted_cache_can_be_removed(self):
        task = {'key': 'G1_s020', 'actor': '/training/actor'}
        cache = self.directory/'model_cache'/task['key']
        cache.mkdir(parents=True)
        (cache/'weights').write_text('temporary')
        with self.assertRaises(ValueError):
            resume.cleanup_completed_cache(self.directory, task)
        receipts = self.directory/'export_receipts'
        receipts.mkdir()
        (receipts/(task['key']+'.json')).write_text(json.dumps({'actor':task['actor']}))
        resume.cleanup_completed_cache(self.directory, task)
        self.assertFalse(cache.exists())

    def test_cache_symlink_never_deleted(self):
        outside = self.directory/'training'
        outside.mkdir()
        (outside/'weights').write_text('KEEP')
        cache = self.directory/'model_cache'/'G1_s020'
        cache.parent.mkdir()
        cache.symlink_to(outside, target_is_directory=True)
        with self.assertRaises(ValueError):
            resume.cleanup_completed_cache(self.directory, {'key':'G1_s020'})
        self.assertEqual((outside/'weights').read_text(), 'KEEP')


if __name__ == '__main__':
    unittest.main()
