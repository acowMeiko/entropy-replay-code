"""【CPU回归】冲突审计、完整采样复用、双组排队与20步checkpoint；不冒充GPU验收。"""
from __future__ import annotations
import contextlib
import copy
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from entropy_replay.fingerprint import digest, question_key, signed
from entropy_replay.pool_audit import catalogue_training_rows, check_training_membership, audit_rollout
from entropy_replay.buffer import build_pool, ReplayBuffer
from scripts import continue_entropy_replay as continuation
from scripts import run_entropy_edcr_suite as suite

ARROW = importlib.util.find_spec("pyarrow") is not None


def training_row(text, answer):
    return {"prompt": [{"role": "user", "content": text}], "reward_model": {"ground_truth": answer}}


class CatalogTests(unittest.TestCase):
    def test_identical_duplicates_are_not_conflicts(self):
        rows = [training_row("q", "2")] * 2
        catalog = catalogue_training_rows(rows)
        self.assertEqual(catalog.summary["rows"], 2)
        self.assertEqual(catalog.summary["unique_prompt_keys"], 1)
        self.assertFalse(catalog.conflicting_keys)

    def test_whitespace_normalization_and_raw_membership(self):
        rows = [training_row("q  x", "2"), training_row("q\nx", "2")]
        catalog = catalogue_training_rows(rows)
        self.assertEqual(catalog.summary["unique_prompt_keys"], 1)
        for number, row in enumerate(rows):
            check_training_membership({"question_id": f"row-{number}", "messages": row["prompt"],
                                       "ground_truth": "2"}, catalog)
        with self.assertRaisesRegex(ValueError, "raw prompt"):
            check_training_membership({"question_id": "legacy", "messages": training_row("q x", "2")["prompt"],
                                       "ground_truth": "2"}, catalog)

    def test_equivalent_looking_raw_answers_are_not_guessed(self):
        rows = [training_row("q", "907,200"), training_row("q", "907200")]
        catalog = catalogue_training_rows(rows)
        self.assertEqual(len(catalog.conflicting_keys), 1)
        self.assertEqual(catalog.conflicts[0]["variants"][0].keys(), {"ground_truth", "row_indices"})
        self.assertEqual(len(catalog.answer_hashes[question_key(rows[0]["prompt"])]), 2)

    def test_genuinely_different_labels_remain_conflicts(self):
        catalog = catalogue_training_rows([training_row("dice", "1/24"), training_row("dice", "1/36")])
        self.assertEqual(catalog.summary["rows_in_conflicting_groups"], 2)
        with self.assertRaisesRegex(ValueError, "absent"):
            check_training_membership({"question_id": "row-0", "messages": training_row("dice", "x")["prompt"],
                                       "ground_truth": "7/216"}, catalog)

    def test_original_row_id_cannot_be_swapped(self):
        rows = [training_row("q", "2"), training_row("q", "3")]
        catalog = catalogue_training_rows(rows)
        for identifier in ("row-1", "row--1", "row-9", "row-bad"):
            with self.subTest(identifier=identifier), self.assertRaises(ValueError):
                check_training_membership({"question_id": identifier, "messages": rows[0]["prompt"],
                                           "ground_truth": "2"}, catalog)

    def test_row_id_binds_exact_raw_prompt_not_another_duplicate(self):
        rows = [training_row("q  x", "2"), training_row("q x", "2")]
        catalog = catalogue_training_rows(rows)
        with self.assertRaisesRegex(ValueError, "row ID/answer mismatch"):
            check_training_membership({"question_id": "row-0", "messages": rows[1]["prompt"],
                                       "ground_truth": "2"}, catalog)

    def test_empty_training_rejected(self):
        with self.assertRaises(ValueError):
            catalogue_training_rows([])


class FakeTokenizer:
    def __len__(self):
        return 1000

    def decode(self, ids, skip_special_tokens):
        return "toy text"

    def get_vocab(self):
        return {str(i): i for i in range(1000)}


@unittest.skipUnless(ARROW, "Existing Arrow runtime required; never auto-installed")
class AuditPoolTests(unittest.TestCase):
    def setUp(self):
        from scripts.test_entropy_replay_core import toy_rollout, MODEL
        self.model = MODEL
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.raw = self.root / "raw"
        self.manifest = toy_rollout(self.raw)
        self.rows = [{"prompt": q["messages"], "reward_model": {"ground_truth": q["ground_truth"]}}
                     for q in self.manifest["selected_questions"]]

    def tearDown(self):
        self.temporary.cleanup()

    def catalog(self, conflict=True):
        rows = copy.deepcopy(self.rows)
        if conflict:
            rows.append({"prompt": rows[0]["prompt"], "reward_model": {"ground_truth": {"answer": "wrong"}}})
        return catalogue_training_rows(rows)

    def audit(self, catalog=None, **kwargs):
        return audit_rollout(self.raw, catalog or self.catalog(), "same-eval-data",
                             tokenizer=FakeTokenizer(), verifier=lambda row: True,
                             model_vocab_size=1000, **kwargs)

    def build(self, report=None, catalog=None):
        catalog = catalog or self.catalog()
        report = report or self.audit(catalog)
        output = self.root / "pool"
        result = build_pool(self.raw, output, self.model, "same-eval-data", catalog.answer_hashes,
            verifier=lambda row: True, excluded_question_keys=catalog.conflicting_keys, data_audit=report,
            registered_token_ids=frozenset(range(1000)), model_vocab_size=1000)
        return output, result

    def test_conflicts_excluded_and_other_correct_trajectories_preserved(self):
        report = self.audit()
        self.assertEqual(report["raw_counters"]["total"], 16)
        self.assertEqual(report["pool_counters"]["conflicting_training_ground_truth"], 8)
        self.assertEqual(report["pool_counters"]["accepted"], 1)
        self.assertEqual(report["pool_counters"]["duplicate"], 7)
        self.assertTrue(all(isinstance(k, str) for k in report["candidate_count_distribution"]))
        output, result = self.build(report)
        self.assertEqual(result["counters"]["total"], 16)
        buffer = ReplayBuffer(output, self.model, "same-eval-data")
        try:
            self.assertFalse(set(buffer.index) & self.catalog().conflicting_keys)
            self.assertEqual(len(buffer.draw("short_correct", 8, 1, 0, 0)), 8)
        finally:
            buffer.close()

    def test_conflict_not_in_selected_questions_does_not_abort_build(self):
        rows = self.rows + [training_row("unselected", "1"), training_row("unselected", "2")]
        catalog = catalogue_training_rows(rows)
        report = self.audit(catalog)
        self.assertEqual(report["selected_conflicting_keys"], 0)
        self.assertEqual(report["pool_counters"]["accepted"], 3)
        self.build(report, catalog)

    def test_ambiguous_answers_cannot_be_enabled_as_multi_reference(self):
        with self.assertRaisesRegex(ValueError, "explicit exclusion"):
            build_pool(self.raw, self.root / "pool", self.model, "same-eval-data", self.catalog().answer_hashes)

    def test_wrong_training_file_hash_rejected(self):
        with self.assertRaisesRegex(ValueError, "different training file"):
            audit_rollout(self.raw, self.catalog(), "different")

    def test_unaudited_tokens_cannot_publish_a_verified_pool(self):
        report = audit_rollout(self.raw, self.catalog(), "same-eval-data")
        with self.assertRaisesRegex(ValueError, "audit identity/verification"):
            self.build(report)

    def test_token_text_mismatch_stops_full_audit(self):
        class Wrong(FakeTokenizer):
            def decode(self, *args, **kwargs):
                return "different"
        with self.assertRaisesRegex(ValueError, "tokens and scoring"):
            audit_rollout(self.raw, self.catalog(), "same-eval-data", tokenizer=Wrong())

    def test_tokenizer_vocabulary_size_is_queried_once(self):
        class Counted(FakeTokenizer):
            calls = 0
            def __len__(self):
                self.calls += 1
                return super().__len__()
        tokenizer = Counted()
        audit_rollout(self.raw, self.catalog(), "same-eval-data", tokenizer=tokenizer)
        self.assertEqual(tokenizer.calls, 1)

    def test_model_valid_unregistered_tokens_are_excluded_not_marked_out_of_bounds(self):
        class Sparse(FakeTokenizer):
            def get_vocab(self):
                return {"prompt": 10, "first": 11, "second": 12, "eos": 99}
        report = audit_rollout(self.raw, self.catalog(False), "same-eval-data",
            tokenizer=Sparse(), verifier=lambda row: True, model_vocab_size=1000)
        self.assertEqual(report["pool_counters"]["unregistered_token_id"], 8)
        self.assertEqual(report["pool_counters"]["accepted"], 2)

    def test_true_model_vocabulary_overflow_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "model vocabulary"):
            audit_rollout(self.raw, self.catalog(), "same-eval-data",
                tokenizer=FakeTokenizer(), model_vocab_size=99)

    def test_data_audit_file_tamper_rejected(self):
        output, _ = self.build()
        (output / "data_audit.json").write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "data_audit.json"):
            ReplayBuffer(output)

    def test_audit_counts_cannot_disagree_with_build(self):
        report = self.audit()
        report["pool_counters"]["accepted"] += 1
        report = signed({k: v for k, v in report.items() if k != "fingerprint"})
        with self.assertRaisesRegex(ValueError, "differs from the full data audit"):
            self.build(report)
        self.assertFalse((self.root / "pool/manifest.json").exists())

    def test_source_mutation_during_audit_is_rejected(self):
        changed = False
        def mutate(row):
            nonlocal changed
            if not changed:
                path = self.raw / "batches/batch_00000_sample_00.jsonl"
                path.write_text(path.read_text()+"\n", encoding="utf-8")
                changed = True
            return True
        with self.assertRaisesRegex(ValueError, "changed during"):
            audit_rollout(self.raw, self.catalog(), "same-eval-data", verifier=mutate)


class ContinuationTests(unittest.TestCase):
    def arguments(self, *extra):
        return ["--source-run", str(ROOT / "outputs/entropy_replay/old_pool"),
                "--train-file", "/data/train", "--val-file", "/data/val",
                "--run-dir", str(ROOT / "outputs/entropy_replay/recovery_test"), *extra]

    def test_default_plan_only_g1_g2_and_no_repeated_sampling(self):
        args = continuation.parser().parse_args(self.arguments())
        tasks = continuation.plan(args)
        self.assertEqual([t["name"] for t in tasks], ["build_pool", "acceptance", "pilot100"])
        self.assertIn("exclude", tasks[0]["command"])
        for task in tasks[1:]:
            cmd = task["command"]
            offset = cmd.index("--groups")
            self.assertEqual(cmd[offset+1:offset+3], ["G1", "G2"])
        self.assertNotIn("pre_rollout_diagnostics.py", json.dumps(tasks))
        self.assertNotIn("random_correct", json.dumps(tasks))

    def test_only_pool_option_never_schedules_training(self):
        args = continuation.parser().parse_args(self.arguments("--stop-after", "pool"))
        self.assertEqual([t["name"] for t in continuation.plan(args)], ["build_pool"])

    def test_two_step_option_does_not_schedule_a_pilot(self):
        args = continuation.parser().parse_args(self.arguments("--steps", "2"))
        self.assertEqual([t["name"] for t in continuation.plan(args)], ["build_pool", "acceptance"])

    def test_formal_plan_preserves_review_and_two_groups(self):
        args = continuation.parser().parse_args(self.arguments("--steps", "400", "--pilot-review", "/review.json"))
        task = continuation.plan(args)[-1]
        self.assertEqual(task["name"], "formal400")
        self.assertIn("--pilot-review", task["command"])

    def test_nested_old_directory_is_not_an_output_target(self):
        args = continuation.parser().parse_args(self.arguments())
        args.run_dir = str(Path(args.source_run) / "new")
        with self.assertRaisesRegex(ValueError, "separate"):
            continuation.paths(args)

    def test_long_ray_path_is_rejected(self):
        args = continuation.parser().parse_args(self.arguments("--runtime-tmp", "/home/czhu/workplace/runtime-tmp/entropy-replay"))
        with self.assertRaisesRegex(ValueError, "short absolute"):
            continuation.paths(args)

    def test_dry_run_has_no_input_loading_or_writes(self):
        with patch.object(continuation, "inspect_source", side_effect=AssertionError("input loading")), \
             patch.object(continuation.subprocess, "run", side_effect=AssertionError("subprocess")), \
             patch.object(Path, "mkdir", side_effect=AssertionError("write")), \
             contextlib.redirect_stdout(io.StringIO()):
            continuation.main(self.arguments())

    def test_preflight_never_creates_output_or_launches_training(self):
        audit = {"raw_counters": {"total": 16384}, "selected_conflicting_keys": 27}
        with patch.object(continuation, "inspect_source", return_value=({}, audit)), \
             patch.object(continuation.subprocess, "run", side_effect=AssertionError("subprocess")), \
             patch.object(Path, "mkdir", side_effect=AssertionError("write")), \
             contextlib.redirect_stdout(io.StringIO()):
            continuation.main(self.arguments("--preflight"))

    def test_unapproved400_fails_before_inspecting_or_writing(self):
        with patch.object(continuation, "inspect_source", side_effect=AssertionError("input loading")):
            with self.assertRaisesRegex(ValueError, "pilot review"):
                continuation.main(self.arguments("--execute", "--steps", "400"))

    def test_both_normal_training_commands_save_every20_steps(self):
        for steps in (100, 400):
            args = suite.parser().parse_args(["--stage1-model", "same", "--train-file", "train",
                "--val-file", "val", "--pool-dir", "pool", "--run-dir", "/queue", "--steps", str(steps)])
            self.assertEqual(args.groups, ["G1", "G2"])
            for group in args.groups:
                cmd = suite.command(args, group)
                self.assertEqual(cmd[cmd.index("--save-freq")+1], "20")
                self.assertEqual(cmd[cmd.index("--stage1-model")+1], "same")

    @unittest.skipUnless(os.name == "posix", "Linux advisory lock test")
    def test_failed_g1_does_not_start_g2(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            flags = ["--stage1-model", "same", "--train-file", "train", "--val-file", "val",
                "--pool-dir", "pool", "--run-dir", str(root / "outputs/entropy_replay/queue"), "--execute"]
            calls = []
            def fail(cmd, **kwargs):
                calls.append(cmd)
                if "--preflight" not in cmd:
                    raise subprocess.CalledProcessError(1, cmd)
            with patch.object(suite, "ROOT", root), patch.object(suite, "experiment_sources", return_value={}), \
                 patch.object(suite, "model_identity", return_value={}), patch.object(suite, "file_sha256", return_value="h"), \
                 patch.object(suite, "read_signed", return_value={"fingerprint": "pool"}), \
                 patch.object(suite.subprocess, "run", side_effect=fail):
                with self.assertRaises(subprocess.CalledProcessError):
                    suite.main(flags)
            self.assertEqual(len(calls), 2)
            self.assertTrue(all("entropy_direction" not in cmd for cmd in calls))


if __name__ == "__main__":
    unittest.main(verbosity=2)
