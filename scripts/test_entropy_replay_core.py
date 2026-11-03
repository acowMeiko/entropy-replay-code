"""CPU contract tests. These do not claim real verl/FSDP/Ray GPU equivalence."""
from __future__ import annotations
import copy
import importlib.util
import json
import math
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from entropy_replay.buffer import (ReplayBuffer, build_pool, choose_candidates,
                                   eligibility_reason, iter_rollout_rows, validate_rollout_manifest)
from entropy_replay.config import profile_overrides, validate_args
from entropy_replay.evaluation import (compare_evaluations, freeze_probe, load_evaluation,
                                       summarize, verify_evaluation_protocol)
from entropy_replay.fingerprint import digest, question_key, signed, write_json_new
from entropy_replay.train import claim_run, parser

MODEL = {"model_metadata_sha256": {"config.json": "config-hash", "tokenizer.json": "tokenizer-hash"},
         "weight_file_sha256": [{"name": "model.safetensors", "size": 3, "sha256": "weight-hash"}]}


def toy_rollout(directory, seed=1, samples=8, accuracy=None):
    directory = Path(directory)
    directory.mkdir()
    (directory / "batches").mkdir()
    questions = [{"question_id": q, "messages": [{"role": "user", "content": f"question {q}"}],
                  "ground_truth": {"answer": str(q)}} for q in (0, 1)]
    identity = {"schema_version": 1, "parameters": {
        "num_questions": 2, "samples_per_question": samples, "batch_size": 2,
        "seed": seed, "prompt_length": 1024, "response_length": 8192,
        "temperature": 1.0, "top_p": 1.0, "top_k": -1},
        "selected_questions": questions, "data_sha256": "same-eval-data",
        "eos_token_ids": [99], "pad_token_id": 0,
        "source_sha256": {path: "grader-hash" for path in (
            "deepscaler/rewards/l2s_reward.py", "deepscaler/rewards/math_utils/utils.py",
            "deepscaler/rewards/reward_types.py")}, **MODEL}
    manifest = {**identity, "fingerprint": digest(identity), "created_utc": "toy", "notes": []}
    write_json_new(directory / "manifest.json", manifest)
    for sample in range(samples):
        rows = []
        for question in questions:
            q = question["question_id"]
            tokens = [11, 99] if sample % 2 == 0 else [12] * 7 + [99]
            if q == 1:
                tokens = [13, 14, 99]
            correct = True if accuracy is None else sample < accuracy[q]
            rows.append({
                **question, "fingerprint": manifest["fingerprint"], "sample_id": sample,
                "batch_id": 0, "prompt_token_ids": [10], "prompt_length": 1,
                "response_token_ids": tokens, "response_length": len(tokens),
                "judge_error": None, "is_correct": correct,
                "raw_score": 1.0 if correct else -1.0, "format_valid": True,
                "observed_eos": True, "at_response_limit": False,
                "possibly_truncated": False, "prompt_truncated": False,
                "scoring_text": "toy text", "sampling_seed": seed + sample,
                "data_source": "toy"})
        path = directory / "batches" / f"batch_00000_sample_{sample:02d}.jsonl"
        with path.open("x", encoding="utf-8") as out:
            for row in rows:
                out.write(json.dumps(row) + "\n")
    return manifest


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.index = {str(q): [{"length": n, "response_hash": str(n)}
                              for n in (2, 5, 8, 12)] for q in range(7)}

    def test_same_questions_different_selectors(self):
        a = choose_candidates(self.index, "random_correct", 80, 123, 4, 2)
        b = choose_candidates(self.index, "short_correct", 80, 123, 4, 2)
        self.assertEqual([q for q, _ in a], [q for q, _ in b])
        self.assertTrue(all(r["length"] == 2 for _, r in b))
        self.assertTrue(any(r["length"] > 2 for _, r in a))

    def test_restore_is_stateless(self):
        a = choose_candidates(self.index, "short_correct", 8, 11, 5, 0)
        choose_candidates(self.index, "random_correct", 8, 11, 4, 3)
        self.assertEqual(a, choose_candidates(self.index, "short_correct", 8, 11, 5, 0))

    def test_single_candidate_identical(self):
        index = {"q": [{"length": 3, "response_hash": "same"}]}
        self.assertEqual(choose_candidates(index, "random_correct", 8, 1, 0, 0),
                         choose_candidates(index, "short_correct", 8, 1, 0, 0))

    def test_empty_pool_rejected(self):
        with self.assertRaises(ValueError):
            choose_candidates({}, "short_correct", 8, 1, 0, 0)

    def test_invalid_fraction_rejected(self):
        with self.assertRaises(ValueError):
            choose_candidates(self.index, "short_correct", 8, 1, 0, 0, 0)


class PoolTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.rollout = self.root / "rollout"
        self.manifest = toy_rollout(self.rollout)
        self.pool = self.root / "pool"

    def tearDown(self):
        self.temp.cleanup()

    def build(self, **kwargs):
        return build_pool(self.rollout, self.pool, MODEL, "train", {
            question_key(q["messages"]): digest(q["ground_truth"])
            for q in self.manifest["selected_questions"]}, verifier=lambda row: True, **kwargs)

    def test_filter_dedup_index_and_short_draw(self):
        meta = self.build()
        self.assertEqual(meta["counters"]["accepted"], 3)
        self.assertEqual(meta["num_questions"], 2)
        self.assertTrue(meta["labels_reverified"])
        pool = ReplayBuffer(self.pool, MODEL, "train")
        rows = pool.draw("short_correct", 20, 1, 0, 0)
        self.assertTrue(all(r["response_length"] in (2, 3) for r in rows))
        self.assertIn("ground_truth_json", rows[0])
        pool.close()

    def test_missing_shard_rejected(self):
        (self.rollout / "batches/batch_00000_sample_07.jsonl").unlink()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            list(iter_rollout_rows(self.rollout, self.manifest))

    def test_extra_shard_rejected(self):
        (self.rollout / "batches/extra.jsonl").write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            list(iter_rollout_rows(self.rollout, self.manifest))

    def test_wrong_model_rejected(self):
        wrong = copy.deepcopy(MODEL)
        wrong["model_metadata_sha256"]["config.json"] = "other"
        with self.assertRaisesRegex(ValueError, "stage-one"):
            build_pool(self.rollout, self.pool, wrong, "train", set())

    def test_changed_pool_file_rejected(self):
        self.build()
        (self.pool / "index.json").write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "changed"):
            ReplayBuffer(self.pool)

    def test_wrong_train_rejected(self):
        self.build()
        with self.assertRaisesRegex(ValueError, "training data"):
            ReplayBuffer(self.pool, MODEL, "different")

    def test_missing_manifest_rejected(self):
        self.pool.mkdir()
        with self.assertRaises(FileNotFoundError):
            ReplayBuffer(self.pool)

    def test_ground_truth_mismatch_rejected(self):
        with self.assertRaisesRegex(ValueError, "ground truth"):
            build_pool(self.rollout, self.pool, MODEL, "train",
                       {question_key(q["messages"]): "wrong" for q in self.manifest["selected_questions"]})

    def test_reject_incomplete_or_nonfinite_label(self):
        row = next(iter_rollout_rows(self.rollout, self.manifest))
        for change in ({"at_response_limit": True}, {"observed_eos": False},
                       {"prompt_truncated": True}, {"raw_score": math.nan},
                       {"format_valid": False}, {"judge_error": "error"}):
            self.assertIsNotNone(eligibility_reason({**row, **change}, self.manifest))

    def test_corrupt_source_manifest_rejected(self):
        self.build()
        (self.pool / "source_rollout_manifest.json").write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "changed"):
            ReplayBuffer(self.pool)


class LossTests(unittest.TestCase):
    def test_sequence_not_global_token_average(self):
        import torch
        from entropy_replay.losses import response_nll
        logp = torch.tensor([[-1., float("nan")], [-2., -4.]], requires_grad=True)
        mask = torch.tensor([[1, 0], [1, 1]])
        loss = response_nll(logp, mask)
        self.assertAlmostEqual(loss.item(), 2)
        loss.backward()
        self.assertEqual(logp.grad[0, 1].item(), 0)

    def test_empty_response_rejected(self):
        import torch
        from entropy_replay.losses import response_nll
        with self.assertRaises(ValueError):
            response_nll(torch.zeros(1, 2), torch.zeros(1, 2))

    def test_nonfinite_valid_response_rejected(self):
        import torch
        from entropy_replay.losses import response_nll
        with self.assertRaises(ValueError):
            response_nll(torch.tensor([[float("inf")]]), torch.ones(1, 1))

    def test_left_prompt_padding_eos_and_pad_id_target(self):
        from entropy_replay.losses import replay_microbatch
        rows = [{"prompt_token_ids": [10], "response_token_ids": [0, 99]},
                {"prompt_token_ids": [10, 11], "response_token_ids": [99]}]
        data = replay_microbatch(rows, 0, "cpu")
        self.assertEqual(data["attention_mask"].tolist(), [[0, 1, 1, 1], [1, 1, 1, 0]])
        self.assertEqual(data["response_mask"].tolist(), [[True, True], [True, False]])
        self.assertEqual(data["position_ids"].tolist(), [[0, 0, 1, 2], [0, 1, 2, 2]])


class UpdateTests(unittest.TestCase):
    def test_auxiliary_gradient_same_step(self):
        import torch
        dummy = types.ModuleType("verl.workers.actor.dp_actor")
        dummy.DataParallelPPOActor = object
        with patch.dict(sys.modules, {"verl.workers.actor.dp_actor": dummy}):
            spec = importlib.util.spec_from_file_location("entropy_replay._actor_test", ROOT / "entropy_replay/actor.py")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)

        class Base:
            device_name = "cpu"
            def __init__(self):
                self.w = torch.nn.Parameter(torch.tensor(0.5))
                self.actor_optimizer = torch.optim.SGD([self.w], lr=0.1)
                self.steps = 0
            def update_policy(self, data):
                self.actor_optimizer.zero_grad()
                ((self.w-3)**2).backward()
                self._optimizer_step()
                self.actor_optimizer.zero_grad()
                return {"actor/pg_loss": [1.0]}
            def _optimizer_step(self):
                self.steps += 1
                torch.nn.utils.clip_grad_norm_([self.w], 10)
                self.actor_optimizer.step()
                return torch.tensor(1.0)
            def _forward_micro_batch(self, data, temperature, calculate_entropy):
                return None, -torch.nn.functional.softplus(self.w).expand_as(data["responses"])

        class Actor(module.ReplayUpdateMixin, Base):
            pass

        class Buffer:
            manifest = {"pad_token_id": 0}
            def draw(self, *args):
                return [{"question_key": "q", "response_hash": "h", "response_length": 2,
                         "prompt_token_ids": [10], "response_token_ids": [11, 99]}] * 8

        actor = Actor()
        actor.configure_replay(Buffer(), {"mode": "short_correct", "alpha": .05, "count": 8,
                                         "seed": 1, "short_fraction": .25}, lambda: 0)
        metrics = actor.update_policy(None)
        expected = .5 - .1 * (-5 + .05 * torch.sigmoid(torch.tensor(.5)).item())
        self.assertAlmostEqual(actor.w.item(), expected, places=6)
        self.assertEqual(actor.steps, 1)
        self.assertEqual(metrics["replay/count"], [8])
        self.assertFalse(actor._replay_active)


class ConfigTests(unittest.TestCase):
    def test_evaluation_protocol_rejects_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            reference = toy_rollout(Path(tmp) / "ref")
            for kind in ("grader", "tokenizer", "budget", "missing"):
                changed = copy.deepcopy(reference)
                if kind == "grader":
                    changed["source_sha256"]["deepscaler/rewards/l2s_reward.py"] = "changed"
                elif kind == "tokenizer":
                    changed["model_metadata_sha256"]["tokenizer.json"] = "changed"
                elif kind == "budget":
                    changed["parameters"]["response_length"] = 16384
                else:
                    changed.pop("source_sha256")
                with self.subTest(kind=kind), self.assertRaises(ValueError):
                    verify_evaluation_protocol(changed, reference, independent_seed=True)
            changed = copy.deepcopy(reference)
            changed["parameters"]["seed"] += 1
            verify_evaluation_protocol(changed, reference, independent_seed=True)
            with self.assertRaises(ValueError):
                verify_evaluation_protocol(changed, reference)

    def args(self, **updates):
        args = parser().parse_args(["--stage1-model", "model", "--train-file", "train.parquet",
                                    "--run-dir", "out", "--mode", "short_correct",
                                    "--pool-dir", "pool"])
        for k, v in updates.items():
            setattr(args, k, v)
        return args

    def test_zero_weight_does_not_require_pool(self):
        validate_args(self.args(alpha=0, pool_dir=None))

    def test_nonzero_requires_pool(self):
        with self.assertRaises(ValueError):
            validate_args(self.args(pool_dir=None))

    def test_stage_one_forbids_replay(self):
        with self.assertRaises(ValueError):
            validate_args(self.args(phase="stage1", model_path="base"))

    def test_profile_keeps_original_optimizer_and_group(self):
        values = profile_overrides(self.args(), "model")
        self.assertIn("actor_rollout_ref.actor.ppo_mini_batch_size=16", values)
        self.assertIn("actor_rollout_ref.actor.optim.lr=1e-06", values)
        self.assertIn("actor_rollout_ref.rollout.n=4", values)
        self.assertIn("actor_rollout_ref.actor.ulysses_sequence_parallel_size=4", values)
        self.assertIn("actor_rollout_ref.actor.fsdp_config.fsdp_size=4", values)

    def test_claim_fresh_and_resume_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "run"
            value = signed({"resolved_config": {"trainer": {"resume_mode": "disable"}},
                            "external_and_grading_source_sha256": {"actor.py": "a"}})
            claim_run(run, copy.deepcopy(value), False)
            with self.assertRaises(ValueError):
                claim_run(run, copy.deepcopy(value), False)
            (run / "latest_checkpointed_iteration.txt").write_text("50")
            resume = copy.deepcopy(value)
            resume["resolved_config"]["trainer"]["resume_mode"] = "auto"
            claim_run(run, resume, True)
            changed = copy.deepcopy(value)
            changed["external_and_grading_source_sha256"]["actor.py"] = "b"
            with self.assertRaisesRegex(ValueError, "differs"):
                claim_run(run, changed, True)


class EvaluationTests(unittest.TestCase):
    def test_fixed_categories_and_budget_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            toy_rollout(root / "screen", accuracy={0: 8, 1: 0})
            _, groups = load_evaluation(root / "screen")
            probe = freeze_probe(groups)
            self.assertEqual(sorted(probe["categories"].values()), ["stable", "unresolved"])
            metrics = summarize(groups, probe["budgets"])
            self.assertEqual(metrics["accuracy"], .5)
            self.assertEqual(metrics["pass_at_k_observed"], .5)
            self.assertEqual(metrics["budget_correct_rate"], .5)
            self.assertEqual(metrics["best_single_round_accuracy"], .5)
            self.assertEqual(metrics["best_single_round_correct"], 1)
            self.assertEqual(metrics["best_single_rounds"], list(range(1, 9)))
            self.assertEqual([row["accuracy"] for row in metrics["single_rounds"]], [.5] * 8)

    def test_best_single_round_is_separate_from_mean_pass_at_1(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            toy_rollout(root / "eval", accuracy={0: 2, 1: 1})
            _, groups = load_evaluation(root / "eval")
            metrics = summarize(groups)
            self.assertEqual(metrics["accuracy"], 3 / 16)
            self.assertEqual(metrics["pass_at_k_observed"], 1.0)
            self.assertEqual(metrics["best_single_round_accuracy"], 1.0)
            self.assertEqual(metrics["best_single_round_correct"], 2)
            self.assertEqual(metrics["best_single_rounds"], [1])
            self.assertEqual([row["correct"] for row in metrics["single_rounds"]],
                             [2, 1, 0, 0, 0, 0, 0, 0])

    def test_compare_rejects_nonindependent_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            toy_rollout(root / "screen", seed=1)
            toy_rollout(root / "ref", seed=1)
            with self.assertRaisesRegex(ValueError, "independent"):
                compare_evaluations(root / "screen", root / "ref", {})

    def test_compare_paired_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            toy_rollout(root / "screen", seed=1, accuracy={0: 8, 1: 0})
            toy_rollout(root / "ref", seed=2, accuracy={0: 8, 1: 0})
            toy_rollout(root / "new", seed=2, accuracy={0: 8, 1: 4})
            result = compare_evaluations(root / "screen", root / "ref", {"short": root / "new"})
            self.assertEqual(result["reports"]["short"]["paired_accuracy_change_from_stage1"], .25)


@unittest.skip("历史划分脚本不属于当前完整DeepScaleR协议；不复制已废弃训练入口")
class SplitTests(unittest.TestCase):
    def test_no_test_or_diagnostic_questions_in_training(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        spec = importlib.util.spec_from_file_location("_prepare_test", ROOT / "scripts/prepare_entropy_replay_data.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [{"prompt": [{"role": "user", "content": f"q{i}"}],
                     "reward_model": {"ground_truth": {"answer": str(i)}}, "data_source": "toy"}
                    for i in range(10)]
            pq.write_table(pa.Table.from_pylist(rows), root / "source.parquet")
            pq.write_table(pa.Table.from_pylist(rows[:1]), root / "test.parquet")
            result = module.prepare(root / "source.parquet", root / "data", 2, 3, 42,
                                    [root / "test.parquet"])
            train = pq.read_table(root / "data/train.parquet").to_pylist()
            diag = pq.read_table(root / "data/diagnostic.parquet").to_pylist()
            train_keys = {question_key(r["prompt"]) for r in train}
            self.assertFalse(train_keys & {question_key(r["prompt"]) for r in diag})
            self.assertNotIn(question_key(rows[0]["prompt"]), train_keys)
            self.assertEqual(result["removed_exact_test_overlap"], 1)
            with self.assertRaises(FileExistsError):
                module.prepare(root / "source.parquet", root / "data", 2, 3, 42)


if __name__ == "__main__":
    unittest.main(verbosity=2)
