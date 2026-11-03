from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]


class ConfigurationTests(unittest.TestCase):
    def test_g1_scientific_profile(self):
        from entropy_replay.common.config_schema import load_config
        config = load_config()
        stage2 = config.stage2_shared
        self.assertEqual(stage2["rollout_n"], 8)
        self.assertEqual(stage2["temperature"], 1.2)
        self.assertEqual(stage2["prompt_length"], 1536)
        self.assertEqual(stage2["response_length"], 8192)
        self.assertEqual(stage2["ppo_micro_batch_size"], 4)
        self.assertFalse(config.g1["replay_enabled"])
        self.assertFalse(stage2["adv_isreward"])
        self.assertTrue(config.g2["implemented"])
        self.assertEqual(config.g2["implementation_phase"], 5)
        self.assertEqual(config.g2["method"], "prefix_guided_recovery")
        self.assertEqual(config.g2["history_rollout_schedule"], [2, 4, 8])
        self.assertEqual(config.g2["prefix_strategy"], "P4-")
        self.assertEqual(config.g2["max_guided_questions"], 8)
        self.assertEqual(config.g2["guided_length_bucket_size"], 256)
        self.assertEqual(config.g2["effective_advantage_epsilon"], 1e-12)
        self.assertEqual(config.g2["suffix_grpo_weight"], .2)
        self.assertEqual(config.g2["prefix_nll_weight"], .01)
        self.assertEqual(config.g2["acceptance"]["steps"], 2)
        self.assertEqual(config.g2["acceptance"]["save_freq"], 1)

    def test_g1_preflight_contract(self):
        from entropy_replay.common.config_schema import load_config
        from entropy_replay.common.runtime import training_args, training_plan
        config = load_config()
        plan = training_plan(config, training_args(config, "stage2", "G1", False))
        self.assertEqual(plan["observation_contract"]["rows_per_step"], 512)
        self.assertEqual(plan["observation_contract"]["correct_count_range"], list(range(9)))
        overrides = plan["verl_overrides"]
        self.assertEqual(overrides["actor_rollout_ref.rollout.n"], 8)
        self.assertEqual(overrides["actor_rollout_ref.rollout.temperature"], 1.2)
        self.assertEqual(overrides["actor_rollout_ref.actor.ppo_micro_batch_size"], 4)
        self.assertFalse(overrides["++algorithm.adv_isreward"])
        self.assertFalse(overrides["actor_rollout_ref.actor.use_kl_loss"])

    def test_stage1_observation_contract(self):
        from entropy_replay.common.config_schema import load_config
        from entropy_replay.common.runtime import training_args, training_plan
        config = load_config()
        self.assertEqual(config.runtime["wandb_mode"], "online")
        self.assertTrue(config.stage1["observation"]["enabled"])
        plan = training_plan(config, training_args(config, "stage1", None, False))
        self.assertEqual(plan["observation_contract"]["rows_per_step"], 256)
        self.assertIsNone(plan["verl_overrides"]["trainer.rollout_data_dir"])
        observed = plan["verl_overrides"]
        self.assertTrue(observed["++trainer.stage1_observation.enabled"])
        self.assertEqual(observed["++trainer.stage1_observation.entropy_position_bins"],
                         [[1, 16], [17, 32], [33, 64], [65, None]])

    def test_main_import_is_gpu_free(self):
        import sys
        before = set(sys.modules)
        import main  # noqa: F401
        added = set(sys.modules) - before
        self.assertFalse({"torch", "ray", "vllm"} & added)


class DispatchTests(unittest.TestCase):
    def test_stage1_and_g1_preflight(self):
        import main
        for argv in (("--task", "stage1", "--preflight"),
                     ("--task", "stage2", "--group", "G1", "--preflight")):
            output = io.StringIO()
            with redirect_stdout(output):
                self.assertEqual(main.main(list(argv)), 0)
            result = json.loads(output.getvalue())
            self.assertEqual(result["preflight"], "passed")

    def test_g2_formal_run_stops_without_phase5_receipt(self):
        import main
        from entropy_replay.common.config_schema import load_config
        output = Path(load_config().paths["g2_run_dir"])
        existed = output.exists()
        error = io.StringIO()
        with patch("entropy_replay.stage2.g2_acceptance.verify_acceptance_receipt",
                   side_effect=FileNotFoundError("正式G2训练缺少阶段5验收凭证")), \
                redirect_stderr(error):
            self.assertEqual(main.main(["--task", "stage2", "--group", "G2"]), 2)
        self.assertIn("阶段5验收凭证", error.getvalue())
        self.assertEqual(output.exists(), existed)

    def test_g2_acceptance_preflight_is_two_step_isolated_run(self):
        import main
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(main.main([
                "--task", "stage2", "--group", "G2", "--acceptance", "--preflight"
            ]), 0)
        result = json.loads(output.getvalue())
        self.assertTrue(result["acceptance_mode"])
        self.assertIn("acceptance_prerequisites", result)
        self.assertEqual(result["verl_overrides"]["trainer.total_training_steps"], 2)
        self.assertEqual(result["verl_overrides"]["trainer.save_freq"], 1)
        self.assertEqual(result["verl_overrides"]["trainer.test_freq"], 0)
        self.assertFalse(result["verl_overrides"]["trainer.val_before_train"])
        self.assertIn("stage2_g2_phase5_acceptance", result["run_dir"])

    def test_test_preflight_uses_six_benchmarks(self):
        import main
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(main.main(["--task", "test", "--target", "stage1", "--preflight"]), 0)
        result = json.loads(output.getvalue())
        command = result["plans"][0]["command"]
        index = command.index("--benchmarks")
        self.assertEqual(command[index + 1:index + 7],
                         ["aime24", "minerva", "math500", "gsm8k", "amc", "olympiad"])
        self.assertIn("--temperature", command)
        self.assertIn("--top-p", command)
        self.assertIn("--top-k", command)

    def test_test_all_rejects_missing_models(self):
        import main
        error = io.StringIO()
        with redirect_stderr(error):
            self.assertEqual(main.main(["--task", "test", "--target", "all", "--preflight"]), 2)
        self.assertIn("G1=<未配置>", error.getvalue())
        self.assertIn("G2=<未配置>", error.getvalue())


class ObservationTests(unittest.TestCase):
    def test_g2_k0_uses_explicit_correctness_not_reward(self):
        from entropy_replay.stage2.g2_core import classify_correctness_groups

        groups = ["q0"] * 4 + ["q1"] * 4 + ["q2"] * 4
        keys = ["k0"] * 4 + ["k1"] * 4 + ["k2"] * 4
        flags = [False] * 4 + [True, False, True, False] + [True] * 4
        partition = classify_correctness_groups(groups, keys, flags, 4)
        self.assertEqual([row["question_key"] for row in partition.zero_groups], ["k0"])
        self.assertEqual([row["correct_count"] for row in partition.mixed_groups], [2])
        self.assertEqual([row["question_key"] for row in partition.all_correct_groups], ["k2"])
        self.assertEqual(partition.metrics()["g2/original_zero_group_ratio"], 1 / 3)

    def test_g2_rejects_numeric_correctness_and_mixed_question_key(self):
        from entropy_replay.stage2.g2_core import classify_correctness_groups
        with self.assertRaisesRegex(ValueError, "显式布尔"):
            classify_correctness_groups(["q", "q"], ["k", "k"], [0, 1], 2)
        with self.assertRaisesRegex(ValueError, "混用了"):
            classify_correctness_groups(["q", "q"], ["a", "b"], [False, False], 2)

    def test_g2_disabled_auxiliary_path_is_standard(self):
        from entropy_replay.stage2.g2_trainer import auxiliary_signals_disabled
        self.assertTrue(auxiliary_signals_disabled({
            "suffix_grpo_weight": 0.0, "prefix_nll_weight": 0.0,
        }))
        self.assertFalse(auxiliary_signals_disabled({
            "suffix_grpo_weight": 0.2, "prefix_nll_weight": 0.01,
        }))
        source = (ROOT / "entropy_replay/stage2/g2_trainer.py").read_text("utf-8")
        self.assertIn("if not self._g2_disabled", source)

    def test_g2_deterministic_selection_and_response_budget(self):
        from entropy_replay.stage2.g2_online import select_guided_questions

        class History:
            def get(self, key):
                if key == "missing":
                    return None
                length = {"a": 100, "b": 300, "long": 9000}[key]
                return {"prefix_token_ids": list(range(length)), "question_id": key}

        groups = [
            {"question_group_id": key, "question_key": key, "row_indices": (index,) }
            for index, key in enumerate(("a", "b", "missing", "long"))
        ]
        first, skips = select_guided_questions(
            groups, History(), seed=7, global_step=3, limit=2,
            response_budget=8192, bucket_size=256)
        second, _ = select_guided_questions(
            reversed(groups), History(), seed=7, global_step=3, limit=2,
            response_budget=8192, bucket_size=256)
        self.assertEqual([row.question_key for row in first],
                         [row.question_key for row in second])
        self.assertTrue(all(len(row.history["prefix_token_ids"]) + row.length_bucket <= 8192
                            for row in first))
        self.assertEqual(skips["missing_history"], 1)
        self.assertEqual(skips["prefix_too_long"], 1)

    def test_g2_short_remaining_budget_and_duplicate_question(self):
        from entropy_replay.stage2.g2_online import select_guided_questions

        class History:
            def get(self, key):
                return {"prefix_token_ids": list(range(8000)), "question_id": key}

        groups = [
            {"question_group_id": "random-b", "question_key": "same",
             "row_indices": (8,)},
            {"question_group_id": "random-a", "question_key": "same",
             "row_indices": (0,)},
        ]
        selected, skips = select_guided_questions(
            groups, History(), seed=7, global_step=3, limit=8,
            response_budget=8192, bucket_size=256)
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0].source_row, 0)
        self.assertEqual(selected[0].remaining_tokens, 192)
        self.assertEqual(selected[0].length_bucket, 192)
        self.assertEqual(skips["duplicate_question"], 1)
        self.assertEqual(skips["unique_questions"], 1)

    def test_g2_guided_groups_share_prefix_and_have_independent_metrics(self):
        from entropy_replay.stage2.g2_online import guided_metrics, validate_guided_group_metadata
        keys = ["q0"] * 4 + ["q1"] * 4
        prefixes = ["p0"] * 4 + ["p1"] * 4
        groups = ["g0"] * 4 + ["g1"] * 4
        validate_guided_group_metadata(keys, prefixes, groups, 4)
        metrics = guided_metrics([True, False, False, False] + [False] * 4, groups, 4)
        self.assertEqual(metrics["g2/mixed_correctness_groups"], 1)
        self.assertEqual(metrics["g2/prefix_nll_questions"], 1)
        with self.assertRaisesRegex(ValueError, "共享"):
            validate_guided_group_metadata(keys, prefixes[:-1] + ["wrong"], groups, 4)
        with self.assertRaisesRegex(ValueError, "长度不一致"):
            validate_guided_group_metadata(keys, prefixes[:-1], groups, 4)
        with self.assertRaisesRegex(ValueError, "长度不一致"):
            guided_metrics([True], ["g0", "g0"], 2)

    def test_g2_fixed_budget_does_not_amplify_sparse_success(self):
        from entropy_replay.stage2.g2_online import fixed_budget_contribution
        self.assertEqual(fixed_budget_contribution(2.0, 1, 8), 0.25)
        self.assertEqual(fixed_budget_contribution(2.0, 4, 8, 0.2), 0.2)
        self.assertEqual(fixed_budget_contribution(2.0, 8, 8), 2.0)
        with self.assertRaises(ValueError):
            fixed_budget_contribution(1.0, 9, 8)

    def test_g2_prefix_nll_masks_prompt_padding_and_normalizes_per_question(self):
        import torch
        from entropy_replay.losses import replay_microbatch, response_nll
        from entropy_replay.stage2.g2_online import fixed_budget_contribution
        rows = [
            {"prompt_token_ids": [10, 11], "response_token_ids": [20],
             "question_key": "a"},
            {"prompt_token_ids": [12], "response_token_ids": [21, 22, 23],
             "question_key": "b"},
        ]
        micro = replay_microbatch(rows, pad_token_id=0, device=torch.device("cpu"))
        self.assertEqual(micro["response_mask"].sum(1).tolist(), [1, 3])
        self.assertEqual(tuple(micro["response_mask"].shape), (2, 3))
        log_probs = torch.tensor([[-2.0, 99.0, 99.0], [-3.0, -3.0, -3.0]],
                                 requires_grad=True)
        nll = response_nll(log_probs, micro["response_mask"])
        self.assertEqual(float(nll), 2.5)
        fixed_budget_contribution(nll, represented_questions=2, budget=8,
                                  weight=0.01).backward()
        self.assertEqual(float(log_probs.grad[0, 1]), 0.0)
        self.assertEqual(float(log_probs.grad[0, 2]), 0.0)

    def test_g2_prefix_nll_uses_next_token_alignment(self):
        from types import SimpleNamespace
        import torch
        from entropy_replay.losses import replay_microbatch
        from verl.workers.actor.dp_actor import DataParallelPPOActor

        class NextTokenModel(torch.nn.Module):
            def forward(self, input_ids, **kwargs):
                batch, width = input_ids.shape
                logits = torch.full((batch, width, 8), -20.0)
                for row in range(batch):
                    for position in range(width - 1):
                        logits[row, position, int(input_ids[row, position + 1])] = 20.0
                return SimpleNamespace(logits=logits)

        actor = DataParallelPPOActor.__new__(DataParallelPPOActor)
        actor.use_remove_padding = False
        actor.use_fused_kernels = False
        actor.actor_module = NextTokenModel()
        actor.device_name = "cpu"
        micro = replay_microbatch([{
            "prompt_token_ids": [1, 2], "response_token_ids": [3, 4],
        }], pad_token_id=0, device=torch.device("cpu"))
        plain_log_probs = lambda logits, labels: torch.log_softmax(
            logits.float(), dim=-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        with patch("verl.workers.actor.dp_actor.logprobs_from_logits",
                   side_effect=plain_log_probs):
            _, log_probs = actor._forward_micro_batch(
                micro, temperature=1.0, calculate_entropy=False)
        self.assertEqual(tuple(log_probs.shape), (1, 2))
        self.assertTrue(bool(torch.all(log_probs > -1e-5)))

    def test_g2_worker_trims_global_response_padding(self):
        from types import SimpleNamespace
        import torch
        from entropy_replay.stage2.g2_online import trim_rollout_to_max_tokens
        output = SimpleNamespace(batch={
            "prompts": torch.zeros((2, 3), dtype=torch.long),
            "responses": torch.zeros((2, 8), dtype=torch.long),
            "input_ids": torch.zeros((2, 11), dtype=torch.long),
            "attention_mask": torch.ones((2, 11), dtype=torch.long),
            "position_ids": torch.zeros((2, 11), dtype=torch.long),
            "rollout_log_probs": torch.zeros((2, 8)),
        })
        trim_rollout_to_max_tokens(output, 4)
        self.assertEqual(tuple(output.batch["responses"].shape), (2, 4))
        self.assertEqual(tuple(output.batch["input_ids"].shape), (2, 7))
        self.assertEqual(tuple(output.batch["rollout_log_probs"].shape), (2, 4))

        broken = SimpleNamespace(batch={
            "prompts": torch.zeros((2, 3), dtype=torch.long),
            "responses": torch.zeros((2, 8), dtype=torch.long),
            "input_ids": torch.zeros((2, 11), dtype=torch.long),
            "attention_mask": torch.ones((2, 10), dtype=torch.long),
            "position_ids": torch.zeros((2, 11), dtype=torch.long),
        })
        with self.assertRaisesRegex(ValueError, "宽度未对齐"):
            trim_rollout_to_max_tokens(broken, 4)

    def test_g2_phase5_audit_requires_checkpoint_wandb_and_three_gradients(self):
        from entropy_replay.fingerprint import signed
        from entropy_replay.stage2.g2_acceptance import audit_acceptance_run
        acceptance = {
            "steps": 2, "save_freq": 1, "run_validation": False,
            "require_online_wandb": True, "require_standard_gradient": True,
            "require_suffix_gradient": True, "require_prefix_gradient": True,
        }
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            (run / "execution_status.json").write_text(
                json.dumps({"status": "completed"}), encoding="utf-8")
            manifest = signed({
                "phase": "stage2", "experiment_group": "G2",
                "g2_acceptance_mode": True, "wandb_run_id": "run-id",
                "resolved_config": {"trainer": {
                    "total_training_steps": 2, "save_freq": 1,
                }},
            })
            (run / "run_manifest.json").write_text(
                json.dumps(manifest), encoding="utf-8")
            (run / "tracking.json").write_text(json.dumps({
                "run_id": "run-id", "options": {"mode": "online"},
            }), encoding="utf-8")
            (run / "latest_checkpointed_iteration.txt").write_text("2", encoding="utf-8")
            checkpoint = run / "global_step_2"
            (checkpoint / "actor").mkdir(parents=True)
            (checkpoint / "actor/model.pt").write_bytes(b"checkpoint")
            (checkpoint / "data.pt").write_bytes(b"data")
            metrics = {
                "g2/auxiliary_path_enabled": 1.0,
                "g2/auxiliary_gradient_enabled": 1.0,
                "g2/effective_auxiliary_update": 1.0,
                "g2/original_zero_group_ratio": 0.5,
                "g2/original_mixed_group_ratio": 0.5,
                "g2/original_all_correct_group_ratio": 0.0,
                "g2/history_match_rate": 1.0,
                "g2/history_missing_questions": 0.0,
                "g2/prefix_too_long_questions": 0.0,
                "g2/guidance_overflow_questions": 0.0,
                "g2/guided_questions": 1.0,
                "g2/guided_accuracy": 0.5,
                "g2/mixed_correctness_groups": 1.0,
                "g2/prefix_nll_questions": 1.0,
                "g2/standard_grad_norm_before_aux": 1.0,
                "g2/suffix_loss_unweighted": 0.3,
                "g2/suffix_loss_weighted": 0.06,
                "g2/suffix_groups_applied": 1.0,
                "g2/suffix_backward_signal_norm_weighted": 0.2,
                "g2/prefix_nll_unweighted": 0.4,
                "g2/prefix_nll_weighted": 0.004,
                "g2/prefix_questions_applied": 1.0,
                "g2/prefix_backward_signal_norm_weighted": 0.1,
                "g2/combined_grad_norm_before_clip": 1.1,
                "g2/auxiliary_injected_optimizer_steps": 1.0,
                "g2/auxiliary_injection_calls": 1.0,
                "g2/optimizer_steps_total": 4.0,
                "g2/auxiliary_injection_optimizer_step": 1.0,
                "g2/auxiliary_seconds": 1.0,
                "g2/suffix_tokens": 20.0,
                "g2/prefix_tokens": 10.0,
                "g2/actual_guided_questions": 1.0,
                "g2/effective_suffix_groups": 1.0,
            }
            (run / "g2_guidance_metrics.jsonl").write_text("".join(
                json.dumps({"step": step, "policy_version": step,
                            "metrics": metrics}) + "\n" for step in (1, 2)
            ), encoding="utf-8")
            result = audit_acceptance_run(run, acceptance)
            self.assertEqual(result["status"], "passed")
            self.assertFalse(result["resume_observed"])
            self.assertEqual(result["steps"], 2)

    def test_g2_resume_truncates_metrics_after_last_complete_checkpoint(self):
        from entropy_replay.stage2.g2_trainer import _prepare_resume_safe_metrics
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            path = run / "g2_guidance_metrics.jsonl"
            path.write_text("".join(json.dumps({"step": step}) + "\n"
                                    for step in (1, 2)), encoding="utf-8")
            (run / "latest_checkpointed_iteration.txt").write_text("1", encoding="utf-8")
            _prepare_resume_safe_metrics(path, run, True)
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual([row["step"] for row in rows], [1])

    def test_g2_signed_history_index_rejects_changed_file(self):
        from entropy_replay.fingerprint import file_sha256, signed
        from entropy_replay.stage2.g2_online import PrefixHistoryIndex
        model = {"identity": "stage1"}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            selected = root / "selected_prefixes.jsonl"
            row = {
                "question_key": "k", "prompt_token_hash": "k", "question_id": "row-0",
                "prefix_token_ids": [1, 2], "prefix_token_count": 2,
                "prefix_strategy": "P4-",
                "support_delta": 0.5, "correctness_verified": True,
                "leakage": False, "ground_truth_text_warning": False,
            }
            selected.write_text(json.dumps(row) + "\n", encoding="utf-8")
            body = {
                "artifact": "g2_prefix_history", "prefix_strategy": "P4-",
                "requires_positive_support_drop": True, "train_sha256": "train",
                "model_identities": {"stage2_initial_model": model},
                "files": {"selected_prefixes.jsonl": {"sha256": file_sha256(selected)}},
            }
            (root / "manifest.json").write_text(json.dumps(signed(body)), encoding="utf-8")
            self.assertIsNotNone(PrefixHistoryIndex(
                root, expected_stage_model=model, expected_train_sha256="train").get("k"))
            selected.write_text(selected.read_text() + "{}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "已改变"):
                PrefixHistoryIndex(root, expected_stage_model=model,
                                   expected_train_sha256="train")

    def test_g2_history_rejects_nan_support_or_missing_leakage_verdict(self):
        from entropy_replay.fingerprint import file_sha256, signed
        from entropy_replay.stage2.g2_online import PrefixHistoryIndex
        model = {"identity": "stage1"}
        for invalid in (
                {"support_delta": float("nan"), "leakage": False,
                 "ground_truth_text_warning": False},
                {"support_delta": 0.5, "ground_truth_text_warning": False},
                {"support_delta": 0.5, "leakage": False}):
            with self.subTest(invalid=invalid), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                selected = root / "selected_prefixes.jsonl"
                row = {
                    "question_key": "k", "prompt_token_hash": "k",
                    "prefix_token_ids": [1], "prefix_token_count": 1,
                    "prefix_strategy": "P4-", "correctness_verified": True,
                    **invalid,
                }
                selected.write_text(json.dumps(row) + "\n", encoding="utf-8")
                body = {
                    "artifact": "g2_prefix_history", "prefix_strategy": "P4-",
                    "requires_positive_support_drop": True, "train_sha256": "train",
                    "model_identities": {"stage2_initial_model": model},
                    "files": {selected.name: {"sha256": file_sha256(selected)}},
                }
                (root / "manifest.json").write_text(
                    json.dumps(signed(body)), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "无效"):
                    PrefixHistoryIndex(root, expected_stage_model=model,
                                       expected_train_sha256="train")

    def test_math_reward_requires_valid_generated_suffix(self):
        from deepscaler.rewards.l2s_reward import deepscaler_reward_fn
        score, correct = deepscaler_reward_fn(
            "Problem mentions 42. <think>Useful fixed prefix only.", "42")
        self.assertFalse(correct)
        self.assertLessEqual(score, 0)
        _, correct = deepscaler_reward_fn(
            "Problem mentions 42. <think>Useful prefix.</think> no final answer", "42")
        self.assertFalse(correct)
        score, correct = deepscaler_reward_fn(
            r"Problem. <think>Useful prefix plus reasoning.</think> Therefore \boxed{42}",
            "42")
        self.assertTrue(correct)
        self.assertGreater(score, 0)

    def test_g2_explicit_correctness_preserves_original_reward(self):
        from types import SimpleNamespace
        import numpy as np
        import torch
        from entropy_replay.fingerprint import digest
        from entropy_replay.stage2.g2_core import G2ExplicitCorrectnessReward

        class Tokenizer:
            def decode(self, values):
                return " ".join(str(int(value)) for value in values)

        reward = torch.zeros((2, 2), dtype=torch.float32)
        reward[0, 0] = 1.0

        class Original:
            calls = 0

            def __call__(self, data, return_dict=False):
                self.calls += 1
                result = {"reward_tensor": reward,
                          "reward_extra_info": {"existing": ["a", "b"]}}
                return result if return_dict else reward

        original = Original()
        data = SimpleNamespace(
            batch={
                "prompts": torch.tensor([[0, 10], [0, 20]]),
                "responses": torch.tensor([[30, 0], [40, 0]]),
                "attention_mask": torch.tensor([[0, 1, 1, 0], [0, 1, 1, 0]]),
            },
            non_tensor_batch={"reward_model": np.array([
                {"ground_truth": "right"}, {"ground_truth": "wrong"},
            ], dtype=object)},
        )
        observed = G2ExplicitCorrectnessReward(
            original, Tokenizer(),
            judge=lambda text, truth: (1.0, True) if truth == "right" else (-1.0, False),
        )(data, return_dict=True)
        self.assertIs(observed["reward_tensor"], reward)
        self.assertEqual(original.calls, 1)
        self.assertEqual(observed["reward_extra_info"]["existing"], ["a", "b"])
        self.assertEqual(observed["reward_extra_info"]["is_correct"], [True, False])
        self.assertEqual(observed["reward_extra_info"]["question_key"],
                         [digest([10]), digest([20])])
        self.assertEqual(G2ExplicitCorrectnessReward(
            Original(), Tokenizer(),
            judge=lambda text, truth: (1.0, True) if truth == "right" else (-1.0, False),
        )._pending_score, None)

    def test_g2_guided_reward_preserves_original_question_key(self):
        from types import SimpleNamespace
        import numpy as np
        import torch
        from entropy_replay.stage2.g2_core import G2ExplicitCorrectnessReward

        class Original:
            def __call__(self, data, return_dict=False):
                reward = torch.ones((1, 1))
                result = {"reward_tensor": reward, "reward_extra_info": {}}
                return result if return_dict else reward

        class Tokenizer:
            def decode(self, values):
                return "answer"

        data = SimpleNamespace(
            batch={"prompts": torch.tensor([[1, 2]]), "responses": torch.tensor([[3]]),
                   "attention_mask": torch.tensor([[1, 1, 1]])},
            non_tensor_batch={
                "reward_model": np.array([{"ground_truth": "x"}], dtype=object),
                "g2_original_question_key": np.array(["original-key"], dtype=object),
            })
        reward = G2ExplicitCorrectnessReward(
            Original(), Tokenizer(), judge=lambda text, truth: (1.0, True))
        result = reward(data, return_dict=True)
        self.assertEqual(result["reward_extra_info"]["question_key"], ["original-key"])
        self.assertEqual(reward.pop_scored(data)["is_correct"], [True])
        with self.assertRaisesRegex(RuntimeError, "一一对应"):
            reward.pop_scored(data)

    def test_g1_and_stage1_do_not_import_g2(self):
        for relative in ("entropy_replay/stage2/g1.py", "entropy_replay/stage1/task_runner.py"):
            source = (ROOT / relative).read_text("utf-8")
            self.assertNotIn("g2_", source.lower())
            self.assertNotIn("stage2.g2", source.lower())

    def test_dynamic_group_size_eight(self):
        from entropy_replay.observations import trajectory_metrics
        rows = []
        for group in range(2):
            for sample in range(8):
                rows.append({
                    "question_group_id": f"q{group}", "response_token_length": sample + 1,
                    "observed_eos": True, "at_response_limit": False,
                    "possibly_truncated": False, "training_observation_step": 1,
                    "step": 1, "score": float(sample < group + 1),
                    "output": f"{group}-{sample}",
                })
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            metrics = trajectory_metrics(path, expected=16, group_size=8)
        self.assertIn("online/correct_1_of_8_group_ratio", metrics)
        self.assertIn("online/correct_2_of_8_group_ratio", metrics)
        self.assertNotIn("online/correct_1_of_4_group_ratio", metrics)

    def test_stage1_metric_definitions(self):
        from entropy_replay.stage1.observations import aggregate_stage1_metrics
        rows = []
        for group, correct_count in (("q0", 0), ("q1", 2)):
            for sample in range(4):
                correct = sample < correct_count
                rows.append({
                    "question_group_id": group,
                    "response_token_length": 10 + sample,
                    "observed_eos": sample != 3,
                    "at_response_limit": sample == 3,
                    "format_valid": sample != 2,
                    "is_correct": correct,
                    "raw_score": 1.0 if correct else -1.0,
                    "stage1_shaped_reward": .5 if correct else 0.0,
                })
        entropy = {
            "stage1/entropy_token_mean": 1.25,
            "stage1/entropy_response_mean": 1.5,
            "stage1/entropy_position_1_16_mean": 1.1,
        }
        metrics = aggregate_stage1_metrics(rows, [.5 if row["is_correct"] else 0
                                                   for row in rows], entropy, 4)
        self.assertEqual(metrics["stage1/raw_accuracy"], .25)
        self.assertEqual(metrics["stage1/correct_0_of_4_group_ratio"], .5)
        self.assertEqual(metrics["stage1/correct_2_of_4_group_ratio"], .5)
        self.assertEqual(metrics["stage1/all_wrong_group_ratio"], .5)
        self.assertEqual(metrics["stage1/mixed_group_ratio"], .5)
        self.assertEqual(metrics["stage1/all_correct_group_ratio"], 0)
        self.assertEqual(metrics["stage1/reward_mean"],
                         metrics["stage1/shaped_reward_mean"])

    def test_stage1_reward_observer_returns_original_tensor(self):
        try:
            import pylatexenc  # noqa: F401 - 原数学判分器的运行依赖
        except ModuleNotFoundError:
            self.skipTest("当前轻量 Python 环境没有原判分器依赖 pylatexenc")
        from types import SimpleNamespace
        import numpy as np
        import torch
        from entropy_replay.stage1.observations import Stage1ObservedReward

        class Tokenizer:
            pieces = {
                0: "", 1: "Question ", 2: "<think>x</think>",
                3: " \\boxed{1}", 4: "plain",
            }

            def decode(self, values):
                return "".join(self.pieces[int(value)] for value in values)

        reward = torch.zeros((2, 4), dtype=torch.float32)
        reward[0, 1] = .5

        class Original:
            calls = 0

            def __call__(self, data, return_dict=False):
                self.calls += 1
                result = {"reward_tensor": reward, "reward_extra_info": {}}
                return result if return_dict else reward

        class Store:
            records = None

            def capture_reward(self, records):
                self.records = records

        original = Original()
        data = SimpleNamespace(
            batch={
                "prompts": torch.tensor([[0, 1], [0, 1]]),
                "responses": torch.tensor([[2, 3, 0, 0], [4, 4, 4, 4]]),
                "attention_mask": torch.tensor([
                    [0, 1, 1, 1, 0, 0],
                    [0, 1, 1, 1, 1, 1],
                ]),
            },
            non_tensor_batch={"uid": np.array(["q0", "q1"], dtype=object)},
        )
        store = Store()
        observed = Stage1ObservedReward(
            original, Tokenizer(), [3], first_step=1, total_steps=2, save_freq=1,
            observation_config={
                "full_payload_first_step": True,
                "full_payload_checkpoint_steps": True,
                "full_payload_final_step": True,
            }, store=store,
        )(data, return_dict=True)
        self.assertIs(observed["reward_tensor"], reward)
        self.assertEqual(original.calls, 1)
        self.assertEqual(observed["reward_extra_info"], {})
        self.assertEqual([row["is_correct"] for row in store.records], [True, False])
        self.assertEqual([row["raw_score"] for row in store.records], [1.0, -1.0])
        self.assertEqual([row["format_valid"] for row in store.records], [True, False])
        self.assertEqual([row["response_token_length"] for row in store.records], [2, 4])
        self.assertEqual([row["at_response_limit"] for row in store.records], [False, True])
        self.assertEqual([row["observed_eos"] for row in store.records], [True, False])

    def test_stage1_tracking_and_local_metrics_share_values(self):
        from entropy_replay.stage1.observations import (
            Stage1ObservationStore, observed_tracking_class,
        )

        class Sink:
            def __init__(self, *args, **kwargs):
                self.logged = []

            def log(self, data, step, backend=None):
                self.logged.append((step, dict(data)))

        with tempfile.TemporaryDirectory() as directory:
            store = Stage1ObservationStore(
                directory,
                {"entropy_position_bins": [[1, 16], [17, 32], [33, 64], [65, None]]},
                group_size=4, rows_per_step=4, total_steps=1, resume=False,
            )
            store.committed[1] = {
                "step": 1, "rows": [], "response_tokens": 40,
                "metrics": {"stage1/raw_accuracy": .5},
            }
            original = {
                "actor/pg_loss": .2, "actor/entropy": 1.5, "actor/grad_norm": .7,
                "actor/pg_clipfrac": .1, "actor/lr": 1e-6,
                "timing_s/step": 8.0, "timing_s/gen": 2.0,
                "timing_s/update_actor": 3.0,
                "perf/max_memory_allocated_gb": 10.0,
                "perf/max_memory_reserved_gb": 12.0,
            }
            Tracking = observed_tracking_class(Sink, store)
            tracker = Tracking()
            tracker.log(original, 1)
            uploaded = tracker.logged[0][1]
            local = json.loads((Path(directory) / "training_metrics.jsonl").read_text())
            self.assertEqual(uploaded["stage1/raw_accuracy"],
                             local["metrics"]["stage1/raw_accuracy"])
            self.assertEqual(uploaded["actor/learning_rate"], 1e-6)
            self.assertEqual(uploaded["actor/clip_fraction"], .1)
            self.assertEqual(uploaded["timing_s/rollout"], 2.0)
            self.assertEqual(uploaded["perf/response_tokens_per_second"], 20.0)


if __name__ == "__main__":
    unittest.main()
