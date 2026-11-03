from __future__ import annotations

from pathlib import Path
import tempfile
import unittest


class ProgressiveBudgetTests(unittest.TestCase):
    def test_two_four_eight_adds_only_unresolved_questions(self):
        from entropy_replay.g2_history import plan_generation_round

        questions = [
            {"question_key": "a", "question_id": "qa", "prompt_token_ids": [1],
             "prompt_token_hash": "ha", "ground_truth": "1"},
            {"question_key": "b", "question_id": "qb", "prompt_token_ids": [2],
             "prompt_token_hash": "hb", "ground_truth": "2"},
            {"question_key": "c", "question_id": "qc", "prompt_token_ids": [3],
             "prompt_token_hash": "hc", "ground_truth": "3"},
        ]
        previous = [
            {"question_key": "a", "sample_id": 0, "is_correct": True},
            {"question_key": "a", "sample_id": 1, "is_correct": False},
            {"question_key": "b", "sample_id": 0, "is_correct": True},
            {"question_key": "b", "sample_id": 1, "is_correct": True},
            {"question_key": "c", "sample_id": 0, "is_correct": False},
            {"question_key": "c", "sample_id": 1, "is_correct": False},
        ]
        tasks = plan_generation_round(questions, previous, 4, 2, 7, 8192)
        self.assertEqual([(row["question_key"], row["sample_id"]) for row in tasks],
                         [("a", 2), ("a", 3), ("c", 2), ("c", 3)])
        self.assertTrue(all(row["max_new_tokens"] == 8192 for row in tasks))
        self.assertEqual(len({row["sampling_seed"] for row in tasks}), len(tasks))

    def test_first_round_is_exactly_two_per_question(self):
        from entropy_replay.g2_history import plan_generation_round
        questions = [{"question_key": "a", "question_id": "qa", "prompt_token_ids": [1],
                      "prompt_token_hash": "ha", "ground_truth": "1"}]
        tasks = plan_generation_round(questions, [], 2, 2, 7, 8192)
        self.assertEqual([row["sample_id"] for row in tasks], [0, 1])


class P4HistoryTests(unittest.TestCase):
    def test_shared_step_selector_requires_positive_drop(self):
        from entropy_replay.prefix_pilot import select_support_drop_steps
        config = {"p4_min_step_tokens": 2, "p4_max_reasoning_ratio": .75}
        rows, selected, no_drop = select_support_drop_steps(
            [-1.0, -1.0, -1.0], [-1.0, -2.0, -1.0], [2, 4, 6], config)
        self.assertEqual(selected["step_index"], 2)
        self.assertEqual(selected["start_token"], 2)
        self.assertEqual(selected["support_delta"], 1.0)
        self.assertFalse(no_drop)
        _, selected, no_drop = select_support_drop_steps(
            [-2.0, -2.0, -2.0], [-1.0, -1.0, -1.0], [2, 4, 6], config)
        self.assertLessEqual(selected["support_delta"], 0)
        self.assertTrue(no_drop)

    def test_multiple_prefixes_use_fixed_tie_breaking(self):
        from entropy_replay.g2_history import choose_history_prefixes
        common = {"question_key": "q", "prefix_token_ids": [1],
                  "prefix_token_count": 1, "correctness_verified": True,
                  "leakage": False, "ground_truth_text_warning": False}
        candidates = [
            {**common, "support_delta": .8, "base_response_hash": "z"},
            {**common, "support_delta": 1.0, "base_response_hash": "b",
             "prefix_token_ids": [1, 2], "prefix_token_count": 2},
            {**common, "support_delta": 1.0, "base_response_hash": "a"},
        ]
        selected = choose_history_prefixes(candidates)
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]["base_response_hash"], "a")
        self.assertEqual(selected[0]["selection_rule"],
                         "max_support_drop_then_shorter_then_response_hash")

    def test_invalid_candidate_never_enters_final_pool(self):
        from entropy_replay.g2_history import choose_history_prefixes
        with self.assertRaises(ValueError):
            choose_history_prefixes([{"question_key": "q", "support_delta": 0,
                                      "prefix_token_ids": [1], "prefix_token_count": 1,
                                      "base_response_hash": "x", "correctness_verified": True,
                                      "leakage": False,
                                      "ground_truth_text_warning": False}])


class RunIdentityTests(unittest.TestCase):
    def test_resume_requires_identical_config_and_source(self):
        from entropy_replay.g2_history import ensure_run
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            train = root / "train.parquet"
            train.write_bytes(b"test")
            config = {"output_dir": str(root / "pool"), "train_file": str(train),
                      "marker": 1}
            identity = {"schema_version": 1, "artifact": "test", "config": config}
            with patch("entropy_replay.g2_history._source_identity", return_value=identity):
                directory, first = ensure_run(config, resume=False)
                resumed, second = ensure_run(config, resume=True)
            self.assertEqual(directory, resumed)
            self.assertEqual(first, second)
            changed = {**config, "marker": 2}
            changed_identity = {"schema_version": 1, "artifact": "test", "config": changed}
            with patch("entropy_replay.g2_history._source_identity", return_value=changed_identity):
                with self.assertRaisesRegex(RuntimeError, "身份不同"):
                    ensure_run(changed, resume=True)


if __name__ == "__main__":
    unittest.main()
