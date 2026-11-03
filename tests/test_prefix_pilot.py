from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]


class FakeTokenizer:
    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True):
        return [10, 11, 12]


class PrefixPilotUnitTests(unittest.TestCase):
    def test_import_is_gpu_free_and_g2_is_not_imported(self):
        before = set(sys.modules)
        import entropy_replay.prefix_pilot as pilot
        added = set(sys.modules) - before
        self.assertFalse({"torch", "ray", "vllm"} & added)
        source = Path(pilot.__file__).read_text("utf-8")
        self.assertNotIn("stage2.g2", source)
        self.assertNotIn("from .stage2", source)

    def test_config_has_fixed_seven_card_scientific_protocol(self):
        from entropy_replay.prefix_pilot import CONDITIONS, load_probe_config, validate_config
        config = validate_config(load_probe_config())
        self.assertEqual(config["gpu_ids"], "0,1,2,3,5,6,7")
        self.assertNotIn(4, [gpu for pool in config["gpu_pools"].values()
                             for gpu in pool["gpu_ids"]])
        self.assertEqual(config["stage1_screen_samples"], 8)
        self.assertEqual(config["probe_samples_per_condition"], 4)
        self.assertEqual(tuple(config["conditions"]), CONDITIONS)
        self.assertEqual(config["temperature"], 1.2)
        self.assertGreater(config["worker_exit_grace_seconds"], 0)
        self.assertEqual(config["candidate_source_mode"], "old_n4_all_wrong_only")
        self.assertEqual(config["max_screen_questions"], 1000)
        self.assertEqual(config["screen_chunk_questions"], 1000)

    def test_old_n4_candidate_is_union_across_steps_not_merged_history(self):
        from entropy_replay.prefix_pilot import priority_problem_keys

        prompt = "<｜User｜>Find x.<｜Assistant｜>"
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            wrong = [{"question_group_id": "q", "input": prompt, "score": 0}
                     for _ in range(4)]
            mixed = [{"question_group_id": "q", "input": prompt, "score": score}
                     for score in (0, 0, 0, 1)]
            for name, rows in (("1.jsonl", wrong), ("2.jsonl", mixed)):
                (directory / name).write_text(
                    "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            self.assertEqual(len(priority_problem_keys([directory])), 1)

    def test_vllm_worker_shutdown_uses_engine_core(self):
        from entropy_replay.prefix_pilot import _shutdown_worker_engine

        class Core:
            called = False

            def shutdown(self):
                self.called = True

        core = Core()
        engine = type("Engine", (), {
            "llm_engine": type("LLMEngine", (), {"engine_core": core})()
        })()
        _shutdown_worker_engine(engine)
        self.assertTrue(core.called)

    def test_k0_is_strictly_eight_valid_wrong_samples(self):
        from entropy_replay.prefix_pilot import strict_k0
        rows = [{"sample_id": index, "is_correct": False, "judge_error": None}
                for index in range(8)]
        self.assertTrue(strict_k0(rows))
        self.assertFalse(strict_k0(rows[:7]))
        rows[3]["is_correct"] = True
        self.assertFalse(strict_k0(rows))
        rows[3]["is_correct"] = False
        rows[3]["judge_error"] = "failed"
        self.assertFalse(strict_k0(rows))

    def test_formal_prompt_suffix_is_removed_for_overlap_identity(self):
        from entropy_replay.prefix_pilot import problem_key
        original = [{"role": "user", "content": "Find x."}]
        formal = [{"role": "user", "content":
                   "Find x. Let's think step by step and output the final answer within \\boxed{}."}]
        self.assertEqual(problem_key(original), problem_key(formal))

    def test_leakage_detection_rejects_answer_and_role_markers(self):
        from entropy_replay.prefix_pilot import detect_answer_leakage
        self.assertTrue(detect_answer_leakage("Thus \\boxed{7}")["leakage"])
        self.assertTrue(detect_answer_leakage("<|Assistant|> bad")["leakage"])
        clean = detect_answer_leakage("Let x satisfy x+1=4.", "3")
        self.assertFalse(clean["leakage"])

    def test_p4_uses_largest_eligible_base_minus_stage_support_drop(self):
        from entropy_replay.prefix_pilot import select_support_drop
        config = {"p4_min_step_tokens": 2, "p4_max_reasoning_ratio": .8}
        base = [-1] * 8
        stage = [-1, -1, -3, -3, -2, -2, -1, -1]
        details, selected, no_drop = select_support_drop(base, stage, [2, 4, 6, 8], config)
        self.assertEqual(selected["step_index"], 2)
        self.assertEqual(selected["support_delta"], 2)
        self.assertFalse(no_drop)
        self.assertEqual(len(details), 4)

    def test_aliases_generate_once_and_prefix_counts_against_total_budget(self):
        from entropy_replay.prefix_pilot import build_probe_tasks, digest
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            key = "a" * 64
            target = {"question_key": key, "question_id": "row-1", "split": "development",
                      "messages": [{"role": "user", "content": "Q"}], "ground_truth": "1"}
            (directory / "targets.jsonl").write_text(json.dumps(target) + "\n", encoding="utf-8")
            rows = []
            for condition in ("P1", "P2"):
                rows.append({"question_key": key, "question_id": "row-1", "split": "development",
                             "condition": condition, "available": True, "leakage": False,
                             "boundary_reviewed": True, "prefix_token_ids": [20, 21],
                             "prefix_tokens": 2, "prefix_ratio": .2,
                             "token_hash": digest([20, 21])})
            (directory / "prefix_candidates.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            config = {"require_manual_boundary_review": True, "prompt_length": 10,
                      "total_response_length": 12, "probe_samples_per_condition": 4, "seed": 9}
            with patch("entropy_replay.prefix_pilot.load_tokenizers",
                       return_value=(FakeTokenizer(), FakeTokenizer())):
                tasks, aliases, _, _ = build_probe_tasks(config, directory, "development")
            self.assertEqual(len(tasks), 4)
            self.assertEqual(tasks[0]["max_new_tokens"], 10)
            self.assertEqual(len(tasks[0]["prompt_token_ids"]), 5)
            self.assertEqual(set(next(iter(aliases.values()))), {"P1", "P2"})

    def test_development_rule_requires_two_more_rescued_questions(self):
        from entropy_replay.prefix_pilot import choose_development, condition_metrics
        rows = []
        for condition, rescued in (("B0", 1), ("B1", 1), ("P1", 3)):
            for question in range(4):
                for sample in range(4):
                    rows.append({"condition": condition, "question_key": f"q{question}",
                                 "judge_error": None, "is_correct": question < rescued and sample == 0,
                                 "prefix_ratio": 0 if condition == "B0" else .1,
                                 "prefix_tokens": 0 if condition == "B0" else 10,
                                 "continuation_length": 20, "format_valid": True,
                                 "at_response_limit": False, "substantive_suffix": True})
        decision = choose_development(rows, {"minimum_development_rescue_gain": 2})
        self.assertEqual(decision["winner"], "P1")
        self.assertTrue(decision["clear_viable_strategy"])
        self.assertTrue(decision["recommend_g2"])
        p1 = condition_metrics([row for row in rows if row["condition"] == "P1"])
        self.assertEqual(p1["median_successful_prefix_ratio"], .1)
        self.assertEqual(p1["median_successful_prefix_tokens"], 10)
        self.assertEqual(p1["substantive_among_correct_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
