"""小规模CPU自测，不访问服务器、不加载模型、不启动GPU。"""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from audit_samples import audit, discover, summarize, training_process
from check_model import check_inputs_unchanged, export_receipt, select_probes, source_check
from common import known_marker, probe_positions, question_key, valid_response_ids, write_json


def fixture(index=0, bad=True, correct=True):
    return {"index": index, "response_text": "年前 history" if bad else "A useful answer",
        "response_length": 3, "prompt_token_ids": [1, index + 20], "response_token_ids": [4, 5, 9],
        "correct": correct, "format_valid": True, "at_response_limit": False,
        "scoring_text": "question<｜Assistant｜>answer", "ground_truth": "9"}


def make_dataset(root, rows):
    directory = root / "results/checkpoints/step0150/math500"
    directory.mkdir(parents=True)
    write_json(directory / "rank0_batch0000.json", {"records": rows})
    write_json(root / "results/evaluation_manifest.json", {
        "datasets": {"math500": {"rows": len(rows)}, "aime24": {"rows": 30}},
        "protocol": {"seed": 7}})
    return directory.parent


class DiagnosticsTests(unittest.TestCase):
    def test_marker_is_specific_not_semantic_classifier(self):
        self.assertTrue(known_marker("年前 history"))
        self.assertFalse(known_marker("First, there are unrelated plates"))
        self.assertFalse(known_marker("x" * 350 + "年前 history"))

    def test_correct_answer_can_have_known_bad_prefix(self):
        result = summarize([fixture(), fixture(1, bad=False, correct=False)])
        self.assertEqual(result["correct_with_known_marker"], 1)
        self.assertEqual(result["known_marker_rate"], 0.5)

    def test_repeat_prefix_counts_unique_questions(self):
        a, b, c = fixture(), fixture(1), fixture(2)
        a["response_token_ids"] = b["response_token_ids"] = c["response_token_ids"] = list(range(13))
        c["prompt_token_ids"] = a["prompt_token_ids"]
        result = summarize([a, b, c])
        self.assertEqual(result["top_13token_prefixes"][0]["distinct_questions"], 2)

    def test_eos_included_padding_excluded(self):
        row = fixture()
        row["response_token_ids"] = [4, 5, 9, 9, 9]
        self.assertEqual(valid_response_ids(row, [9]), [4, 5, 9])
        row["response_length"] = 4
        with self.assertRaises(ValueError):
            valid_response_ids(row, [9])

    def test_no_eos_is_valid_at_cap(self):
        row = fixture()
        self.assertEqual(valid_response_ids(row, [99]), [4, 5, 9])

    def test_positions_cover_start_and_end(self):
        positions = probe_positions(256)
        self.assertEqual(positions[0], 0)
        self.assertEqual(positions[-1], 255)
        self.assertEqual(probe_positions(1), [0])

    def test_audit_produces_new_report_and_marks_incomplete(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
            root = Path(tmp)
            make_dataset(root, [fixture(), fixture(1, False)])
            output = root / "audit"
            result = audit(root, output)
            group = result["groups"][0]
            self.assertEqual(group["overall"]["records"], 2)
            self.assertFalse(group["complete_against_manifest"])
            self.assertEqual(group["protocol"]["seed"], 7)
            self.assertTrue((output / "manual_review.jsonl").is_file())
            with self.assertRaises(FileExistsError):
                audit(root, output)

    def test_duplicate_record_refused(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
            root = Path(tmp)
            make_dataset(root, [fixture(), fixture()])
            with self.assertRaises(ValueError):
                audit(root, root / "out")

    def test_non_boolean_correct_refused(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
            root = Path(tmp)
            row = fixture(); row["correct"] = "false"
            make_dataset(root, [row])
            with self.assertRaises(ValueError):
                audit(root, root / "out")

    def test_probes_use_stored_ids_not_retokenization(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
            root = Path(tmp)
            directory = make_dataset(root, [fixture(), fixture(1)])
            a = select_probes(directory, [9], 2, 2)
            b = select_probes(directory, [9], 2, 2)
            self.assertEqual(a, b)
            self.assertTrue(all(row["response_ids"] == [4, 5] for row in a))
            self.assertTrue(all(row["prefix_truncated_for_diagnostic"] for row in a))

    def test_source_check_accepts_lf_normalization_and_rejects_change(self):
        import hashlib
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
            root = Path(tmp); run = root / "run"; run.mkdir()
            source = root / "verl/verl/example.py"; source.parent.mkdir(parents=True)
            source.write_bytes(b"hello\r\n")
            write_json(run / "run_manifest.json", {"source_sha256": {
                "verl/example.py": hashlib.sha256(b"hello\n").hexdigest()},
                "external_and_grading_source_sha256": {}})
            self.assertEqual(len(source_check(root, run)), 1)
            source.write_bytes(b"changed\n")
            with self.assertRaises(ValueError): source_check(root, run)

    def test_input_change_refused(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
            path = Path(tmp) / "data"; path.write_bytes(b"a")
            stat = path.stat()
            plan = {"input_file_stats": {str(path): {"bytes": 1, "mtime_ns": stat.st_mtime_ns}}}
            check_inputs_unchanged(plan)
            path.write_bytes(b"longer")
            with self.assertRaises(ValueError): check_inputs_unchanged(plan)

    def test_json_cannot_overwrite(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
            path = Path(tmp) / "report.json"
            write_json(path, {"ok": True})
            with self.assertRaises(FileExistsError): write_json(path, {"ok": False})

    def test_training_metrics_deduplicate_and_refuse_conflicts(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
            path = Path(tmp) / "metrics.jsonl"
            row = {"step": 1, "metrics": {"actor/entropy": .2, "response_length/mean": 1000}}
            path.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")
            result = training_process(path)
            self.assertEqual(result["steps"], [1])
            self.assertEqual(result["windows"][0]["complete_rows"], 1)
            row["metrics"]["actor/entropy"] = .3
            with path.open("a", encoding="utf-8") as handle: handle.write(json.dumps(row) + "\n")
            with self.assertRaises(ValueError): training_process(path)

    def test_wrong_step_receipt_refused(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
            root = Path(tmp)
            write_json(root / "run_manifest.json", {"fingerprint": "run-id"})
            model = root / "hf_model"
            self.assertEqual(export_receipt(model, root, 150)["status"], "not_available")
            write_json(root / "hf_model.merge_manifest.json", {
                "source": {"step": 150, "run_fingerprint": "run-id"}})
            self.assertEqual(export_receipt(model, root, 150)["status"], "step_and_run_match")
            with self.assertRaises(ValueError): export_receipt(model, root, 400)


@unittest.skipUnless(importlib.util.find_spec("torch"), "当前Python无torch，张量比较需grpo环境")
class ProbabilityTests(unittest.TestCase):
    def test_equal_and_changed_distributions(self):
        import torch
        from probability_worker import compare_distributions
        a = torch.tensor([[0.9, 0.1]]).log()
        self.assertTrue(compare_distributions(a, a, [0], 0.02, 0.1)["within_tolerance"])
        b = torch.tensor([[0.1, 0.9]]).log()
        self.assertFalse(compare_distributions(a, b, [0], 0.02, 0.1)["within_tolerance"])

    def test_nonfinite_refused(self):
        import torch
        from probability_worker import compare_distributions
        with self.assertRaises(ValueError):
            compare_distributions(torch.tensor([[float("nan"), 0.0]]), torch.zeros(1, 2), [0], .02, .1)


if __name__ == "__main__":
    unittest.main()
