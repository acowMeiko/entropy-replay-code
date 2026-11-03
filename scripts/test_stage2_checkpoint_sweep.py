"""CPU contract tests for the independent G1 checkpoint sweep."""
from __future__ import annotations

import contextlib
import importlib.util
import json
from pathlib import Path
import subprocess
import shutil
import sys
import types
import unittest
import uuid
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from entropy_replay.benchmarks import EXPECTED_ROWS, SIX_BENCHMARKS
from entropy_replay.evaluation import load_evaluation, summarize
from entropy_replay.fingerprint import digest, signed, write_json_new
from entropy_replay.reporting import read_results
from entropy_replay.resources import validate_tensor_parallel_config
from entropy_replay.tracking import RolloutTracking
from entropy_replay.stage2_sweep import (AGGREGATE_FIELDS, CORE_PROTOCOL, aggregate_rows,
                                         build_report, checkpoint_steps, claim_sweep,
                                         make_stage1_reference,
                                         validate_evaluation, verify_stage1_reference,
                                         write_aggregates, write_or_verify_text,
                                         write_wandb_summary)
from export_entropy_replay_checkpoint import check_checkpoint
from evaluate_stage2_checkpoint_sweep import (_checkpoint_identity, _evaluate,
                                               worker_assignments)
from smoke_stage2_checkpoint_workers import (ASSIGNMENTS, _command as smoke_command,
                                             _validate_worker as validate_smoke_worker)


@contextlib.contextmanager
def workspace_temp():
    """Avoid Windows TemporaryDirectory ACLs under the managed test sandbox."""
    path = ROOT / "outputs/entropy_replay" / ("_stage2_test_" + uuid.uuid4().hex)
    path.mkdir(parents=True)
    try:
        yield str(path)
    finally:
        shutil.rmtree(path)


def fake_model(label):
    return {
        "model_metadata_sha256": {"config.json": f"config-{label}"},
        "weight_file_sha256": [{"name": "model.safetensors", "size": 1,
                                "sha256": f"weights-{label}"}],
    }


def fake_suite_manifest():
    return signed({
        "schema_version": 1,
        "datasets": {"full": {
            name: {"file": f"{name}_full.parquet", "sha256": f"data-{name}",
                   "rows": EXPECTED_ROWS[name]}
            for name in SIX_BENCHMARKS
        }},
    })


def write_evaluation(directory, suite_manifest=None, model=None, gpus="0,1,2,3",
                     tensor_parallel_size=None, missing=None, separate_resources=False,
                     child_model=None, child_data=None):
    directory = Path(directory)
    directory.mkdir()
    suite_manifest = suite_manifest or fake_suite_manifest()
    model = model or fake_model("stage1")
    protocol = dict(CORE_PROTOCOL)
    resources = None
    if separate_resources:
        count = len(gpus.split(","))
        resources = {"physical_gpus": gpus,
                     "cuda_local_devices": ",".join(map(str, range(count))),
                     "tensor_parallel_size": tensor_parallel_size or count}
    else:
        protocol["gpus"] = gpus
        if tensor_parallel_size is not None:
            protocol["tensor_parallel_size"] = tensor_parallel_size
    names = [name for name in SIX_BENCHMARKS if name != missing]
    identity = {"schema_version": 1, "suite_fingerprint": suite_manifest["fingerprint"],
                       "subset": "full", "benchmarks": names,
                       "model_identity": model,
                       "protocol": protocol, "grading_and_external_sources": {},
                       "tracking_options": {}}
    if resources is not None:
        identity["resources"] = resources
    manifest = signed(identity)
    write_json_new(directory / "evaluation_suite_manifest.json", manifest)
    reports, fingerprints = {}, {}
    for index, name in enumerate(names):
        child = directory / name
        child.mkdir()
        questions = [{"question_id": f"{name}-{question}", "data_source": name,
                      "messages": [{"role": "user", "content": f"{name} question {question}"}],
                      "ground_truth": str(question)}
                     for question in range(EXPECTED_ROWS[name])]
        bound_model = child_model or model
        child_identity = {
            "schema_version": 1,
            "parameters": {
                "num_questions": EXPECTED_ROWS[name],
                "seed": CORE_PROTOCOL["seed"], "samples_per_question": 1,
                "batch_size": CORE_PROTOCOL["batch_size"],
                "prompt_length": CORE_PROTOCOL["prompt_length"],
                "response_length": CORE_PROTOCOL["response_length"],
                "temperature": 1.0, "top_p": 1.0, "top_k": -1,
                "reject_prompt_truncation": True, "gpus": gpus,
                "tensor_parallel_size": tensor_parallel_size or len(gpus.split(",")),
                "evaluation_mode": True,
            },
            "model_path": f"/models/{index}", "data_path": f"/{name}.parquet",
            "data_sha256": child_data or suite_manifest["datasets"]["full"][name]["sha256"],
            "selected_questions": questions, "versions": {}, "python": "test",
            "source_sha256": {}, **bound_model, "eos_token_ids": [2], "pad_token_id": 0,
        }
        child_manifest = {**child_identity, "fingerprint": digest(child_identity),
                          "created_utc": "test", "notes": ["informational"],
                          "selected_questions_sha256": "informational"}
        write_json_new(child / "manifest.json", child_manifest)
        visible = len(gpus.split(","))
        uuids = [f"GPU-test-{gpu}" for gpu in gpus.split(",")]
        write_json_new(child / "runtime_resources.json", signed({
            "schema_version": 2, "rollout_fingerprint": child_manifest["fingerprint"],
            "requested_physical_gpus": gpus, "cuda_visible_devices": gpus,
            "physical_gpu_uuids": uuids,
            "torch_visible_gpu_count": visible, "ray_cluster_gpu_capacity": visible,
            "tensor_parallel_size": tensor_parallel_size or visible,
            "ray_worker_probes": [{"cuda_visible_devices": str(index),
                                   "torch_visible_gpu_count": 1,
                                   "torch_current_device": 0,
                                   "cuda_pci_bus_id": f"0000:0{index}:00.0",
                                   "physical_gpu_uuid": gpu_uuid}
                                  for index, gpu_uuid in enumerate(uuids)],
        }))
        fingerprints[name] = child_manifest["fingerprint"]
        batches = child / "batches"
        batches.mkdir()
        for start in range(0, len(questions), CORE_PROTOCOL["batch_size"]):
            batch_id = start // CORE_PROTOCOL["batch_size"]
            rows = []
            for offset, question in enumerate(questions[start:start + CORE_PROTOCOL["batch_size"]]):
                correct = (start + offset) < index
                rows.append({
                    "fingerprint": child_manifest["fingerprint"],
                    "question_id": question["question_id"], "sample_id": 0,
                    "batch_id": batch_id, "messages": question["messages"],
                    "ground_truth": question["ground_truth"], "prompt_token_ids": [1],
                    "response_token_ids": [2], "prompt_length": 1, "response_length": 1,
                    "format_valid": True, "observed_eos": True,
                    "at_response_limit": False, "possibly_truncated": False,
                    "prompt_truncated": False, "judge_error": None,
                    "is_correct": correct, "raw_score": int(correct), "data_source": name,
                })
            shard = batches / f"batch_{batch_id:05d}_sample_00.jsonl"
            shard.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
                             encoding="utf-8", newline="\n")
        _, groups = load_evaluation(child)
        reports[name] = summarize(groups)
    result = {"schema_version": 1, "evaluation_suite_fingerprint": manifest["fingerprint"],
              "subset": "full", "protocol": protocol, "reports": reports,
              "rollout_fingerprints": fingerprints}
    if resources is not None:
        result["resources"] = resources
    write_json_new(directory / "benchmark_results.json", result)
    return manifest


def synthetic_validation(stage1=False, step=0):
    reports = {}
    for index, name in enumerate(SIX_BENCHMARKS):
        expected = EXPECTED_ROWS[name]
        reports[name] = {
            "questions": expected, "trajectories": expected,
            "accuracy": (index + step / 20) / (expected + 20),
            "length_mean": 1000 + index + step, "format_rate": 1.0,
            "at_limit_rate": 0.0, "judge_error_rate": 0.0,
            "prompt_truncated_rate": 0.0,
        }
    return {
        "reports": reports,
        "resources": ({"physical_gpus": "0,1,2,3", "tensor_parallel_size": 4}
                      if stage1 else
                      {"physical_gpus": ("5", "6", "7")[(step // 20 - 1) % 3],
                       "tensor_parallel_size": 1}),
    }


class SequenceAndCheckpointTests(unittest.TestCase):
    def test_formal_sequence(self):
        self.assertEqual(checkpoint_steps(), list(range(20, 401, 20)))
        self.assertEqual(len(checkpoint_steps()), 20)
        assignments = worker_assignments(checkpoint_steps())
        self.assertEqual(assignments["5"], list(range(20, 401, 60)))
        self.assertEqual(assignments["6"], list(range(40, 401, 60)))
        self.assertEqual(assignments["7"], list(range(60, 401, 60)))
        self.assertEqual(sorted(step for values in assignments.values() for step in values),
                         checkpoint_steps())

    def test_invalid_sequence(self):
        for values in ((0, 400, 20), (20, 399, 20), (40, 20, 20), (20, 400, 0)):
            with self.assertRaises(ValueError):
                checkpoint_steps(*values)

    def test_missing_training_shard_rejected(self):
        with workspace_temp() as tmp:
            run = Path(tmp)
            write_json_new(run / "run_manifest.json", signed({"group": "G1"}))
            actor = run / "global_step_20/actor"
            (actor / "huggingface").mkdir(parents=True)
            (actor / "huggingface/config.json").write_text("{}", encoding="utf-8")
            (actor / "fsdp_config.json").write_text('{"world_size":4}', encoding="utf-8")
            for rank in range(3):
                (actor / f"model_world_size_4_rank_{rank}.pt").write_bytes(b"x")
            with self.assertRaisesRegex(ValueError, "四个"):
                check_checkpoint(run, 20)

    def test_fresh_output_and_strict_resume(self):
        with workspace_temp() as tmp:
            output = Path(tmp) / "G1_GPU567_TP1x3"
            identity = signed({"group": "G1", "steps": checkpoint_steps()})
            reference = signed({"stage1": "same"})
            claim_sweep(output, identity, reference)
            with self.assertRaises(FileExistsError):
                claim_sweep(output, identity, reference)
            claim_sweep(output, identity, reference, resume=True)
            with self.assertRaisesRegex(ValueError, "Resume refused"):
                claim_sweep(output, signed({"group": "G1", "steps": [20]}), reference,
                            resume=True)

    def test_checkpoint_content_identity_changes_with_a_source_file(self):
        with workspace_temp() as tmp:
            actor = Path(tmp) / "actor"
            (actor / "huggingface").mkdir(parents=True)
            (actor / "huggingface/config.json").write_text('{"num_attention_heads":12}',
                                                            encoding="utf-8")
            (actor / "fsdp_config.json").write_text('{"world_size":4}', encoding="utf-8")
            shards = []
            for rank in range(4):
                path = actor / f"model_world_size_4_rank_{rank}.pt"
                path.write_bytes(f"rank-{rank}".encode())
                shards.append(path)
            before = _checkpoint_identity(actor, shards)
            shards[2].write_bytes(b"changed")
            self.assertNotEqual(before, _checkpoint_identity(actor, shards))


class EvaluationContractTests(unittest.TestCase):
    def test_existing_reporter_accepts_new_separated_default_topology(self):
        with workspace_temp() as tmp:
            target = Path(tmp) / "default-tp4"
            write_evaluation(target, tensor_parallel_size=4, separate_resources=True)
            reports, source = read_results(target)
            self.assertEqual(set(reports), set(SIX_BENCHMARKS))
            self.assertIsNotNone(source)

    def test_stage1_old_tp4_and_g1_tp1_are_explicit(self):
        with workspace_temp() as tmp:
            root = Path(tmp)
            suite = fake_suite_manifest()
            model = fake_model("same-stage1")
            g1_model = fake_model("g1")
            write_evaluation(root / "stage1", suite, model=model)
            write_evaluation(root / "g1", suite, model=g1_model, gpus="5",
                             tensor_parallel_size=1, separate_resources=True)
            stage1 = validate_evaluation(root / "stage1", suite, model)
            g1 = validate_evaluation(root / "g1", suite, g1_model,
                                     require_runtime_receipt=True)
            self.assertEqual(stage1["resources"],
                             {"physical_gpus": "0,1,2,3", "tensor_parallel_size": 4})
            self.assertEqual(g1["resources"],
                             {"physical_gpus": "5", "tensor_parallel_size": 1})

    def test_wrong_model_and_missing_benchmark_rejected(self):
        with workspace_temp() as tmp:
            root = Path(tmp)
            suite = fake_suite_manifest()
            write_evaluation(root / "wrong", suite, model=fake_model("other"))
            with self.assertRaisesRegex(ValueError, "different model"):
                validate_evaluation(root / "wrong", suite, fake_model("expected"))
            write_evaluation(root / "missing", suite, missing="amc")
            with self.assertRaisesRegex(ValueError, "complete"):
                validate_evaluation(root / "missing", suite)

    def test_child_model_data_and_batch_integrity_are_enforced(self):
        with workspace_temp() as tmp:
            root = Path(tmp)
            suite = fake_suite_manifest()
            model = fake_model("expected")
            write_evaluation(root / "wrong-model", suite, model=model,
                             child_model=fake_model("child"))
            with self.assertRaisesRegex(ValueError, "child rollout belongs to a different model"):
                validate_evaluation(root / "wrong-model", suite, model)
            write_evaluation(root / "wrong-data", suite, model=model, child_data="wrong")
            with self.assertRaisesRegex(ValueError, "different benchmark file"):
                validate_evaluation(root / "wrong-data", suite, model)
            write_evaluation(root / "missing-batch", suite, model=model)
            (root / "missing-batch/aime24/batches/batch_00000_sample_00.jsonl").unlink()
            with self.assertRaisesRegex(ValueError, "Incomplete rollout"):
                validate_evaluation(root / "missing-batch", suite, model)
            write_evaluation(root / "missing-runtime", suite, model=model, gpus="5",
                             tensor_parallel_size=1, separate_resources=True)
            (root / "missing-runtime/aime24/runtime_resources.json").unlink()
            with self.assertRaises(FileNotFoundError):
                validate_evaluation(root / "missing-runtime", suite, model,
                                    require_runtime_receipt=True)
            write_evaluation(root / "wrong-worker-gpu", suite, model=model, gpus="5",
                             tensor_parallel_size=1, separate_resources=True)
            receipt_path = root / "wrong-worker-gpu/aime24/runtime_resources.json"
            receipt = json.loads(receipt_path.read_text("utf-8"))
            receipt.pop("fingerprint")
            receipt["ray_worker_probes"][0]["physical_gpu_uuid"] = "GPU-wrong"
            receipt_path.write_text(json.dumps(signed(receipt)), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "runtime GPU/Ray receipt"):
                validate_evaluation(root / "wrong-worker-gpu", suite, model,
                                    require_runtime_receipt=True)

    def test_smoke_rejects_judge_errors_and_prompt_truncation(self):
        with workspace_temp() as tmp:
            root = Path(tmp)
            model = fake_model("g1")
            parent = {"fingerprint": "parent", "suite_fingerprint": "suite",
                      "subset": "smoke", "benchmarks": ["aime24"],
                      "model_identity": model,
                      "resources": {"physical_gpus": "5", "cuda_local_devices": "0",
                                    "tensor_parallel_size": 1}}
            runtime = {"schema_version": 2, "rollout_fingerprint": "child",
                       "requested_physical_gpus": "5", "cuda_visible_devices": "5",
                       "torch_visible_gpu_count": 1, "ray_cluster_gpu_capacity": 1,
                       "tensor_parallel_size": 1, "physical_gpu_uuids": ["GPU-test-5"],
                       "ray_worker_probes": [{"physical_gpu_uuid": "GPU-test-5",
                                              "torch_visible_gpu_count": 1,
                                              "torch_current_device": 0,
                                              "cuda_visible_devices": "0",
                                              "cuda_pci_bus_id": "0000:05:00.0"}]}
            child = {"fingerprint": "child", "data_sha256": "smoke-data",
                     "parameters": {"gpus": "5", "tensor_parallel_size": 1}, **model}
            suite = {"fingerprint": "suite", "datasets": {"smoke": {
                "aime24": {"rows": 8, "sha256": "smoke-data"}}}}
            base_report = {"questions": 8, "trajectories": 8,
                           "judge_error_rate": 0.0, "prompt_truncated_rate": 0.0}
            for metric in ("judge_error_rate", "prompt_truncated_rate"):
                report = {**base_report, metric: 0.125}
                (root / "benchmark_results.json").write_text(json.dumps({
                    "evaluation_suite_fingerprint": "parent",
                    "resources": parent["resources"], "reports": {"aime24": report}}),
                    encoding="utf-8")
                def receipt_for(path):
                    return parent if Path(path).name == "evaluation_suite_manifest.json" else runtime
                with patch("smoke_stage2_checkpoint_workers.read_signed",
                           side_effect=receipt_for), \
                        patch("smoke_stage2_checkpoint_workers.load_evaluation",
                              return_value=(child, {})), \
                        patch("smoke_stage2_checkpoint_workers.summarize", return_value=report):
                    with self.assertRaisesRegex(ValueError, "smoke rollout"):
                        validate_smoke_worker(root, suite, model, "5", ("aime24",))

    def test_stage1_reference_detects_any_file_change(self):
        with workspace_temp() as tmp:
            root = Path(tmp)
            suite = fake_suite_manifest()
            model = fake_model("stage1")
            write_evaluation(root / "stage1", suite, model=model)
            reference, _ = make_stage1_reference(root / "stage1", suite, model)
            verify_stage1_reference(reference)
            (root / "stage1/benchmark_results.json").write_text("changed", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "changed"):
                verify_stage1_reference(reference)


class AggregateAndReportTests(unittest.TestCase):
    def build_validations(self, root):
        return (synthetic_validation(stage1=True),
                {step: synthetic_validation(step=step) for step in checkpoint_steps()})

    def test_aggregate_has_21_points_per_curve_and_strict_files(self):
        with workspace_temp() as tmp:
            root = Path(tmp)
            rows = aggregate_rows(*self.build_validations(root))
            self.assertEqual(len(rows), 126)
            for name in SIX_BENCHMARKS:
                curve = [row for row in rows if row["benchmark"] == name]
                self.assertEqual([row["stage2_step"] for row in curve],
                                 [0, *checkpoint_steps()])
                self.assertEqual(curve[0]["global_step"], 400)
                self.assertEqual(curve[-1]["global_step"], 800)
                self.assertEqual({row["physical_gpus"] for row in curve[1:]},
                                 {"5", "6", "7"})
                self.assertEqual({row["tensor_parallel_size"] for row in curve[1:]}, {1})
            receipt = write_aggregates(root / "aggregate", rows)
            write_aggregates(root / "aggregate", rows)
            self.assertEqual(receipt["rows_fingerprint"], digest(rows))
            with self.assertRaisesRegex(ValueError, "refusing overwrite"):
                write_or_verify_text(root / "aggregate/g1_checkpoint_metrics.jsonl", "different")

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "需要已有matplotlib")
    def test_report_contains_stage1_and_final_g1(self):
        with workspace_temp() as tmp:
            root = Path(tmp)
            rows = aggregate_rows(*self.build_validations(root))
            aggregate = write_aggregates(root / "aggregate", rows)
            build_report(root / "report", rows, aggregate)
            build_report(root / "report", rows, aggregate)
            table = (root / "report/g1_final_table.csv").read_text(encoding="utf-8")
            self.assertIn("Stage1,0,400", table)
            self.assertIn("G1,400,800", table)
            for stem in ("g1_accuracy_curves", "g1_length_curves"):
                for suffix in ("png", "svg"):
                    self.assertGreater((root / f"report/{stem}.{suffix}").stat().st_size, 100)

    def test_wandb_payload_is_the_same_rows_as_local_aggregate(self):
        class FakeRun:
            def __init__(self):
                self.logged = None
                self.summary = {}
                self.finished = False
            def log(self, value): self.logged = value
            def finish(self): self.finished = True
        class FakeWandb(types.ModuleType):
            def __init__(self):
                super().__init__("wandb"); self.run = FakeRun()
            def init(self, **kwargs): self.init_kwargs = kwargs; return self.run
            def Table(self, columns, data): return {"columns": columns, "data": data}
        fake = FakeWandb()
        fake.plot = types.SimpleNamespace(line_series=lambda **kwargs: kwargs)
        with workspace_temp() as tmp:
            root = Path(tmp)
            rows = aggregate_rows(*self.build_validations(root))
            aggregate = write_aggregates(root / "aggregate", rows)
            options = {"mode": "offline", "project": "test", "entity": None,
                       "group": "G1-TP1x3-GPU567"}
            with patch.dict(sys.modules, {"wandb": fake}):
                receipt = write_wandb_summary(root, rows, aggregate, options, "sweep")
            table = fake.run.logged["checkpoint_metrics"]
            self.assertEqual(table["columns"], list(AGGREGATE_FIELDS))
            self.assertEqual(table["data"], [[row[field] for field in AGGREGATE_FIELDS]
                                               for row in rows])
            self.assertEqual(receipt["aggregate"], aggregate)
            self.assertTrue(fake.run.finished)
            self.assertEqual(fake.init_kwargs["config"]["parallel_workers"], 3)
            self.assertEqual(fake.init_kwargs["config"]["tensor_parallel_size_per_worker"], 1)
            self.assertNotIn("tensor_parallel_size", fake.init_kwargs["config"])
            # A matching receipt is reused and never creates a duplicate summary run.
            with patch.dict(sys.modules, {"wandb": types.ModuleType("wandb")}):
                self.assertEqual(write_wandb_summary(root, rows, aggregate, options, "sweep"), receipt)


class ResourceLayoutTests(unittest.TestCase):
    def test_three_way_smoke_covers_six_benchmarks_with_single_gpu_commands(self):
        self.assertEqual({name for names in ASSIGNMENTS.values() for name in names},
                         set(SIX_BENCHMARKS))
        self.assertTrue(all(len(names) == 2 for names in ASSIGNMENTS.values()))
        with workspace_temp() as tmp:
            root = Path(tmp)
            args = types.SimpleNamespace(
                wandb_mode="disabled", wandb_project="test", wandb_entity=None,
                terminal_progress="off")
            for gpu, benchmarks in ASSIGNMENTS.items():
                _, command = smoke_command(args, root / "formal", root / "suite",
                                           root / "smoke", root / "model", gpu, benchmarks)
                values = [str(value) for value in command]
                self.assertEqual(values[values.index("--gpus") + 1], gpu)
                start = values.index("--benchmarks") + 1
                end = values.index("--seed")
                self.assertEqual(tuple(values[start:end]), benchmarks)

    def test_wandb_child_name_includes_sweep_identity(self):
        class FakeRun:
            def log(self, value): pass
            def finish(self, **kwargs): pass
        class FakeWandb:
            def init(self, **kwargs): self.kwargs = kwargs; return FakeRun()
        with workspace_temp() as tmp:
            args = types.SimpleNamespace(
                wandb_mode="offline", wandb_project="test", wandb_entity=None,
                wandb_group="G1-step020-TP1-GPU5-sweepGPU567",
                terminal_progress="off", seed=CORE_PROTOCOL["seed"])
            fake = FakeWandb()
            directory = Path(tmp) / "aime24"
            directory.mkdir()
            tracker = RolloutTracking(args, directory,
                                      {"parameters": {}, "fingerprint": "rollout"},
                                      wandb_module=fake)
            with patch("entropy_replay.tracking.require_tracking_runtime"), \
                    patch("entropy_replay.tracking.configure_environment"):
                tracker.start()
            self.assertEqual(
                fake.kwargs["name"],
                "G1-step020-TP1-GPU5-sweepGPU567-aime24-attempt1")
            tracker.finish({})

    def test_checkpoint_child_command_is_bound_to_one_worker_gpu(self):
        with workspace_temp() as tmp:
            root = Path(tmp)
            args = types.SimpleNamespace(
                wandb_mode="disabled", wandb_project="test", wandb_entity=None,
                terminal_progress="off")
            with patch("evaluate_stage2_checkpoint_sweep._run") as launch:
                _evaluate(args, root / "formal", root / "suite", root / "sweep",
                          root / "model", 80, "5")
            command = [str(value) for value in launch.call_args.args[0]]
            self.assertEqual(command[command.index("--gpus") + 1], "5")
            group = command[command.index("--wandb-group") + 1]
            self.assertIn("G1-step080-TP1-GPU5-sweepGPU567", group)

    def test_gpu567_query_never_mentions_old_cards(self):
        from entropy_replay.resources import gpu_snapshot
        for gpu in ("5", "6", "7"):
            completed = subprocess.CompletedProcess([], 0, stdout=f"{gpu}, GPU-test-{gpu}, 1")
            with patch("entropy_replay.resources.subprocess.run", return_value=completed) as call:
                self.assertEqual(tuple(gpu_snapshot(gpu)), (gpu,))
                query = call.call_args.args[0]
                self.assertIn(f"--id={gpu}", query)
                self.assertNotIn("--id=0,1,2,3", query)

    def test_evaluation_argument_layer_accepts_gpu567_but_pool_protocol_remains_tp4(self):
        from pre_rollout_diagnostics import parser as rollout_parser, validate_args
        with workspace_temp() as tmp:
            root = Path(tmp)
            model = root / "model"; model.mkdir()
            data = root / "data.parquet"; data.write_bytes(b"x")
            common = ["--model-path", str(model), "--data-path", str(data),
                      "--output-dir", str(root / "output"), "--wandb-mode", "disabled"]
            evaluation = rollout_parser().parse_args(
                [*common, "--gpus", "5", "--tensor-parallel-size", "1", "--evaluation-mode"])
            validate_args(evaluation)
            pool = rollout_parser().parse_args(
                [*common, "--gpus", "5,6,7", "--tensor-parallel-size", "3"])
            with self.assertRaisesRegex(ValueError, "Pool collection"):
                validate_args(pool)
            original = rollout_parser().parse_args(common)
            validate_args(original)

    def test_qwen_two_kv_heads_reject_tp3_before_gpu_start(self):
        config = {"num_attention_heads": 12, "num_key_value_heads": 2}
        with self.assertRaisesRegex(ValueError, "2 KV heads.*TP3"):
            validate_tensor_parallel_config(config, 3)
        self.assertEqual(validate_tensor_parallel_config(config, 2)["tensor_parallel_size"], 2)
        self.assertEqual(validate_tensor_parallel_config(config, 4)["tensor_parallel_size"], 4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
