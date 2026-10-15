"""【CPU验收】测试配置/排队/落盘/恢复/报告边界；不替代四卡GPU验收。"""
from __future__ import annotations
import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from entropy_replay.config import MODES, profile_overrides, validate_args
from entropy_replay.train import parser as training_parser
from entropy_replay.benchmarks import convert_rows, SIX_BENCHMARKS, EXPECTED_ROWS, answer_text
from entropy_replay.observations import parse_metric_line, trajectory_metrics, record_training
from entropy_replay.reporting import lac, metric_rows, cache_formulas, read_results
from entropy_replay.fingerprint import signed, write_json_new
import run_entropy_replay_pipeline as pipeline


def trajectories(step=1, rows=256):
    return [{"step": step, "question_group_id": f"q{i//4}", "response_token_length": 4,
             "output": "same" if i%4<3 else "other", "score": 1 if i%4 < 2 else 0,
             "observed_eos": True, "at_response_limit": False, "possibly_truncated": False}
            for i in range(rows)]


def write_rollouts(root, step=1, rows=256):
    target = Path(root) / "online_rollouts"
    target.mkdir(exist_ok=True)
    (target / f"{step}.jsonl").write_text(
        "".join(json.dumps(r)+"\n" for r in trajectories(step,rows)), encoding="utf-8")


class ConfigTests(unittest.TestCase):
    def test_checkpoint_interval_for_both_stages_and_explicit_override(self):
        for phase in ("stage1", "stage2"):
            flags = ["--phase", phase, "--train-file", "/data", "--run-dir", "/run",
                     "--wandb-mode", "disabled",
                     "--model-path" if phase == "stage1" else "--stage1-model", "/model"]
            for extra, expected in (([], 20), (["--save-freq", "7"], 7)):
                with self.subTest(phase=phase, save_freq=expected):
                    args = training_parser().parse_args(flags + extra)
                    validate_args(args)
                    values = {k: json.loads(v) for k, v in
                              (x.split("=", 1) for x in profile_overrides(args, "/model"))}
                    self.assertEqual(args.save_freq, expected)
                    self.assertEqual(values["trainer.save_freq"], expected)
                    self.assertEqual(values["trainer.test_freq"], 50)

    def test_missing_checkpoint_interval_uses_twenty_step_fallback(self):
        args = training_parser().parse_args(["--stage1-model", "/model", "--train-file", "/data",
                                             "--run-dir", "/run", "--wandb-mode", "disabled"])
        del args.save_freq
        validate_args(args)
        values = {k: json.loads(v) for k, v in
                  (x.split("=", 1) for x in profile_overrides(args, "/model"))}
        self.assertEqual(values["trainer.save_freq"], 20)

    def test_invalid_checkpoint_interval_is_rejected(self):
        args = training_parser().parse_args(["--stage1-model", "/model", "--train-file", "/data",
                                             "--run-dir", "/run", "--save-freq", "0"])
        with self.assertRaises(ValueError):
            validate_args(args)

    def test_mode_order(self):
        self.assertEqual(MODES, ("none", "short_correct", "random_correct"))
    def test_profile_parameters(self):
        args = training_parser().parse_args(["--stage1-model", "/model", "--train-file", "/data",
                                             "--run-dir", "/run", "--wandb-mode", "disabled"])
        values = {k:json.loads(v) for k,v in (x.split("=",1) for x in profile_overrides(args,"/model"))}
        expected = {"data.train_batch_size":64, "actor_rollout_ref.rollout.n":4,
                    "actor_rollout_ref.actor.ppo_mini_batch_size":16,
                    "actor_rollout_ref.actor.optim.lr":1e-6, "data.max_response_length":8192,
                    "trainer.total_training_steps":400, "actor_rollout_ref.actor.entropy_coeff":0.0}
        for key,value in expected.items():
            self.assertEqual(values[key],value)
        self.assertEqual(values["trainer.logger"],["console"])
        self.assertEqual(values["trainer.rollout_data_dir"],"/run/online_rollouts" if os.name!="nt"
                         else str(Path("/run").resolve()/"online_rollouts"))
    def test_help_no_gpu_import(self):
        import subprocess
        code = ("import runpy,sys; sys.argv=['train','--help']; "
                "\ntry: runpy.run_module('entropy_replay.train',run_name='__main__')"
                "\nexcept SystemExit as e: assert e.code==0"
                "\nassert not any(x in sys.modules for x in ['torch','ray','vllm','wandb'])")
        result = subprocess.run([sys.executable,"-B","-c",code], cwd=ROOT,
                                env={**os.environ,"PYTHONPATH":str(ROOT)}, capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(result.returncode,0,result.stderr)


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.root=Path(self.temp.name)
        stage1=self.root/"stage1"; (stage1/"wandb/run").mkdir(parents=True)
        (stage1/"wandb/run/run.wandb").write_text("stub")
        self.args=argparse.Namespace(run_dir=str(self.root/"outputs/entropy_replay/new"),
                  stage1_run=str(stage1),base_model=str(self.root/"base"),data_dir=str(self.root/"data"),
                  gsm8k_file=str(self.root/"gsm.jsonl"),seed=20261007,wandb_mode="disabled",
                  wandb_project="test",wandb_entity=None)
    def tearDown(self): self.temp.cleanup()
    def build(self):
        with patch.object(pipeline,"ROOT",self.root):
            return pipeline.build_tasks(self.args)
    def test_dry_plan_no_write(self):
        run,tasks,spec=self.build()
        self.assertFalse(run.exists())
        self.assertGreater(len(tasks),40)
    def test_training_order(self):
        _,tasks,_=self.build()
        names=[t["name"] for t in tasks]
        ordered=[t["name"] for t in tasks if t["kind"]=="train"]
        self.assertEqual(ordered,["acceptance_none","train_none","train_short_correct","train_random_correct"])
        self.assertLess(names.index("train_none"), names.index("collect_pool"))
        self.assertLess(names.index("eval_none"), names.index("train_short_correct"))
    def test_same_model_no_pool_none(self):
        _,tasks,_=self.build()
        train=[t for t in tasks if t["kind"]=="train"]
        models=[t["command"][t["command"].index("--stage1-model")+1] for t in train]
        self.assertEqual(len(set(models)),1)
        self.assertNotIn("--pool-dir",train[1]["command"])
        self.assertEqual([t["steps"] for t in train],[2,400,400,400])
    def test_pipeline_checkpoint_interval_and_acceptance_override(self):
        _, tasks, _ = self.build()
        for task in (t for t in tasks if t["kind"] == "train"):
            cmd = task["command"]
            acceptance = task["name"] == "acceptance_none"
            self.assertEqual(cmd[cmd.index("--save-freq") + 1], "1" if acceptance else "20")
            self.assertEqual(cmd[cmd.index("--test-freq") + 1], "1" if acceptance else "50")

    def test_edcr_checkpoint_interval_and_acceptance_override(self):
        spec = importlib.util.spec_from_file_location(
            "_checkpoint20_edcr_queue", ROOT / "scripts/run_entropy_edcr_suite.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for steps in (2, 100, 400):
            args = module.parser().parse_args([
                "--stage1-model", "/model", "--train-file", "/data", "--val-file", "/val",
                "--run-dir", str(self.root / "edcr"), "--pool-dir", "/pool",
                "--steps", str(steps)])
            for group in module.ORDER:
                with self.subTest(steps=steps, group=group):
                    cmd = module.command(args, group)
                    self.assertEqual(cmd[cmd.index("--save-freq") + 1], "1" if steps == 2 else "20")
                    self.assertEqual(cmd[cmd.index("--test-freq") + 1], "1" if steps == 2 else "50")

    def test_three_mode_suite_forwards_checkpoint_interval(self):
        spec = importlib.util.spec_from_file_location(
            "_checkpoint20_stage2_queue", ROOT / "scripts/run_entropy_replay_stage2_suite.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for extra, expected in (([], "20"), (["--save-freq", "7"], "7")):
            args = module.parser().parse_args([
                "--stage1-model", "/model", "--train-file", "/data", "--pool-dir", "/pool",
                "--run-dir", str(self.root / "stage2"), *extra])
            for mode in MODES:
                with self.subTest(mode=mode, save_freq=expected):
                    cmd = module.command(args, mode)
                    self.assertEqual(cmd[cmd.index("--save-freq") + 1], expected)
                    self.assertEqual(cmd[cmd.index("--test-freq") + 1], "50")

    def test_all_inference_four_cards(self):
        _,tasks,_=self.build()
        for task in tasks:
            cmd=task["command"]
            if "--gpus" in cmd: self.assertEqual(cmd[cmd.index("--gpus")+1],"0,1,2,3")
            if task["kind"]=="eval":
                self.assertEqual(cmd[cmd.index("--response-length")+1],"32768")
                self.assertEqual(cmd[cmd.index("--batch-size")+1],"16")
    def test_curve_global_axis(self):
        _,_,spec=self.build()
        for name in pipeline.ORDER:
            self.assertEqual([p["global_step"] for p in spec["curve"] if p["model"]==name],
                             [400,500,600,700,800])
        self.assertEqual([m["key"] for m in spec["models"]],["base","stage1",*pipeline.ORDER])
    def test_old_output_refused(self):
        self.args.run_dir=str(self.root/"verl-train-main/outputs/run")
        with self.assertRaises(ValueError): self.build()
    def test_no_guess_wandb(self):
        (Path(self.args.stage1_run)/"wandb/run/second.wandb").write_text("other")
        with self.assertRaises(ValueError): self.build()
    def test_completed_child_adopted_without_retraining(self):
        directory=self.root/"completed";directory.mkdir()
        (directory/"execution_status.json").write_text('{"status":"completed"}')
        task={"name":"train_none","kind":"train","run":str(directory),
              "command":["trainer"],"outputs":[str(directory)]}
        with (patch.object(pipeline,"task_evidence",return_value={"hash":"verified"}),
              patch.object(pipeline.subprocess,"run") as call):
            self.assertEqual(pipeline.recover_completed_task(task,{}),{"hash":"verified"})
            self.assertIn("--verify-existing",call.call_args.args[0])
            self.assertNotIn("--resume",call.call_args.args[0])
    def test_incomplete_child_not_adopted(self):
        task={"name":"train_none","kind":"train","run":str(self.root/"missing"),
              "command":["trainer"],"outputs":[]}
        self.assertIsNone(pipeline.recover_completed_task(task,{}))
    def test_existing_cpu_output_must_verify(self):
        output=self.root/"suite_manifest.json";output.write_text("changed")
        task={"name":"prepare_eval","kind":"cpu","command":[],"outputs":[str(output)]}
        with patch.object(pipeline,"task_evidence",side_effect=ValueError("changed")):
            with self.assertRaises(ValueError): pipeline.recover_completed_task(task,{})


class ObservationTests(unittest.TestCase):
    def test_parse_completed_metric(self):
        row=parse_metric_line("(Task pid=1) step:2 - actor/entropy:0.2 - training/global_step:2 - actor/lr:1e-06")
        self.assertEqual(row["step"],2)
        self.assertEqual(row["metrics"]["actor/lr"],1e-6)
    def test_validation_not_completed(self):
        self.assertIsNone(parse_metric_line("step:0 - val-core/reward:0.5"))
        self.assertIsNone(parse_metric_line("step:1 - val-core/reward:0.5"))
    def test_numpy_scalar_repr(self):
        row=parse_metric_line("step:2 - training/global_step:np.int64(2) - actor/pg_loss:np.float64(-1.2e-3)")
        self.assertEqual(row["metrics"]["actor/pg_loss"],-1.2e-3)
    def test_nan_refused(self):
        with self.assertRaises(ValueError): parse_metric_line("step:1 - training/global_step:1 - actor/entropy:nan")
    def test_group_statistics(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_rollouts(tmp)
            values=trajectory_metrics(Path(tmp)/"online_rollouts/1.jsonl")
            self.assertEqual(values["online/accuracy"],.5)
            self.assertEqual(values["online/group_reward_variance_mean"],.25)
            self.assertEqual(values["online/text_duplicate_ratio"],.5)
    def test_partial_rollout_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_rollouts(tmp,rows=255)
            with self.assertRaises(ValueError): trajectory_metrics(Path(tmp)/"online_rollouts/1.jsonl")
    def test_recorder_local_no_duplicate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); write_rollouts(root)
            line="step:1 - actor/entropy:0.2 - training/global_step:1\n"
            # 与实际训练入口一致，指定末步，避免测试线程尚未读取日志就退出。
            with record_training(root,expected_steps=1):
                (root/"driver.log").write_text(line+line)
            rows=metric_rows(root/"training_metrics.jsonl")
            self.assertEqual(len(rows),1)
            self.assertEqual(rows[0]["metrics"]["online/accuracy"],.5)
    def test_restore_discards_old_future(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); write_rollouts(root,2)
            (root/"latest_checkpointed_iteration.txt").write_text("1")
            (root/"training_metrics.jsonl").write_text(
                json.dumps({"step":1,"metrics":{"actor/entropy":.3}})+"\n"+
                json.dumps({"step":2,"metrics":{"actor/entropy":99}})+"\n")
            (root/"driver.log").write_text("old partial attempt\n")
            with record_training(root,resume=True,expected_steps=2):
                with (root/"driver.log").open("a") as out:
                    out.write("step:2 - training/global_step:2 - actor/entropy:0.4\n")
            self.assertEqual([r["metrics"]["actor/entropy"] for r in metric_rows(root/"training_metrics.jsonl")],[.3,.4])
    def test_recorder_error_not_swallowed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with self.assertRaises(RuntimeError):
                with record_training(root,expected_steps=1,final_timeout=1):
                    (root/"driver.log").write_text("step:1 - training/global_step:1\n")
    def test_final_ray_log_delay(self):
        import threading,time
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); write_rollouts(root)
            def later():
                time.sleep(.1)
                (root/"driver.log").write_text("step:1 - training/global_step:1 - actor/entropy:0.2\n")
            with record_training(root,expected_steps=1,final_timeout=3):
                thread=threading.Thread(target=later);thread.start()
            thread.join()
            self.assertEqual(len(metric_rows(root/"training_metrics.jsonl")),1)
    def test_checkpoint_without_observation_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/"latest_checkpointed_iteration.txt").write_text("1")
            with self.assertRaises(ValueError):
                with record_training(root,resume=True): pass
    def test_missing_final_metric_times_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError):
                with record_training(tmp,expected_steps=1,final_timeout=.1): pass


class BenchmarkTests(unittest.TestCase):
    def test_six_sizes(self):
        self.assertEqual(sum(EXPECTED_ROWS.values()),2879)
        self.assertEqual(len(SIX_BENCHMARKS),6)
    def test_multi_answer_preserved(self):
        for name in ("minerva","olympiad"):
            rows=convert_rows([{"prompt":[{"role":"user","content":"q"}],
                               "reward_model":{"ground_truth":["1","2"]}}],name)
            self.assertEqual(rows[0]["reward_model"]["ground_truth"],["1","2"])
    def test_gsm_no_solution_leak(self):
        row=convert_rows([{"question":"q","answer":"secret reasoning #### 1,000"}],"gsm8k")[0]
        self.assertNotIn("secret",row["prompt"][0]["content"])
        self.assertEqual(row["reward_model"]["ground_truth"],"1000")
    def test_duplicate_question_refused(self):
        row={"prompt":[{"role":"user","content":"q"}],"reward_model":{"ground_truth":"1"}}
        with self.assertRaises(ValueError): convert_rows([row,row],"aime24")
    def test_empty_multi_answer_refused(self):
        with self.assertRaises(ValueError): convert_rows(
            [{"prompt":[{"role":"user","content":"q"}],"reward_model":{"ground_truth":[]}}],"minerva")
    @unittest.skipUnless(importlib.util.find_spec("pyarrow"),"需要已有pyarrow")
    def test_six_suite_and_old_three_suite(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        from entropy_replay.benchmarks import prepare_suite, suite_inputs, BENCHMARKS
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); inputs={}
            for name in SIX_BENCHMARKS:
                path=root/(name+".parquet")
                row=({"question":"q","answer":"solution #### 1"} if name=="gsm8k" else
                     {"prompt":[{"role":"user","content":"q"}],
                      "reward_model":{"ground_truth":["1","2"] if name in ("minerva","olympiad") else "1"}})
                pq.write_table(pa.Table.from_pylist([row]),path);inputs[name]=path
            six=prepare_suite(inputs,root/"six",strict_sizes=False)
            _, full=suite_inputs(root/"six","full")
            self.assertEqual(set(full),set(SIX_BENCHMARKS))
            self.assertEqual(pq.read_table(full["minerva"]).to_pylist()[0]["reward_model"]["ground_truth"],["1","2"])
            prepare_suite({k:inputs[k] for k in BENCHMARKS},root/"three",strict_sizes=False)
            self.assertEqual(set(suite_inputs(root/"three","full")[1]),set(BENCHMARKS))


class ReportTests(unittest.TestCase):
    def test_lac_formula(self): self.assertAlmostEqual(lac(80,25,100),80*math.sqrt(.75))
    def test_lac_equal_length(self): self.assertEqual(lac(80,100,100),0)
    def test_lac_longer_not_zero(self): self.assertIsNone(lac(80,101,100))
    def test_lac_missing(self): self.assertIsNone(lac(80,20,None))
    def test_lac_invalid(self):
        for values in ((80,20,0),(101,20,100),(80,-1,100),(80,20,math.nan)):
            with self.assertRaises(ValueError): lac(*values)
    @unittest.skipUnless(importlib.util.find_spec("openpyxl"),"需要已有openpyxl")
    def test_live_formula_and_numeric_cache(self):
        from openpyxl import Workbook,load_workbook
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"report.xlsx"; wb=Workbook(); ws=wb.active
            ws["A1"]=80;ws["B1"]=25;ws["C1"]=100;ws["D1"]="=A1*SQRT(1-B1/C1)"
            ws["D2"]='=IF(ISNUMBER(A2),A2,"未测")'
            wb.save(path)
            cache_formulas(path,{"D1":lac(80,25,100),"D2":"未测"})
            formulas=load_workbook(path,data_only=False,read_only=True)
            values=load_workbook(path,data_only=True,read_only=True)
            try:
                formula_rows=list(formulas.active.iter_rows(values_only=True))
                value_rows=list(values.active.iter_rows(values_only=True))
                self.assertEqual(formula_rows[0][3],"=A1*SQRT(1-B1/C1)")
                self.assertAlmostEqual(value_rows[0][3],lac(80,25,100))
                self.assertEqual(value_rows[1][3],"未测")
            finally:
                formulas.close();values.close()
                __import__("gc").collect()
    def test_missing_report_is_missing(self):
        with tempfile.TemporaryDirectory() as tmp: self.assertEqual(read_results(tmp),({},None))
    @unittest.skipUnless(importlib.util.find_spec("matplotlib") and importlib.util.find_spec("openpyxl"),
                         "需要已有绘图与Excel依赖")
    def test_report_integration_synthetic_only(self):
        from entropy_replay.reporting import build_report
        from openpyxl import load_workbook
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            protocol={"seed":20261008,"samples":1,"batch_size":16,"prompt_length":4096,
                      "response_length":32768,"gpus":"0,1,2,3"}
            models=[]
            for key,label,accuracy,length in [("base","Base",.7,2000),("stage1","Stage1",.6,500),
                                              ("none","Original stage2",.8,1000),
                                              ("short_correct","Short-correct replay",None,None),
                                              ("random_correct","Random-correct replay",None,None)]:
                directory=root/key
                models.append({"key":key,"label":label,"evaluation":str(directory)})
                if accuracy is None: continue
                directory.mkdir()
                manifest=signed({"schema_version":1,"protocol":protocol,"suite_fingerprint":"SYNTHETIC_QA_ONLY"})
                write_json_new(directory/"evaluation_suite_manifest.json",manifest)
                reports={name:{"questions":EXPECTED_ROWS[name],"trajectories":EXPECTED_ROWS[name],
                               "accuracy":accuracy,"length_mean":length,"prompt_truncated_rate":0}
                         for name in SIX_BENCHMARKS}
                write_json_new(directory/"benchmark_results.json",
                               {"subset":"full","protocol":protocol,"reports":reports,
                                "evaluation_suite_fingerprint":manifest["fingerprint"]})
            spec={"models":models,"curve":[{"model":"stage1","global_step":0,"evaluation":str(root/"base")},
                                            {"model":"stage1","global_step":400,"evaluation":str(root/"stage1")},
                                            {"model":"none","global_step":800,"evaluation":str(root/"none")}]}
            path=root/"SYNTHETIC_QA_SPEC.json";path.write_text(json.dumps(spec))
            build_report(path,root/"qa")
            wb=load_workbook(root/"qa/results.xlsx",data_only=True,read_only=True)
            try:
                rows=list(wb["Results"].iter_rows(values_only=True))
                self.assertAlmostEqual(rows[4][9],80*math.sqrt(.5))
                self.assertEqual(rows[5][9],"未测")
                self.assertEqual(rows[2][9],"-")
            finally:
                wb.close();__import__("gc").collect()
            for stem in ("main_table","accuracy_length","online_entropy","fixed_prefix_entropy"):
                for suffix in ("png","svg"):
                    self.assertGreater((root/f"qa/{stem}.{suffix}").stat().st_size,100)


class TorchTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("torch"),"需要已有CPU torch")
    def test_reward_tensor_identical_and_metadata(self):
        import torch
        from types import SimpleNamespace
        from entropy_replay.observations import ObservedReward
        tensor=torch.tensor([[0.,1.],[0.,0.]])
        def original(data,return_dict=False):
            return {"reward_tensor":tensor,"reward_extra_info":{}} if return_dict else tensor
        data=SimpleNamespace(batch={"responses":torch.tensor([[10,99],[11,12]]),
                 "attention_mask":torch.tensor([[1,1,1],[1,1,1]])},non_tensor_batch={"uid":["a","b"]})
        wrapper=ObservedReward(original,[99],first_step=51)
        result=wrapper(data,return_dict=True)
        self.assertIs(result["reward_tensor"],tensor)
        self.assertTrue(torch.equal(result["reward_tensor"],tensor))
        self.assertEqual(result["reward_extra_info"]["observed_eos"],[True,False])
        self.assertEqual(result["reward_extra_info"]["training_observation_step"],[51,51])
        self.assertIs(wrapper(data),tensor)
    @unittest.skipUnless(importlib.util.find_spec("torch"),"需要已有CPU torch")
    def test_full_vocab_entropy(self):
        import torch
        from entropy_replay.entropy_probe import full_entropy
        values=full_entropy(torch.tensor([[0.,0.],[10.,-10.]]))
        self.assertAlmostEqual(values[0].item(),math.log(2),places=6)
        self.assertLess(values[1].item(),1e-5)


class ResourceTests(unittest.TestCase):
    def test_snapshot_only_four_cards(self):
        import subprocess
        from entropy_replay.resources import gpu_snapshot
        lines="\n".join(f"{i}, GPU-test-{i}, 1" for i in range(4))
        with patch("entropy_replay.resources.subprocess.run",return_value=subprocess.CompletedProcess([],0,stdout=lines)) as call:
            self.assertEqual(set(gpu_snapshot()),set("0123"))
            self.assertIn("--id=0,1,2,3",call.call_args.args[0])
    def test_missing_card_not_idle(self):
        import subprocess
        from entropy_replay.resources import gpu_snapshot
        with patch("entropy_replay.resources.subprocess.run",return_value=subprocess.CompletedProcess([],0,stdout="0, GPU-test, 1")):
            with self.assertRaises(ValueError): gpu_snapshot()
    @unittest.skipIf(os.name=="nt","fcntl锁需要Linux")
    def test_lease_sets_numeric_ids_and_keeps_uuids(self):
        import entropy_replay.resources as resources
        with (tempfile.TemporaryDirectory() as tmp,
              patch.object(resources,"PROJECT_ROOT",Path(tmp)),
              patch.object(resources,"gpu_snapshot",return_value={str(i):(f"GPU-test-{i}",1) for i in range(4)}),
              patch.dict(os.environ,{},clear=False)):
            with resources.gpu_lease():
                self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"],"0,1,2,3")
                self.assertEqual([int(x) for x in os.environ["CUDA_VISIBLE_DEVICES"].split(",")],[0,1,2,3])
                self.assertEqual(os.environ["ENTROPY_GPU_UUIDS"],"GPU-test-0,GPU-test-1,GPU-test-2,GPU-test-3")
    @unittest.skipIf(os.name=="nt","fcntl锁需要Linux")
    def test_lease_excludes_second_task(self):
        import threading,time
        import entropy_replay.resources as resources
        entered=threading.Event()
        with (tempfile.TemporaryDirectory() as tmp,
              patch.object(resources,"PROJECT_ROOT",Path(tmp)),
              patch.object(resources,"gpu_snapshot",return_value={str(i):(f"GPU-test-{i}",1) for i in range(4)}),
              patch.dict(os.environ,{},clear=False)):
            def second():
                with resources.gpu_lease(): entered.set()
            with resources.gpu_lease():
                thread=threading.Thread(target=second);thread.start()
                time.sleep(.05);self.assertFalse(entered.is_set())
            thread.join(3)
            self.assertFalse(thread.is_alive());self.assertTrue(entered.is_set())


if __name__=="__main__":
    unittest.main(verbosity=2)
