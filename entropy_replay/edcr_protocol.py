"""【独立实验协议】G0～G5不改变旧MODES或旧队列默认含义。"""
from __future__ import annotations
import json
from pathlib import Path
import copy
from .config import DEFAULT_SAVE_FREQ

GROUPS = {
    "G0": {"mode":"none", "policy":"full", "entropy":0., "label":"GRPO-only"},
    "G1": {"mode":"short_correct", "policy":"full", "entropy":0., "label":"Full short-correct replay"},
    "G2": {"mode":"short_correct", "policy":"entropy_direction", "entropy":0., "label":"EDCR"},
    "G3": {"mode":"none", "policy":"full", "entropy":.001, "label":"Entropy bonus 0.001"},
    "G4": {"mode":"short_correct", "policy":"random_matched", "entropy":0., "label":"Random matched tokens"},
    "G5": {"mode":"short_correct", "policy":"strength_matched", "entropy":0., "label":"Strength-matched replay"},
}
ORDER = ("G0", "G1", "G2", "G4", "G5", "G3")


def paired_scientific_config(config):
    """公平G1/G2：仅忽略运行路径/追踪/恢复与指定token策略差异。"""
    value=copy.deepcopy(config)
    trainer=value["trainer"]
    for key in ("default_local_dir","rollout_data_dir","resume_mode","logger","project_name","experiment_name"):
        trainer.pop(key,None)
    replay=value["actor_rollout_ref"]["actor"].get("replay",{})
    for key in ("metrics_path","token_policy","algorithm_version"):
        replay.pop(key,None)
    return value


def completed_run(run, steps):
    run = Path(run)
    status = run / "execution_status.json"
    if not status.is_file() or json.loads(status.read_text()).get("status") != "completed":
        return False
    if int((run / "latest_checkpointed_iteration.txt").read_text()) != steps:
        raise ValueError("Completed run checkpoint step differs")
    rows = [json.loads(line) for line in (run / "training_metrics.jsonl").read_text().splitlines()]
    if [r["step"] for r in rows] != list(range(1, steps+1)):
        raise ValueError("Completed run has missing/duplicated scalar steps")
    if any(not (run / "online_rollouts" / f"{step}.jsonl").is_file() for step in range(1,steps+1)):
        raise ValueError("Completed run has missing online trajectories")
    return True


def coverage_review(g2_run, window=20):
    """止损只看已完成步骤，不纳入checkpoint后失败步骤或重复追加记录。"""
    from .fingerprint import read_signed
    run = Path(g2_run)
    manifest = read_signed(run / "run_manifest.json")
    replay = manifest["resolved_config"]["actor_rollout_ref"]["actor"].get("replay", {})
    if replay.get("token_policy") != "entropy_direction":
        raise ValueError("Review requires G2 entropy_direction run")
    rows = [json.loads(line) for line in (run / "training_metrics.jsonl").read_text().splitlines()]
    selected = rows[-window:]
    if not selected or any("replay/selected_ratio" not in r["metrics"] for r in selected):
        raise ValueError("No complete G2 token coverage metrics")
    ratio = sum(r["metrics"]["replay/selected_ratio"] for r in selected)/len(selected)
    return {"run_fingerprint":manifest["fingerprint"], "completed_steps":len(rows),
            "window":len(selected), "coverage_mean":ratio, "coverage_stop":ratio < .05}


def validate_formal_review(path, expected=None):
    from .fingerprint import read_signed
    review = read_signed(path)
    if review.get("allow_formal") is not True or not review.get("development_review"):
        raise ValueError("Need explicit training-internal pilot review, not a test-driven parameter choice")
    current = coverage_review(review["g2_run"])
    if current != review["coverage"] or current["coverage_stop"] or current["completed_steps"] != 100:
        raise ValueError("Pilot review changed, coverage<5%, or pilot is not 100 complete steps")
    if not completed_run(review["g2_run"], 100):
        raise ValueError("G2 pilot not completed")
    if expected is not None:
        if not expected.pool_dir:
            raise ValueError("Formal review must declare the approved pool identity, even for a no-replay-only group")
        pilot=read_signed(Path(review["g2_run"])/"run_manifest.json")
        from .fingerprint import experiment_sources, file_sha256, model_identity
        if (pilot["model_identity"] != model_identity(expected.stage1_model)
                or pilot["train_sha256"] != file_sha256(expected.train_file)
                or pilot["val_sha256"] != file_sha256(expected.val_file)
                or pilot["seed"] != expected.seed
                or pilot["external_and_grading_source_sha256"] != experiment_sources()
                or pilot["pool_fingerprint"] != read_signed(Path(expected.pool_dir)/"manifest.json")["fingerprint"]):
            raise ValueError("Formal stage1/data/seed/pool/source differs from the approved pilot")
        cfg=pilot["resolved_config"]
        actor=cfg["actor_rollout_ref"]["actor"]
        rollout=cfg["actor_rollout_ref"]["rollout"]
        replay=actor["replay"]
        if (cfg["data"]["train_batch_size"] != 64 or cfg["data"]["max_prompt_length"] != 1024
                or cfg["data"]["max_response_length"] != 8192 or actor["optim"]["lr"] != 1e-6
                or actor["entropy_coeff"] != 0 or rollout["temperature"] != 1 or rollout["n"] != 4
                or rollout["top_p"] != 1 or rollout["top_k"] != -1
                or replay["alpha"] != .05 or replay["count"] != 8
                or replay["short_fraction"] != .25 or replay["direction_eps"] != 1e-6):
            raise ValueError("Approved pilot differs from the fixed EDCR scientific profile")
        if (actor["ppo_mini_batch_size"]!=16 or actor["ppo_max_token_len_per_gpu"]!=9216
                or actor["ulysses_sequence_parallel_size"]!=4 or actor["fsdp_config"]["fsdp_size"]!=4
                or actor["clip_ratio_low"]!=.2 or actor["clip_ratio_high"]!=.28
                or actor["grad_clip"]!=1 or actor["loss_agg_mode"]!="token-mean"
                or actor["ppo_epochs"]!=1 or actor["use_kl_loss"]
                or rollout["tensor_model_parallel_size"]!=4 or rollout["gpu_memory_utilization"]!=.7
                or actor["optim"]["lr_warmup_steps"]!=10 or actor["optim"]["weight_decay"]!=.1
                or cfg["trainer"]["save_freq"]!=DEFAULT_SAVE_FREQ or cfg["trainer"]["test_freq"]!=50):
            raise ValueError("Approved pilot parallel/optimization/budget settings differ from formal profile")
        # 比较当前profile中每一项科学覆盖值；不把手写子集当完整协议。
        from .train import parser
        from .config import profile_overrides
        candidate=parser().parse_args(["--stage1-model",expected.stage1_model,
            "--train-file",expected.train_file,"--val-file",expected.val_file,"--run-dir",expected.run_dir])
        operational={"actor_rollout_ref.model.path","trainer.default_local_dir","trainer.rollout_data_dir",
            "trainer.total_training_steps","trainer.resume_mode","trainer.logger","trainer.project_name","trainer.experiment_name"}
        for entry in profile_overrides(candidate,expected.stage1_model):
            name,raw=entry.lstrip("+").split("=",1)
            if name in operational:continue
            actual=cfg
            for part in name.split("."):actual=actual[part]
            if actual!=json.loads(raw):
                raise ValueError(f"Approved pilot scientific override differs: {name}")
    return review
