"""Immutable contracts, aggregation, plots, and W&B summary for the G1 sweep."""
from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
import secrets

from .benchmarks import EXPECTED_ROWS, SIX_BENCHMARKS, suite_inputs
from .evaluation import load_evaluation, summarize
from .fingerprint import digest, file_sha256, read_signed, signed, write_json_new
from .reporting import DISPLAY


SCHEMA_VERSION = 1
CORE_PROTOCOL = {
    "seed": 20261008,
    "samples": 1,
    "batch_size": 16,
    "prompt_length": 4096,
    "response_length": 32768,
}
AGGREGATE_FIELDS = (
    "group", "source_stage", "stage2_step", "global_step", "benchmark",
    "accuracy", "length_mean", "format_rate", "at_limit_rate",
    "judge_error_rate", "prompt_truncated_rate", "questions", "trajectories",
    "physical_gpus", "tensor_parallel_size",
)
TOPOLOGY_CAVEAT = (
    "Stage1 was measured with its recorded inference topology while G1 checkpoints "
    "are distributed across three independent TP1 workers on physical GPUs 5,6,7. "
    "The curves compare model states, but the inference topology is not numerically identical."
)


def checkpoint_steps(start=20, stop=400, interval=20):
    if any(not isinstance(value, int) for value in (start, stop, interval)):
        raise TypeError("Checkpoint bounds and interval must be integers")
    if start < 1 or stop < start or interval < 1 or (stop - start) % interval:
        raise ValueError("Checkpoint range must be positive, ascending, and exactly divisible")
    return list(range(start, stop + 1, interval))


def validate_suite(directory):
    manifest, inputs = suite_inputs(directory, "full")
    if len(inputs) != len(SIX_BENCHMARKS) or set(inputs) != set(SIX_BENCHMARKS):
        raise ValueError("Stage2 requires the complete full six-benchmark suite")
    for name, path in inputs.items():
        entry = manifest["datasets"]["full"][name]
        if entry["rows"] != EXPECTED_ROWS[name]:
            raise ValueError(f"{name}: expected {EXPECTED_ROWS[name]} full-suite rows")
        if not Path(path).is_file():
            raise FileNotFoundError(path)
    return manifest, inputs


def _resource_layout(protocol, declared=None):
    declared = declared or {}
    gpus = declared.get("physical_gpus", protocol.get("gpus"))
    if not isinstance(gpus, str) or not gpus:
        raise ValueError("Evaluation protocol does not record physical GPUs")
    ids = gpus.split(",")
    if any(not value.isdigit() for value in ids) or len(set(ids)) != len(ids):
        raise ValueError("Evaluation protocol has invalid physical GPU IDs")
    tp = declared.get("tensor_parallel_size", protocol.get("tensor_parallel_size", len(ids)))
    if not isinstance(tp, int) or tp < 1 or tp != len(ids):
        raise ValueError("Evaluation TP must equal the number of recorded physical GPUs")
    expected_local = ",".join(map(str, range(len(ids))))
    if declared and declared.get("cuda_local_devices") != expected_local:
        raise ValueError("Evaluation CUDA-local device mapping does not match physical GPU visibility")
    return {"physical_gpus": gpus, "tensor_parallel_size": tp}


def validate_evaluation(directory, suite_manifest, expected_model_identity=None,
                        require_runtime_receipt=False):
    directory = Path(directory).resolve(strict=True)
    manifest = read_signed(directory / "evaluation_suite_manifest.json")
    result_path = directory / "benchmark_results.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    suite_fingerprint = suite_manifest.get("fingerprint")
    suite_datasets = suite_manifest.get("datasets", {}).get("full", {})
    if set(suite_datasets) != set(SIX_BENCHMARKS):
        raise ValueError("Benchmark suite manifest is not the complete full six-benchmark suite")
    if manifest.get("suite_fingerprint") != suite_fingerprint:
        raise ValueError(f"Evaluation uses a different benchmark suite: {directory}")
    if expected_model_identity is not None and manifest.get("model_identity") != expected_model_identity:
        raise ValueError(f"Evaluation belongs to a different model: {directory}")
    benchmarks = manifest.get("benchmarks", ())
    if (manifest.get("subset") != "full" or len(benchmarks) != len(SIX_BENCHMARKS)
            or set(benchmarks) != set(SIX_BENCHMARKS)):
        raise ValueError(f"Evaluation is not the complete six-benchmark suite: {directory}")
    protocol = manifest.get("protocol", {})
    if any(protocol.get(key) != value for key, value in CORE_PROTOCOL.items()):
        raise ValueError(f"Evaluation sampling/length protocol differs: {directory}")
    fields = set(protocol)
    core_fields = set(CORE_PROTOCOL)
    if (("resources" in manifest and fields != core_fields)
            or ("resources" not in manifest
                and fields not in (core_fields | {"gpus"},
                                   core_fields | {"gpus", "tensor_parallel_size"}))):
        raise ValueError(f"Evaluation mixes scientific protocol and resource topology fields: {directory}")
    resources = _resource_layout(protocol, manifest.get("resources"))
    if (result.get("evaluation_suite_fingerprint") != manifest["fingerprint"]
            or result.get("subset") != "full" or result.get("protocol") != protocol
            or ("resources" in manifest and result.get("resources") != manifest["resources"])):
        raise ValueError(f"Evaluation result and manifest disagree: {directory}")
    reports = result.get("reports", {})
    fingerprints = result.get("rollout_fingerprints", {})
    if set(reports) != set(SIX_BENCHMARKS) or set(fingerprints) != set(SIX_BENCHMARKS):
        raise ValueError(f"Evaluation is missing a benchmark or contains an extra one: {directory}")
    for name in SIX_BENCHMARKS:
        row = reports[name]
        expected = EXPECTED_ROWS[name]
        if row.get("questions") != expected or row.get("trajectories") != expected:
            raise ValueError(f"{name}: expected exactly {expected} questions and trajectories")
        for metric in ("accuracy", "format_rate", "at_limit_rate", "judge_error_rate",
                       "prompt_truncated_rate"):
            value = row.get(metric)
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
                raise ValueError(f"{name}: invalid {metric}")
            if not 0 <= value <= 1:
                raise ValueError(f"{name}: {metric} is outside [0,1]")
        if row["judge_error_rate"] != 0 or row["prompt_truncated_rate"] != 0:
            raise ValueError(f"{name}: formal evaluation contains a judge error or prompt truncation")
        length = row.get("length_mean")
        if not isinstance(length, (int, float)) or isinstance(length, bool) or not math.isfinite(length) or length < 0:
            raise ValueError(f"{name}: invalid mean response length")
        per_question = row.get("per_question")
        if (not isinstance(per_question, dict) or len(per_question) != expected
                or any(not isinstance(value, dict) or value.get("n") != 1
                       or value.get("accuracy") not in (0, 1) for value in per_question.values())
                or abs(sum(value["accuracy"] for value in per_question.values()) / expected
                       - row["accuracy"]) > 1e-12):
            raise ValueError(f"{name}: per-question completeness disagrees with the aggregate")
        child, groups = load_evaluation(directory / name)
        if child["fingerprint"] != fingerprints[name]:
            raise ValueError(f"{name}: child rollout fingerprint differs from suite result")
        rebuilt = summarize(groups)
        if rebuilt != row:
            raise ValueError(f"{name}: saved report differs from the complete rollout shards")
        bound_model = expected_model_identity or manifest.get("model_identity")
        if not isinstance(bound_model, dict) or any(
                child.get(key) != bound_model.get(key)
                for key in ("model_metadata_sha256", "weight_file_sha256")):
            raise ValueError(f"{name}: child rollout belongs to a different model")
        if child.get("data_sha256") != suite_datasets[name].get("sha256"):
            raise ValueError(f"{name}: child rollout belongs to a different benchmark file")
        parameters = child.get("parameters", {})
        child_expected = {
            "seed": CORE_PROTOCOL["seed"],
            "samples_per_question": CORE_PROTOCOL["samples"],
            "batch_size": CORE_PROTOCOL["batch_size"],
            "prompt_length": CORE_PROTOCOL["prompt_length"],
            "response_length": CORE_PROTOCOL["response_length"],
            "temperature": 1.0, "top_p": 1.0, "top_k": -1,
            "reject_prompt_truncation": True,
            "gpus": resources["physical_gpus"],
            "tensor_parallel_size": resources["tensor_parallel_size"],
        }
        if (any(parameters.get(key) != value for key, value in child_expected.items())
                or parameters.get("evaluation_mode", True) is not True):
            raise ValueError(f"{name}: child rollout generation protocol differs")
        selected = child.get("selected_questions")
        if (not isinstance(selected, list) or len(selected) != expected
                or any(question.get("data_source") != name for question in selected)):
            raise ValueError(f"{name}: child rollout does not contain the expected dataset rows")
        if require_runtime_receipt:
            runtime = read_signed(directory / name / "runtime_resources.json")
            expected_uuids = runtime.get("physical_gpu_uuids", ())
            worker_probes = runtime.get("ray_worker_probes", ())
            if (runtime.get("schema_version") != 2
                    or runtime.get("rollout_fingerprint") != child["fingerprint"]
                    or runtime.get("requested_physical_gpus") != resources["physical_gpus"]
                    or runtime.get("cuda_visible_devices") != resources["physical_gpus"]
                    or runtime.get("tensor_parallel_size") != resources["tensor_parallel_size"]
                    or runtime.get("torch_visible_gpu_count") != len(resources["physical_gpus"].split(","))
                    or runtime.get("ray_cluster_gpu_capacity") != len(resources["physical_gpus"].split(","))
                    or len(expected_uuids) != len(resources["physical_gpus"].split(","))
                    or any(not value.startswith("GPU-") for value in expected_uuids)
                    or len(worker_probes) != len(expected_uuids)
                    or {probe.get("physical_gpu_uuid") for probe in worker_probes}
                    != set(expected_uuids)
                    or any(probe.get("torch_visible_gpu_count") != 1
                           or probe.get("torch_current_device") != 0
                           or not probe.get("cuda_visible_devices")
                           or not probe.get("cuda_pci_bus_id")
                           for probe in worker_probes)):
                raise ValueError(f"{name}: runtime GPU/Ray receipt differs from the declared topology")
    return {
        "directory": str(directory),
        "manifest": manifest,
        "result_file": str(result_path),
        "result_sha256": file_sha256(result_path),
        "reports": reports,
        "resources": resources,
    }


def tree_hashes(directory):
    root = Path(directory).resolve(strict=True)
    return {str(path.relative_to(root)).replace("\\", "/"): file_sha256(path)
            for path in sorted(root.rglob("*")) if path.is_file()}


def make_stage1_reference(directory, suite_manifest, expected_model_identity):
    before = tree_hashes(directory)
    validated = validate_evaluation(directory, suite_manifest, expected_model_identity)
    after = tree_hashes(directory)
    if after != before:
        raise ValueError("Stage1 evaluation files changed while they were being validated")
    identity = {
        "schema_version": SCHEMA_VERSION,
        "source_directory": validated["directory"],
        "suite_fingerprint": suite_manifest["fingerprint"],
        "model_identity": expected_model_identity,
        "protocol": {key: validated["manifest"]["protocol"][key] for key in CORE_PROTOCOL},
        "resources": validated["resources"],
        "files_sha256": after,
        "topology_caveat": TOPOLOGY_CAVEAT,
    }
    return signed(identity), validated


def verify_stage1_reference(reference):
    identity = {key: value for key, value in reference.items() if key != "fingerprint"}
    if reference.get("fingerprint") != digest(identity):
        raise ValueError("Stage1 reference receipt fingerprint changed")
    if tree_hashes(reference["source_directory"]) != reference["files_sha256"]:
        raise ValueError("Stage1 evaluation files changed during or after the sweep")


def claim_sweep(output, identity, stage1_reference, resume=False):
    """Create a fresh immutable sweep root or strictly adopt an identical one."""
    output = Path(output)
    manifest_path = output / "sweep_manifest.json"
    reference_path = output / "stage1_reference.json"
    if resume:
        if not output.is_dir():
            raise FileNotFoundError("Cannot resume: sweep output does not exist")
        if read_signed(manifest_path) != identity:
            raise ValueError("Resume refused: sweep inputs/protocol/source/tracking identity changed")
        if read_signed(reference_path) != stage1_reference:
            raise ValueError("Resume refused: Stage1 reference or source files changed")
        return
    output.mkdir(parents=True, exist_ok=False)
    write_json_new(manifest_path, identity)
    write_json_new(reference_path, stage1_reference)


def aggregate_rows(stage1, checkpoints):
    rows = []

    def append(source_stage, stage2_step, global_step, validated):
        resources = validated["resources"]
        for name in SIX_BENCHMARKS:
            report = validated["reports"][name]
            rows.append({
                "group": "G1", "source_stage": source_stage,
                "stage2_step": stage2_step, "global_step": global_step,
                "benchmark": name,
                **{key: report[key] for key in (
                    "accuracy", "length_mean", "format_rate", "at_limit_rate",
                    "judge_error_rate", "prompt_truncated_rate", "questions", "trajectories")},
                **resources,
            })

    append("Stage1", 0, 400, stage1)
    for step in sorted(checkpoints):
        append("G1", step, 400 + step, checkpoints[step])
    expected_steps = [0, *checkpoint_steps()]
    actual_steps = sorted({row["stage2_step"] for row in rows})
    if actual_steps != expected_steps or len(rows) != len(expected_steps) * len(SIX_BENCHMARKS):
        raise ValueError("Aggregate must contain Stage1 plus all 20 G1 checkpoints")
    return rows


def _json_lines(rows):
    return "".join(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
                   for row in rows)


def _csv_text(rows, fields=AGGREGATE_FIELDS):
    import io
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n", extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def write_or_verify_text(path, text):
    path = Path(path)
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise ValueError(f"Existing aggregate differs; refusing overwrite: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())


def write_aggregates(directory, rows):
    directory = Path(directory)
    jsonl = directory / "g1_checkpoint_metrics.jsonl"
    csv_path = directory / "g1_checkpoint_metrics.csv"
    write_or_verify_text(jsonl, _json_lines(rows))
    write_or_verify_text(csv_path, _csv_text(rows))
    return {
        "rows_fingerprint": digest(rows),
        "jsonl_sha256": file_sha256(jsonl),
        "csv_sha256": file_sha256(csv_path),
    }


def _validate_report(report, aggregate_receipt):
    report = Path(report)
    receipt = read_signed(report / "report_manifest.json")
    if receipt["aggregate"] != aggregate_receipt:
        raise ValueError("Existing plots belong to a different aggregate")
    actual = {path.name for path in report.iterdir() if path.is_file()}
    if actual != set(receipt["files_sha256"]) | {"report_manifest.json"}:
        raise ValueError("Existing report contains missing or unrecognized files")
    for name, expected in receipt["files_sha256"].items():
        if file_sha256(report / name) != expected:
            raise ValueError(f"Existing report file changed: {name}")
    return receipt


def build_report(directory, rows, aggregate_receipt):
    directory = Path(directory)
    if directory.exists():
        return _validate_report(directory, aggregate_receipt)
    directory.parent.mkdir(parents=True, exist_ok=True)
    staging = directory.parent / (directory.name + "-build-" + secrets.token_hex(6))
    staging.mkdir()
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        by_name = {name: [row for row in rows if row["benchmark"] == name]
                   for name in SIX_BENCHMARKS}
        stage1_topology = (f"Stage1 GPU{rows[0]['physical_gpus'].replace(',', '')}/"
                           f"TP{rows[0]['tensor_parallel_size']}")
        for metric, stem, ylabel in (
                ("accuracy", "g1_accuracy_curves", "Accuracy"),
                ("length_mean", "g1_length_curves", "Mean response tokens")):
            figure, axes = plt.subplots(3, 2, figsize=(12, 12), sharex=True)
            for axis, name in zip(axes.flat, SIX_BENCHMARKS):
                values = by_name[name]
                xs = [row["stage2_step"] for row in values]
                ys = [row[metric] for row in values]
                axis.plot(xs, ys, marker="o", markersize=3, linewidth=1.5, label="G1 sweep")
                axis.scatter([0], [ys[0]], marker="D", s=38, color="black", zorder=3,
                             label="Stage1 anchor")
                axis.set_title(DISPLAY[name])
                axis.set_ylabel(ylabel)
                axis.grid(alpha=.25)
                if metric == "accuracy":
                    axis.set_ylim(0, 1)
            for axis in axes[-1]:
                axis.set_xlabel("Stage2 step")
            handles, labels = axes.flat[0].get_legend_handles_labels()
            figure.legend(handles, labels, loc="upper center", ncol=2)
            figure.suptitle(f"G1 checkpoint sweep — {ylabel}\n"
                            f"{stage1_topology} anchor + G1 GPU567 / 3 parallel TP1 workers",
                            y=.995)
            figure.tight_layout(rect=(0, 0, 1, .965))
            for suffix in ("png", "svg"):
                figure.savefig(staging / f"{stem}.{suffix}", dpi=180, bbox_inches="tight")
            plt.close(figure)

        final_rows = [row for row in rows if row["stage2_step"] in (0, 400)]
        final_fields = ("source_stage", "stage2_step", "global_step", "benchmark",
                        "accuracy", "length_mean", "format_rate", "at_limit_rate",
                        "judge_error_rate", "physical_gpus", "tensor_parallel_size")
        (staging / "g1_final_table.csv").write_text(
            _csv_text(final_rows, final_fields), encoding="utf-8", newline="")
        files = {path.name: file_sha256(path) for path in staging.iterdir() if path.is_file()}
        receipt = signed({"schema_version": SCHEMA_VERSION, "aggregate": aggregate_receipt,
                          "files_sha256": files, "topology_caveat": TOPOLOGY_CAVEAT})
        write_json_new(staging / "report_manifest.json", receipt)
        staging.rename(directory)
        return receipt
    except BaseException:
        # Keep the uniquely named staging directory for forensic inspection.
        raise


def write_wandb_summary(output, rows, aggregate_receipt, options, sweep_fingerprint):
    output = Path(output)
    receipt_path = output / "wandb_summary_receipt.json"
    payload_fingerprint = digest({"rows": rows, "aggregate": aggregate_receipt,
                                  "topology_caveat": TOPOLOGY_CAVEAT})
    run_id = digest(["G1-stage2-summary", sweep_fingerprint])[:16]
    expected = {"schema_version": SCHEMA_VERSION, "run_id": run_id,
                "mode": options["mode"], "project": options["project"],
                "entity": options.get("entity"), "group": options["group"],
                "payload_fingerprint": payload_fingerprint,
                "aggregate": aggregate_receipt}
    expected_status = "disabled" if options["mode"] == "disabled" else "finished"
    if receipt_path.exists():
        previous = read_signed(receipt_path)
        if (any(previous.get(key) != value for key, value in expected.items())
                or previous.get("status") != expected_status):
            raise ValueError("Existing W&B summary receipt differs from this sweep")
        return previous
    status = "disabled"
    if options["mode"] != "disabled":
        import wandb
        wandb_dir = output / "wandb_summary"
        wandb_dir.mkdir(exist_ok=True)
        run = wandb.init(project=options["project"], entity=options.get("entity"),
                         group=options["group"], id=run_id, resume="allow",
                         mode=options["mode"], dir=str(wandb_dir),
                         name="G1-stage2-sixbench-20step-TP1x3-GPU567-summary",
                         config={"group": "G1", "checkpoints": checkpoint_steps(),
                                 "physical_gpus": "5,6,7", "parallel_workers": 3,
                                 "tensor_parallel_size_per_worker": 1,
                                 "topology_caveat": TOPOLOGY_CAVEAT,
                                 "aggregate_fingerprint": aggregate_receipt["rows_fingerprint"]})
        if run is None:
            raise RuntimeError("wandb.init returned no summary run")
        try:
            table = wandb.Table(columns=list(AGGREGATE_FIELDS),
                                data=[[row[field] for field in AGGREGATE_FIELDS] for row in rows])
            metrics = {"checkpoint_metrics": table}
            for metric in ("accuracy", "length_mean", "format_rate", "at_limit_rate",
                           "judge_error_rate"):
                series = [[row[metric] for row in rows if row["benchmark"] == name]
                          for name in SIX_BENCHMARKS]
                metrics[f"curves/{metric}"] = wandb.plot.line_series(
                    xs=[0, *checkpoint_steps()], ys=series,
                    keys=[DISPLAY[name] for name in SIX_BENCHMARKS],
                    title=f"G1 {metric}: Stage1 anchor + checkpoints", xname="stage2_step")
            run.log(metrics)
            final = {row["benchmark"]: row for row in rows if row["stage2_step"] == 400}
            run.summary.update({f"final/{name}/{metric}": final[name][metric]
                                for name in SIX_BENCHMARKS
                                for metric in ("accuracy", "length_mean", "format_rate",
                                               "at_limit_rate", "judge_error_rate")})
            status = "finished"
        finally:
            run.finish()
    receipt = signed({**expected, "status": status})
    write_json_new(receipt_path, receipt)
    return receipt
