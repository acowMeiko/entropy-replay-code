"""Download pinned upstream benchmarks into a NEW evaluation suite.

No old parquet or LLM-extracted answer is used as an input. Minerva references
are extracted deterministically from the SAME row's published solution, never
from the question (which can contain solved preceding subproblems).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import re
import urllib.request

COUNTS = {"aime24": 30, "minerva": 272, "math500": 500,
          "gsm8k": 1319, "amc": 83, "olympiad": 674}
QWEN = "a45202bd16f1ec06f433442dc1152d0074773465"
SOURCES = {
    # Qwen/AI-MO mirrors repeat the torus inside/outside typo. This pinned
    # original DeepScaler JSON retains the correct competition question.
    "aime24": "https://raw.githubusercontent.com/tongyao-zhu/deepscaler/0dbb438e5b57039c26d2fea2cfbf66fb7546860c/deepscaler/data/test/aime.json",
    "minerva": f"https://raw.githubusercontent.com/QwenLM/Qwen2.5-Math/{QWEN}/evaluation/data/minerva_math/test.jsonl",
    "math500": "https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/test.jsonl",
    "gsm8k": "https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl",
    "amc": "https://huggingface.co/datasets/AI-MO/aimo-validation-amc/resolve/69d78a4a2c840e82d69af6bc742bda09005f6316/data/train-00000-of-00001.parquet",
    "olympiad": "https://huggingface.co/datasets/Hothan/OlympiadBench/resolve/91184b52131e7fc9455fef848035173aea8cc01a/OlympiadBench/OE_TO_maths_en_COMP/OE_TO_maths_en_COMP.parquet",
}
INSTRUCTION = r"Let's think step by step and output the final answer within \boxed{}."


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def final_box(solution):
    """Read the last balanced boxed expression, including nested LaTeX braces."""
    answers = []
    for match in re.finditer(r"\\boxed\s*\{", solution):
        begin = match.end()
        depth = 1
        for position in range(begin, len(solution)):
            char = solution[position]
            if char == "{" and (position == 0 or solution[position - 1] != "\\"):
                depth += 1
            elif char == "}" and (position == 0 or solution[position - 1] != "\\"):
                depth -= 1
            if depth == 0:
                answers.append(solution[begin:position].strip())
                break
        else:
            raise ValueError("Unbalanced boxed expression in reference solution")
    if not answers or not answers[-1]:
        raise ValueError("No final boxed answer in reference solution")
    return answers[-1]


def answer_text(value):
    if value is None or isinstance(value, (bool, list, dict)):
        raise ValueError("Invalid scalar reference")
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    result = str(value).strip()
    if not result:
        raise ValueError("Empty reference")
    return result


def references(name, row):
    if name == "minerva":
        answer = final_box(row["solution"])
        candidates = [answer]
        # Same numeric value, alternate notation; not additional distinct answers.
        scientific = re.fullmatch(r"([+-]?(?:\d+(?:\.\d*)?|\.\d+))[eE]([+-]?\d+)", answer)
        if scientific:
            coefficient, exponent = scientific.groups()
            candidates.append(coefficient + r" \times 10^{" + str(int(exponent)) + "}")
        if answer.startswith("np.arcsin("):
            candidates.append(answer.replace("np.arcsin", r"\arcsin", 1))
        return candidates
    if name == "gsm8k":
        if "####" not in row["answer"]:
            raise ValueError("Missing official GSM8K answer separator")
        return [row["answer"].rsplit("####", 1)[1].strip().replace(",", "")]
    if name == "olympiad":
        result = row["final_answer"]
        # Official multiple required answers are stored in one expression. Never
        # reinterpret a multi-element list as interchangeable candidate answers.
        if not isinstance(result, list) or len(result) != 1:
            raise ValueError("Review Olympiad multi-element reference semantics before evaluation")
        return [answer_text(result[0])]
    return [answer_text(row["answer"])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    raw_dir = output / "raw"
    raw_dir.mkdir()
    import pyarrow as pa
    import pyarrow.parquet as pq
    datasets, provenance, minerva_audit = {}, {}, []
    for name, expected in COUNTS.items():
        url = SOURCES[name]
        print(f"DOWNLOAD {name}: {url}", flush=True)
        request = urllib.request.Request(url, headers={"User-Agent": "benchmark-provenance-audit/1.0"})
        with urllib.request.urlopen(request, timeout=90) as response:
            payload = response.read()
        parquet = url.endswith(".parquet")
        raw_path = raw_dir / (name + (".parquet" if parquet else ".json" if url.endswith(".json") else ".jsonl"))
        raw_path.write_bytes(payload)
        rows = (pq.read_table(io.BytesIO(payload)).to_pylist() if parquet else
                json.loads(payload) if url.endswith(".json") else
                [json.loads(line) for line in payload.decode("utf-8").splitlines() if line.strip()])
        if len(rows) != expected:
            raise ValueError(f"{name}: expected {expected} upstream rows, got {len(rows)}")
        seen = set()
        converted = []
        for index, row in enumerate(rows):
            question = row["question"] if name in ("gsm8k", "olympiad") else row["problem"]
            if not isinstance(question, str) or not question.strip():
                raise ValueError(f"{name}/{index}: missing question")
            if name == "olympiad" and row.get("context"):
                context = row["context"]
                if not isinstance(context, str):
                    raise ValueError("Unexpected Olympiad context type")
                if context not in question:
                    question = context + "\n\n" + question
            key = re.sub(r"\s+", " ", question).strip()
            if key in seen:
                raise ValueError(f"Duplicate question: {name}/{index}")
            seen.add(key)
            truth = references(name, row)
            if not truth or any(not value.strip() for value in truth):
                raise ValueError(f"{name}/{index}: empty reference")
            converted.append({"prompt": [{"role": "user", "content": question + " " + INSTRUCTION}],
                              "data_source": name, "ability": "math",
                              "reward_model": {"style": "rule", "ground_truth": truth},
                              "extra_info": {"index": index}})
            if name == "minerva":
                minerva_audit.append({"row": index, "upstream_idx": row["idx"],
                                      "question_sha256": digest(question.encode()),
                                      "solution_sha256": digest(row["solution"].encode()),
                                      "reference": truth, "extraction": "same-row solution only, last balanced boxed"})
        if name == "minerva":
            by_id = {row["upstream_idx"]: row["reference"][0] for row in minerva_audit}
            # Previously confirmed wrong-subproblem labels must not recur.
            for idx, wanted in {57: "0.53", 68: "0", 75: "2", 114: "20", 129: "1e-8",
                                134: "0.05", 145: "400000", 151: "566", 167: "0.5",
                                211: "84.01", 227: "12.4", 226: "1700", 242: "12.5", 254: "64"}.items():
                if by_id[idx] != wanted:
                    raise ValueError(f"Minerva regression: {idx}, wanted {wanted}, got {by_id[idx]}")
        if name == "aime24":
            torus = [r for r in rows if r["answer"] in (127, "127") and "Torus" in r["problem"]]
            if len(torus) != 1 or "inside" not in torus[0]["problem"] or "internally tangent" not in torus[0]["problem"]:
                raise ValueError("AIME torus inside/outside regression")
        target = output / f"{name}_full.parquet"
        pq.write_table(pa.Table.from_pylist(converted), target)
        datasets[name] = {"file": target.name, "rows": len(converted), "sha256": digest(target.read_bytes())}
        provenance[name] = {"url": url, "raw_file": str(raw_path.relative_to(output)),
                            "raw_sha256": digest(payload), "rows": len(rows),
                            "answer_source": "same-row published solution, deterministic final boxed extraction" if name == "minerva" else
                                             "official #### final answer" if name == "gsm8k" else
                                             "official final_answer" if name == "olympiad" else "upstream answer field"}
        print(f"VERIFIED {name}: {len(converted)} complete question/answer pairs", flush=True)
    write_json(output / "minerva_reference_audit.json", minerva_audit)
    manifest = {"schema_version": 2, "dataset_version": "fresh-upstream-20261023-v2",
                "created_at": datetime.now(timezone.utc).isoformat(),
                "seed": 20261008, "datasets": {"full": datasets}, "provenance": provenance,
                "questions_per_model": sum(COUNTS.values()),
                "prompt_policy": "Unchanged upstream question/context, append identical boxed-answer instruction to all six benchmarks",
                "limitations": ["Published solution annotations can themselves contain errors; no claim that every upstream answer is mathematically certified.",
                                "Minerva uses published solution boxes, not old Gemini extraction; scientific-notation aliases preserve the same value.",
                                "Official current OlympiadBench English text-only competition split has 674 rows, not the legacy 675.",
                                "This dataset/prompt version is distinct from the old 2879-question suite; do not mix scores."]}
    manifest["fingerprint"] = digest(json.dumps(manifest, sort_keys=True, ensure_ascii=False).encode())
    # Written last: absence of manifest means preparation did not complete.
    write_json(output / "suite_manifest.json", manifest)
    print(f"READY {sum(COUNTS.values())} questions/model: {output}", flush=True)


if __name__ == "__main__":
    main()
