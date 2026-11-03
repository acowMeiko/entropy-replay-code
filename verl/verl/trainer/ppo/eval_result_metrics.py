"""Exact question-level pass@1/pass@3; deliberately no bootstrap resampling."""
from collections import defaultdict


def summarize_rows(rows, samples):
    if samples not in (1, 3):
        raise ValueError("Only the audited n=1/n=3 protocols are supported")
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        groups[row["data_source"]][row["question_index"]].append(row)
    summaries = []
    for source, questions in sorted(groups.items()):
        part = []
        for question, answers in questions.items():
            if len(answers) != samples or {x["sample_index"] for x in answers} != set(range(samples)):
                raise ValueError(f"Incomplete/duplicate samples: {source}/{question}")
            if len({x["input"] for x in answers}) != 1:
                raise ValueError(f"Question text differs across samples: {source}/{question}")
            part.extend(answers)
        count = len(questions)
        correct = sum(row["correct"] for row in part)
        any_correct = sum(any(x["correct"] for x in answers) for answers in questions.values())
        summary = {"benchmark": source, "questions": count, "trajectories": len(part),
                   "samples_per_question": samples, "correct": correct,
                   "questions_with_any_correct": any_correct,
                   "accuracy": correct / len(part), "pass_at_1": correct / len(part),
                   "pass_at_3": any_correct / count if samples == 3 else None,
                   "first_sample_accuracy": sum(x["correct"] for x in part if x["sample_index"] == 0) / count,
                   "at_limit_count": sum(row["at_response_limit"] for row in part)}
        for key in ("prompt_tokens", "response_tokens", "total_tokens"):
            summary[key] = sum(row[key] for row in part)
            summary[key + "_mean"] = summary[key] / len(part)
        summaries.append(summary)
    return summaries
