"""Local-data adapter for the original verl-train-main Minerva-Algebra task."""

import re

import datasets


def doc_to_text(doc: dict) -> str:
    problem = doc["problem"]
    instruction = "Please reason step by step, and put your final answer within \\boxed{}"
    return f"{instruction}\n{problem}"


def _last_boxed(text: str) -> str:
    if r"\boxed " in text:
        return text.rsplit(r"\boxed ", 1)[-1].split("$", 1)[0].strip()
    start = text.rfind(r"\boxed")
    if start < 0:
        start = text.rfind(r"\fbox")
    if start < 0:
        raise ValueError("Reference solution has no boxed answer")
    depth = 0
    opened = False
    for index in range(start, len(text)):
        if text[index] == "{":
            depth += 1
            opened = True
        elif text[index] == "}":
            depth -= 1
            if opened and depth == 0:
                boxed = text[start:index + 1]
                return boxed[boxed.find("{") + 1:-1]
    raise ValueError("Reference solution has an unbalanced boxed answer")


def _normalize(answer: str) -> str:
    answer = answer.split("=")[-1]
    substitutions = (
        ("an ", ""), ("a ", ""), (".$", "$"), (r"\ ", ""), (" ", ""),
        ("mbox", "text"), (r",\text{and}", ","), (r"\text{and}", ","),
        (r"\text{m}", r"\text{}"),
    )
    for before, after in substitutions:
        answer = answer.replace(before, after)
    for expression in (
        "square", "ways", "integers", "dollars", "mph", "inches", "ft", "hours",
        "km", "units", r"\ldots", "points", "feet", "minutes", "digits", "cents",
        "degrees", "cm", "gm", "pounds", "meters", "meals", "edges", "students",
        r"\text{s}", r"\text{.}", r"\text{}^2", r"\text{}^3", r"\text{}",
        r"\mathrm{th}", r"^\circ", r"^{\circ}", r"\;", r",\!", "{,}", '"',
        r"\dots",
    ):
        answer = answer.replace(expression, "")
    answer = re.sub(r"(.*?)(\$)(.*?)(\$)(.*)", r"$\3$", answer)
    answer = re.sub(r"(\\text\{)(.*?)(\})", r"\2", answer)
    answer = re.sub(r"(\\textbf\{)(.*?)(\})", r"\2", answer)
    answer = re.sub(r"(\\overline\{)(.*?)(\})", r"\2", answer)
    answer = re.sub(r"(\\boxed\{)(.*)(\})", r"\2", answer)
    answer = re.sub(r"(frac)([^{])(.)", r"frac{\2}{\3}", answer)
    answer = re.sub(r"(sqrt)([^{])", r"sqrt{\2}", answer)
    answer = answer.replace("$", "")
    if answer.replace(",", "").isdigit():
        answer = answer.replace(",", "")
    return answer


def process_docs(dataset: datasets.Dataset) -> datasets.Dataset:
    def process(doc: dict) -> dict:
        return {
            "problem": doc["problem"],
            "solution": doc["solution"],
            "answer": _normalize(_last_boxed(doc["solution"])),
        }

    return dataset.map(process)
