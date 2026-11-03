"""Portable provenance helpers. This module needs only the standard library."""
# 【安全检查】模型、数据及源码身份校验；注释也会改变外部源码哈希，旧运行需保留旧版本恢复。
# 【本轮修改】仅补充中文检查说明，不改变原有执行语句；详细改动见CODE_GUIDE_ZH.md。
from __future__ import annotations

import hashlib
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False).encode("utf-8")).hexdigest()


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json_new(path, value):
    path = Path(path)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2,
                  allow_nan=False)
        stream.write("\n")


def signed(value):
    return {**value, "fingerprint": digest(value)}


def read_signed(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    identity = {k: v for k, v in data.items() if k != "fingerprint"}
    if data.get("fingerprint") != digest(identity):
        raise ValueError(f"Manifest fingerprint mismatch: {path}")
    return data


def model_identity(path):
    root = Path(path).expanduser().resolve(strict=True)
    if not (root / "config.json").is_file():
        raise ValueError("An existing HF model with config.json is required")
    weights = sorted(list(root.glob("*.safetensors")) + list(root.glob("*.bin")))
    if not weights:
        raise ValueError("No HF model weight files found")
    return {
        "model_metadata_sha256": {p.name: file_sha256(p) for p in sorted(root.glob("*.json"))},
        "weight_file_sha256": [{"name": p.name, "size": p.stat().st_size,
                               "sha256": file_sha256(p)} for p in weights],
    }


def verify_sources(root=PROJECT_ROOT):
    expected = json.loads((Path(__file__).parent / "verl_source_sha256.json").read_text("utf-8"))
    actual = {name: file_sha256(Path(root) / "verl" / name) for name in expected}
    changed = [name for name in expected if expected[name] != actual[name]]
    if changed:
        raise ValueError(f"Bundled verl interfaces changed; review the adapter first: {changed}")
    return actual


def experiment_sources(root=PROJECT_ROOT):
    """Include the actual extension and grading code, not just bundled interfaces."""
    root = Path(root)
    files = list((root / "entropy_replay").rglob("*.py"))
    files += list((root / "entropy_replay").glob("*.json"))
    files += list((root / "deepscaler/rewards").rglob("*.py"))
    files += [root / "scripts/__init__.py", root / "scripts/pre_rollout_diagnostics.py",
              root / "scripts/rollout_progress.py",
              root / "scripts/build_g2_prefix_history.py"]
    files += list((root / "scripts").glob("*entropy*replay*.py"))
    files += list((root / "scripts").glob("*entropy*edcr*.py"))
    files += list((root / "scripts").glob("*entropy*.sh"))
    files += [root / "config.py", root / "main.py"]
    return {str(p.relative_to(root)): file_sha256(p) for p in sorted(set(files))}


def question_key(messages):
    """Exact normalized-text overlap only; not a semantic contamination detector."""
    if isinstance(messages, str):
        normalized = " ".join(messages.split())
    elif isinstance(messages, list):
        normalized = [{"role": str(m.get("role", "")),
                       "content": " ".join(str(m.get("content", "")).split())}
                      for m in messages]
    else:
        raise ValueError("Expected a text prompt or a list of chat messages")
    return digest(normalized)
