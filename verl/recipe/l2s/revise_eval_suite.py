"""Offline, versioned corrections for confirmed errors in published Minerva gold.

Never modifies the downloaded snapshot. Every override is tied to its question,
original reference, raw solution and a reproducible calculation in a receipt.
This is a known-error audit, not a claim to have re-solved every benchmark.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil


CORRECTIONS = {
    126: ([r"(t - \frac{1}{2} \sin{2t}) u(t)"], "4/[s^2(s^2+4)]=1/s^2-1/(s^2+4); the sine term is negative"),
    154: (["0.265"], "Hydrogenic He+ radius=0.529177 Angstrom/2, rounded to three decimal places"),
    155: (["4.4677e14", r"4.4677 \times 10^{14}"], "Frequency=2.9979e8/6.7102e-7 Hz; published box omitted 10^14"),
    162: (["1.22e-18", "1.2224e-18", r"1.22 \times 10^{-18}"], "Mg ionization energy=7.64*1.6e-19 J; restore omitted unit scale, allow rounded/exact value"),
    165: (["8.224e-19", r"8.224 \times 10^{-19}"], "Na ionization energy=5.14*1.6e-19 J; restore omitted unit scale"),
    201: (["3.53e2", "353", r"3.53 \times 10^{2}"], "FCC Ni second-neighbor distance=(58.70*4/(8.83*6.023e23))^(1/3)*1e10 pm=353.4339 pm; round mantissa to two decimals"),
    240: (["6.4330e16", "6.43e16", r"6.4330 \times 10^{16}"], "Concentration=5e16/erfc(25e-4/[2*sqrt(7.23e-9*5400)])=6.4330153e16; the last source box 0.7773 is an intermediate erfc value; retain source rounded concentration alias"),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = args.source.resolve(strict=True)
    output = args.output.resolve()
    old = json.loads((source / "suite_manifest.json").read_text())
    import pyarrow as pa
    import pyarrow.parquet as pq
    rows = pq.read_table(source / "minerva_full.parquet").to_pylist()
    raw = [json.loads(line) for line in (source / "raw/minerva.jsonl").read_text().splitlines() if line.strip()]
    assert len(raw) == len(rows) == 272
    assert round(0.529177 / 2, 3) == 0.265
    assert abs((58.70 * 4 / (8.83 * 6.023e23)) ** (1 / 3) * 1e10 - 353.4338774) < 1e-6
    assert abs(5e16 / math.erfc(25e-4 / (2 * math.sqrt(7.23e-9 * 5400))) / 1e16 - 6.4330153167) < 1e-9
    receipt = []
    for i, original in enumerate(raw):
        assert rows[i]["prompt"][0]["content"].startswith(original["problem"])
        if original["idx"] not in CORRECTIONS:
            continue
        new, reason = CORRECTIONS[original["idx"]]
        receipt.append({"row": i, "upstream_idx": original["idx"],
                        "question_sha256": hashlib.sha256(original["problem"].encode()).hexdigest(),
                        "old_reference": rows[i]["reward_model"]["ground_truth"],
                        "new_reference": new, "reason": reason,
                        "question_unchanged": True})
        rows[i]["reward_model"]["ground_truth"] = new
    assert len(receipt) == len(CORRECTIONS)
    for name, item in old["datasets"]["full"].items():
        assert sha(source / item["file"]) == item["sha256"], name
    shutil.copytree(source, output)  # fails on any existing destination
    pq.write_table(pa.Table.from_pylist(rows), output / "minerva_full.parquet")
    (output / "known_error_corrections.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2))
    audit = json.loads((output / "minerva_reference_audit.json").read_text())
    overrides = {item["upstream_idx"]: item for item in receipt}
    for item in audit:
        if item["upstream_idx"] in overrides:
            change = overrides[item["upstream_idx"]]
            item["published_box_reference"] = item["reference"]
            item["reference"] = change["new_reference"]
            item["extraction"] = "versioned known-error correction; see known_error_corrections.json"
    (output / "minerva_reference_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2))
    manifest = dict(old)
    manifest.pop("fingerprint", None)
    manifest.update(dataset_version="fresh-upstream-known-error-audit-20261023-v3",
                    parent_suite=str(source), parent_suite_manifest_sha256=sha(source / "suite_manifest.json"),
                    known_error_corrections_sha256=sha(output / "known_error_corrections.json"))
    manifest["datasets"]["full"]["minerva"]["sha256"] = sha(output / "minerva_full.parquet")
    manifest["provenance"]["minerva"]["answer_source"] += "; seven versioned known-error corrections with separate receipt"
    manifest["limitations"].append("Seven confirmed Minerva reference errors have versioned mathematical corrections. Other upstream annotations were not all independently re-solved; code-level integrity alone cannot certify semantic correctness.")
    manifest["fingerprint"] = hashlib.sha256(json.dumps(manifest, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    (output / "suite_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"AUDITED_KNOWN_ERRORS={len(receipt)} QUESTIONS=2878 OUTPUT={output}")


if __name__ == "__main__":
    main()
