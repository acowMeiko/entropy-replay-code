#!/usr/bin/env python3
"""只读查看或重新审核G2阶段5验收结果。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("status", "audit"), default="status")
    args = parser.parse_args(argv)
    from entropy_replay.common.config_schema import load_config
    from entropy_replay.stage2.g2_acceptance import (
        audit_acceptance_run, receipt_status,
    )

    config = load_config()
    if args.phase == "status":
        result = receipt_status(config)
    else:
        result = audit_acceptance_run(
            config.paths["g2_acceptance_run_dir"], config.g2["acceptance"])
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as error:
        raise SystemExit(f"ERROR: {error}") from None
