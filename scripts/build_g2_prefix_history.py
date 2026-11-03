#!/usr/bin/env python3
"""Build the offline Base-correct P4- prefix history used by G2."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
for path in (PROJECT_ROOT / "verl", PROJECT_ROOT):
    if str(path) in sys.path:
        sys.path.remove(str(path))
    sys.path.insert(0, str(path))


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--phase", choices=("preflight", "generate", "score-p4", "finalize", "all"))
    result.add_argument("--resume", action="store_true")
    result.add_argument("--internal-worker", choices=("generate", "teacher-force"),
                        help=argparse.SUPPRESS)
    result.add_argument("--model", help=argparse.SUPPRESS)
    result.add_argument("--input", help=argparse.SUPPRESS)
    result.add_argument("--output", help=argparse.SUPPRESS)
    result.add_argument("--worker-config", help=argparse.SUPPRESS)
    result.add_argument("--worker-batch-size", type=int, help=argparse.SUPPRESS)
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    from entropy_replay.g2_history import internal_worker, run_phase
    if args.internal_worker:
        required = (args.model, args.input, args.output, args.worker_config)
        if any(value is None for value in required):
            raise SystemExit("Internal worker arguments are incomplete")
        internal_worker(args.internal_worker, args.model, args.input, args.output,
                        args.worker_config, args.worker_batch_size)
        return 0
    if args.phase is None:
        parser().error("--phase is required")
    return run_phase(args.phase, resume=args.resume)


if __name__ == "__main__":
    raise SystemExit(main())
