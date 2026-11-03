#!/usr/bin/env python3
"""Stage1 / Stage2(G1,G2) / Test 的唯一推荐入口。"""
from __future__ import annotations

import argparse
import sys


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--task", required=True, choices=("stage1", "stage2", "test"))
    result.add_argument("--group", choices=("G1", "G2"), help="--task stage2 时必须指定")
    result.add_argument("--target", choices=("stage1", "G1", "G2", "all"),
                        help="--task test 时必须指定")
    result.add_argument("--preflight", action="store_true",
                        help="只读检查配置和输入，不初始化GPU/Ray，不创建输出")
    result.add_argument("--resume", action="store_true", help="从同目录的完整checkpoint/评测继续")
    result.add_argument("--acceptance", action="store_true",
                        help="仅用于G2：运行独立两步GPU验收并签发正式训练凭证")
    result.add_argument("--smoke", action="store_true",
                        help="仅用于G2：运行30至50题历史池的独立两步最小GPU验证")
    return result


def dispatch(args: argparse.Namespace) -> int:
    # 只加载配置架构；具体训练/评测模块均延迟到选中分支后导入。
    from entropy_replay.common.config_schema import load_config

    config = load_config()
    if args.task == "stage1":
        if args.group or args.target or args.acceptance or args.smoke:
            raise ValueError("stage1 不接受 --group、--target、--acceptance 或 --smoke")
        from entropy_replay.stage1.runner import run
        return run(config, preflight=args.preflight, resume=args.resume)
    if args.task == "stage2":
        if not args.group or args.target:
            raise ValueError("stage2 必须使用 --group G1|G2，且不接受 --target")
        if args.acceptance and args.group != "G2":
            raise ValueError("--acceptance 只适用于 stage2 G2")
        if args.smoke and args.group != "G2":
            raise ValueError("--smoke 只适用于 stage2 G2")
        if args.smoke and args.acceptance:
            raise ValueError("--smoke 与 --acceptance 不能同时使用")
        if args.group == "G1":
            from entropy_replay.stage2.g1 import run
        else:
            from entropy_replay.stage2.g2 import run
        if args.group == "G2":
            return run(config, preflight=args.preflight, resume=args.resume,
                       acceptance=args.acceptance, smoke=args.smoke)
        return run(config, preflight=args.preflight, resume=args.resume)
    if not args.target or args.group or args.acceptance or args.smoke:
        raise ValueError("test 必须使用 --target stage1|G1|G2|all，且不接受 --group")
    from entropy_replay.test.runner import run
    return run(config, target=args.target, preflight=args.preflight, resume=args.resume)


def main(argv=None) -> int:
    try:
        return dispatch(parser().parse_args(argv))
    except (ValueError, FileNotFoundError, NotImplementedError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
