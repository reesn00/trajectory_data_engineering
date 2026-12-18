"""Static validation and sequential pipeline control."""
import argparse
import asyncio
import json
import sys

from .config import load
from .planner import plan
from .registry import PLUGINS, SPECS
from .runner import describe, execute


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m trajectory_pipeline.orchestration.cli")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list-stages")
    history = commands.add_parser("agent-baseline", help="离线评估历史 Hermes 目标站执行与训练候选")
    history.add_argument("--root", required=True)
    history.add_argument("--out", required=True)
    check = commands.add_parser("check-batch", help="只读验收已有 Hermes 批次，不调用模型")
    check.add_argument("--root", required=True, help="包含 orchestration/collection.json 的批次目录")
    for name in ("validate", "run", "resume", "retry", "rollback"):
        command = commands.add_parser(name)
        command.add_argument("-c", "--config", required=True)
        if name in ("run", "resume", "rollback"):
            command.add_argument("--approve", help="绑定来源和操作的预演摘要")
        if name == "retry":
            command.add_argument("--attempt", type=int, required=True)
            command.add_argument("--resume", action="store_true")
        if name in ("run", "retry", "rollback"):
            command.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "agent-baseline":
        from pathlib import Path

        from trajectory_pipeline.evaluation.trajectory_eval.agent_baseline import baseline, write_baseline

        try:
            result = baseline(Path(args.root))
            if not result["runs"]:
                print("没有可评估的 Hermes 目标站归档", file=sys.stderr)
                return 2
            write_baseline(result, Path(args.out))
        except (OSError, ValueError) as exc:
            print(f"离线评估失败，{exc}", file=sys.stderr)
            return 2
        print(json.dumps({key: result[key] for key in ("history", "audited", "excluded")}, ensure_ascii=False))
        return 0
    if args.command == "check-batch":
        from pathlib import Path

        from trajectory_pipeline.evaluation.trajectory_eval.acceptance import inspect_batch

        try:
            result = inspect_batch(Path(args.root))
        except (ValueError, OSError, KeyError, TypeError, IndexError, AttributeError):
            print(json.dumps({"execution_acceptance": "error", "quality_decision": "not_run",
                              "problems": ["invalid_batch"]}))
            return 2
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["execution_acceptance"] == "passed" else 1
    if args.command == "list-stages":
        print(json.dumps({p: {s.stage: "ready" if s.handler else "declared"
                             for s in SPECS if s.plugin == p} for p in PLUGINS}, indent=2))
        return 0
    try:
        pipeline = plan(load(args.config))
        if pipeline.scope in ("maintenance", "golden") and args.command in ("run", "resume", "rollback"):
            if pipeline.scope == "golden":
                from .golden import execute as maintain
            else:
                from .maintenance import execute as maintain
            try:
                result = asyncio.run(maintain(pipeline, resume=args.command == "resume",
                                             rollback=args.command == "rollback",
                                             dry_run=getattr(args, "dry_run", False),
                                             approval=args.approve))
            except Exception:
                print("操作未完成，请检查授权、指纹、运行锁和事务台账", file=sys.stderr)
                return 2
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return result["exit_code"]
        if args.command == "rollback" or (args.command == "retry" and pipeline.scope in ("maintenance", "golden")):
            return 2
        if args.command == "retry":
            from .retry import retry
            try:
                result = asyncio.run(retry(pipeline, args.attempt, dry_run=args.dry_run,
                                           resume=args.resume))
            except Exception:
                print("重试失败，请核对来源、提交回执及目标目录", file=sys.stderr)
                return 2
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return result["exit_code"]
        if args.command == "validate" or getattr(args, "dry_run", False):
            print(json.dumps(describe(pipeline), ensure_ascii=False, indent=2))
            return 0
        result = asyncio.run(execute(pipeline, resume=args.command == "resume"))
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return result["exit_code"]
    except (ValueError, OSError, KeyError, TypeError) as exc:
        message = str(exc) if type(exc) is ValueError else "无法读取配置或提交台账"
        print(message, file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
