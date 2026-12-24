"""Build a production function graph without importing pipeline handlers or executing Git code."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml

from .callgraph.baseline import compare
from .callgraph.models import ROOT
from .callgraph.reachability import DEFAULT, GROUPS, analyze
from .callgraph.report import query, summarize, write_report
from .callgraph.scanner import scan


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="YAML stem or profile: " + ", ".join(GROUPS))
    parser.add_argument("--full", action="store_true", help="select all entries unless --config is given")
    parser.add_argument("--base", help="compare a Git commit against current worktree")
    parser.add_argument("--fail-on-new", action="store_true", help="exit 1 for newly unreachable functions")
    parser.add_argument("--runtime", type=Path, help="compare a scripts.callgraph.profile JSON trace")
    parser.add_argument("--out", type=Path, help="report directory (default outputs/callgraph)")
    group = parser.add_mutually_exclusive_group()
    for option in ("callers", "callees", "module"):
        group.add_argument("--" + option)
    parser.add_argument("--depth", type=int, help="maximum query distance (default unlimited)")
    args = parser.parse_args(argv)
    if args.fail_on_new and not args.base:
        parser.error("--fail-on-new requires --base")
    if args.depth is not None and args.depth < 1:
        parser.error("--depth must be positive")
    config = args.config or ("all" if args.full else DEFAULT)
    config = config.removesuffix(".yaml")
    direction = next((k for k in ("callers", "callees", "module") if getattr(args, k)), None)
    try:
        analysis = analyze(scan(), config)
        diff = None
        if args.base:
            diff = compare(analyze(scan(args.base), config), analysis)
        report = summarize(analysis, config, diff, args.runtime)
        focus = query(analysis, direction, getattr(args, direction), args.depth) if direction else None
        folder = args.out or ROOT / "outputs" / "callgraph"
        if focus and not args.out:
            folder /= "query"
        write_report(folder, analysis, report, focus)
        data = dict(config=config, stats=report["stats"], profiles=report["profile_counts"],
                    report=str(folder / "report.html"))
        if focus:
            data["query"] = focus
        if diff:
            data["diff"] = {k: len(v) if isinstance(v, list) else v for k, v in diff.items()
                            if k not in {"profiles", "previous_paths"}}
        if report["runtime"]:
            data["runtime"] = {k: len(v) if isinstance(v, list) else v
                               for k, v in report["runtime"].items()}
        print(json.dumps(data, indent=2, ensure_ascii=False))
        return int(bool(args.fail_on_new and diff["newly_unreachable"]))
    except (ValueError, SyntaxError, OSError, KeyError, yaml.YAMLError, subprocess.SubprocessError) as exc:
        print(f"callgraph: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
