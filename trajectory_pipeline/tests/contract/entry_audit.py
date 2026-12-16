"""Retired entry and dependency checks. Run with python -m trajectory_pipeline.tests.contract.entry_audit."""
import ast
import json
import re
from collections import defaultdict
from importlib.util import resolve_name
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT.name
RETIRED = {
    "executor.cli", "evaluation.cli", "evaluation.scout.cli", "evaluation.trajectory_eval.cli",
    "evaluation.golden_ls.cli", "evaluation.ls_bridge.cli", "evaluation.golden.builder",
    "evaluation.scorers.rubric_changelog",
    *("evaluation.calibration." + name for name in (
        "goldwork", "worklist", "triage", "gate", "verify", "sampling", "triggers",
        "d10_judge", "d10_readout", "judge_pairs")),
}
WRAPPERS = {"evaluation." + name for name in ("ls_bridge", "golden_ls", "trajectory_eval")}
DIAGNOSTICS = {"evaluation.goto_trace", "perception.probe_llm", "executor.browser.mcp_probe",
               "executor.browser.probe_observe", "executor.browser.probe_result_titles",
               "executor.browser.probe_returns"}
PREFIX = PACKAGE + "."
TARGETS = {PREFIX + k for k in RETIRED}
CLI_MEMBERS = {"main", "build_parser", "_build_parser", "_parser", "from_cli"}
PLUGIN = PREFIX + "orchestration.plugins"
MODULE_LAUNCH = re.compile(r"(?:^|\s)-m\s+(trajectory_pipeline[.\w]+)")


def imports(tree, module):
    package = module.rpartition(".")[0]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for item in node.names:
                first = item.name.split(".")[0]
                yield node, item.asname or first, item.name if item.asname else first, item.name
        elif isinstance(node, ast.ImportFrom):
            parent = resolve_name("." * node.level + (node.module or ""), package)
            for item in node.names:
                name = parent + "." + item.name
                yield node, item.asname or item.name, name, name


def entry(name):
    for target in TARGETS:
        if name == target and target.endswith(".cli"):
            return target, "module"
        if name.startswith(target + "."):
            member = name[len(target) + 1:].split(".")[0]
            if target.endswith(".cli") or member in CLI_MEMBERS or member.startswith(("cmd_", "_cmd_")):
                return target, member
    return None


def references(tree, module):
    """Resolve imports and executable references without importing any application code."""
    aliases = defaultdict(set)
    for node, local, bound, full in imports(tree, module):
        aliases[local].add(bound)
        if ref := entry(full):
            yield node.lineno, *ref
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            parts = []
            head = node
            while isinstance(head, ast.Attribute):
                parts.append(head.attr)
                head = head.value
            if isinstance(head, ast.Name):
                for prefix in aliases.get(head.id, ()):
                    if ref := entry(".".join([prefix, *reversed(parts)])):
                        yield node.lineno, *ref
        if not (isinstance(node, ast.Constant) and isinstance(node.value, str)):
            continue
        text = node.value
        if text.startswith(PREFIX) and not any(c.isspace() for c in text):
            if ref := entry(text):
                yield node.lineno, *ref
        path = text.replace("\\", "/")
        if path.endswith("/cli.py"):
            module_path = path[:-3].replace("/", ".")
            if module_path in TARGETS:
                yield node.lineno, module_path, "source"
        if "-m " in text:
            for name in MODULE_LAUNCH.findall(text):
                if name in TARGETS or name.removeprefix(PREFIX) in WRAPPERS:
                    yield node.lineno, name, "-m"
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and node.args:
            func = node.func
            invoked = getattr(func, "attr", getattr(func, "id", None))
            arg = node.args[0]
            if invoked in ("run_module", "import_module", "__import__") and isinstance(arg, ast.Constant):
                if arg.value in TARGETS or arg.value in {PREFIX + m for m in WRAPPERS}:
                    if invoked == "run_module" or str(arg.value).endswith(".cli"):
                        yield arg.lineno, arg.value, invoked
        if isinstance(node, (ast.List, ast.Tuple)):
            for flag, arg in zip(node.elts, node.elts[1:]):
                if isinstance(flag, ast.Constant) and flag.value == "-m" and isinstance(arg, ast.Constant):
                    if arg.value in TARGETS or arg.value in {PREFIX + m for m in WRAPPERS}:
                        yield arg.lineno, arg.value, "-m"


def sources():
    for path in sorted(ROOT.glob("*.py")):
        yield path
    for folder in sorted(ROOT.iterdir()):
        if folder.is_dir() and folder.name not in {"output", "__pycache__"} and not folder.name.startswith("."):
            yield from sorted(folder.rglob("*.py"))


def scan():
    violations = []
    for path in sources():
        relative = path.relative_to(ROOT)
        if relative.name in {"entry_audit.py", "test_entry_audit.py"} and relative.parts[:2] == ("tests", "contract"):
            continue
        key = relative.as_posix()
        short = ".".join(relative.with_suffix("").parts)
        module = PREFIX + short
        tree = ast.parse(path.read_text("utf-8-sig"), filename=key)
        area = relative.parts[0]
        product = area not in ("research", "tests")
        if product and any(isinstance(n, ast.If) and "__name__" in ast.unparse(n.test)
                           and "__main__" in ast.unparse(n.test) for n in tree.body):
            if short not in DIAGNOSTICS and short != "orchestration.cli":
                violations.append(f"{key}: unclassified entry")
        for node, _, _, name in imports(tree, module):
            if not product:
                continue
            if name.split(".")[0] == "argparse" and short not in DIAGNOSTICS and short != "orchestration.cli":
                violations.append(f"{key}:{node.lineno}: business imports argparse")
            if area != "orchestration" and (name == PREFIX + "orchestration" or name.startswith(PREFIX + "orchestration.")):
                violations.append(f"{key}:{node.lineno}: business imports orchestration")
            if module.startswith(PLUGIN + ".") and (name == PLUGIN or name.startswith(PLUGIN + ".")):
                violations.append(f"{key}:{node.lineno}: plugin imports plugin")
        for line, target, member in references(tree, module):
            violations.append(f"{key}:{line}: {target}.{member}")
    return sorted(set(violations))


if __name__ == "__main__":
    errors = scan()
    print(json.dumps(errors, ensure_ascii=False, indent=2))
    raise SystemExit(int(bool(errors)))
