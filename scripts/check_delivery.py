"""Check collect_delivery wiring without starting a collection or importing its handlers."""

import argparse
import ast
import json
from collections import defaultdict
from importlib.util import resolve_name
from pathlib import Path

from trajectory_pipeline.orchestration.config import load
from trajectory_pipeline.orchestration.planner import plan
from trajectory_pipeline.orchestration.registry import SPECS
from trajectory_pipeline.tests.contract.entry_audit import DIAGNOSTICS

ROOT = Path(__file__).resolve().parents[1] / "trajectory_pipeline"
PKG = ROOT.name
PLUGINS = "orchestration.plugins."
# Snapshot at c4a9838. Remove an entry when it is wired back in or retired.
OUT_OF_SCOPE = {
    "evaluation._fail_closed_notes",
    "evaluation.scout.fail_closed",
    "evaluation.trajectory_eval.blind",
    "evaluation.trajectory_eval.negative",
    "executor.arbitration",
}
KNOWN_UNREACHABLE = OUT_OF_SCOPE | {
    "evaluation.golden_ls.report",
    "evaluation.ls_bridge.project_manager",
    "taskgen.rewriter",
}
STAGES = {
    "plan": "task_generation:sample",
    "preflight": "task_execution:preflight",
    "run": "task_execution:run",
    "check_archives": "guardrail_flow:archives_gate",
    "evidence_review": "guardrail_flow:evidence_review",
    "native": "trajectory_synthesis:build_native",
    "p1_report": "validation:p1_report",
    "audit": "evaluation:native_audit",
}

# Keep these obligations independent of the registry so a changed binding cannot approve itself.
CALLS = {
    "orchestration.cli:main": ["orchestration.runner.execute"],
    "orchestration.runner:execute": ["_handler()"],
    "orchestration.runner:_handler": ["importlib.import_module", "getattr"],
    PLUGINS + STAGES["plan"]: ["taskgen.sampler.sample_tasks"],
    PLUGINS + STAGES["preflight"]: ["collection.preflight"],
    PLUGINS + STAGES["run"]: ["collection.collect"],
    "collection:preflight": ["_target_runtime", "target.preflight"],
    "collection:_target_runtime": ["executor.hermes_runtime.HermesRuntime"],
    "collection:_runtime": [
        "make_orchestrator=orchestrator", "hermes_retrieval=target is not None",
        "collection_clients.make_rationale_writer",
    ],
    "collection:collect": ["_target_runtime", "_runtime", "consume"],
    "collection:collect.consume": ["executor.batch.execute_batch"],
    "collection:_runtime.orchestrator": [
        "executor.orchestrator.Orchestrator", "perception.factory.build_perceptor",
        "rationale_writer=writer",
    ],
    "executor.batch:execute_batch": ["make_orchestrator", "orch.run"],
    "executor.orchestrator:Orchestrator.run": ["self._retrieve", "self._write_rationales(record.steps)"],
    "executor.orchestrator:Orchestrator._write_rationales": ["asyncio.to_thread(self._writer)"],
    "collection_clients:make_rationale_writer.write": ["rationale.writer.write_one"],
    "executor.orchestrator:Orchestrator._retrieve": ["executor.retrieval.Retrieval", "flow.run"],
    "executor.retrieval:Retrieval.run": ["self._session", "answer_issues"],
    "executor.retrieval:Retrieval._session": ["self.runtime.run"],
    "executor.retrieval:answer_issues": ["executor.claim_checks.claim_findings"],
    "executor.hermes_runtime:HermesRuntime.run": ["self._run_node"],
    "executor.hermes_runtime:HermesRuntime._run_node": ["self._execute"],
    "executor.hermes_runtime:HermesRuntime._execute": [
        "asyncio.create_subprocess_exec", "executor.hermes_channel.serve_worker",
    ],
    PLUGINS + STAGES["check_archives"]: [
        "executor.integrity.check_root", "collection.pool_matches_commit",
    ],
    PLUGINS + STAGES["evidence_review"]: ["_check_pointer"],
    PLUGINS + STAGES["native"]: ["synthesis.Synthesis().build_native"],
    "synthesis:Synthesis.build_native": ["assembler.native.export_native"],
    "assembler.native:export_native": [
        "native_traces.project_run", "native_traces.rejection",
        "assembler.search_projection.project_search", "common.action_summaries.enrich",
    ],
    PLUGINS + STAGES["p1_report"]: ["executor.report.summarize"],
    PLUGINS + STAGES["audit"]: [
        "assembler.native.export_native", "evaluation.trajectory_eval.native.evaluate_paths",
    ],
    "evaluation.trajectory_eval.native:evaluate_paths": ["evaluate_runs"],
    "evaluation.trajectory_eval.native:evaluate_runs": [
        "_run_metrics", "evaluation.trajectory_eval.rubric_v2.audit_run",
    ],
    "evaluation.trajectory_eval.native:_run_metrics": ["executor.claim_checks.claim_findings"],
}


def _imports(node, package):
    if isinstance(node, ast.Import):
        for item in node.names:
            first = item.name.split(".")[0]
            yield item.asname or first, item.name if item.asname else first, item.name
    elif isinstance(node, ast.ImportFrom):
        base = resolve_name("." * node.level + (node.module or ""), package)
        for item in node.names:
            yield item.asname or item.name, base + "." + item.name, base


def _name(expr, aliases):
    if isinstance(expr, ast.Name):
        return aliases.get(expr.id, expr.id)
    if isinstance(expr, ast.Attribute):
        return _name(expr.value, aliases) + "." + expr.attr
    if isinstance(expr, ast.Call):
        return _name(expr.func, aliases) + "()"
    return "?"


class _Calls(ast.NodeVisitor):
    def __init__(self, aliases, package):
        self.aliases = aliases.copy()
        self.package = package
        self.calls = set()

    def visit_Import(self, node):
        for key, target, _ in _imports(node, self.package):
            self.aliases[key] = target

    visit_ImportFrom = visit_Import

    def visit_Call(self, node):
        target = _name(node.func, self.aliases).removeprefix(PKG + ".")
        self.calls.add(target)
        if node.args and target in {"asyncio.to_thread", "self._write_rationales"}:
            self.calls.add(f"{target}({ast.unparse(node.args[0])})")
        for kw in node.keywords:
            if (target, kw.arg) in {("dict", "make_orchestrator"),
                                    ("executor.orchestrator.Orchestrator", "rationale_writer"),
                                    ("executor.orchestrator.RunConfig", "hermes_retrieval")}:
                self.calls.add(f"{kw.arg}={ast.unparse(kw.value)}")
        self.generic_visit(node)

    def visit_If(self, node):
        # A judge-only fallback must not mask removal of the default audit path.
        if isinstance(node.test, ast.Constant) or (
            isinstance(node.test, ast.Name) and node.test.id in {"TYPE_CHECKING", "use_judge"}
        ):
            live = isinstance(node.test, ast.Constant) and node.test.value
            for stmt in node.body if live else node.orelse:
                self.visit(stmt)
        else:
            self.generic_visit(node)

    def visit_FunctionDef(self, node):
        pass

    visit_AsyncFunctionDef = visit_ClassDef = visit_Lambda = visit_FunctionDef


def _bindings(scope):
    for node in ast.iter_child_nodes(scope):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.Import, ast.ImportFrom)):
            yield node
        elif isinstance(node, (ast.stmt, ast.ExceptHandler, ast.match_case)):
            yield from _bindings(node)


def _calls(tree, module, qualname):
    package = (PKG + "." + module).rpartition(".")[0]
    visitor = _Calls({}, package)
    scope = tree
    for part in qualname.split("."):
        # Writer callbacks close over aliases imported inside the factory's try block.
        bindings = list(_bindings(scope))
        for stmt in bindings:
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                visitor.visit(stmt)
        scope = next((s for s in bindings if getattr(s, "name", None) == part), None)
        if scope is None:
            return None
    for stmt in scope.body:
        visitor.visit(stmt)
        if isinstance(stmt, (ast.Return, ast.Raise)):
            break
    return visitor.calls


def _check(steps, trees):
    errors = []
    enabled = {s.id: s for s in steps if s.enabled}
    for key, handler in STAGES.items():
        step = enabled.get(key)
        if not step or step.spec.handler != PKG + "." + PLUGINS + handler:
            errors.append(f"{key}: expected enabled {handler}")
    run = enabled.get("run")
    if run and (run.params["executor_mode"], run.params["driver"]) != ("agent", "camofox"):
        errors.append("run: expected agent + camofox")
    if run and run.params.get("discovery_path", "direct") != "direct":
        errors.append("run: expected direct retrieval")
    for caller, expected in CALLS.items():
        module, name = caller.split(":")
        actual = _calls(trees[module], module, name) if module in trees else None
        if actual is None:
            errors.append(f"{caller}: missing definition")
        else:
            errors.extend(f"{caller} -> {target}" for target in sorted(set(expected) - actual))
    return errors


def _reachable(graph, roots):
    seen = set()
    todo = list(roots)
    while todo:
        module = todo.pop()
        if module not in seen:
            seen.add(module)
            todo.extend(graph.get(module, ()))
    return seen


def _processing(steps, errors):
    enabled = [s for s in steps if s.enabled]
    return {
        "rationale": {
            "writer_links_present": not any(
                "rationale" in err or "self._writer" in err or err.startswith(
                    ("collection:_runtime:", "collection:_runtime.orchestrator:",
                     "executor.orchestrator:Orchestrator.run:")
                ) for err in errors
            ),
            "runtime_execution": "conditional, not measured",
        },
        "refine": {
            "stage_enabled": any(s.spec.handler == PKG + "." + PLUGINS
                                 + "trajectory_synthesis:refine" for s in enabled),
            "native_declares_refined_dir_input": any(
                s.spec.stage == "build_native" and "refined_dir" in s.inputs for s in enabled
            ),
        },
    }


def _inventory(trees, steps):
    graph = defaultdict(set)
    for mod, tree in trees.items():
        dotted = PKG + "." + mod
        package = dotted if (ROOT / mod.replace(".", "/")).is_dir() else dotted.rpartition(".")[0]
        for node in ast.walk(tree):
            for _, target, base in _imports(node, package):
                for path in (target, base):
                    if path.startswith(PKG + "."):
                        dependency = path[len(PKG) + 1:]
                        if dependency in trees and dependency != mod:
                            graph[mod].add(dependency)
        parent = mod.rpartition(".")[0]
        if parent in trees:
            graph[mod].add(parent)

    def handlers(specs):
        return {s.handler.split(":")[0].removeprefix(PKG + ".") for s in specs if s.handler}

    roots = {"executor._hermes_worker", "orchestration.runner"}
    # CLI imports optional subcommands locally. Only follow runner and selected handlers here.
    delivery = _reachable(graph, roots | handlers(s.spec for s in steps if s.enabled))
    delivery.add("orchestration.cli")
    all_paths = _reachable(graph, roots | handlers(SPECS) | {"orchestration.cli"} | DIAGNOSTICS)
    incoming = set().union(*graph.values())
    unreachable = trees.keys() - all_paths
    return dict(modules=len(trees), delivery_imports=len(delivery & trees.keys()),
                other_entries=sorted((all_paths - delivery) & trees.keys()),
                unreachable=sorted(unreachable),
                out_of_scope=sorted(unreachable & OUT_OF_SCOPE),
                pending_review=sorted(unreachable - OUT_OF_SCOPE),
                new_unreachable=sorted(unreachable - KNOWN_UNREACHABLE),
                no_importers=sorted(unreachable - incoming))


def _sources(full=False):
    required = {key.split(":")[0] for key in CALLS}
    trees = {}
    for path in ROOT.rglob("*.py"):
        rel = path.relative_to(ROOT)
        if rel.parts[0] in {"tests", "research", "output"}:
            continue
        mod = ".".join(rel.with_suffix("").parts).removesuffix(".__init__")
        if mod != "__init__" and (full or mod in required):
            trees[mod] = ast.parse(path.read_text("utf-8-sig"), filename=str(path))
    return trees


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="include package import inventory")
    args = parser.parse_args()
    steps = plan(load("collect_delivery")).steps
    trees = _sources(args.full)
    errors = _check(steps, trees)
    result = dict(config="collect_delivery", stages=len(STAGES),
                  required_links=sum(map(len, CALLS.values())), errors=errors,
                  processing=_processing(steps, errors))
    if args.full:
        result["inventory"] = _inventory(trees, steps)
        errors.extend(f"new unreachable: {m}" for m in result["inventory"]["new_unreachable"])
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
