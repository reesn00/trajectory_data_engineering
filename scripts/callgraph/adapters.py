import ast
from dataclasses import dataclass

import yaml

from .models import Edge, PACKAGE, Unknown
from .resolver import Resolver
from .scanner import Snapshot

CLI = "orchestration.cli:main"
RUNNER = "orchestration.runner:execute"
SESSION = "executor.retrieval:Retrieval._session"
RUNTIME = "executor.hermes_runtime:HermesRuntime"
CHANNEL = "executor.hermes_channel:serve_worker"
BATCH = "executor.batch:execute_batch"


@dataclass
class Entry:
    handlers: set[str]
    mode: str = ""
    discovery: str = "direct"
    driver: str = ""
    hermes: bool = False


def _string(expr, constants):
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return expr.value
    if isinstance(expr, ast.Name):
        return constants.get(expr.id, "")
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
        return _string(expr.left, constants) + _string(expr.right, constants)
    return ""


def _registry(snapshot):
    handlers = {}
    for name in ("registry", "maintenance_specs", "golden_specs"):
        source = snapshot.sources.get("orchestration." + name)
        if not source:
            continue
        constants = {}
        for stmt in source.tree.body:
            if isinstance(stmt, ast.Assign) and isinstance(stmt.targets[0], ast.Name):
                constants[stmt.targets[0].id] = _string(stmt.value, constants)
        calls = [n for n in ast.walk(source.tree) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Name) and len(n.args) >= 2]
        for call in calls:
            if call.func.id != "StageSpec":
                continue
            handler = next((_string(k.value, constants) for k in call.keywords if k.arg == "handler"), "")
            if not handler:
                continue
            value = handler.removeprefix(PACKAGE + ".")
            if name == "registry":
                key = tuple(_string(arg, constants) for arg in call.args[:2])
                handlers[key] = value
                continue
            # Maintenance and golden specs use generators to bind many stages to one handler.
            for spec in calls:
                plugin = _string(spec.args[0], constants)
                if spec.func.id == "stages" and isinstance(spec.args[1], ast.Call):
                    for kw in spec.args[1].keywords:
                        handlers[plugin, kw.arg] = value
                if spec.func.id == "spec" and (stage := _string(spec.args[1], constants)):
                    handlers[plugin, stage] = value
            for gen in ast.walk(source.tree):
                if isinstance(gen, ast.GeneratorExp) and isinstance(gen.elt, ast.Call):
                    plugin = _string(gen.elt.args[0], constants)
                    items = gen.generators[0].iter
                    if isinstance(items, ast.Tuple):
                        for item in items.elts:
                            arg = item.elts[0] if isinstance(item, ast.Tuple) else item
                            handlers[plugin, _string(arg, constants)] = value
    return handlers


def entries(snapshot: Snapshot) -> dict[str, Entry]:
    registry = _registry(snapshot)
    collection = snapshot.sources.get("collection")
    has_target = bool(collection and any(isinstance(n, ast.keyword) and n.arg == "hermes_target"
                                         for n in ast.walk(collection.tree)))
    result = {}
    for name, source in snapshot.configs.items():
        doc = yaml.safe_load(source)
        entry = Entry(set())
        for stage in doc["stages"]:
            if not stage.get("when", True):
                continue
            key = stage["plugin"], stage["stage"]
            if key not in registry:
                raise ValueError(f"{name}: no static registration for {key}")
            entry.handlers.add(registry[key])
            if key == ("task_execution", "run"):
                params = stage.get("params", {})
                entry.mode = params.get("executor_mode", "scripted")
                entry.hermes = has_target and entry.mode == "agent"
                entry.discovery = params.get("discovery_path", "direct")
                entry.driver = params.get("driver", "")
        result[name] = entry
    return result


def _commands(call):
    for option, command in zip(call.args, call.args[1:]):
        if (isinstance(option, ast.Constant) and option.value == "-c"
                and isinstance(command, ast.Constant) and isinstance(command.value, str)):
            yield ast.parse(command.value)


def _seed(resolver):
    scopes = resolver.scopes
    runtime = scopes.get("collection:_runtime")
    if runtime and BATCH in scopes:
        for call in runtime.calls:
            if not isinstance(call.func, ast.Name) or call.func.id != "dict":
                continue
            for kw in call.keywords:
                if kw.arg in {"make_orchestrator", "open_driver"}:
                    resolver.arguments[BATCH, kw.arg].update(resolver.resolve(runtime, kw.value))
    # Only connect an RPC callback if the frame carries it and the receiver invokes it.
    session = scopes.get(SESSION)
    run = scopes.get(RUNTIME + ".run")
    execute = scopes.get(RUNTIME + "._execute")
    if not session or not run or not execute:
        return
    respond = run.name + ".respond"
    for call in session.calls:
        if ast.unparse(call.func) != "self.runtime.run" or not call.args:
            continue
        job = call.args[0]
        if isinstance(job, ast.Call):
            for kw in job.keywords:
                if kw.arg == "_handler":
                    for fn in resolver.resolve(session, kw.value):
                        resolver.graph.registrations.add(Edge(SESSION, fn, call.lineno, "rpc", "registered"))
                        if any(ast.unparse(c) == "job.pop('_handler')" for c in run.calls):
                            resolver.arguments[respond, "handler"].add(fn)
    if not any(ast.unparse(c) == "job.pop('_handler', None)" for c in execute.calls):
        return
    for target, value in run.assignments:
        if ast.unparse(target) == "request['_handler']":
            resolver.arguments[execute.name, "handler"].update(resolver.resolve(run, value))


def _callbacks(resolver, scope, call, targets):
    scheduled = {"!asyncio.to_thread", "!builtins.map", "!builtins.filter", "!asyncio.threads.to_thread"}
    if call.args and targets & scheduled:
        for fn in resolver.resolve(scope, call.args[0]):
            if fn in resolver.scopes:
                resolver.graph.edges.add(Edge(scope.name, fn, call.lineno, "scheduled", "inferred"))
    if isinstance(call.func, ast.Attribute) and call.func.attr in {"register_hook", "register_tool"}:
        for arg in [*call.args, *(k.value for k in call.keywords if k.arg == "handler")]:
            if isinstance(arg, ast.Call) and arg.args and ast.unparse(arg.func) == "partial":
                arg = arg.args[0]
            for fn in resolver.resolve(scope, arg):
                if fn in resolver.scopes:
                    resolver.graph.registrations.add(Edge(scope.name, fn, call.lineno, "hook", "registered"))


def adapt(resolver: Resolver, configs: dict[str, Entry]) -> None:
    _seed(resolver)
    resolver.propagate()
    resolver.emit()
    graph = resolver.graph
    for scope in resolver.scopes.values():
        for call in scope.calls:
            targets = resolver.resolve(scope, call.func)
            _callbacks(resolver, scope, call, targets)
            if "!asyncio.create_subprocess_exec" in targets:
                for cmd in _commands(call):
                    if (any(isinstance(n, ast.ImportFrom) and n.module == "_hermes_worker"
                            and any(a.name == "_serve" for a in n.names) for n in cmd.body)
                            and any(isinstance(n, ast.Call) and ast.unparse(n.func) == "_serve"
                                    for n in ast.walk(cmd))):
                        worker = "executor._hermes_worker:_serve"
                        if worker in graph.nodes:
                            graph.edges.add(Edge(scope.name, worker, call.lineno, "subprocess", "inferred"))
            if (scope.name == RUNNER and isinstance(call.func, ast.Call)
                    and "orchestration.runner:_handler" in resolver.resolve(scope, call.func.func)):
                for handler in set().union(*(c.handlers for c in configs.values())):
                    if handler.startswith("orchestration.plugins."):
                        if handler not in graph.nodes:
                            raise ValueError(f"Missing handler {handler}")
                        graph.edges.add(Edge(RUNNER, handler, call.lineno, "registry", "inferred"))
                graph.unresolved.discard(Unknown(RUNNER, call.lineno, ast.unparse(call.func)))
        for target, value in scope.assignments:
            if ast.unparse(target) in {"_hermes_worker._register", "_register"}:
                for fn in resolver.resolve(scope, value):
                    if fn in graph.nodes:
                        graph.registrations.add(Edge(scope.name, fn, target.lineno, "plugin", "registered"))
