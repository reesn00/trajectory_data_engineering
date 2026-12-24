from dataclasses import dataclass

from .adapters import CHANNEL, CLI, RUNTIME, SESSION, Entry, adapt, entries
from .graph import Links, path_to
from .models import Edge, Graph
from .resolver import Resolver
from .scanner import Snapshot
from .symbols import Index

DEFAULT = "collect_delivery"
GROUPS = ("agent_delivery", "scripted_delivery", "sdk", "e2e", "governance", "diagnostics", "all")
ADMIN = {"orchestration.maintenance:execute", "orchestration.golden:execute"}
NORMAL = {"orchestration.runner:execute", "orchestration.config:load", "orchestration.planner:plan",
          "orchestration.sdk:Pipeline.from_config", "orchestration.sdk:Pipeline.run"}


@dataclass
class Analysis:
    revision: str
    graph: Graph
    profiles: dict[str, set[str]]
    parents: dict[str, str | None]
    selected: set[Edge]
    configs: dict[str, Entry]


def _allows(edge, entry, profile):
    target = edge.callee
    if edge.kind == "registry":
        return target in entry.handlers
    if target in ADMIN:
        return target in entry.handlers
    if edge.caller == "orchestration.sdk:Pipeline._execute" and target == "orchestration.runner:execute":
        return not entry.handlers.intersection(ADMIN)
    if entry.driver == "camofox" and target.startswith("executor.browser.obscura_driver:"):
        return False
    # Old snapshots had an internal Agent fallback. Hermes still used some of its helpers.
    if ((entry.hermes or entry.mode == "scripted") and edge.caller.startswith("executor.orchestrator:")
            and (target.startswith(("executor.steps.agent_visit:", "executor.agent_loop:"))
                 or target.endswith("._intermediate_visit_agent"))):
        return False
    if edge.caller == CLI:
        if profile == "e2e":
            return target.startswith(("orchestration.e2e:", "orchestration.e2e_suite:"))
        if entry.handlers & ADMIN:
            return target in entry.handlers or target in NORMAL - {"orchestration.runner:execute"}
        return target in NORMAL
    if entry.mode == "scripted":
        if target.startswith(("executor.hermes_", "executor._hermes_worker:", "executor.retrieval:")):
            return False
        if target.endswith(("Orchestrator._retrieve", "Orchestrator._intermediate_visit_hermes")):
            return False
    if entry.mode == "agent":
        if target == "executor.steps.visit:visit_site" or target.endswith("._intermediate_visit_scripted"):
            return False
        if entry.discovery != "aggregator" and target.endswith("._intermediate_visit_hermes"):
            return False
        if entry.discovery != "direct" and target.endswith("Orchestrator._retrieve"):
            return False
    return True


def _with_initializers(edges, parents):
    # A reachable module runs its top-level calls on import, but not its __main__ guard.
    links = Links(e for e in edges if not e.callee.endswith(":main"))
    processed = set()
    while True:
        modules = {k.split(":")[0] + ":<module>" for k in parents}
        roots = (modules - processed) & links.outgoing.keys()
        if not roots:
            return parents
        processed.update(roots)
        for key, parent in links.parents(roots).items():
            parents.setdefault(key, parent)


def _traverse(edges, roots):
    # Preflight shares _execute with real jobs, but never dispatches a retrieval or an RPC.
    retrieval = "executor.retrieval_worker:run_retrieval"
    worker = "executor._hermes_worker:_serve"
    common = {e for e in edges if e.callee not in {retrieval, CHANNEL}}
    links = Links(common)
    parents = links.parents(roots)
    if SESSION not in parents:
        return common, parents
    session = links.parents({SESSION})
    execute = RUNTIME + "._execute"
    if execute not in session:
        return common, parents
    parents = Links(edges).parents(roots)
    # Prefer the witnessed controller path over the shorter probe path in the report.
    for target in (execute, worker):
        chain = path_to(session, target)
        if not set(chain[1:]).intersection(path_to(parents, SESSION)):
            for previous, current in zip(chain, chain[1:]):
                parents[current] = previous
    return edges, parents


def analyze(snapshot: Snapshot, config: str = DEFAULT) -> Analysis:
    configs = entries(snapshot)
    resolver = Resolver(Index(snapshot))
    adapt(resolver, configs)
    graph = resolver.graph
    if CLI not in graph.nodes:
        raise ValueError("Missing orchestration.cli:main")
    # Only exported SDK methods are independent roots. Keep the batch CLI path separate.
    package = resolver.scopes.get("orchestration:<module>")
    sdk = set()
    pipeline = resolver.scopes.get("orchestration.sdk:Pipeline")
    if (package and pipeline
            and package.imports.get("Pipeline") == "trajectory_pipeline.orchestration.sdk.Pipeline"):
        sdk.add(pipeline.name)
        sdk.update(key for name, key in pipeline.definitions.items()
                   if not name.startswith("_") and key in graph.functions)
    diagnostics = {e.callee for e in graph.edges
                   if e.caller.endswith(":<module>") and e.callee.endswith(":main") and e.callee != CLI}
    admin = Entry(ADMIN)
    groups = {
        "agent_delivery": configs.get(DEFAULT, Entry(set())),
        "scripted_delivery": configs.get("scripted_delivery", Entry(set())),
        "e2e": configs.get("e2e_acceptance", Entry(set())),
        "governance": admin,
    }
    if config not in GROUPS and config not in configs:
        raise ValueError(f"Unknown config {config}. Choose an orchestration/configs YAML name.")
    profiles = {}
    for name in dict.fromkeys([*GROUPS, config]):
        roots = {CLI}
        if name == "sdk":
            roots = sdk
            edges = graph.edges
        elif name == "diagnostics":
            roots = diagnostics
            edges = graph.edges
        elif name == "all":
            roots |= diagnostics | sdk
            edges = graph.edges
        else:
            entry = groups[name] if name in groups else configs[name]
            if not entry.handlers:
                roots = set()
            edges = {e for e in graph.edges if _allows(e, entry, name)}
        edges, parents = _traverse(edges, roots)
        parents = _with_initializers(edges, parents)
        profiles[name] = set(parents)
        if name == config:
            selected, tree = edges, parents
    return Analysis(snapshot.revision, graph, profiles, tree, selected, configs)
