import json
from dataclasses import asdict
from pathlib import Path

from .graph import Links, isolated_groups, path_to
from .reachability import Analysis, GROUPS


def _runtime(path, analysis):
    data = json.loads(path.read_text("utf-8-sig"))
    if data["scope"] != "current_thread" or not isinstance(data["nodes"], dict):
        raise ValueError("Expected a scripts.callgraph.profile trace")
    observed = set(data["nodes"])
    actual = {(a, b) for a, b, count in data["edges"] if count > 0}
    known = {(e.caller, e.callee) for e in analysis.selected}
    # CPython enters __init__ directly, while the static graph goes via the class node.
    known.update((a, b + ".__init__") for a, b in list(known)
                 if (b, b + ".__init__") in known)
    reachable = analysis.parents.keys() & analysis.graph.functions
    return dict(scope=data["scope"], observed=sorted(observed), observed_edges=len(actual),
                outside_profile=sorted(observed - reachable), unobserved=sorted(reachable - observed),
                missing_edges=sorted(actual - known))


def summarize(analysis: Analysis, config: str, diff: dict | None = None,
              runtime: Path | None = None) -> dict:
    g = analysis.graph
    functions = g.functions
    unseen = functions - analysis.profiles["all"]
    links = Links(g.edges)
    stats = dict(functions=len(functions), internal_edges=len(g.edges),
                 inferred=sum(e.resolution == "inferred" for e in g.edges),
                 registrations=len(g.registrations), external=len(g.external),
                 unresolved=len(g.unresolved), reachable=len(analysis.parents.keys() & functions),
                 unreachable_all=len(unseen))
    report = dict(config=config, revision=analysis.revision, stats=stats,
                  profile_counts={k: len(v & functions) for k, v in analysis.profiles.items()},
                  unreachable=sorted(unseen),
                  no_callers=sorted(k for k in unseen if not links.incoming.get(k)),
                  isolated_groups=isolated_groups(g, unseen),
                  unresolved=[asdict(row) for row in sorted(g.unresolved)],
                  diff=diff, runtime=_runtime(runtime, analysis) if runtime else None)
    return report


def query(analysis: Analysis, direction: str, target: str, depth: int | None) -> dict:
    graph = analysis.graph
    if direction == "module":
        matches = sorted(k for k in graph.functions if k.split(":")[0] == target
                         or k.startswith(target + "."))
        if not matches:
            raise ValueError(f"No functions in {target}")
        return dict(module=target, functions=len(matches),
                    profiles={p: len(seen.intersection(matches)) for p, seen in analysis.profiles.items()},
                    members=matches)
    if target not in graph.nodes:
        raise ValueError(f"Unknown symbol {target}. Use --module to list exact IDs.")
    links = Links(analysis.selected)
    parents = links.parents([target], reverse=direction == "callers", depth=depth)
    neighbors = links.incoming if direction == "callers" else links.outgoing
    return dict(target=target, direction=direction, direct=sorted(neighbors.get(target, ())),
                members=sorted(parents.keys() - {target}), entry_path=path_to(analysis.parents, target),
                profiles=[p for p in GROUPS if target in analysis.profiles[p]])


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def write_report(folder: Path, analysis: Analysis, report: dict, focus: dict | None = None) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    g = analysis.graph
    nodes = [asdict(n) for n in sorted(g.nodes.values())]
    edges = [dict(**asdict(e), selected=e in analysis.selected) for e in sorted(g.edges)]
    graph = dict(nodes=nodes, edges=edges, profiles={k: sorted(v) for k, v in analysis.profiles.items()},
                 external=[asdict(e) for e in sorted(g.external)],
                 registrations=[asdict(e) for e in sorted(g.registrations)],
                 unresolved=report["unresolved"], config=report["config"])
    (folder / "graph.json").write_text(_json(graph), encoding="utf8")
    (folder / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")

    subset = set(focus["members"]) if focus else set(g.nodes)
    if focus and "target" in focus:
        subset.add(focus["target"])
    with (folder / "graph.dot").open("w", encoding="utf8") as out:
        out.write('digraph calls {\nrankdir=LR;\nnode [shape=box];\n')
        for key in sorted(subset):
            color = "#146554" if key in analysis.parents else "#8b93a3"
            out.write(f'{_json(key)} [color="{color}"];\n')
        for edge in sorted(analysis.selected):
            if edge.caller in subset and edge.callee in subset:
                style = "solid" if edge.resolution == "direct" else "dashed"
                out.write(f'{_json(edge.caller)} -> {_json(edge.callee)} '
                          f'[style={style}, label="{edge.kind} L{edge.line}"];\n')
        out.write("}\n")
    template = Path(__file__).with_name("viewer.html").read_text("utf8")
    payload = dict(report=report, nodes=nodes, edges=edges, profiles=graph["profiles"],
                   registrations=graph["registrations"], parents=analysis.parents, focus=focus)
    html = template.replace("__CALLGRAPH_DATA__", _json(payload).replace("<", "\\u003c"))
    (folder / "report.html").write_text(html, encoding="utf8")
