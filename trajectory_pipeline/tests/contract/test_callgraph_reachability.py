from scripts.callgraph.baseline import compare
from scripts.callgraph.graph import Links, isolated_groups, path_to
from scripts.callgraph.models import Edge, Graph, Node
from scripts.callgraph.reachability import Analysis, _traverse


def _analysis(nodes, edges):
    graph = Graph({key: Node(key, "m.py", 1, "function") for key in nodes}, set(edges))
    parents = Links(edges).parents(["entry"])
    return Analysis("base", graph, {"all": set(parents)}, parents, graph.edges, {})


def test_dropped_edge_isolates_cycle():
    edges = [Edge(a, b, 1, "direct") for a, b in (("entry", "a"), ("a", "b"), ("b", "a"))]
    old = _analysis(["entry", "a", "b"], edges)
    new = _analysis(["entry", "a", "b"], edges[1:])
    diff = compare(old, new)
    assert diff["newly_unreachable"] == ["a", "b"]
    assert diff["cut_edges"] == [("entry", "a")]
    assert isolated_groups(new.graph, {"a", "b"}) == [["a", "b"]]
    assert path_to(old.parents, "b") == ["entry", "a", "b"]
    assert path_to(new.parents, "b") == []


def test_deleted_symbol_is_separate_and_line_shifts_do_not_count():
    old = _analysis(["entry", "gone", "kept"], [
        Edge("entry", "kept", 2, "direct"), Edge("entry", "gone", 3, "direct")])
    new = _analysis(["entry", "kept"], [Edge("entry", "kept", 47, "inferred")])
    diff = compare(old, new)
    assert diff["newly_unreachable"] == []
    assert diff["deleted_functions"] == ["gone"]
    assert diff["removed_edges"] == [("entry", "gone")]


def test_probe_cannot_reach_rpc_or_real_retrieval():
    runtime = "executor.hermes_runtime:HermesRuntime._execute"
    channel = "executor.hermes_channel:serve_worker"
    worker = "executor._hermes_worker:_serve"
    retrieval = "executor.retrieval_worker:run_retrieval"
    edges = {Edge("probe", runtime, 1, "direct"), Edge(runtime, channel, 2, "direct"),
             Edge(runtime, worker, 3, "subprocess"), Edge(worker, retrieval, 4, "direct")}
    _, parents = _traverse(edges, {"probe"})
    assert worker in parents
    assert not {channel, retrieval}.intersection(parents)
