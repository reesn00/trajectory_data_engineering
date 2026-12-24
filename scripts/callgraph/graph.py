from collections import defaultdict, deque
from collections.abc import Iterable

from .models import Edge, Graph


class Links:
    def __init__(self, edges: Iterable[Edge]):
        self.outgoing = defaultdict(set)
        self.incoming = defaultdict(set)
        for edge in edges:
            self.outgoing[edge.caller].add(edge.callee)
            self.incoming[edge.callee].add(edge.caller)

    def parents(self, roots: Iterable[str], reverse: bool = False,
                depth: int | None = None) -> dict[str, str | None]:
        neighbors = self.incoming if reverse else self.outgoing
        parents = dict.fromkeys(sorted(roots))
        queue = deque((key, 0) for key in parents)
        while queue:
            key, distance = queue.popleft()
            if depth is not None and distance >= depth:
                continue
            for child in sorted(neighbors.get(key, ())):
                if child not in parents:
                    parents[child] = key
                    queue.append((child, distance + 1))
        return parents


def path_to(parents: dict, target: str) -> list[str]:
    if target not in parents:
        return []
    path = []
    while target is not None:
        path.append(target)
        target = parents[target]
    return path[::-1]


def isolated_groups(graph: Graph, unseen: set[str]) -> list[list[str]]:
    links = Links(e for e in graph.edges if e.caller in unseen and e.callee in unseen)
    left = unseen.copy()
    groups = []
    while left:
        pending = [left.pop()]
        group = []
        while pending:
            key = pending.pop()
            group.append(key)
            extra = (links.outgoing[key] | links.incoming[key]) & left
            pending.extend(extra)
            left.difference_update(extra)
        groups.append(sorted(group))
    return sorted(groups, key=lambda g: (-len(g), g[0]))
