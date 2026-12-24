from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "trajectory_pipeline"
EXCLUDED = {"tests", "research", "output", "__pycache__"}


@dataclass(frozen=True, order=True, slots=True)
class Node:
    id: str
    file: str
    line: int
    kind: str
    asynchronous: bool = False


@dataclass(frozen=True, order=True, slots=True)
class Edge:
    caller: str
    callee: str
    line: int
    kind: str
    resolution: str = "direct"


@dataclass(frozen=True, order=True, slots=True)
class Unknown:
    caller: str
    line: int
    expression: str


@dataclass
class Graph:
    nodes: dict[str, Node] = field(default_factory=dict)
    edges: set[Edge] = field(default_factory=set)
    unresolved: set[Unknown] = field(default_factory=set)
    external: set[Edge] = field(default_factory=set)
    registrations: set[Edge] = field(default_factory=set)

    @property
    def functions(self) -> set[str]:
        return {k for k, node in self.nodes.items() if node.kind not in {"module", "class"}}
