import ast
from collections import defaultdict
from dataclasses import dataclass, field
from importlib.util import resolve_name

from .models import Graph, Node
from .scanner import Snapshot, Source


@dataclass
class Scope:
    name: str
    parent: str
    owner: str
    body: ast.AST
    imports: dict[str, str] = field(default_factory=dict)
    definitions: dict[str, str] = field(default_factory=dict)
    values: dict = field(default_factory=lambda: defaultdict(list))
    parameters: set = field(default_factory=set)
    calls: list = field(default_factory=list)
    attrs: list = field(default_factory=list)
    returns: list = field(default_factory=list)
    assignments: list = field(default_factory=list)
    iterations: dict = field(default_factory=lambda: defaultdict(list))
    lambda_count: int = 0


class Index(ast.NodeVisitor):
    def __init__(self, snapshot: Snapshot):
        self.graph = Graph()
        self.scopes = {}
        self.names = {}
        self.properties = set()
        self.source: Source
        for mod, self.source in snapshot.sources.items():
            self.module = mod
            self.scope = Scope(mod + ":<module>", "", "", self.source.tree)
            self._add(self.scope, "module")
            self._block(self.source.tree.body)

    def _add(self, scope, kind):
        expr = scope.body
        self.graph.nodes[scope.name] = Node(scope.name, self.source.path, getattr(expr, "lineno", 1),
                                            kind, isinstance(expr, ast.AsyncFunctionDef))
        self.scopes[scope.name] = scope
        self.names[expr] = scope.name

    def _block(self, statements):
        for stmt in statements:
            self.visit(stmt)
            if isinstance(stmt, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
                break

    def _define(self, node, name, kind):
        parent = self.scope
        prefix = self.module + ":" if isinstance(parent.body, ast.Module) else parent.name + "."
        key = prefix + name
        if key in self.scopes:
            key += f"@{node.lineno}"
        if not name.startswith("<"):
            parent.definitions[name] = key
        owner = key if kind == "class" else parent.owner
        self.scope = Scope(key, parent.name, owner, node)
        self._add(self.scope, kind)
        if isinstance(node, ast.ClassDef):
            self._block(node.body)
        else:
            args = node.args
            for arg in [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg]:
                if arg:
                    self.scope.parameters.add(arg.arg)
                    if arg.annotation:
                        self.scope.values[arg.arg].append((arg.annotation, None))
            if isinstance(node, ast.Lambda):
                self.scope.returns.append(node.body)
                self.visit(node.body)
            else:
                self._block(node.body)
        self.scope = parent
        return key

    def visit_ClassDef(self, node):
        for expr in [*node.bases, *node.decorator_list, *node.keywords]:
            self.visit(expr)
        self._define(node, node.name, "class")

    def visit_FunctionDef(self, node):
        kind = "method" if isinstance(self.scope.body, ast.ClassDef) else "function"
        for dec in node.decorator_list:
            self.visit(dec)
            if isinstance(dec, ast.Name) and dec.id in {"property", "staticmethod", "classmethod"}:
                kind = dec.id
        for expr in [*node.args.defaults, *node.args.kw_defaults]:
            if expr:
                self.visit(expr)
        key = self._define(node, node.name, kind)
        if kind == "property":
            self.properties.add(key)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Lambda(self, node):
        # Source line changes alone must not remove and recreate every subsequent lambda.
        self.scope.lambda_count += 1
        self._define(node, f"<lambda#{self.scope.lambda_count}>", "lambda")

    def visit_Import(self, node):
        for a in node.names:
            root = a.name.split(".")[0]
            self.scope.imports[a.asname or root] = a.name if a.asname else root

    def visit_ImportFrom(self, node):
        base = resolve_name("." * node.level + (node.module or ""), self.source.package)
        for a in node.names:
            self.scope.imports[a.asname or a.name] = base + "." + a.name

    def visit_If(self, node):
        test = node.test
        if isinstance(test, ast.Constant):
            self._block(node.body if test.value else node.orelse)
        elif isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
            self._block(node.orelse)
        else:
            self.visit(test)
            self._block(node.body)
            self._block(node.orelse)

    def _bind(self, target, value, position=None):
        if isinstance(target, (ast.Tuple, ast.List)):
            for i, part in enumerate(target.elts):
                self._bind(part, value, i)
        elif isinstance(target, (ast.Name, ast.Attribute)):
            self.scope.values[ast.unparse(target)].append((value, position))
            self.scope.assignments.append((target, value))
        elif isinstance(target, ast.Subscript):
            self.scope.assignments.append((target, value))

    def visit_Assign(self, node):
        for target in node.targets:
            self._bind(target, node.value)
        self.visit(node.value)

    def visit_AnnAssign(self, node):
        self._bind(node.target, node.annotation)
        if node.value:
            self._bind(node.target, node.value)
            self.visit(node.value)

    def visit_NamedExpr(self, node):
        self._bind(node.target, node.value)
        self.visit(node.value)

    def visit_withitem(self, node):
        if node.optional_vars:
            self._bind(node.optional_vars, node.context_expr)
        self.visit(node.context_expr)

    def _iteration(self, target, iterable):
        if isinstance(iterable, (ast.List, ast.Tuple, ast.Set)):
            for value in iterable.elts:
                self._bind(target, value)
        elif isinstance(target, ast.Name) and isinstance(iterable, (ast.Name, ast.Attribute)):
            self.scope.iterations[target.id].append(iterable)

    def visit_For(self, node):
        self._iteration(node.target, node.iter)
        self.generic_visit(node)

    def visit_comprehension(self, node):
        self._iteration(node.target, node.iter)
        self.generic_visit(node)

    def visit_Return(self, node):
        if node.value:
            self.scope.returns.append(node.value)
            self.visit(node.value)

    def visit_Yield(self, node):
        if node.value:
            if any(isinstance(d, ast.Name) and d.id in {"contextmanager", "asynccontextmanager"}
                   for d in getattr(self.scope.body, "decorator_list", [])):
                self.scope.returns.append(node.value)
            self.visit(node.value)

    def visit_Call(self, node):
        self.scope.calls.append(node)
        self.generic_visit(node)

    def visit_Attribute(self, node):
        if isinstance(node.ctx, ast.Load):
            self.scope.attrs.append(node)
        self.generic_visit(node)
