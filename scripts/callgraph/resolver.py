import ast
import builtins
from collections import defaultdict

from .models import Edge, PACKAGE, Unknown
from .symbols import Index, Scope


class Resolver:
    """Resolve local symbols and propagate possible object types across call sites."""

    def __init__(self, index: Index):
        self.index = index
        self.graph = index.graph
        self.scopes = index.scopes
        self.arguments = defaultdict(set)
        self.cache = {}
        self.active = set()

    def _imported(self, path):
        if path != PACKAGE and not path.startswith(PACKAGE + "."):
            return {"!" + path}
        mod = path.removeprefix(PACKAGE).lstrip(".")
        if mod + ":<module>" in self.scopes:
            return {mod + ":<module>"}
        parent, _, attr = mod.rpartition(".")
        scope = self.scopes.get(parent + ":<module>")
        if scope:
            return self._lookup(scope, attr)
        return set()

    def _lookup(self, scope, name):
        key = (scope.name, name)
        if key in self.active or len(self.active) > 24:
            return set()
        if key in self.cache:
            return self.cache[key]
        self.active.add(key)
        result = self._local(scope, name)
        self.active.remove(key)
        self.cache[key] = result
        return result

    def _local(self, scope, name):
        if name in ("self", "cls") and scope.owner:
            return {scope.owner}
        if name in scope.definitions:
            return {scope.definitions[name]}
        if name in scope.imports:
            return self._imported(scope.imports[name])
        result = set(self.arguments.get((scope.name, name), ()))
        for iterable in scope.iterations.get(name, ()):
            result.update(self._elements(scope, iterable))
        for expr, position in scope.values.get(name, ()):
            if isinstance(expr, ast.Constant) and isinstance(expr.value, str) and name in scope.parameters:
                # Forward annotations are strings on projects supporting Python 3.11.
                if expr.value.isidentifier():
                    result.update(self._lookup(scope, expr.value))
            else:
                result.update(self.resolve(scope, expr, position))
        if result or name in scope.parameters or name in scope.values:
            return result
        if scope.parent:
            parent = self.scopes[scope.parent]
            if isinstance(parent.body, ast.ClassDef) and parent.parent:
                parent = self.scopes[parent.parent]
            return self._lookup(parent, name)
        return {"!builtins." + name} if hasattr(builtins, name) else set()

    def _elements(self, scope, iterable):
        if isinstance(iterable, ast.Name):
            sources = [(scope, iterable.id)]
        else:
            sources = [(self.scopes[key], iterable.attr) for key in self.resolve(scope, iterable.value)
                       if key in self.scopes]
        for owner, attr in sources:
            for annotation, _ in owner.values.get(attr, ()):
                if (isinstance(annotation, ast.Subscript)
                        and ast.unparse(annotation.value) in {"Sequence", "tuple", "list", "set", "Iterable"}):
                    element = annotation.slice
                    if isinstance(element, ast.Tuple) and element.elts:
                        element = element.elts[0]
                    yield from self.resolve(owner, element)

    def _member(self, target, attr, seen=frozenset()):
        if target in seen:
            return set()
        if target.startswith("!"):
            if target in {"!typing.Any", "!typing.Callable"}:
                return set()
            return {target + "." + attr}
        scope = self.scopes[target]
        if isinstance(scope.body, ast.Module):
            child = target.split(":")[0]
            child = (child + "." if child else "") + attr + ":<module>"
            if child in self.scopes:
                return {child}
            if attr in scope.imports or attr in scope.definitions or attr in scope.values:
                return self._lookup(scope, attr)
            return set()
        if attr in scope.definitions:
            return {scope.definitions[attr]}
        if not isinstance(scope.body, ast.ClassDef):
            return set()
        init = self.scopes.get(scope.definitions.get("__init__"))
        if init and "self." + attr in init.values:
            return self._lookup(init, "self." + attr)
        if attr in scope.values:
            return self._lookup(scope, attr)
        for base in scope.body.bases:
            for parent in sorted(self.resolve(self.scopes[scope.parent], base)):
                value = self._member(parent, attr, seen | {target})
                if value:
                    return value
        return set()

    def _result(self, key, position):
        if key.startswith("!"):
            return {key} if key.rsplit(".", 1)[-1][:1].isupper() else set()
        fn = self.scopes[key]
        if isinstance(fn.body, ast.ClassDef):
            return {key}
        guard = (key, "<return>", position)
        if guard in self.active or len(self.active) > 24:
            return set()
        self.active.add(guard)
        result = set()
        for value in fn.returns:
            result.update(self.resolve(fn, value, position))
        hint = getattr(fn.body, "returns", None)
        if hint is not None:
            result.update(self.resolve(fn, hint, position))
        self.active.remove(guard)
        return result

    def resolve(self, scope: Scope, expr: ast.AST, position: int | None = None) -> set[str]:
        if isinstance(expr, ast.Name):
            return self._lookup(scope, expr.id)
        if isinstance(expr, ast.Lambda):
            return {self.index.names[expr]}
        if isinstance(expr, ast.Await):
            return self.resolve(scope, expr.value, position)
        if isinstance(expr, ast.IfExp):
            return self.resolve(scope, expr.body, position) | self.resolve(scope, expr.orelse, position)
        if isinstance(expr, ast.BoolOp):
            return set().union(*(self.resolve(scope, v, position) for v in expr.values))
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.BitOr):
            return self.resolve(scope, expr.left) | self.resolve(scope, expr.right)
        if isinstance(expr, (ast.Tuple, ast.List)) and position is not None and position < len(expr.elts):
            return self.resolve(scope, expr.elts[position])
        if isinstance(expr, ast.Constant) and isinstance(expr.value, (str, bytes, int, float)):
            return {"!builtins." + type(expr.value).__name__}
        if isinstance(expr, (ast.Dict, ast.DictComp)):
            return {"!builtins.dict"}
        if isinstance(expr, (ast.List, ast.ListComp)):
            return {"!builtins.list"}
        if isinstance(expr, (ast.Set, ast.SetComp)):
            return {"!builtins.set"}
        if isinstance(expr, ast.Subscript) and isinstance(expr.value, ast.Name):
            if expr.value.id in {"dict", "list", "set", "tuple"}:
                return {"!builtins." + expr.value.id}
            if expr.value.id == "Optional":
                return self.resolve(scope, expr.slice)
        if isinstance(expr, ast.Attribute):
            values = set()
            for target in self.resolve(scope, expr.value):
                values.update(self._member(target, expr.attr))
            return values
        if isinstance(expr, ast.Call):
            if (isinstance(expr.func, ast.Attribute) and expr.func.attr in
                    {"enter_context", "enter_async_context"} and expr.args):
                return self.resolve(scope, expr.args[0], position)
            if isinstance(expr.func, ast.Name) and expr.func.id == "super" and scope.owner:
                owner = self.scopes[scope.owner]
                return set().union(*(self.resolve(owner, b) for b in owner.body.bases))
            if (isinstance(expr.func, ast.Name) and expr.func.id == "getattr" and len(expr.args) > 1
                    and isinstance(expr.args[1], ast.Constant) and isinstance(expr.args[1].value, str)):
                return set().union(*(self._member(v, expr.args[1].value)
                                     for v in self.resolve(scope, expr.args[0])))
            result = set()
            for fn in self.resolve(scope, expr.func):
                result.update(self._result(fn, position))
            return result
        return set()

    def _bind_arguments(self, scope, call, target):
        if self.graph.nodes[target].kind == "class":
            target = self.scopes[target].definitions.get("__init__")
        if not target:
            return
        params = getattr(self.scopes[target].body, "args", None)
        if not params:
            return
        names = [a.arg for a in (*params.posonlyargs, *params.args)]
        if names and names[0] in ("self", "cls"):
            names.pop(0)
        pairs = list(zip(names, call.args))
        pairs.extend((kw.arg, kw.value) for kw in call.keywords if kw.arg)
        for arg, value in pairs:
            if arg in self.scopes[target].parameters:
                for obj in self.resolve(scope, value):
                    if obj in self.scopes:
                        self.arguments[target, arg].add(obj)

    def propagate(self) -> None:
        # A bounded fixed point handles constructor injection without following arbitrary runtime data.
        for _ in range(5):
            before = sum(map(len, self.arguments.values()))
            self.cache.clear()
            for scope in self.scopes.values():
                for call in scope.calls:
                    for target in self.resolve(scope, call.func):
                        if target in self.scopes:
                            self._bind_arguments(scope, call, target)
            if sum(map(len, self.arguments.values())) == before:
                break
        self.cache.clear()

    def _edge(self, scope, call, target):
        func = call.func
        if target.startswith("!"):
            self.graph.external.add(Edge(scope.name, target[1:], call.lineno, "external", "external"))
            return
        kind, resolution = "direct", "direct"
        if self.graph.nodes[target].kind == "class":
            kind = "constructor"
        elif isinstance(func, ast.Name) and (func.id in scope.parameters
                                             or (scope.name, func.id) in self.arguments):
            kind, resolution = "callback", "inferred"
        elif isinstance(func, ast.Attribute):
            if isinstance(func.value, ast.Name) and func.value.id in ("self", "cls"):
                kind = "method"
            elif target.split(":")[0] + ":<module>" in self.resolve(scope, func.value):
                kind = "import"
            else:
                kind, resolution = "method", "inferred"
        elif not isinstance(func, ast.Name) or func.id in scope.values:
            kind, resolution = "indirect", "inferred"
        elif target.split(":")[0] != scope.name.split(":")[0]:
            kind = "import"
        self.graph.edges.add(Edge(scope.name, target, call.lineno, kind, resolution))

    def emit(self) -> None:
        for scope in self.scopes.values():
            if isinstance(scope.body, ast.ClassDef):
                methods = ["__new__", "__init__"]
                if any(ast.unparse(d).startswith("dataclass") for d in scope.body.decorator_list):
                    methods.append("__post_init__")
                for method in methods:
                    for target in self._member(scope.name, method):
                        if target in self.scopes:
                            self.graph.edges.add(Edge(scope.name, target, scope.body.lineno,
                                                      "constructor", "inferred"))
            for call in scope.calls:
                targets = self.resolve(scope, call.func)
                if not targets:
                    self.graph.unresolved.add(Unknown(scope.name, call.lineno, ast.unparse(call.func)[:180]))
                for target in targets:
                    self._edge(scope, call, target)
            for expr in scope.attrs:
                for prop in self.resolve(scope, expr) & self.index.properties:
                    self.graph.edges.add(Edge(scope.name, prop, expr.lineno, "property", "inferred"))
