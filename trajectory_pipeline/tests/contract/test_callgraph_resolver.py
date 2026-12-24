import ast
from textwrap import dedent

from scripts.callgraph.adapters import adapt
from scripts.callgraph.resolver import Resolver
from scripts.callgraph.scanner import Snapshot, Source
from scripts.callgraph.symbols import Index


def _graph(sources):
    modules = {}
    for name, text in sources.items():
        package = ("trajectory_pipeline." + name).rpartition(".")[0]
        modules[name] = Source(name.replace(".", "/") + ".py", package, ast.parse(dedent(text)))
    resolver = Resolver(Index(Snapshot("test", modules, {})))
    adapt(resolver, {})
    return resolver.graph


def test_imports_class_dispatch_and_forward_types():
    graph = _graph({
        "pkg.base": """
            class Base:
                @staticmethod
                def finish(): pass

                @property
                def ready(self): return True

                @classmethod
                def start(cls): cls.finish()
        """,
        "pkg.worker": """
            from .base import Base as Parent

            class Impl(Parent):
                def run(self):
                    if self.ready:
                        self.start()
                    super().finish()

            def make():
                return Impl()
        """,
        "client": """
            import trajectory_pipeline.pkg.worker as api
            from .pkg.worker import Impl

            class Job:
                def __init__(self, worker):
                    self.worker = worker

                async def do(self):
                    self.worker.run()

            def call(arg: 'Impl'):
                obj = Job(api.make())
                obj.do()
                arg.run()
        """,
    })
    pairs = {(e.caller, e.callee) for e in graph.edges}
    assert {
        ("client:call", "client:Job.do"),
        ("client:call", "pkg.worker:make"),
        ("client:call", "pkg.worker:Impl.run"),
        ("client:Job.do", "pkg.worker:Impl.run"),
        ("pkg.worker:Impl.run", "pkg.base:Base.ready"),
        ("pkg.worker:Impl.run", "pkg.base:Base.start"),
        ("pkg.worker:Impl.run", "pkg.base:Base.finish"),
        ("pkg.base:Base.start", "pkg.base:Base.finish"),
    } <= pairs
    assert graph.nodes["client:Job.do"].asynchronous


def test_lexical_scope_and_dead_code():
    g = _graph({"m": """
        def called(): pass
        def unused(): pass

        def outer():
            def inner():
                unused()
            if False:
                unused()
            callback = lambda: called()
            callback()
            return
            unused()
    """})
    parents = {e.caller for e in g.edges if e.callee == "m:unused"}
    assert parents == {"m:outer.inner"}
    assert any(e.caller == "m:outer" and g.nodes[e.callee].kind == "lambda" for e in g.edges)
    assert any(e.callee == "m:called" and g.nodes[e.caller].kind == "lambda" for e in g.edges)


def test_callbacks_must_be_invoked():
    g = _graph({"m": """
        import asyncio
        def passive(): pass
        def active(): pass
        def forward(cb):
            cb()
        def register(ctx):
            ctx.register_hook("ready", passive)
        async def run():
            forward(active)
            await asyncio.to_thread(active)
            unknown.dispatch()
    """})
    assert any(e.callee == "m:passive" for e in g.registrations)
    assert not any(e.callee == "m:passive" for e in g.edges)
    assert {e.kind for e in g.edges if e.callee == "m:active"} == {"scheduled", "callback"}
    assert "unknown.dispatch" in {u.expression for u in g.unresolved}


def test_callers_with_same_name_and_indirect_recursion():
    g = _graph({"m": """
        def factory(): return factory()
        def unresolved(): factory()()
        class Left:
            def run(self): pass
        class Right:
            def run(self): pass
        def caller(): Left().run()
    """})
    assert any(e.callee == "m:Left.run" for e in g.edges)
    assert not any(e.callee == "m:Right.run" for e in g.edges)
    assert any(u.caller == "m:unresolved" for u in g.unresolved)


def test_tuple_dispatch_and_import_reexport():
    g = _graph({
        "leaf": "def score(): pass",
        "bridge": "from .leaf import score as rate",
        "m": """
            from . import bridge
            def grade(data):
                return {name: fn(data) for name, fn in (("x", bridge.rate),)}
        """,
    })
    assert any(e.caller == "m:grade" and e.callee == "leaf:score" for e in g.edges)


def test_typed_iteration_and_stable_lambda_ids():
    source = """
        class Report:
            def items(self): pass

        def consume(rows: list[Report]):
            callback = lambda: 1
            for row in rows:
                row.items()
            callback()
    """
    before = _graph({"m": source})
    after = _graph({"m": "\n\n" + source})
    assert before.functions == after.functions
    assert any(e.callee == "m:Report.items" for e in before.edges)
