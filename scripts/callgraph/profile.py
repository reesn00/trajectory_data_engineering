"""Run the pipeline CLI under an opt-in, current-thread profile. No arguments or data recorded."""

import inspect
import json
import sys
from collections import Counter
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from types import CodeType

from .models import EXCLUDED, PACKAGE, ROOT

TRACE = ROOT / "outputs/callgraph/runtime.json"


@lru_cache(maxsize=16384)
def _identity(code: CodeType):
    # Class suite execution and Python 3.14 annotation thunks are not function calls in the index.
    if (PACKAGE not in code.co_filename or not code.co_flags & inspect.CO_OPTIMIZED
            or code.co_name == "__annotate__"):
        return None
    path = Path(code.co_filename).resolve()
    if not path.is_relative_to(ROOT / PACKAGE):
        return None
    rel = path.relative_to(ROOT / PACKAGE)
    if EXCLUDED.intersection(rel.parts) or code.co_name.startswith("<"):
        return None
    mod = ".".join(rel.with_suffix("").parts).removesuffix(".__init__")
    return mod + ":" + code.co_qualname.replace(".<locals>.", ".")


@contextmanager
def record(output: Path):
    """Capture only project symbols and call counts, including resumption of coroutines."""
    nodes = Counter()
    edges = Counter()

    def observe(frame, event, arg):
        if event == "call" and (name := _identity(frame.f_code)):
            nodes[name] += 1
            if frame.f_back and (caller := _identity(frame.f_back.f_code)):
                edges[caller, name] += 1

    previous = sys.getprofile()
    sys.setprofile(observe)
    try:
        yield
    finally:
        sys.setprofile(previous)
        data = dict(scope="current_thread", nodes=dict(nodes),
                    edges=[[a, b, n] for (a, b), n in sorted(edges.items())])
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")


def main() -> int:
    from trajectory_pipeline.orchestration.cli import main as cli

    with record(TRACE):
        return cli(sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
