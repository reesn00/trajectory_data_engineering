"""The orchestration CLI is the sole production pipeline entry."""
import ast

import pytest

from trajectory_pipeline.tests.contract.entry_audit import (
    CLI_MEMBERS, PREFIX, RETIRED, ROOT, WRAPPERS, references, scan,
)


def test_old_entry_boundaries_and_callers():
    assert scan() == []
    for name in WRAPPERS:
        assert not ROOT.joinpath(*name.split("."), "__main__.py").exists()
    for name in RETIRED:
        path = ROOT.joinpath(*name.split(".")).with_suffix(".py")
        if name.endswith(".cli"):
            assert not path.exists()
        elif path.exists():
            tree = ast.parse(path.read_text("utf-8-sig"))
            assert not any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                           and (n.name in CLI_MEMBERS or n.name.startswith(("cmd_", "_cmd_")))
                           for n in ast.walk(tree)), name


def test_build_has_no_legacy_launcher():
    build = (ROOT.parent / "pyproject.toml").read_text("utf-8")
    for module in RETIRED | WRAPPERS:
        assert PREFIX + module + ":" not in build
        assert PREFIX + module + ".__main__:" not in build


@pytest.mark.parametrize("snippet", [
    "from ..executor import cli as old; old.main([])",
    "from trajectory_pipeline.evaluation.golden import builder as b; b.cmd_freeze(x)",
    "from trajectory_pipeline.evaluation.calibration.gate import main as run; run([])",
    "import trajectory_pipeline.executor.cli as c",
    "run([python, '-m', 'trajectory_pipeline.evaluation.ls_bridge'])",
    "run('python -m trajectory_pipeline.evaluation.scout.cli run')",
    "import_module('trajectory_pipeline.evaluation.trajectory_eval.cli')",
    "runpy.run_module('trajectory_pipeline.evaluation.golden.builder')",
    "read('trajectory_pipeline/executor/cli.py')",
    r"read(r'trajectory_pipeline\evaluation\scout\cli.py')",
])
def test_old_entry_patterns(snippet):
    assert list(references(ast.parse(snippet), PREFIX + "research.example"))


def test_mixed_module_service_does_not_count_as_cli():
    code = "from trajectory_pipeline.evaluation.golden import builder; builder.run_freeze(options)"
    assert not list(references(ast.parse(code), PREFIX + "research.example"))

def test_current_entry_is_allowed():
    code = "read('trajectory_pipeline/orchestration/cli.py')"
    assert not list(references(ast.parse(code), PREFIX + "research.example"))
