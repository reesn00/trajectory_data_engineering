"""Offline release checks for the public entry point and runtime distribution."""
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile
from zipfile import ZipFile

import pytest

from trajectory_pipeline.orchestration import config, planner, registry
from trajectory_pipeline.tests.contract.entry_audit import RETIRED, ROOT, WRAPPERS


CONFIGS = ROOT / "orchestration/configs"
CLI = "trajectory_pipeline.orchestration.cli"


def test_public_instructions_use_current_entry():
    for path in (ROOT.parent / "README.md", ROOT.parent / "AGENTS.md",
                 ROOT / "docs/01-架构总览.md", ROOT / "docs/02-插件化编排层方案.md"):
        text = path.read_text("utf-8-sig")
        assert CLI in text, path
        for module in re.findall(r"-m\s+trajectory_pipeline\.([.\w]+)", text):
            assert module not in RETIRED | WRAPPERS, (path, module)
        assert not re.search(r"\]\([^)]*(?:executor|evaluation(?:/[^/)]+)?)/cli\.py", text), path
    for path in (ROOT.parent / "README.md", ROOT.parent / "AGENTS.md"):
        assert "trajectory_pipeline/docs/02-插件化编排层方案.md" in path.read_text("utf-8-sig")


def test_all_configs_cover_registered_plugin_stage_pairs():
    assert len(registry.SPECS) == len(registry.REGISTRY)
    covered = set()
    for path in CONFIGS.glob("*.yaml"):
        flow = planner.plan(config.load(path.stem))
        for step in flow.steps:
            assert step.spec.handler, (path, step.id)
            covered.add((step.spec.plugin, step.spec.stage))
    assert covered == set(registry.REGISTRY)


def test_delivery_example_tracks_batch_identity():
    example = config.load("collect_eval_scout")
    for batch in ("release_a", "release_b"):
        example.run.batch_id = batch
        assert planner.plan(example).layout.root.name == batch


def _runtime_files():
    files = {p.relative_to(ROOT).as_posix() for p in ROOT.glob("*.py")}
    for folder in ROOT.iterdir():
        if (folder / "__init__.py").is_file() and folder.name not in {"research", "tests"}:
            files.update(p.relative_to(ROOT).as_posix() for p in folder.rglob("*.py"))
    files.update(p.relative_to(ROOT).as_posix() for p in CONFIGS.glob("*.yaml"))
    files.update({
        "assembler/session-camofox.json",
        "taskgen/data/tasks.yaml", "taskgen/persona/library.yaml",
        "evaluation/scorers/在线视频场景rubric.md",
        "evaluation/scorers/Agent原生轨迹质量与真实性v2.md",
        "evaluation/trajectory_eval/negative_review.html",
        "evaluation/ls_bridge/label_configs/trajectory_review_v2.xml",
    })
    return {"trajectory_pipeline/" + name for name in files}


@pytest.mark.package
def test_release_from_sdist(tmp_path):
    """Build without dependency downloads, then import from the extracted wheel."""
    pytest.importorskip("build", reason="Use the development dependency group for release tests")
    pytest.importorskip("hatchling")
    dist = tmp_path / "dist"
    subprocess.run([sys.executable, "-m", "build", "--no-isolation", "--outdir", str(dist)],
                   cwd=ROOT.parent, check=True)
    source, = dist.glob("*.tar.gz")
    wheel, = dist.glob("*.whl")
    expected = _runtime_files()
    with tarfile.open(source) as archive:
        names = {p.name.split("/", 1)[1] for p in archive if p.isfile()}
        assert names - {".gitignore", "pyproject.toml", "PKG-INFO"} == expected
    installed = tmp_path / "installed"
    with ZipFile(wheel) as archive:
        names = set(archive.namelist())
        assert {n for n in names if ".dist-info/" not in n} == expected
        assert not any(n.endswith("/entry_points.txt") for n in names)
        archive.extractall(installed)

    # -I ignores PYTHONPATH. Check the import path even in an editable environment.
    script = """
from pathlib import Path
from importlib import import_module
import runpy, sys
sys.path.insert(0, str(Path.cwd()))
from trajectory_pipeline.orchestration import registry
assert Path(registry.__file__).resolve().is_relative_to(Path.cwd())
for spec in registry.SPECS:
    module, name = spec.handler.split(":")
    assert callable(getattr(import_module(module), name))
sys.argv = sys.argv[1:]
runpy.run_module(sys.argv[0], run_name="__main__")
"""
    result = subprocess.run([sys.executable, "-I", "-X", "utf8", "-c", script, CLI,
                             "run", "--dry-run", "-c", "collect_eval_scout"],
                            cwd=installed, check=True, stdout=subprocess.PIPE, encoding="utf-8")
    preview = json.loads(result.stdout)
    assert preview["scope"] == "native_delivery"
    assert preview["stages"][-1]["stage"] == "native_audit"
    assert not (installed / "trajectory_pipeline/output").exists()
