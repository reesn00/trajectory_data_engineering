import ast
from dataclasses import replace

import pytest

from scripts import check_delivery as audit


@pytest.fixture(scope="module")
def steps():
    return audit.plan(audit.load("collect_delivery")).steps


@pytest.fixture(scope="module")
def trees():
    return audit._sources()


def test_delivery_wiring(steps, trees):
    assert audit._check(steps, trees) == []


def test_missing_sdk_export(steps, trees):
    errors = audit._check(steps, {**trees, "orchestration": ast.parse("")})
    assert "orchestration: missing public Pipeline import" in errors


@pytest.mark.parametrize(("before", "after", "missing"), [
    ("self._plan = plan(candidate)", "plan(candidate)", "Pipeline.configure -> self._plan=plan"),
    ("resume=True", "resume=False", "Pipeline.resume -> resume=True"),
    ("rollback=True", "rollback=False", "Pipeline.rollback -> rollback=True"),
    ("runner.execute(", "runner.describe(", "Pipeline._execute -> orchestration.runner.execute"),
])
def test_sdk_disconnect(steps, trees, before, after, missing):
    source = ast.unparse(trees["orchestration.sdk"])
    changed = ast.parse(source.replace(before, after))
    errors = audit._check(steps, {**trees, "orchestration.sdk": changed})
    assert "orchestration.sdk:" + missing in errors


def test_swapped_cli_dispatch(steps, trees):
    source = ast.unparse(trees["orchestration.cli"])
    source = source.replace("pipeline.resume(", "pipeline.other(").replace(
        "pipeline.run(", "pipeline.resume(").replace("pipeline.other(", "pipeline.run(")
    errors = audit._check(steps, {**trees, "orchestration.cli": ast.parse(source)})
    assert "orchestration.cli:main -> run -> pipeline.run" in errors
    assert "orchestration.cli:main -> resume -> pipeline.resume" in errors


def test_new_unreachable_modules(steps):
    trees = audit._sources(full=True)
    assert not audit._check(steps, trees)
    inventory = audit._inventory(trees, steps)
    assert set(inventory["unreachable"]) == audit.KNOWN_UNREACHABLE
    assert set(inventory["out_of_scope"]) == audit.OUT_OF_SCOPE
    assert set(inventory["pending_review"]) == audit.KNOWN_UNREACHABLE - audit.OUT_OF_SCOPE


def test_retired_executor_imports(steps, trees):
    old = ast.parse("""
from .steps import agent_visit
from .agent_loop import run
import trajectory_pipeline.executor.steps.agent_intermediate as intermediate
""")
    errors = audit._check(steps, {**trees, "executor.extra": old})
    assert len(errors) == 3
    assert all(any(err.endswith(name) for err in errors) for name in audit.RETIRED)


def test_normal_retrieval_cannot_be_replaced_by_failure_paths():
    tree = ast.parse("""
class Orchestrator:
    async def run(self):
        retrieval = False
        if retrieval:
            return await self._retrieve(record, started, "search_failed")
        if retrieval:
            return await self._retrieve(record, started, "search_blocked")
""")
    calls = audit._calls(tree, "executor.orchestrator", "Orchestrator.run")
    assert "self._retrieve" in calls
    assert "direct Hermes retrieval enabled" not in calls
    assert "if retrieval: return await self._retrieve(record, started)" not in calls


@pytest.mark.parametrize(("module", "before", "after", "missing"), [
    ("collection", "hermes_target=target", "hermes_target=None", "hermes_target=target"),
    ("executor.retrieval", "_handler=self.exchange", "_handler=None", "_handler=self.exchange"),
    ("executor.retrieval", "verified_playback(evidence,", "other(evidence,",
     "executor.hermes_player.verified_playback"),
    ("executor.hermes_runtime", "import _serve; _serve()", "import _serve", "_hermes_worker._serve"),
    ("executor.orchestrator", "return self._intermediate_visit_hermes, role",
     "return self._intermediate_visit_scripted, role", "self._intermediate_visit_hermes"),
])
def test_hermes_disconnect(steps, trees, module, before, after, missing):
    source = (audit.ROOT / module.replace(".", "/")).with_suffix(".py").read_text("utf-8-sig")
    assert before in source
    changed = ast.parse(source.replace(before, after))
    errors = audit._check(steps, {**trees, module: changed})
    assert any(err.endswith(" -> " + missing) for err in errors)


def test_native_processing(steps, trees):
    report = audit._processing(steps, audit._check(steps, trees))
    assert report["rationale"]["writer_links_present"]
    assert not report["refine"]["stage_enabled"]
    assert not report["refine"]["native_declares_refined_dir_input"]


def test_rationale_callback_removed(steps, trees):
    factory = ast.parse("""
def make_rationale_writer():
    try:
        from trajectory_pipeline.rationale import writer as rationale_writer
    except ImportError:
        return None
    def write(**kw):
        return {}
    return write
""")
    errors = audit._check(steps, {**trees, "collection_clients": factory})
    assert errors == ["collection_clients:make_rationale_writer.write -> rationale.writer.write_one"]
    assert not audit._processing(steps, errors)["rationale"]["writer_links_present"]


def test_disabled_stage(steps, trees):
    disabled = [replace(s, enabled=False) if s.id == "native" else s for s in steps]
    assert any(e.startswith("native:") for e in audit._check(disabled, trees))


def test_import_is_not_execution(steps, trees):
    tree = ast.parse("""
from trajectory_pipeline.common.action_summaries import enrich

def export_native():
    def unused():
        enrich()
    if False:
        enrich()
    return []
    enrich()
""")
    errors = audit._check(steps, {**trees, "assembler.native": tree})
    assert "assembler.native:export_native -> common.action_summaries.enrich" in errors


def test_optional_judge_does_not_cover_default(steps, trees):
    tree = ast.parse("""
def native_audit(ctx):
    from ...evaluation.trajectory_eval.native import evaluate_paths as evaluate
    if use_judge:
        evaluate()
    else:
        pass
""")
    module = "orchestration.plugins.evaluation"
    errors = audit._check(steps, {**trees, module: tree})
    assert f"{module}:native_audit -> evaluation.trajectory_eval.native.evaluate_paths" in errors
    tree.body[0].body[-1].orelse = tree.body[0].body[-1].body
    assert "evaluation.trajectory_eval.native.evaluate_paths" in audit._calls(tree, module, "native_audit")


def test_unreachable_cycle_and_relative_imports():
    trees = {
        "orchestration.cli": ast.parse("from .. import active"),
        "active": ast.parse("from .child import value"),
        "child": ast.parse("value = 1"),
        "unused": ast.parse("from . import peer"),
        "peer": ast.parse("from . import unused"),
    }
    inventory = audit._inventory(trees, [])
    assert inventory["unreachable"] == ["peer", "unused"]
    assert inventory["new_unreachable"] == ["peer", "unused"]
    assert inventory["no_importers"] == []
