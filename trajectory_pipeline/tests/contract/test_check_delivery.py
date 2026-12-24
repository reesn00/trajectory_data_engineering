import ast
from dataclasses import replace

import pytest

from scripts import check_delivery as audit


@pytest.fixture(scope="module")
def steps():
    return audit.plan(audit.load("collect_delivery")).steps


@pytest.fixture(scope="module")
def trees():
    return audit._sources(full=True)


def test_delivery_wiring(steps, trees):
    assert audit._check(steps, trees) == []


def test_new_unreachable_modules(steps, trees):
    inventory = audit._inventory(trees, steps)
    assert set(inventory["unreachable"]) == audit.KNOWN_UNREACHABLE
    assert set(inventory["out_of_scope"]) == audit.OUT_OF_SCOPE
    assert set(inventory["pending_review"]) == audit.KNOWN_UNREACHABLE - audit.OUT_OF_SCOPE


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
