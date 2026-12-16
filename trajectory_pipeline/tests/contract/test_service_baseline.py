"""Offline service and migration contracts. No live browser, model or golden data."""
import ast
import json
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from trajectory_pipeline import synthesis
from trajectory_pipeline.evaluation import service
from trajectory_pipeline.evaluation.scout import io
from trajectory_pipeline.executor.archive import P1Archive
from trajectory_pipeline.executor.batch import agent_budget, execute_batch, planned_task
from trajectory_pipeline.executor.orchestrator import RunRecord
from trajectory_pipeline.executor.plan import PlanError, parse_plan
from trajectory_pipeline.refine.batch import execute_refine, plan_refine
from trajectory_pipeline.storage.manifest import ArtifactManifest, TaskCheckpoint, TaskState
from trajectory_pipeline.taskgen.sampler import SampleBatch, SamplingReport


def test_batch_identity_is_explicit_even_with_identical_filenames():
    batch = SampleBatch((), SamplingReport(0, 0, 0, 0, 0, 0))
    assert "batch_id" not in batch.to_json()
    for name in ("a", "b"):
        plan = parse_plan(batch.to_json(batch_id=name), source="plan.json")
        assert plan.require_batch(name) == name
        with pytest.raises(PlanError):
            plan.require_batch("plan")
    with pytest.raises(PlanError):
        parse_plan(batch.to_json(), source="a.json").require_batch("a")
    with pytest.raises(ValueError):
        batch.to_json(batch_id=" ")


@pytest.mark.asyncio
async def test_batch_preserves_plan_and_marks_trust_before_write(tmp_path):
    task = parse_plan({"instances": [{
        "task_id": "T001", "title": "片名", "persona_id": "p",
        "retrieval_mode": "single_title", "search_query": "检索词",
        "prompt_text": "用户原话", "provenance": {"persona_id": "p"},
    }]}).tasks[0]
    job = planned_task(task, {"type": "example"})
    events = []

    @asynccontextmanager
    async def session():
        yield object()
        events.append("closed")

    class Runner:
        async def run(self, task_id, title, **kw):
            events.append(kw)
            return RunRecord(task_id=task_id, title=title, query="q", search_url="u",
                             driver="camofox")

    result = await execute_batch(
        [job], batch_id="b", archive=P1Archive(tmp_path), open_driver=session,
        make_orchestrator=lambda driver, title: Runner(),
        breaker=SimpleNamespace(open=True, reason=lambda: "offline"),
    )
    assert events == [dict(user_prompt="用户原话", search_query="检索词",
                           provenance={"persona_id": "p", "output_contract": {"type": "example"}}),
                      "closed"]
    assert not result.ok and not result.failed
    saved = json.loads(result.archives[0].read_text("utf8"))
    assert saved["batch_id"] == "b" and not saved["judgement_trustworthy"]
    assert agent_budget(22).max_llm_calls == 33
    with pytest.raises(ValueError):
        agent_budget(0)


def test_scoped_manifest_and_incomplete_commit(tmp_path):
    root = tmp_path / "batch"
    root.mkdir()
    p1 = root / "T001__abc.json"
    p1.write_bytes(b"{}")

    def capture(*paths):
        return ArtifactManifest.capture(root, paths, batch_id="b", kind="p1_set",
                                        schema_version="1")

    manifest = capture(p1)
    other = root / "plan.json"
    other.write_bytes(b"{}")
    assert capture(p1.name).fingerprint == manifest.fingerprint
    assert capture(p1, other) == capture(other, p1)
    p1.write_bytes(b'{"changed":true}')
    assert capture(p1).fingerprint != manifest.fingerprint
    with pytest.raises(ValueError):
        capture(tmp_path)
    cp = TaskCheckpoint("b", "plan", 0, "T001", "abc", TaskState.ARCHIVED, manifest)
    with pytest.raises(ValueError):
        replace(cp, state=TaskState.COMPLETE)
    with pytest.raises(ValueError):
        replace(cp, batch_id="different")
    assert replace(cp, state=TaskState.COMPLETE, pool_receipt="excluded").archive == manifest


def test_reviewed_selection_and_empty_refine(tmp_path):
    original = tmp_path / "T001__abc.json"
    reviewed = original.with_suffix(".reviewed.json")
    for path in (original, reviewed):
        path.write_text("{}", encoding="utf8")
    files = synthesis.selected_paths(tmp_path)
    assert files == [reviewed] == service._picked(tmp_path, None)
    plan = plan_refine(files, semantic=True)
    assert plan.estimated_calls == 0
    report = execute_refine(plan, client=None, out_dir=tmp_path / "refined")
    assert report.written == 1 and not report.all_failed
    assert service.check_p3(tmp_path)["checked"] == 0


def test_scout_circuit_reads_both_sources(tmp_path):
    assert io.circuit_failure(tmp_path, {}) is None
    assert io.circuit_failure(tmp_path, {"llm_circuit_open": True})
    (tmp_path / io.BATCH_META_FILE).write_text(
        json.dumps({"llm_circuit_open": True, "circuit_reason": "offline"}), encoding="utf8")
    assert io.circuit_failure(tmp_path, {}).reason == "offline"




@pytest.mark.parametrize("module,allowed", [
    ("executor/batch.py", {"executor"}),
    ("refine/batch.py", {"refine", "common"}),
    ("synthesis.py", {"assembler", "executor", "storage"}),
    ("storage/manifest.py", set()),
    ("evaluation/service.py", {"assembler", "evaluation", "executor", "judgement_causes",
                               "llm", "outcomerules", "projection", "storage"}),
])
def test_service_import_boundaries(module, allowed):
    root = Path(__file__).resolve().parents[2]
    tree = ast.parse((root / module).read_text("utf8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            prefix = node.module or ""
            if node.level:
                prefix = ".".join(["trajectory_pipeline", *module.split("/")[:-node.level],
                                   prefix]).rstrip(".")
            names = [f"{prefix}.{alias.name}" for alias in node.names]
        else:
            continue
        for name in names:
            parts = name.split(".")
            assert parts[0] != "argparse"
            if parts[0] == "trajectory_pipeline":
                assert parts[1] in allowed and "cli" not in parts, name
