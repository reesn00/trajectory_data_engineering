"""Execution contracts for bounded parallel refinement and Scout quarantine attribution."""
import json
from threading import Barrier, Lock

import pytest

from trajectory_pipeline.evaluation.scout import aggregate, io, policy
from trajectory_pipeline.orchestration import config, planner
from trajectory_pipeline.orchestration.plugins.trajectory_synthesis import _BatchBreaker
from trajectory_pipeline.refine import batch, refiner
from trajectory_pipeline.refine.checkpoints import RefinementJournal


def test_parallel_refinement_is_ordered_deduplicated_and_budgeted(tmp_path, monkeypatch):
    archive = tmp_path / "T001__12345678.json"
    archive.write_text(json.dumps({"steps": [
        {"action": {}, "observation": {"body_text": f"body {i}"}} for i in [1, 2, 1, 3, 4]
    ]}), "utf-8")
    plan = batch.plan_refine([archive], semantic=True)
    assert plan.estimated_calls == 4
    clients = [object(), object()]
    barrier, lock = Barrier(2, timeout=5), Lock()
    active, calls = set(), []
    parallel = False

    def fake(client, body, **kwargs):
        with lock:
            assert client not in active
            active.add(client)
            calls.append(body)
        if parallel:
            barrier.wait()
        with lock:
            active.remove(client)
        return refiner.RefineOutcome("llm", lines=(body,), call={"chunks": 1})

    monkeypatch.setattr(refiner, "refine_body", fake)
    serial = batch.execute_refine(plan, client=clients[0], out_dir=tmp_path / "serial")
    assert len(calls) == 4
    calls.clear()
    parallel = True
    (tmp_path / "orchestration").mkdir()
    journal = RefinementJournal(tmp_path, "p1", True, 4)
    path = tmp_path / "parallel" / "T001__12345678.refined.json"
    journal.begin(path, 4, 2)
    result = batch.execute_refine(plan, client=clients[0], extra_clients=(clients[1],),
                                  max_calls=4, out_dir=path.parent, on_complete=journal.advance)
    assert result == serial and result.calls_used == len(calls) == 4
    assert path.read_bytes() == (tmp_path / "serial" / path.name).read_bytes()
    state = json.loads(journal.path.read_text("utf-8"))
    assert state["progress"]["completed_chunks"] == state["progress"]["planned_chunks"] == 4
    assert state["pending"] and state["files"] == {}
    assert "body" not in journal.path.read_text("utf-8")
    journal.commit(path, result)
    assert journal.committed(path)
    parallel = False
    calls.clear()
    limited = batch.execute_refine(plan, client=clients[0], extra_clients=(clients[1],),
                                   max_calls=1, out_dir=tmp_path / "limited")
    assert limited.budget_hit and len(calls) == 1 and limited.written == 0


def test_late_success_cannot_reset_shared_breaker():
    breaker = _BatchBreaker(2)
    breaker.record_4xx(401)
    breaker.record_4xx(401)
    breaker.record_ok()
    assert breaker.open


@pytest.mark.parametrize("n", [0, 9, True])
def test_invalid_worker_count_fails_before_dispatch(n):
    cfg = config.load("scripted_delivery")
    cfg.stages[5].params["workers"] = n
    with pytest.raises(ValueError):
        planner.plan(cfg)


def test_quarantine_attribution_and_trajectory_rollup(tmp_path, monkeypatch):
    from types import SimpleNamespace
    branches = ["unresolved", "blocked", "player_unverified", None, None, None]
    sample = SimpleNamespace(sample_id="T001__run")
    monkeypatch.setattr(io, "list_p2_samples", lambda root: [
        {"task_id": "T001", "_p2_path": "T001__run.json"}])
    monkeypatch.setattr(io, "_resolve_sample", lambda *args: sample)
    monkeypatch.setattr(io, "_units_of", lambda _: [
        (f"T001__run__site-{i}", i, {"branch": branch}, i)
        for i, branch in enumerate(branches, 1)])

    def scores(unit, **kwargs):
        cause = {4: "data", 5: "llm"}.get(unit, "")
        return [dict(dimension=dim, score=None if cause else 5, cause=cause,
                     is_veto=False, reasons=[]) for dim in ("d2", "d4", "d5", "d6")]

    monkeypatch.setattr(io, "_score_one", scores)
    stats = io.run_scout(tmp_path, tmp_path)
    reasons = {name: 1 for name in ("unresolved", "player_unverified", "blocked", "data", "llm")}
    assert stats["quarantine"] == 5 and stats["positive"] == 1
    assert stats["quarantine_branch"] == 3
    assert stats["quarantine_data"] == stats["quarantine_llm"] == 1
    assert json.loads((tmp_path / io.BATCH_META_FILE).read_text("utf-8"))["quarantine_reasons"] == reasons
    rows, _ = aggregate.aggregate_from_buckets(tmp_path)
    assert rows[0]["quarantine_reasons"] == reasons
    assert policy.classify({"outcome_branch": "unresolved", "status": "scored",
                            "scores": [{"score": 1, "is_veto": True}]}) == "quarantine"
