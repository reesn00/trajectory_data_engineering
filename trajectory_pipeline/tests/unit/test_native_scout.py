import json
from contextlib import nullcontext
from copy import deepcopy
from types import SimpleNamespace

import pytest

from trajectory_pipeline.assembler.native import export_native
from trajectory_pipeline.assembler.native_views import render_native_views
from trajectory_pipeline.common.atomic import write_json_atomic
from trajectory_pipeline.evaluation.trajectory_eval import bridge
from trajectory_pipeline.executor.agent_env import render_env_block
from trajectory_pipeline.orchestration import config, layout, planner, runner
from trajectory_pipeline.orchestration.plugins import evaluation
from trajectory_pipeline.tests.unit.test_native_traces import archive, journal


@pytest.fixture
def batch(archive, tmp_path, monkeypatch):
    monkeypatch.setattr(layout, "OUTPUT", tmp_path)
    plan = planner.plan(config.load("collect_agent_delivery"))
    assert plan.scope == "native_scout_delivery"
    stages = {step.spec.stage: step for step in plan.steps}
    root = plan.layout.root
    (root / "orchestration").mkdir(parents=True)
    env = render_env_block({"system": "Test OS", "platform": "test",
                            "shell": "test", "time": "2026-01-01T00:00:00+00:00"})
    for node in [*archive["intermediates"], *archive["visits"]]:
        node["hermes_trace"]["messages"][0]["content"] += "\n\n" + env
    original = archive["visits"][0]
    function = original["hermes_trace"]["tools"][0]["function"]
    function["parameters"] = {"type": "object", "properties": {"action": {"type": "string"}}}
    for tid in ("p3", "p4"):
        target = deepcopy(original)
        target["hermes_trace"]["trajectory_id"] = tid
        archive["visits"].append(target)
    journal(root, archive)
    source = write_json_atomic(root / "t__a.json", archive)
    paths, metrics = export_native([source], root / "native")
    assert metrics["training"] == 4
    areas = render_native_views(root / "native")
    t_paths = [write_json_atomic(root / name, payload) for name, payload in areas.items()
               if name.startswith("task_views/")]
    refs = {
        "native_root": runner.capture(plan, stages["build_native"], "native_root", paths),
        "task_views_root": runner.capture(plan, stages["build_native_views"], "task_views_root", t_paths),
    }
    previous = {}
    ctx = SimpleNamespace(root=root, batch_id=plan.batch_id, inputs=refs, previous=previous,
                          checkpoint=previous.update)
    return plan, stages["native_scout"], ctx


def _stub_judge(monkeypatch, outcomes, threshold=3):
    calls = []
    client = SimpleNamespace(cfg=SimpleNamespace(circuit_breaker_threshold=threshold))
    monkeypatch.setattr(evaluation.judge_backend, "required_judge", lambda: nullcontext(client))

    def score_d2(sample, *, llm_client):
        assert llm_client is client
        calls.append(sample.sample_id)
        score, cause = outcomes[sample.sample_id]
        return SimpleNamespace(kind="undetermined" if score is None else "scored",
                               score=score, cause=cause)

    monkeypatch.setattr(bridge, "score_d2", score_d2)
    for dim in ("d4", "d5", "d6"):
        monkeypatch.setattr(bridge, f"score_{dim}",
                            lambda view: SimpleNamespace(kind="scored", score=5))
    return calls


def test_native_scout_aggregates_target_units_by_task(batch, monkeypatch):
    plan, step, ctx = batch
    calls = _stub_judge(monkeypatch, {"p2": (5, ""), "p3": (2, ""), "p4": (None, "data")})

    path, = (ctx.root / "task_views").glob("*.json")
    view = json.loads(path.read_text("utf-8"))
    actions = view["meta"]["action_provenance"]
    calls_in_order = [a["call_id"] for a in actions if a["representation"] == "call"]
    assert calls_in_order == [f"call_{i}" for i in range(len(calls_in_order))]
    assert [a["node_id"] for a in actions if a.get("original_call_id") == "inspect"] == ["p2", "p3", "p4"]
    result = evaluation.native_scout(ctx)
    assert calls == ["p2", "p3", "p4"]
    assert result.status == "passed"
    assert [result.metrics[k] for k in ("positive", "negative", "quarantine")] == [1, 1, 1]
    rows = [json.loads(line) for line in result.outputs["candidates"][0].read_text("utf-8").splitlines()]
    assert [row["trajectory_id"] for row in rows] == ["task_1"]
    assert len({row["run_id"] for row in rows}) == 1
    assert [row["unit_outcomes"] for row in rows] == [["p2", "p3", "p4"]]
    assert rows[-1]["quarantine_reasons"] == {"data": 1}
    receipt = {"artifacts": {}}
    for key, paths in result.outputs.items():
        ref = runner.capture(plan, step, key, paths)
        receipt["artifacts"][key] = {"files": ref.files, "fingerprint": ref.fingerprint}
    assert set(runner.restore(plan, step, receipt)) == set(result.outputs)


def test_native_scout_circuit_stops_judge_and_resumes_as_pending(batch, monkeypatch):
    _, _, ctx = batch
    calls = _stub_judge(monkeypatch, {"p2": (None, "llm")}, threshold=1)
    result = evaluation.native_scout(ctx)
    assert result.status == "failed"
    assert result.findings[0].code == "circuit_open"
    assert result.metrics["quarantine_llm"] == 3
    assert result.metrics["llm_failure_total"] == 1
    assert evaluation.native_scout(ctx).status == "paused"
    assert calls == ["p2"]


def test_data_side_score_does_not_reset_judge_failure_streak(batch, monkeypatch):
    _, _, ctx = batch
    _stub_judge(monkeypatch, {"p2": (None, "llm"), "p3": (5, "data"), "p4": (None, "llm")},
                threshold=2)
    result = evaluation.native_scout(ctx)
    assert result.status == "failed"
    assert result.findings[0].code == "circuit_open"
    assert result.metrics["llm_failure_total"] == 2
    assert result.metrics["positive"] == 1


def test_native_scout_rejects_mismatched_view_before_judging(batch, monkeypatch):
    _, _, ctx = batch
    calls = _stub_judge(monkeypatch, {})
    path = ctx.root / "task_views/task_1.json"
    view = json.loads(path.read_text("utf-8"))
    view["meta"]["nodes"]["p3"]["index"] = 0
    write_json_atomic(path, view)
    with pytest.raises(ValueError, match="T view identity"):
        evaluation.native_scout(ctx)
    assert not calls
