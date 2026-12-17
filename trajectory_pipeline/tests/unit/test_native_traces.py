import json
from types import SimpleNamespace

import pytest
import pytest_asyncio

from trajectory_pipeline.assembler.schema import split_archive_report
from trajectory_pipeline.evaluation.trajectory_eval.bridge import evaluate_trajectories
from trajectory_pipeline.evaluation.trajectory_eval.inputs import load_record, load_records
from trajectory_pipeline.native_traces import project_run, rejection
from trajectory_pipeline.orchestration import config, planner, runner
from trajectory_pipeline.orchestration.plugins.trajectory_synthesis import build_native
from trajectory_pipeline.sample_gate import sample_blocked_reason
from trajectory_pipeline.synthesis import Synthesis
from trajectory_pipeline.tests.unit import test_hermes_pilot as aggregator
from trajectory_pipeline.tests.unit import test_hermes_player as player


@pytest_asyncio.fixture
async def archive():
    trace = player._trace()
    for message in trace["messages"]:
        for call in message.get("tool_calls", []):
            call["type"] = "function"
    trace.update(trajectory_id="p2", task_id="t", title="星河", tool_surface="hermes-player-1",
                 tools=[{"type": "function", "function": {"name": "player_step"}}])
    _, record, _, _ = await player._visit(trace)
    assert record.llm_calls[0]["trajectory_id"] == "p2"
    parent, _ = await aggregator._visit(dict(aggregator._trace([1]), task_id="t", title="星河"))
    assert parent.llm_calls[0]["trajectory_id"] == "p1"
    record.intermediates = parent.intermediates
    record.run_config.update(hermes_target_hosts=["video.test"],
                             hermes_intermediate_hosts=["agg.test", "video.test"],
                             intermediate_runtime="hermes", target_runtime="hermes")
    return record.to_json()


def test_train_and_evaluate_same_run(archive, tmp_path):
    source = tmp_path / "t__a.json"
    source.write_text(json.dumps(archive), "utf-8")
    from trajectory_pipeline.executor.integrity import check_archive
    from trajectory_pipeline.orchestration.plugins.guardrail_flow import _check_pointer

    assert not any(f.code == "steps_missing" and f.where.startswith("$.visits")
                   for f in check_archive(source).findings)
    _check_pointer(archive, "/intermediates/0/hermes_trace/messages/3")
    assert not split_archive_report(source).samples
    assert "body_text" not in archive["visits"][0]["hermes_trace"]["evidence"]["final"]
    assert "build_native" in sample_blocked_reason(archive)
    assert sample_blocked_reason({"visits": []}) is None
    before = source.read_bytes()
    service = Synthesis(tmp_path, "full")
    paths, metrics = service.build_native()
    assert metrics == dict(runs=1, nodes=2, training=2, preview=0, rejected=0)
    projected = load_record(source).records
    assert projected == load_records(paths[0]).records
    assert [json.loads(line) for line in paths[1].read_text("utf-8").splitlines()] == [
        {key: node["hermes_trace"][key] for key in ("tools", "messages")}
        for node in archive["intermediates"] + archive["visits"]
    ]
    assert source.read_bytes() == before
    assert all(row.status == "partial" for row in evaluate_trajectories(projected).trajectories)
    archive["judgement_trustworthy"] = False
    (tmp_path / "t__a.reviewed.json").write_text(json.dumps(archive), "utf-8")
    assert service.build_native()[1]["rejected"] == 2
    assert not paths[1].read_bytes()
    assert all(row.status == "failed" for row in
               evaluate_trajectories(load_records(paths[0]).records).trajectories)


def test_fail_closed(archive):
    intermediate, target = project_run(archive)
    intermediate["meta"]["execution"]["referrals"][0]["source_href"] = "https://fake.test"
    assert rejection(intermediate) == "unverified_referral"
    ctx = target["meta"]["execution"]
    ctx["outcomes"][0]["branch"] = "unresolved"
    assert rejection(target) == "outcome_mismatch"
    ctx["outcomes"][0]["branch"] = None
    target["messages"][-2]["tool_call_id"] = "wrong"
    assert rejection(target)
    target["messages"][-2]["tool_call_id"] = "verify"
    ctx["evidence"]["second"] = ctx["evidence"]["first"]
    assert rejection(target) == "playback_failed"
    del archive["visits"][0]["hermes_trace"]
    assert rejection(project_run(archive)[1])


def test_fixture_isolation_and_duplicate_ids(archive, tmp_path):
    archive["provenance"]["fixture"] = True
    content = json.dumps(archive)
    (tmp_path / "t__run.json").write_text(content, "utf-8")
    service = Synthesis(tmp_path, "full")
    paths, metrics = service.build_native()
    assert metrics["preview"] == 2 and not paths[1].read_bytes()
    (tmp_path / "t__copy.json").write_text(content, "utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        service.build_native()


@pytest.mark.asyncio
async def test_stage_and_restore(archive, tmp_path, monkeypatch):
    from trajectory_pipeline.orchestration.plugins.diagnostics import _contract
    from trajectory_pipeline.orchestration import layout

    monkeypatch.setattr(layout, "OUTPUT", tmp_path)
    cfg = config.load("scripted_build")
    cfg.run.root = None
    run = next(s for s in cfg.stages if s.id == "run")
    run.params["hermes_target_hosts"] = ["video.test"]
    with pytest.raises(ValueError, match="build_native"):
        planner.plan(cfg)
    plan = planner.plan(config.load("collect_native"))
    root = plan.layout.root
    root.mkdir(parents=True, exist_ok=True)
    name = "t__a.json"
    (root / name).write_text(json.dumps(archive), "utf-8")
    result = build_native(SimpleNamespace(root=root, inputs={"p1_root": SimpleNamespace(files=[name])}))
    code, metrics = await _contract(root, {"format": "native", "onsite": False})
    assert code == 0 and metrics["checked"] == 2
    step = plan.steps[-1]
    ref = runner.capture(plan, step, "native_root", result.outputs["native_root"])
    row = {"artifacts": {"native_root": {"files": ref.files, "fingerprint": ref.fingerprint}}}
    assert runner.restore(plan, step, row)["native_root"] == ref
    (root / "native/extra.jsonl").touch()
    with pytest.raises(ValueError, match="membership"):
        runner.restore(plan, step, row)
