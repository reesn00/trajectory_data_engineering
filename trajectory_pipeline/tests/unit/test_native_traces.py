import json
from types import SimpleNamespace

import pytest
import pytest_asyncio

from trajectory_pipeline.assembler.native_views import render_native_views
from trajectory_pipeline.assembler.schema import split_archive_report
from trajectory_pipeline.evaluation.trajectory_eval.bridge import evaluate_trajectories
from trajectory_pipeline.evaluation.trajectory_eval.inputs import load_record, load_records
from trajectory_pipeline.executor.agent_env import render_env_block
from trajectory_pipeline.native_traces import project_run, rejection
from trajectory_pipeline.orchestration import config, planner, runner
from trajectory_pipeline.orchestration.plugins.trajectory_synthesis import (
    build_native,
    build_native_views,
)
from trajectory_pipeline.sample_gate import sample_blocked_reason
from trajectory_pipeline.synthesis import Synthesis
from trajectory_pipeline.tests.task_event_fixture import journal
from trajectory_pipeline.tests.unit import test_hermes_pilot as aggregator
from trajectory_pipeline.tests.unit import test_hermes_player as player


@pytest_asyncio.fixture
async def archive():
    trace = player._trace()
    for message in trace["messages"]:
        for call in message.get("tool_calls", []):
            call["type"] = "function"
    trace.update(trajectory_id="p2", task_id="t", title="星河", tool_surface="hermes-player-1",
                 tools=[{"type": "function", "function": {
                     "name": "player_step", "parameters": {"type": "object", "properties": {"action": {"type": "string"}}},
                 }}])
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
    journal(tmp_path, archive)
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
    journal(tmp_path, archive)
    content = json.dumps(archive)
    (tmp_path / "t__run.json").write_text(content, "utf-8")
    service = Synthesis(tmp_path, "full")
    paths, metrics = service.build_native()
    assert metrics["preview"] == 2 and not paths[1].read_bytes()
    assert render_native_views(paths[0].parent) == {}
    (tmp_path / "t__copy.json").write_text(content, "utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        service.build_native()


def test_native_views_stage_preserves_source_and_recovers(archive, tmp_path, monkeypatch):
    from trajectory_pipeline.orchestration import layout

    monkeypatch.setattr(layout, "OUTPUT", tmp_path)
    plan = planner.plan(config.load("collect_native_views"))
    stage = next(step for step in plan.steps if step.spec.stage == "build_native_views")
    assert stage.needs == ("native",)
    root = plan.layout.root
    root.mkdir()
    env = render_env_block({"system": "Test OS", "platform": "test",
                            "shell": "test", "time": "2026-01-01T00:00:00+00:00"})
    for node in [*archive["intermediates"], *archive["visits"]]:
        node["hermes_trace"]["messages"][0]["content"] += "\n\n" + env
    function = archive["visits"][0]["hermes_trace"]["tools"][0]["function"]
    function["parameters"] = {"type": "object", "properties": {"action": {"type": "string"}}}
    journal(root, archive)
    (root / "t__a.json").write_text(json.dumps(archive), "utf-8")
    paths, _ = Synthesis(root, "full").build_native()
    before = {path: path.read_bytes() for path in paths}
    native_step = next(step for step in plan.steps if step.spec.stage == "build_native")
    native = runner.capture(plan, native_step, "native_root", paths)
    previous = {}
    ctx = SimpleNamespace(root=root, inputs={"native_root": native}, recovering=False,
                          previous=previous, checkpoint=previous.update)
    result = build_native_views(ctx)
    assert result.status == "passed"
    assert len(result.outputs["p3_root"]) == 3
    assert len(result.outputs["task_views_root"]) == 1
    refs = {
        key: runner.capture(plan, stage, key, files)
        for key, files in result.outputs.items()
    }
    stored = {key: {"files": ref.files, "fingerprint": ref.fingerprint}
              for key, ref in refs.items()}
    assert runner.restore(plan, stage, {"artifacts": stored}) == refs

    target = next(path for path in result.outputs["task_views_root"] if path.stem == "task_1")
    view = json.loads(target.read_text("utf-8"))
    messages = view["openai"]["messages"]
    assert messages[1]["content"] == archive["user_prompt"]
    assert messages[2]["tool_calls"][0]["function"]["name"] == "controller_search"
    assert json.loads(messages[7]["content"])["result"]["context"][0]["content"].endswith(env)
    assert messages[2]["tool_calls"][0]["id"] == messages[3]["tool_call_id"] == "call_0"
    assert messages[4]["tool_calls"][0]["id"] == messages[5]["tool_call_id"] == "call_1"
    assert view["messages"][3] == {"role": "user", "content": messages[3]["content"]}
    assert view["meta"]["role"] == "task"
    assert set(view["meta"]["nodes"]) == {"p1", "p2"}
    assert all(path.read_bytes() == content for path, content in before.items())

    target.unlink()
    ctx.recovering = True
    assert build_native_views(ctx).outputs == result.outputs
    assert json.loads(target.read_text("utf-8")) == view
    target.write_text("{}", "utf-8")
    with pytest.raises(ValueError, match="Unexpected native view output"):
        build_native_views(ctx)

    rows = [json.loads(raw) for raw in paths[0].read_text("utf-8").splitlines()]
    rows[1]["messages"][3]["tool_call_id"] = "mismatched"
    paths[0].write_text("".join(json.dumps(row) + "\n" for row in rows), "utf-8")
    with pytest.raises(ValueError, match="training row"):
        render_native_views(paths[0].parent)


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
    journal(root, archive)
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
