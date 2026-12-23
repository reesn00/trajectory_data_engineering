import json
from contextlib import nullcontext
from dataclasses import asdict
from types import SimpleNamespace

import pytest
import pytest_asyncio

from trajectory_pipeline.common.atomic import write_json_atomic
from trajectory_pipeline.evaluation.trajectory_eval import acceptance, bridge
from trajectory_pipeline.executor.agent_env import render_env_block
from trajectory_pipeline.native_traces import project_run
from trajectory_pipeline.orchestration import config, golden, layout, planner, runner
from trajectory_pipeline.orchestration.contracts import StageResult
from trajectory_pipeline.orchestration.plugins import evaluation, label_studio
from trajectory_pipeline.orchestration.transaction import Conflict
from trajectory_pipeline.tests.contract.flow_fixtures import approve, read
from trajectory_pipeline.tests.contract.test_stage_three import make
from trajectory_pipeline.tests.unit.test_native_traces import archive, journal
from trajectory_pipeline.tests.unit.test_native_quality import _Judge


@pytest_asyncio.fixture
async def veto_delivery(archive, tmp_path, monkeypatch, request):
    monkeypatch.setattr(layout, "OUTPUT", tmp_path)
    monkeypatch.setenv("TRAJECTORY_LS_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("TRAJECTORY_LS_ENABLED", "false")
    monkeypatch.setattr(label_studio.client, "build_client", lambda cfg: pytest.fail("unexpected LS client"))
    variant = getattr(request, "param", None)
    calibrated = variant in {"calibrated", "interrupted_audit"}
    judge = _Judge()
    judge.cfg = SimpleNamespace(model="offline")
    monkeypatch.setattr(evaluation.judge_backend, "required_judge", lambda: nullcontext(judge))
    monkeypatch.setattr(acceptance, "collection_summary", lambda root: {"problems": [], "started": 1})
    monkeypatch.setattr(bridge, "score_d5",
                        lambda view: SimpleNamespace(kind="scored", score=5 if calibrated else 1))
    monkeypatch.setattr(bridge, "score_d2",
                        lambda sample, **kw: SimpleNamespace(kind="scored", score=5))
    for dim in ("d4", "d6"):
        monkeypatch.setattr(bridge, f"score_{dim}", lambda view: SimpleNamespace(kind="scored", score=5))

    env = render_env_block({"system": "Test OS", "platform": "test",
                            "shell": "test", "time": "2026-01-01T00:00:00+00:00"})
    for node in [*archive["intermediates"], *archive["visits"]]:
        node["hermes_trace"]["messages"][0]["content"] += "\n\n" + env
    function = archive["visits"][0]["hermes_trace"]["tools"][0]["function"]
    function["parameters"] = {"type": "object", "properties": {"action": {"type": "string"}}}
    archive["run_id"] = "native_fixture"
    archive["steps"] = [{"action": {"tool": "goto", "params": {"url": "https://agg.test/"}}}]
    archive["candidates"] = [{"url": "https://agg.test/"}]
    blocked_execution = variant == "run_assert"
    if blocked_execution:
        archive["run_config"].pop("max_candidates", None)
    else:
        archive["run_config"]["max_candidates"] = 20
    cfg = config.load("collect_agent_delivery")
    if not calibrated:
        next(row for row in cfg.stages if row.stage == "native_audit").params["use_judge"] = False
    plan = planner.plan(cfg)

    def artifact(key, kind, payload):
        return lambda ctx: StageResult("passed", {
            key: (write_json_atomic(layout.RunLayout(ctx.root).members(kind), payload),),
        })

    def collect(ctx):
        journal(ctx.root, archive)
        name = f"{archive['task_id']}__{archive['run_id']}.json"
        return StageResult("passed", {"p1_root": (write_json_atomic(ctx.root / name, archive),)})

    handlers = {
        "sample": artifact("plan", "plan", {}),
        "run": collect,
        "preflight": lambda ctx: StageResult("passed"),
        "archives_gate": lambda ctx: StageResult("passed"),
        "p1_report": artifact("report", "p1_report", {}),
    }
    paused = await runner.execute(plan, handlers=handlers)
    assert paused["stages"]["evidence_review"]["status"] == "paused"
    approve(plan)
    result = await runner.execute(plan, handlers=handlers, resume=True)
    if calibrated:
        assert result["stages"]["audit"]["status"] == "paused"
        assert "missing_input" in {item["code"] for item in result["stages"]["audit"]["findings"]}
        write_json_atomic(plan.layout.members("native_gold"), {
            "schema_version": 1, "gold_version": "fixture", "split": "calibration",
            "gold_basis": "historical", "rows": [{
                "gold_id": row["trajectory_id"], "trajectory_id": row["trajectory_id"],
                "task_id": row["task_id"], "site_url": row["meta"]["execution"]["url"],
                "url": row["meta"]["execution"]["landed_url"], "branch": None, "pool": "positive",
                "category": "playable" if row["meta"]["execution"]["role"] == "target" else "nav_aggregator",
                "source_kind": "human", "signed_by": "reesn", "captured_at": "2026-01-01T00:00:00Z",
            } for row in project_run(archive)],
        })
        if variant == "interrupted_audit":
            from trajectory_pipeline.evaluation.trajectory_eval import native

            with monkeypatch.context() as failure:
                def interrupted(*args, **kwargs):
                    raise RuntimeError("interrupted judge")

                failure.setattr(native, "evaluate_paths", interrupted)
                result = await runner.execute(plan, handlers=handlers, resume=True)
            assert result["stages"]["audit"]["status"] == "error"
            assert result["stages"]["audit"]["checkpoint"] == {"attempt": 1}
            with monkeypatch.context() as no_retry:
                no_retry.setattr(evaluation.judge_backend, "required_judge",
                                 lambda: pytest.fail("unexpected second judge call"))
                return plan, await runner.execute(plan, handlers=handlers, resume=True)
        result = await runner.execute(plan, handlers=handlers, resume=True)
    if blocked_execution:
        return plan, result
    audit = read(plan.layout.members("native_report"))
    assert result["stages"]["native_views"]["status"] == "passed", (
        audit["release_decision"], audit["acceptance"]["problems"], audit["native"]["runs"],
    )
    assert result["stages"]["scout"]["status"] == "passed"
    return plan, result


def _upload(plan, purpose):
    return make("ls_upload", plugin="evaluation", source=plan.batch_id,
                project_id=1, owner="offline", purpose=purpose, apply=True)


def _refresh_manifest(plan, ledger, stage, artifact, files):
    step = next(step for step in plan.steps if step.id == stage)
    ref = runner.capture(plan, step, artifact, files)
    ledger["stages"][stage]["artifacts"][artifact] = dict(asdict(ref), path=str(ref.path))
    write_json_atomic(plan.layout.ledger, ledger)


@pytest.mark.asyncio
async def test_d5_veto_generates_negative_and_only_manual_preview(veto_delivery):
    plan, ledger = veto_delivery
    audit = read(plan.layout.members("native_report"))
    assert ledger["decision"] == "blocked"
    assert audit["release_decision"]["decision"] == "pause"
    assert audit["reviewable_d5_vetoes"] == ["p2"]
    assert ledger["stages"]["scout"]["metrics"]["negative"] == 1
    preview = await golden.execute(_upload(plan, "manual_review"), dry_run=True)
    assert preview["decision"] == "preview" and preview["tasks"] == 1
    assert await golden.execute(_upload(plan, "release_delivery"), dry_run=True) == {
        "decision": "blocked", "exit_code": 1, "reason": "quality_not_released",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", [
    "candidate_changed", "view_changed", "view_missing", "untrusted", "veto_missing", "training_changed",
])
async def test_manual_preview_rejects_bad_delivery(veto_delivery, fault):
    plan, ledger = veto_delivery
    root = plan.layout.root
    if fault == "candidate_changed":
        plan.layout.members("candidates").write_text("{}", encoding="utf-8")
    elif fault == "view_changed":
        write_json_atomic(root / "task_views/task_1.json", {})
    elif fault == "view_missing":
        (root / "task_views/task_1.json").unlink()
    elif fault in ("untrusted", "training_changed"):
        path = root / "scout/scout_meta.json"
        changes = {"judgement_trustworthy": False} if fault == "untrusted" else {"target_hashes": {}}
        write_json_atomic(path, dict(read(path), **changes))
        names = ledger["stages"]["scout"]["artifacts"]["scout_dir"]["files"]
        _refresh_manifest(plan, ledger, "scout", "scout_dir", [root / name for name in names])
    else:
        path = plan.layout.members("candidates")
        row = read(path)
        row["tags"] = []
        next(score for score in row["scores"] if score["dimension"] == "d5").update(
            score=5, is_veto=False,
        )
        path.write_text(json.dumps(row) + "\n", encoding="utf-8")
        _refresh_manifest(plan, ledger, "scout", "candidates", [path])
    with pytest.raises((ValueError, FileNotFoundError)):
        await golden.execute(_upload(plan, "manual_review"), dry_run=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("veto_delivery", ["calibrated"], indirect=True)
async def test_switching_upload_purpose_invalidates_approval(veto_delivery):
    plan, ledger = veto_delivery
    audit = read(plan.layout.members("native_report"))
    assert ledger["decision"] == "go", (
        audit["native"]["d10_calibration"],
        {clause: item["status"] for clause, item in audit["native"]["runs"][0]["assertions"].items()},
    )
    assert audit["release_decision"]["decision"] == "go"
    assert audit["calibration_input"]["gold_fingerprint"] == ledger["stages"]["audit"]["inputs"]["gold"]
    assert audit["calibration_input"]["judge_model"] == "offline"
    manual = _upload(plan, "manual_review")
    release = _upload(plan, "release_delivery")
    first = await golden.execute(manual, dry_run=True)
    second = await golden.execute(release, dry_run=True)
    assert first["approval"] != second["approval"]
    assert (await golden.execute(release, approval=first["approval"]))["decision"] == "unauthorized"
    assert not release.layout.root.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("veto_delivery", ["calibrated"], indirect=True)
async def test_changed_calibration_blocks_preview(veto_delivery):
    plan, ledger = veto_delivery
    assert ledger["decision"] == "go"
    path = plan.layout.members("native_gold")
    write_json_atomic(path, dict(read(path), gold_version="changed"))
    with pytest.raises(Conflict, match="Changed Hermes delivery input"):
        await golden.execute(_upload(plan, "release_delivery"), dry_run=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("veto_delivery", ["interrupted_audit"], indirect=True)
async def test_interrupted_calibrated_audit_does_not_reissue_requests(veto_delivery):
    plan, result = veto_delivery
    assert result["stages"]["audit"]["status"] == "paused"
    assert result["stages"]["scout"]["status"] == "not_run"
    assert not plan.layout.members("native_report").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("veto_delivery", ["run_assert"], indirect=True)
async def test_run_assert_failure_stops_scout_even_with_d5_veto(veto_delivery):
    plan, result = veto_delivery
    assert result["decision"] == "blocked"
    assert result["stages"]["audit"]["status"] == "failed"
    assert result["stages"]["scout"]["status"] == "not_run"
    assert "reviewable_d5_vetoes" not in read(plan.layout.members("native_report"))


@pytest.mark.asyncio
@pytest.mark.parametrize("blocker", ["execution", "run_assert", "calibration", "d10_veto"])
async def test_d5_exception_never_covers_other_blockers(veto_delivery, blocker):
    plan, ledger = veto_delivery
    path = plan.layout.members("native_report")
    audit = read(path)
    target = next(row for row in audit["trajectories"] if row["trajectory_id"] == "p2")
    if blocker == "execution":
        audit["acceptance"]["execution_acceptance"] = "failed"
    elif blocker == "run_assert":
        target["run_asserts"]["B-4"] = {"status": "不通过"}
    elif blocker == "calibration":
        audit["native"]["d10_calibration"]["below_threshold"] = True
    else:
        target["sites"][0]["track_a"]["D-10"].update(state="scored", score=1)
    write_json_atomic(path, audit)
    _refresh_manifest(plan, ledger, "audit", "report", [path])
    with pytest.raises(Conflict):
        await golden.execute(_upload(plan, "manual_review"), dry_run=True)
