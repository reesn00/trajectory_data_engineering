"""Exercise collection through Scout delivery with local fixtures at the browser and model boundaries."""
import json
from contextlib import asynccontextmanager

import pytest

from trajectory_pipeline import collection
from trajectory_pipeline.orchestration import config, planner, runner
from trajectory_pipeline.refine import refiner
from trajectory_pipeline.tests.contract.flow_fixtures import (
    approve, build, deliver, delivery, flow, read,
)


@pytest.mark.asyncio
async def test_full_collection_and_reuse(flow):
    cfg, calls = flow
    plan = planner.plan(cfg)
    root = plan.layout.root
    result = await runner.execute(plan)
    assert result["decision"] == "go", result["stages"]
    assert result["plan"]["scope"] == "partial"
    assert result["evidence_review"]["required"]
    todo = read(root / result["evidence_review"]["file"])
    assert len(todo["items"]) == 1
    item = todo["items"][0]
    archive = read(root / item["path"])
    pool = read(root / "negative.jsonl")
    assert pool["batch_id"] == archive["batch_id"] == read(root / "plan.json")["batch_id"]
    assert pool["run_id"] == archive["run_id"] == item["run_id"]
    assert archive["user_prompt"] and archive["provenance"]["persona_id"]
    assert calls == ["open", "close", "open", archive["task_id"], "close"]
    resumed = await runner.execute(plan, resume=True)
    assert resumed["stages"]["run"]["reused"]
    assert calls.count(archive["task_id"]) == 1
    assert read(root / "negative.jsonl") == pool
    (root / "negative.jsonl").unlink()
    blocked = await runner.execute(plan, resume=True)
    assert blocked["decision"] == "blocked"


@pytest.mark.asyncio
async def test_preflight_unavailable_no_launch(flow, monkeypatch):
    cfg, calls = flow
    monkeypatch.setattr(collection, "probe", lambda cfg: {"data": []})
    plan = planner.plan(cfg)
    result = await runner.execute(plan)
    assert result["exit_code"] == 2 and not calls
    assert result["stages"]["preflight"]["findings"][0]["code"] == "model_unavailable"
    assert result["stages"]["run"]["status"] == "not_run"
    assert not list(plan.layout.root.glob("*__*.json"))


@pytest.mark.asyncio
async def test_changed_model_does_not_reuse_prior_run(flow, monkeypatch):
    cfg, calls = flow
    plan = planner.plan(cfg)
    assert (await runner.execute(plan))["decision"] == "go"
    monkeypatch.setenv("TRAJECTORY_LLM_MODEL", "changed")
    monkeypatch.setattr(collection, "probe", lambda cfg: {"data": [{"id": "changed"}]})
    result = await runner.execute(plan, resume=True)
    assert result["stages"]["preflight"]["findings"][0]["code"] == "model_changed"
    assert result["stages"]["run"]["status"] == "not_run"
    assert calls.count("open") == 3


@pytest.mark.asyncio
async def test_untrusted_archive_never_pooled(flow, monkeypatch):
    cfg, _ = flow
    plan = planner.plan(cfg)
    original = collection.Orchestrator.run

    async def untrusted(self, *args, **kwargs):
        record = await original(self, *args, **kwargs)
        record.judgement_trustworthy = False
        return record

    monkeypatch.setattr(collection.Orchestrator, "run", untrusted)
    result = await runner.execute(plan)
    assert result["decision"] == "blocked"
    assert result["stages"]["run"]["metrics"]["written"] == 1
    assert not (plan.layout.root / "negative.jsonl").exists()
    assert read(plan.layout.root / result["evidence_review"]["file"])["items"][0]["state"] == "untrusted"


@pytest.mark.asyncio
async def test_driver_preflight_failure_is_redacted(flow, monkeypatch):
    cfg, _ = flow
    plan = planner.plan(cfg)

    @asynccontextmanager
    async def unavailable(*args):
        raise RuntimeError("PRIVATE_FAILURE")
        yield

    monkeypatch.setattr(collection, "_driver", unavailable)
    result = await runner.execute(plan)
    assert result["stages"]["preflight"]["findings"][0]["code"] == "driver_unavailable"
    assert "PRIVATE_FAILURE" not in plan.layout.ledger.read_text("utf-8")


@pytest.mark.asyncio
async def test_interrupted_append_does_not_repeat_collection(flow, monkeypatch):
    cfg, calls = flow
    plan = planner.plan(cfg)

    def interrupt(*args, **kwargs):
        raise OSError("PRIVATE_FAILURE")

    monkeypatch.setattr(collection.P1Archive, "_append_negatives", interrupt)
    result = await runner.execute(plan)
    assert result["exit_code"] == 2
    assert len(list(plan.layout.root.glob("*__*.json"))) == 1
    assert "PRIVATE_FAILURE" not in plan.layout.ledger.read_text("utf-8")
    resumed = await runner.execute(plan, resume=True)
    assert resumed["stages"]["run"]["status"] == "paused"
    assert calls.count("open") == 3
    assert not (plan.layout.root / "negative.jsonl").exists()


@pytest.mark.asyncio
async def test_failed_task_does_not_cancel_remaining_evidence(flow, monkeypatch):
    cfg, calls = flow
    cfg.stages[0].params["n"] = 3
    original = collection.Orchestrator.run
    attempts = []

    async def fail_first(self, task_id, title, **kwargs):
        attempts.append(task_id)
        if len(attempts) == 1:
            raise RuntimeError("PRIVATE_FAILURE")
        return await original(self, task_id, title, **kwargs)

    monkeypatch.setattr(collection.Orchestrator, "run", fail_first)
    plan = planner.plan(cfg)
    result = await runner.execute(plan)
    assert result["decision"] == "blocked" and len(attempts) == 3
    assert result["stages"]["run"]["metrics"]["written"] == 2
    assert len(read(plan.layout.root / result["evidence_review"]["file"])["items"]) == 2
    assert calls.count("open") == calls.count("close")
    assert (await runner.execute(plan, resume=True))["decision"] == "blocked"
    assert len(attempts) == 3


@pytest.mark.asyncio
async def test_review_build_and_reuse(build):
    plan, calls = build
    result = await runner.execute(plan)
    assert result["decision"] == "insufficient"
    assert result["stages"]["evidence_review"]["status"] == "paused"
    assert not plan.layout.members("refined_dir").exists()
    assert "refine" not in calls
    sheet = approve(plan)
    result = await runner.execute(plan, resume=True)
    assert result["decision"] == "go", {k: v["status"] for k, v in result["stages"].items()}
    assert not result["evidence_review"]["required"]
    assert result["stages"]["refine"]["metrics"]["written"] == 1
    for kind, count in (("p2_set", 1), ("p3_set", 3), ("t_set", 1)):
        assert len(list(plan.layout.members(kind).glob("*.json"))) == count
    summary = read(plan.layout.members("p1_report"))
    assert summary["by_branch"]["subscription_wall"] == 1
    assert summary["p1_fingerprint"] == sheet["fingerprint"]
    assert calls.count("refine") == 1
    resumed = await runner.execute(plan, resume=True)
    assert resumed["decision"] == "go"
    assert calls.count("refine") == 1 and resumed["stages"]["build_samples"]["reused"]


@pytest.mark.asyncio
@pytest.mark.parametrize("case, status", [
    ("missing", "paused"), ("stale", "paused"), ("duplicate", "error"),
    ("wrong_batch", "error"), ("bad_pointer", "error"), ("collection", "error"), ("rejected", "failed"),
])
async def test_review_blocks_downstream(build, case, status):
    plan, calls = build
    await runner.execute(plan)
    sheet = approve(plan)
    item = sheet["items"][0]
    if case == "missing":
        item["reviewer"] = ""
    elif case == "stale":
        sheet["fingerprint"] = "old"
    elif case == "duplicate":
        sheet["items"].append(item)
    elif case == "wrong_batch":
        sheet["batch_id"] = "other"
    elif case == "collection":
        item["evidence_ref"] = "/outcomes"
    elif case == "bad_pointer":
        item["evidence_ref"] = "/outcomes/42/evidence"
    else:
        item["verdict"] = "rejected"
    plan.layout.members("review_record").write_text(json.dumps(sheet), "utf-8")
    result = await runner.execute(plan, resume=True)
    assert result["stages"]["evidence_review"]["status"] == status
    assert "refine" not in calls and result["stages"]["build_samples"]["status"] == "not_run"


@pytest.mark.asyncio
async def test_extend_completed_collect(build):
    plan, calls = build
    cfg = config.load("collect")
    cfg.stages[2].params["executor_mode"] = "scripted"
    initial = planner.plan(cfg)
    assert (await runner.execute(initial))["decision"] == "go"
    result = await runner.execute(plan, resume=True)
    assert result["stages"]["run"]["reused"]
    assert result["stages"]["evidence_review"]["status"] == "paused"
    assert calls.count("open") == 3


@pytest.mark.asyncio
async def test_refine_all_failed(build, monkeypatch):
    plan, calls = build
    await runner.execute(plan)
    approve(plan)
    monkeypatch.setattr(refiner, "refine_body", lambda *a, **kw:
                        refiner.RefineOutcome("failed", call={"chunks": 1}))
    result = await runner.execute(plan, resume=True)
    assert result["stages"]["refine"]["status"] == "failed"
    assert result["stages"]["build_samples"]["status"] == "not_run"


@pytest.mark.asyncio
async def test_refine_budget_is_shared_across_archives(build, monkeypatch):
    _, calls = build
    cfg = config.load("scripted_build")
    cfg.stages[0].params["n"] = 2
    cfg.stages[5].params["max_calls"] = 1
    plan = planner.plan(cfg)
    await runner.execute(plan)
    approve(plan)
    result = await runner.execute(plan, resume=True)
    assert result["stages"]["refine"]["findings"][0]["code"] == "budget_exhausted"
    assert calls.count("refine") == 1
    assert (await runner.execute(plan, resume=True))["decision"] == "blocked"
    assert calls.count("refine") == 1


@pytest.mark.asyncio
async def test_unknown_refinement_commit_pauses_instead_of_repeating(build, monkeypatch):
    plan, calls = build
    await runner.execute(plan)
    approve(plan)

    def interrupted(*args, **kwargs):
        calls.append("interrupted")
        raise OSError("model response interrupted")

    monkeypatch.setattr(refiner, "refine_body", interrupted)
    assert (await runner.execute(plan, resume=True))["decision"] == "error"
    result = await runner.execute(plan, resume=True)
    assert result["stages"]["refine"]["pending"]["action"] == "reconcile_refinement"
    assert calls.count("interrupted") == 1


@pytest.mark.asyncio
async def test_unregistered_p2_blocks_reuse(build):
    plan, calls = build
    await runner.execute(plan)
    approve(plan)
    assert (await runner.execute(plan, resume=True))["decision"] == "go"
    extra = plan.layout.members("p2_set") / "unexpected.json"
    extra.write_text("{}", "utf-8")
    result = await runner.execute(plan, resume=True)
    assert result["stages"]["build_samples"]["status"] == "error"
    assert result["stages"]["build_views"]["status"] == "not_run"
    assert extra.exists() and calls.count("refine") == 1


@pytest.mark.asyncio
async def test_delivery_and_resume(delivery):
    plan, calls = delivery
    result = await deliver(plan)
    assert result["decision"] == "go", [(k, v["status"]) for k, v in result["stages"].items()]
    assert result["plan"]["scope"] == "delivery" and len(result["stages"]) == 16
    assert read(plan.layout.members("scores"))["rows"][0]["d2"]["score"] == 2
    assert result["stages"]["scout_check"]["metrics"]["checked"] == 1
    resumed = await runner.execute(plan, resume=True)
    assert resumed["decision"] == "go"
    assert all(resumed["stages"][k]["reused"] for k in ("evaluate", "scout", "scout_agg"))
    assert calls.count("judge") == 2 and calls.count("refine") == 1


@pytest.mark.asyncio
async def test_extend_build_into_delivery(delivery, build):
    plan, calls = delivery
    initial, _ = build
    assert (await deliver(initial))["decision"] == "go"
    result = await runner.execute(plan, resume=True)
    assert result["decision"] == "go" and result["stages"]["build_views"]["reused"]
    assert calls.count("judge") == 2 and calls.count("refine") == 1


@pytest.mark.asyncio
async def test_missing_judge_stops_before_browser(delivery, monkeypatch):
    from trajectory_pipeline.evaluation import judge_backend
    plan, calls = delivery
    monkeypatch.setattr(judge_backend, "judge_client_from_env", lambda: None)
    result = await runner.execute(plan)
    assert result["stages"]["preflight"]["status"] == "error"
    assert result["exit_code"] == 2 and not calls


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["evaluate", "scout"])
async def test_unknown_judge_commit_pauses(delivery, monkeypatch, stage):
    from trajectory_pipeline.evaluation import service
    from trajectory_pipeline.evaluation.scout import io
    plan, calls = delivery

    def interrupt(*args, **kwargs):
        calls.append("interrupt")
        raise RuntimeError("PRIVATE_FAILURE")

    monkeypatch.setitem(service.SCORERS if stage == "evaluate" else io._SCORERS, "d2", interrupt)
    result = await deliver(plan)
    assert result["stages"][stage]["status"] == "error"
    for _ in range(2):
        result = await runner.execute(plan, resume=True)
        assert result["stages"][stage]["status"] == "paused"
        assert result["stages"]["scout_agg"]["status"] == "not_run"
        assert result["decision"] == "insufficient"
    assert calls.count("interrupt") == 1
    assert "PRIVATE_FAILURE" not in plan.layout.ledger.read_text("utf-8")


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["evaluate", "scout"])
async def test_untrusted_judgement_is_not_retried(delivery, monkeypatch, stage):
    from trajectory_pipeline.evaluation import service
    from trajectory_pipeline.evaluation.scout import io
    from trajectory_pipeline.evaluation.scorers.code_scorer import D2Verdict

    plan, calls = delivery

    def failure(*args, **kwargs):
        calls.append("failed")
        return D2Verdict(None, "undetermined", cause="llm")

    monkeypatch.setitem(service.SCORERS if stage == "evaluate" else io._SCORERS, "d2", failure)
    monkeypatch.setattr(io, "_failure_threshold_of", lambda *a: 1)
    result = await deliver(plan)
    for attempt in range(2):
        if attempt:
            result = await runner.execute(plan, resume=True)
        assert result["decision"] == "blocked" and result["exit_code"] == 1
        assert result["stages"][stage]["status"] == "failed"
        assert result["stages"]["scout_agg"]["status"] == "not_run"
        if stage == "scout":
            assert result["stages"][stage]["metrics"]["quarantine_llm"] == 1
            assert result["stages"][stage]["findings"][0]["code"] == "circuit_open"
            assert not read(plan.layout.members("scout_dir") / "scout_meta.json")["judgement_trustworthy"]
        else:
            assert not read(plan.layout.members("scores"))["judgement_trustworthy"]
    assert calls.count("failed") == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["scores", "scout_stats", "candidates", "scout_dir"])
async def test_changed_evaluation_artifact_blocks_resume(delivery, kind):
    plan, calls = delivery
    assert (await deliver(plan))["decision"] == "go"
    target = plan.layout.members(kind)
    if kind == "scout_dir":
        target = target / "unknown.jsonl"
    target.write_text("changed", "utf-8")
    result = await runner.execute(plan, resume=True)
    assert result["decision"] == "error"
    assert calls.count("judge") == 2


@pytest.mark.asyncio
async def test_interrupted_aggregate_reconciles_without_judge(delivery, monkeypatch):
    from pathlib import Path
    plan, calls = delivery
    original = Path.replace

    def interrupt(source, target):
        if target == plan.layout.members("scout_stats"):
            raise OSError("interrupt")
        return original(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", interrupt)
        result = await deliver(plan)
        assert result["stages"]["scout_agg"]["status"] == "error"
    assert plan.layout.members("candidates").is_file()
    assert (await runner.execute(plan, resume=True))["decision"] == "go"
    assert calls.count("judge") == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["evaluate", "scout"])
async def test_receipt_survives_main_ledger_failure(delivery, monkeypatch, stage):
    plan, calls = delivery
    await runner.execute(plan)
    approve(plan)
    original = runner.save

    def interrupt(path, data):
        if path == plan.layout.ledger and data["stages"].get(stage, {}).get("status") == "passed":
            raise OSError("ledger interrupted")
        original(path, data)

    with monkeypatch.context() as patch:
        patch.setattr(runner, "save", interrupt)
        with pytest.raises(OSError, match="ledger interrupted"):
            await runner.execute(plan, resume=True)
    result = await runner.execute(plan, resume=True)
    assert result["decision"] == "go" and result["stages"][stage]["reused"]
    assert calls.count("judge") == 2


@pytest.mark.asyncio
async def test_scout_wrong_unit_same_count(delivery, monkeypatch):
    from trajectory_pipeline.evaluation.scout import io
    plan, _ = delivery
    original = io.run_scout

    def wrong_unit(root, folder, **kwargs):
        stats = original(root, folder, **kwargs)
        for path in folder.glob("*.jsonl"):
            if path.stat().st_size:
                row = read(path)
                row["unit_id"] = "other"
                path.write_text(json.dumps(row), "utf-8")
        return stats

    monkeypatch.setattr(io, "run_scout", wrong_unit)
    result = await deliver(plan)
    assert result["stages"]["scout"]["status"] == "failed"
    assert result["stages"]["scout_agg"]["status"] == "not_run"


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["delivery", "check_p3", "scout_check"])
async def test_invalid_delivery_blocks_go(delivery, monkeypatch, stage):
    from trajectory_pipeline.evaluation import service
    from trajectory_pipeline.evaluation.scout import aggregate
    from trajectory_pipeline.orchestration.plugins import trajectory_synthesis

    plan, calls = delivery
    if stage == "delivery":
        original = trajectory_synthesis.task_view

        def mismatched(ctx):
            result = original(ctx)
            path, = result.outputs["task_views_root"]
            path.write_text(json.dumps(dict(read(path), run_id="other")), "utf-8")
            return result

        monkeypatch.setattr(trajectory_synthesis, "task_view", mismatched)
    elif stage == "check_p3":
        monkeypatch.setattr(service, "check_p3", lambda root: {"checked": 1, "invalid": 1})
    else:
        original = aggregate.aggregate_from_buckets

        def mismatched(folder, *, output_path):
            result = original(folder, output_path=output_path)
            row = dict(read(output_path), unit_outcomes=["other"])
            output_path.write_text(json.dumps(row), "utf-8")
            return result

        monkeypatch.setattr(aggregate, "aggregate_from_buckets", mismatched)
    result = await deliver(plan)
    assert result["stages"][stage]["status"] == "failed"
    assert result["decision"] == "blocked"
    if stage != "scout_check":
        assert "judge" not in calls


@pytest.mark.asyncio
async def test_all_negative_scout_is_valid(delivery, monkeypatch):
    from trajectory_pipeline.evaluation.scout import io
    plan, _ = delivery

    def negative(*args, **kwargs):
        return [dict(dimension=d, score=2, is_veto=False, reasons=["PRIVATE"], cause="")
                for d in ("d2", "d4", "d5", "d6")]

    monkeypatch.setattr(io, "_score_one", negative)
    result = await deliver(plan)
    assert result["decision"] == "go"
    stats = result["stages"]["scout"]["metrics"]
    assert stats["negative"] == stats["units"] == 1 and stats["positive"] == 0
    for path in plan.layout.members("scout_dir").iterdir():
        assert "PRIVATE" not in path.read_text("utf-8")
