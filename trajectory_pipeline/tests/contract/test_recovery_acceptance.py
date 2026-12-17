"""Phase 1D. Interrupt real local writes without using a live browser or model."""
import asyncio
import json
from pathlib import Path

import pytest

from trajectory_pipeline import collection
from trajectory_pipeline.orchestration import cli, config, planner, runner
from trajectory_pipeline.tests.contract.flow_fixtures import (
    approve, build, deliver, delivery, flow, read,
)


class PowerLoss(BaseException):
    """Bypass the ordinary per-task exception handler, as a terminated process would."""


@pytest.mark.asyncio
@pytest.mark.parametrize("in_flight", [False, True])
async def test_interrupt_task_64(flow, monkeypatch, in_flight):
    cfg, calls = flow
    cfg.stages[0].params["n"] = 65
    plan = planner.plan(cfg)
    root = plan.layout.root
    journal = root / "orchestration/collection.json"
    save = collection._save
    launch = collection.execute_batch
    launches = []

    def cut_before_intent(path, payload):
        if path == journal and len(payload["tasks"]) == 64 and not in_flight:
            raise PowerLoss
        save(path, payload)

    async def cut_in_flight(jobs, **kwargs):
        launches.append(jobs[0].run_id)
        if len(launches) == 64 and in_flight:
            raise PowerLoss
        return await launch(jobs, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(collection, "_save", cut_before_intent)
        patch.setattr(collection, "execute_batch", cut_in_flight)
        with pytest.raises(PowerLoss):
            result = await runner.execute(plan)
            pytest.fail(f"Stopped before task 64: {result['stages']['run'].get('checkpoint')}")
    before = read(journal)["tasks"]
    assert len(before) == 63 + int(in_flight)
    assert all(before[str(i)]["state"] == "complete" for i in range(63))
    snapshots = {path: path.read_bytes() for path in root.glob("*__*.json")}
    assert len(snapshots) == 63
    pool = root / "negative.jsonl"
    prefix = pool.read_bytes()
    for _ in range(2):
        result = await runner.execute(plan, resume=True)
        run = result["stages"]["run"]
        if in_flight:
            assert run["status"] == "paused" and result["exit_code"] == 2
            pending = read(root / run["pending"]["file"])["items"][-1]
            assert pending["run_id"] == launches[-1] and pending["index"] == 63
            assert read(journal)["tasks"] == before
            assert pool.read_bytes() == prefix
        else:
            assert result["decision"] == "go", run
            assert run["metrics"]["written"] == 65
            assert pool.read_bytes().startswith(prefix)
        assert all(p.read_bytes() == contents for p, contents in snapshots.items())
    expected = 63 if in_flight else 65
    assert len(list(root.glob("*__*.json"))) == expected
    assert len([c for c in calls if c not in ("open", "close")]) == expected
    rows = [json.loads(line) for line in pool.read_text("utf-8").splitlines()]
    assert len({(row["task_id"], row["url"], row["branch"]) for row in rows}) == len(rows)
    assert len({row["run_id"] for row in rows}) == len(rows)


@pytest.mark.asyncio
@pytest.mark.parametrize("after_append", [False, True])
async def test_p1_pool_crash_boundary(flow, monkeypatch, after_append):
    cfg, calls = flow
    plan = planner.plan(cfg)
    root = plan.layout.root
    append = collection.P1Archive.append_pool_rows

    def interrupt(archive, rows):
        if after_append:
            append(archive, rows)
        raise PowerLoss

    with monkeypatch.context() as patch:
        patch.setattr(collection.P1Archive, "append_pool_rows", interrupt)
        with pytest.raises(PowerLoss):
            await runner.execute(plan)
    archive, = root.glob("*__*.json")
    pool = root / "negative.jsonl"
    assert pool.exists() == after_append
    snapshot = {p: p.read_bytes() for p in (archive, pool) if p.exists()}
    for _ in range(2):
        result = await runner.execute(plan, resume=True)
        assert result["stages"]["run"]["status"] == "paused"
        assert result["stages"]["check_archives"]["status"] == "not_run"
        assert result["evidence_review"]["required"]
        assert pool.exists() == after_append
        assert all(p.read_bytes() == content for p, content in snapshot.items())
    assert calls.count(read(archive)["task_id"]) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["run", "refine"])
async def test_lost_intent_never_replays_started_work(build, monkeypatch, stage):
    from trajectory_pipeline.refine import refiner

    plan, calls = build
    folder = plan.layout.ledger.parent
    if stage == "refine":
        await runner.execute(plan)
        approve(plan)

    def interrupt(*args, **kwargs):
        calls.append("cut")
        raise PowerLoss

    with monkeypatch.context() as patch:
        if stage == "run":
            patch.setattr(collection, "execute_batch", interrupt)
        else:
            patch.setattr(refiner, "refine_body", interrupt)
        with pytest.raises(PowerLoss):
            await runner.execute(plan, resume=stage == "refine")
    assert read(plan.layout.ledger)["stages"][stage]["checkpoint"]["attempt"] == 1
    if stage == "run":
        journal = folder / "collection.json"
        journal.write_text(json.dumps(dict(read(journal), tasks={})), "utf-8")
    else:
        (folder / "refinement.json").unlink()
    for _ in range(2):
        result = await runner.execute(plan, resume=True)
        assert result["stages"][stage]["status"] == "error"
    assert calls.count("cut") == 1 and "refine" not in calls
    if stage == "run":
        assert not list(plan.layout.root.glob("*__*.json"))


@pytest.mark.asyncio
async def test_last_commit_recovers_worksheet(flow, monkeypatch):
    cfg, calls = flow
    plan = planner.plan(cfg)
    todo = plan.layout.ledger.parent / "evidence_todo.json"
    save = collection._save

    def interrupt(path, data):
        if path == todo and data["items"][-1]["state"] == "complete":
            raise PowerLoss
        save(path, data)

    with monkeypatch.context() as patch:
        patch.setattr(collection, "_save", interrupt)
        with pytest.raises(PowerLoss):
            await runner.execute(plan)
    before = read(todo)["items"][0]
    assert before["state"] == "started"
    result = await runner.execute(plan, resume=True)
    after = read(todo)["items"][0]
    assert result["decision"] == "go"
    assert after["state"] == "complete" and after["fingerprint"]
    assert after["run_id"] == before["run_id"]
    assert calls.count(read(plan.layout.root / after["path"])["task_id"]) == 1


@pytest.mark.asyncio
async def test_missing_pool_receipt_invalidates_delivery(delivery):
    plan, calls = delivery
    assert (await deliver(plan))["decision"] == "go"
    journal = plan.layout.ledger.parent / "collection.json"
    data = read(journal)
    data["tasks"]["0"].pop("receipt")
    journal.write_text(json.dumps(data), "utf-8")
    result = await runner.execute(plan, resume=True)
    assert result["decision"] == "blocked"
    assert result["stages"]["check_archives"]["status"] == "failed"
    assert result["stages"]["scout_check"]["status"] == "not_run"
    assert calls.count("judge") == 2


@pytest.mark.asyncio
async def test_concurrent_resume_and_restart_do_not_write(flow, monkeypatch):
    cfg, calls = flow
    plan = planner.plan(cfg)
    active, release = asyncio.Event(), asyncio.Event()
    original = collection.execute_batch

    async def hold(*args, **kwargs):
        active.set()
        await release.wait()
        return await original(*args, **kwargs)

    monkeypatch.setattr(collection, "execute_batch", hold)
    owner = asyncio.create_task(runner.execute(plan))
    try:
        await asyncio.wait_for(active.wait(), 10)
        snapshot = plan.layout.ledger.read_bytes()
        with pytest.raises(OSError):
            await runner.execute(plan, resume=True)
        with pytest.raises(FileExistsError):
            await runner.execute(plan)
        assert plan.layout.ledger.read_bytes() == snapshot
    finally:
        release.set()
        result = await owner
    assert result["decision"] == "go"
    assert calls.count("open") == 2
    assert (await runner.execute(plan, resume=True))["decision"] == "go"


@pytest.mark.asyncio
async def test_changed_evidence_and_transient_preflight_do_not_lose_commits(delivery, monkeypatch):
    plan, calls = delivery
    assert (await deliver(plan))["decision"] == "go"
    root = plan.layout.root
    evidence, = root.glob("*__*.json")
    before = evidence.read_bytes()
    evidence.write_bytes(before + b" ")
    result = await runner.execute(plan, resume=True)
    assert result["decision"] == "error" and result["evidence_review"]["required"]
    assert result["stages"]["evidence_review"]["status"] == "not_run"
    evidence.write_bytes(before)
    with monkeypatch.context() as patch:
        patch.setattr(collection, "probe", lambda model: {"data": []})
        assert (await runner.execute(plan, resume=True))["decision"] == "error"
    resumed = await runner.execute(plan, resume=True)
    assert resumed["decision"] == "go"
    assert all(resumed["stages"][k]["reused"] for k in ("run", "refine", "evaluate", "scout"))
    assert calls.count("judge") == 2 and calls.count("refine") == 1


def test_previews_and_invalid_configs_are_side_effect_free(flow, tmp_path, capsys):
    _, calls = flow
    for command in (["validate"], ["run", "--dry-run"]):
        assert cli.main([*command, "-c", "scripted_delivery"]) == 0
        assert len(json.loads(capsys.readouterr().out)["stages"]) == 16
    assert not calls and not list(tmp_path.iterdir())
    cfg = config.load("scripted_delivery")
    cfg.stages[1].stage = "purge_run"
    with pytest.raises(ValueError):
        planner.plan(cfg)
    assert not list(tmp_path.iterdir())


@pytest.mark.asyncio
async def test_sensitive_record_rejected_without_echo(flow, monkeypatch, caplog, capsys):
    cfg, _ = flow
    plan = planner.plan(cfg)
    original = collection.Orchestrator.run
    marker = "PRIVATE_SYNTHETIC_MARKER"

    async def sensitive(*args, **kwargs):
        rec = await original(*args, **kwargs)
        rec.warnings.append("set-" + "cookie: " + marker)
        return rec

    monkeypatch.setattr(collection.Orchestrator, "run", sensitive)
    result = await runner.execute(plan)
    assert result["decision"] == "blocked"
    root = plan.layout.root
    assert not list(root.glob("*__*.json")) and not (root / "negative.jsonl").exists()
    out, err = capsys.readouterr()
    assert marker not in out + err + caplog.text + json.dumps(result)
    for path in root.rglob("*"):
        if path.is_file():
            assert marker.encode() not in path.read_bytes()


def test_scoring_exception_text_is_never_logged(tmp_path, capsys, caplog):
    from trajectory_pipeline.evaluation import service

    def fail(path):
        raise ValueError("PRIVATE_SYNTHETIC_MARKER")

    (tmp_path / "T001__abcd1234.json").write_text("{}", "utf-8")
    summary, rows = service.evaluate(tmp_path, ["d2"], splitter=fail)
    assert summary["archives"] == 1 and not rows
    out, err = capsys.readouterr()
    assert "PRIVATE_SYNTHETIC_MARKER" not in out + err + caplog.text + json.dumps(summary)


@pytest.mark.asyncio
async def test_direct_and_orchestrated_delivery_same_fixed_evidence(delivery, tmp_path):
    from trajectory_pipeline.evaluation import service
    from trajectory_pipeline.evaluation.scout import aggregate, io, verify
    from trajectory_pipeline.executor.report import summarize
    from trajectory_pipeline.refine.batch import execute_refine, plan_refine
    from trajectory_pipeline.synthesis import Synthesis

    plan, calls = delivery
    assert (await deliver(plan))["decision"] == "go"
    root = plan.layout.root
    direct = tmp_path / "baseline"
    direct.mkdir()
    p1, = root.glob("*__*.json")
    snapshot = {p.name: p.read_bytes() for p in (p1, root / "negative.jsonl")}
    for name, contents in snapshot.items():
        (direct / name).write_bytes(contents)

    synthesis = Synthesis(direct, "semantic")
    work = plan_refine([direct / p1.name], semantic=True)
    assert execute_refine(work, client=object(), out_dir=synthesis.refined_dir).written == 1
    synthesis.build_samples()
    synthesis.build_views()
    synthesis.build_task_views()
    for kind in ("refined_dir", "p2_set", "p3_set", "t_set"):
        path = plan.layout.members(kind)
        expected = {f.name: read(f) for f in (direct / path.name).glob("*.json")}
        assert expected and expected == {f.name: read(f) for f in path.glob("*.json")}
    assert service.check_p3(direct) == service.check_p3(root)
    summary = read(plan.layout.members("p1_report"))
    assert summary["total"] == 1
    assert summary["sites"] == summarize([direct / p1.name]).total_sites
    scores, units = service.evaluate(direct, list(service.SCORERS), llm_client=object())
    report = read(plan.layout.members("scores"))
    assert scores["dimensions"] == report["dimensions"]
    assert [r["sample_id"] for r in units] == [r["sample_id"] for r in report["rows"]]
    folder = direct / "scout"
    io.run_scout(direct, folder, llm_client=object())
    aggregate.aggregate_from_buckets(folder)
    assert not verify.verify_from_dir(folder, task_views_root=direct).issues

    def records(path):
        rows = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
        for row in rows:
            for score in row["scores"]:
                score.pop("reasons", None)  # orchestration suppresses free-form diagnostics
        return rows

    for path in folder.glob("*.jsonl"):
        assert records(path) == records(root / "scout" / path.name)
    for name in ("scout_meta.json", "trajectory_stats.json"):
        assert read(folder / name) == read(root / "scout" / name)
    for name, contents in snapshot.items():
        assert (direct / name).read_bytes() == (root / name).read_bytes() == contents
    assert calls.count(read(p1)["task_id"]) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["plan", "build_samples", "build_views", "task_view"])
async def test_reuse_receipt_after_final_write(build, monkeypatch, stage):
    plan, calls = build
    if stage != "plan":
        await runner.execute(plan)
        approve(plan)
    save = runner.save

    def interrupt(path, data):
        if path == plan.layout.ledger and data["stages"].get(stage, {}).get("status") == "passed":
            raise PowerLoss
        save(path, data)

    with monkeypatch.context() as patch:
        patch.setattr(runner, "save", interrupt)
        with pytest.raises(PowerLoss):
            await runner.execute(plan, resume=stage != "plan")
    result = await runner.execute(plan, resume=True)
    assert result["stages"][stage]["reused"]
    if stage == "plan":
        assert result["stages"]["evidence_review"]["status"] == "paused"
        approve(plan)
        result = await runner.execute(plan, resume=True)
    assert result["decision"] == "go"
    assert calls.count("refine") == 1


@pytest.mark.asyncio
async def test_unconfirmed_local_write_never_overwritten(build, monkeypatch):
    plan, _ = build
    await runner.execute(plan)
    approve(plan)
    save = runner.save

    def interrupt(path, data):
        if path.name == "build_samples_receipt.json":
            raise PowerLoss
        save(path, data)

    with monkeypatch.context() as patch:
        patch.setattr(runner, "save", interrupt)
        with pytest.raises(PowerLoss):
            await runner.execute(plan, resume=True)
    sample, = plan.layout.members("p2_set").glob("*.json")
    before = sample.read_bytes()
    for _ in range(2):
        result = await runner.execute(plan, resume=True)
        assert result["stages"]["build_samples"]["status"] == "error"
        assert result["stages"]["build_views"]["status"] == "not_run"
        assert sample.read_bytes() == before


@pytest.mark.asyncio
@pytest.mark.parametrize("locks", [2, 5])
async def test_worksheet_lock_retries_only_snapshot(flow, monkeypatch, locks):
    cfg, calls = flow
    plan = planner.plan(cfg)
    todo = plan.layout.ledger.parent / "evidence_todo.json"
    replace = Path.replace
    attempts = []

    def locked(path, target):
        if target == todo and read(path)["items"][0]["state"] == "complete":
            attempts.append(path.read_bytes())
            if len(attempts) <= locks:
                exc = PermissionError("sharing violation")
                exc.winerror = 32
                raise exc
        return replace(path, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", locked)
        result = await runner.execute(plan)
    assert len(set(attempts)) == 1 and len(attempts) == min(locks + 1, 5)
    if locks == 5:
        assert result["decision"] == "error"
        assert read(todo)["items"][0]["state"] == "started"
        assert not todo.with_suffix(".json.tmp").exists()
        result = await runner.execute(plan, resume=True)
    assert result["decision"] == "go"
    assert read(todo)["items"][0]["state"] == "complete"
    assert len((plan.layout.root / "negative.jsonl").read_text("utf-8").splitlines()) == 1
    assert calls.count("open") == (3 if locks == 5 else 2)
