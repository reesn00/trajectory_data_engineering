import asyncio
from pathlib import Path

import pytest

from trajectory_pipeline import collection
from trajectory_pipeline.executor.hermes_runtime import HermesRuntime
from trajectory_pipeline.orchestration import config, planner, runner
from trajectory_pipeline.tests.contract.flow_fixtures import read
from trajectory_pipeline.tests.contract.test_hermes_cutover import runtime


def _plan(workers=2, size=6):
    cfg = config.load("collect")
    cfg.stages[0].params["n"] = size
    cfg.stages[2].params["workers"] = workers
    return planner.plan(cfg)


@pytest.mark.parametrize("workers", [0, 5, True, 1.5])
def test_invalid_workers(workers):
    with pytest.raises(ValueError):
        _plan(workers)


def test_relative_batch_fingerprints(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = Path("outputs/batch")
    root.mkdir(parents=True)
    path = root / "T001__12345678.json"
    path.write_text("{}")
    archive = collection.P1Archive(root)
    archive.negative_pool_path.write_text("[]")
    assert collection._manifest(root, path, "batch") == collection._manifest(
        root.absolute(), path.absolute(), "batch")
    assert collection._pool_fingerprint(archive, "batch") == collection._pool_fingerprint(
        collection.P1Archive(root.absolute()), "batch")


def test_scripted_parallel_rejected():
    cfg = config.load("collect")
    cfg.stages[2].params.update(workers=2, executor_mode="scripted")
    with pytest.raises(ValueError, match="Hermes"):
        planner.plan(cfg)


@pytest.mark.asyncio
@pytest.mark.parametrize("workers", [2, 4])
async def test_bounded_concurrent_commit_and_reuse(runtime, monkeypatch, workers):
    plan = _plan(workers, 8)
    execute = HermesRuntime._execute
    running, seen, finished = set(), [], []
    full = asyncio.Event()

    async def delayed(self, job):
        if job.get("probe"):
            return await execute(self, job)
        path = Path(job["checkpoint"])
        assert path not in seen
        running.add(path)
        seen.append(path)
        assert len(running) <= workers
        if len(running) == workers:
            full.set()
        await asyncio.wait_for(full.wait(), 4)
        if path == seen[0]:
            await asyncio.sleep(0.05)
        assert read(path)["task_id"] == job["task_id"]
        result = await execute(self, job)
        running.remove(path)
        finished.append(path)
        return result

    monkeypatch.setattr(HermesRuntime, "_execute", delayed)
    report = await runner.execute(plan)
    assert report["decision"] == "go", report["stages"]
    assert finished[0] != seen[0]
    metrics = report["stages"]["run"]["metrics"]
    assert metrics["attempted"] == metrics["written"] == len(seen) == 8
    assert metrics["peak_active"] == workers
    root = plan.layout.root
    tasks = read(root / "orchestration/collection.json")["tasks"]
    assert all(t["state"] == "complete" for t in tasks.values())
    assert not list((root / "orchestration/hermes").glob("*.json"))
    paths = [row["path"] for row in tasks.values()]
    assert collection.pool_matches_commit(root, plan.batch_id, paths)
    assert {read(root / p)["visits"][0]["hermes_trace"]["trajectory_id"]
            for p in paths} == {p.stem for p in seen}
    assert (await runner.execute(plan, resume=True))["decision"] == "go"
    assert len(seen) == 8


@pytest.mark.asyncio
async def test_quota_stops_new_launches_but_drains_active(runtime, monkeypatch):
    plan = _plan()
    original = collection.execute_batch
    active = asyncio.Event()
    calls = []

    async def quota(jobs, **kwargs):
        calls.append(jobs[0].task_id)
        if len(calls) == 1:
            await active.wait()
        else:
            kwargs["breaker"].trip_quota(429)
            active.set()
        return await original(jobs, **kwargs)

    monkeypatch.setattr(collection, "execute_batch", quota)
    report = await asyncio.wait_for(runner.execute(plan), 10)
    stage = report["stages"]["run"]
    assert stage["findings"][0]["code"] == "quota_exhausted"
    assert len(calls) == stage["metrics"]["written"] == 2


@pytest.mark.asyncio
async def test_cancel_out_of_order_no_replay(runtime, monkeypatch):
    plan = _plan(size=3)
    execute = HermesRuntime._execute
    calls = []
    held = asyncio.Event()

    async def block(self, job):
        if not job.get("probe"):
            calls.append(job["task_id"])
            if len(calls) == 1:
                await asyncio.Event().wait()
            if len(calls) == 3:
                held.set()
                await asyncio.Event().wait()
        return await execute(self, job)

    monkeypatch.setattr(HermesRuntime, "_execute", block)
    work = asyncio.create_task(runner.execute(plan))
    await asyncio.wait_for(held.wait(), 10)
    work.cancel()
    with pytest.raises(asyncio.CancelledError):
        await work
    root = plan.layout.root
    journal = read(root / "orchestration/collection.json")
    assert [journal["tasks"][str(i)]["state"] for i in range(3)] == ["started", "complete", "started"]
    assert len(list((root / "orchestration/hermes").glob("*.json"))) == 2
    resumed = await runner.execute(plan, resume=True)
    assert resumed["stages"]["run"]["status"] == "paused"
    assert resumed["stages"]["run"]["metrics"]["written"] == 1
    assert len(calls) == 3
    assert read(root / "orchestration/collection.json") == journal


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [True, False])
async def test_late_success_does_not_restart_batch(runtime, monkeypatch, cancel):
    plan = _plan()
    execute = HermesRuntime._execute
    released = asyncio.Event()
    calls = []

    async def interrupt(self, job):
        if not job.get("probe"):
            calls.append(self)
            if len(calls) == 1:
                await released.wait()
            else:
                released.set()
                if cancel:
                    raise asyncio.CancelledError
                self.failure_limit = 1
                raise RuntimeError("offline worker failure")
        return await execute(self, job)

    monkeypatch.setattr(HermesRuntime, "_execute", interrupt)
    report = await asyncio.wait_for(runner.execute(plan), 10)
    stage = report["stages"]["run"]
    assert len(calls) == 2
    assert stage["metrics"]["written"] == 1
    if cancel:
        assert stage["status"] == "paused"
        resumed = await runner.execute(plan, resume=True)
        assert resumed["stages"]["run"]["metrics"]["reused"] == 1
        assert len(calls) == 2
    else:
        assert calls[0].circuit_open
        assert stage["findings"][0]["code"] == "circuit_open"
