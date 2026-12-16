"""批次隔离、任务原话和判分可信度。"""
from contextlib import asynccontextmanager
import json
from types import SimpleNamespace

import pytest

from trajectory_pipeline.executor.archive import CredentialLeak, P1Archive
from trajectory_pipeline.executor.batch import BatchTask, execute_batch
from trajectory_pipeline.executor.orchestrator import RunRecord


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["none", "launch", "run", "credentials", "close", "breaker"])
async def test_batch_isolates_failures(tmp_path, fault, monkeypatch):
    archive = P1Archive(tmp_path)
    write = archive.write
    started, received, closed = [], {}, []

    def checked_write(record, **kwargs):
        if record.task_id == "T002" and fault == "credentials":
            raise CredentialLeak("fixture")
        return write(record, **kwargs)

    monkeypatch.setattr(archive, "write", checked_write)

    @asynccontextmanager
    async def session():
        index = len(started) + 1
        started.append(index)
        if index == 2 and fault == "launch":
            raise RuntimeError("fixture")
        try:
            yield SimpleNamespace(close_failures=["fixture"] if index == 2 and fault == "close" else [])
        finally:
            closed.append(index)

    class Orchestrator:
        async def run(self, task_id, title, **kwargs):
            received[task_id] = kwargs["user_prompt"]
            if task_id == "T002" and fault == "run":
                raise RuntimeError("fixture")
            return RunRecord(task_id=task_id, title=title, query="q", search_url="u", driver="camofox")

    tasks = [BatchTask(f"T00{i}", "片名", f"原话 {i}", {}, persona_id="fixture") for i in range(1, 4)]
    result = await execute_batch(
        tasks, batch_id="batch", archive=archive, open_driver=session,
        make_orchestrator=lambda driver, title: Orchestrator(),
        breaker=SimpleNamespace(open=fault == "breaker", reason=lambda: "fixture"),
    )
    assert started == [1, 2, 3]
    assert closed == ([1, 3] if fault == "launch" else started)
    assert received["T003"] == "原话 3"
    assert [key for key, _ in result.failed] == ([] if fault in ("none", "breaker") else ["T002"])
    ids = ["T001", "T003"] if fault in ("launch", "run", "credentials") else ["T001", "T002", "T003"]
    rows = [json.loads(path.read_text("utf-8")) for path in result.archives]
    assert [row["task_id"] for row in rows] == ids
    assert all(row["batch_id"] == "batch" for row in rows)
    if fault == "breaker":
        assert all(not record.judgement_trustworthy for record in result.records)
        assert not archive.negative_pool_path.exists()
