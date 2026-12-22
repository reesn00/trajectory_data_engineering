import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from trajectory_pipeline.executor import hermes_runtime as runtime
from trajectory_pipeline.executor.hermes_checkpoint import NodeCheckpoint, write_snapshot
from trajectory_pipeline.executor.hermes_runtime import HermesRuntime, usage_summary
from trajectory_pipeline.native_traces import rejection

JOB = dict(task_id="t1", title="星河", url="https://site.test/", limit=2)


@pytest.fixture
def worker(tmp_path, monkeypatch):
    (tmp_path / "run_agent.py").touch()
    plugin = tmp_path / "plugin"
    plugin.mkdir()
    (plugin / "plugin.yaml").touch()
    monkeypatch.setattr(runtime, "_validate_installation", lambda repository, plugin: None)
    return HermesRuntime(Path(sys.executable), tmp_path, plugin, "offline",
                         frozenset({"site.test"}), recovery_dir=tmp_path / "pending")


def test_reject_installation_drift(tmp_path, monkeypatch):
    (tmp_path / "plugin.yaml").write_text("version: unsupported", encoding="utf-8")
    monkeypatch.setattr(runtime.subprocess, "run", lambda *a, **k: SimpleNamespace(
        stdout=runtime.HERMES_REVISION))
    with pytest.raises(ValueError, match="version mismatch"):
        runtime._validate_installation(tmp_path, tmp_path)


def test_snapshot_redaction_fails_closed(tmp_path):
    path = tmp_path / "trace.json"
    checkpoint = NodeCheckpoint(path, {"messages": [], "meta": {}})
    checkpoint.save("request", {"role": "user", "content": "test"})
    with pytest.raises(ValueError):
        checkpoint.save("response", {"role": "assistant", "content": "set-cookie: secret"})
    assert checkpoint.failed
    assert "secret" not in path.read_text()
    with pytest.raises(RuntimeError):
        checkpoint.save("tool_requested")


def test_usage_preserves_unknown_cost():
    calls = [dict(prompt_tokens=100, completion_tokens=20, latency_ms=200)]
    assert usage_summary(calls)["estimated_usd"] is None
    assert usage_summary(calls, (1, 5))["estimated_usd"] == pytest.approx(0.0002)
    calls.append({})
    assert usage_summary(calls, (1, 5))["estimated_usd"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize(("node", "tool"), [("player", "player_step"), ("aggregator", "read_aggregator")])
async def test_worker_uses_scoped_identity_and_keeps_supported_tool(worker, monkeypatch, node, tool):
    async def spawn(*args, cwd, env, **kwargs):
        home = Path(env["HERMES_HOME"])
        assert home == Path(cwd)
        assert (home / "SOUL.md").read_text("utf-8").startswith("你是智能助手。")
        plugin = (home / "plugins/p1reader/plugin.yaml").read_text(encoding="utf-8")
        assert f"provides_tools: [{tool}]" in plugin
        (home / "result.json").write_text(json.dumps({"ready": node}), encoding="utf-8")
        return SimpleNamespace(returncode=0, communicate=AsyncMock())

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    assert await worker._execute({"node": node, "probe": True}) == {"ready": node}


@pytest.mark.asyncio
async def test_completed_trace_binds_dispatched_url(worker, monkeypatch):
    dispatched = {}

    async def finish(job):
        dispatched.update(job)
        return dict(trajectory_id=job["trajectory_id"], task_id=job["task_id"], title=job["title"],
                    tool_surface="hermes-player-1", meta={}, llm_calls=[], messages=[])

    monkeypatch.setattr(worker, "_execute", finish)
    trace = await worker.run(dict(JOB, node="player"))
    assert trace["meta"]["status"] == "completed"
    assert trace["meta"]["entry_url"] == JOB["url"]
    assert dispatched["env_block"].startswith("运行环境：\n")


@pytest.mark.asyncio
async def test_timeout_retains_last_snapshot_and_prevents_replay(worker, monkeypatch):
    async def hang(job):
        path = Path(job["checkpoint"])
        trace = json.loads(path.read_text())
        trace["meta"]["last_event"] = "tool_requested"
        trace["llm_calls"].append({"prompt_tokens": 12})
        write_snapshot(path, trace)
        await asyncio.sleep(30)

    run = AsyncMock(side_effect=hang)
    monkeypatch.setattr(worker, "_execute", run)
    worker.failure_limit = 1
    trace = await worker.run(dict(JOB, seconds=0.1))
    assert trace["meta"]["last_event"] == "tool_requested"
    assert trace["meta"]["status"] == "timeout"
    assert trace["meta"]["usage"]["prompt_tokens"] == 12
    assert worker.circuit_open and rejection(trace)
    with pytest.raises(RuntimeError, match="circuit open"):
        await worker.run(JOB)
    assert run.await_count == 1


@pytest.mark.asyncio
async def test_cancel_kills_and_reaps_after_safe_spawn_retry(worker, monkeypatch):
    started = asyncio.Event()

    async def hang(payload):
        started.set()
        await asyncio.sleep(30)

    process = SimpleNamespace(returncode=None, communicate=hang, kill=Mock(), wait=AsyncMock())
    spawn = AsyncMock(side_effect=[BlockingIOError(), process])
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    task = asyncio.create_task(worker.run(JOB))
    await asyncio.wait_for(started.wait(), 3)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    process.kill.assert_called_once()
    process.wait.assert_awaited_once()
    assert spawn.await_count == 2
    path, = worker.recovery_dir.glob("*.json")
    assert json.loads(path.read_text())["meta"]["status"] == "interrupted"
    assert not worker.circuit_open


@pytest.mark.asyncio
async def test_worker_failure_not_retried(worker, monkeypatch):
    run = AsyncMock(side_effect=RuntimeError("SECRET"))
    monkeypatch.setattr(worker, "_execute", run)
    trace = await worker.run(JOB)
    assert "SECRET" not in json.dumps(trace)
    assert trace["meta"]["status"] == "worker_failed"
    run.assert_awaited_once()
    with pytest.raises(ValueError):
        await worker.run(dict(JOB, url="https://other.test/"))
    run.assert_awaited_once()
