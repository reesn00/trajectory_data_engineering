import json
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

from trajectory_pipeline import collection
from trajectory_pipeline.executor.actions import goto
from trajectory_pipeline.executor.branches import RunLedger
from trajectory_pipeline.executor.hermes_runtime import HermesRuntime
from trajectory_pipeline.executor.orchestrator import Orchestrator, RunRecord
from trajectory_pipeline.executor.steps.search import Candidate
from trajectory_pipeline.executor.task_events import WorkerEvents, action
from trajectory_pipeline.orchestration import config, layout, planner, runner
from trajectory_pipeline.perception.base import Decision, Observation, Q
from trajectory_pipeline.tests.contract.flow_fixtures import approve, read
from trajectory_pipeline.tests.unit.test_hermes_player import URL, _trace


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    monkeypatch.setattr(layout, "OUTPUT", tmp_path)
    monkeypatch.setenv("TRAJECTORY_LLM_BASE_URL", "http://127.0.0.1:1/v1")
    monkeypatch.setenv("TRAJECTORY_LLM_MODEL", "offline")
    monkeypatch.setenv("TRAJECTORY_HERMES_TARGET_HOSTS", "VIDEO.test")
    monkeypatch.setenv("TRAJECTORY_HERMES_REPO", str(tmp_path))
    monkeypatch.setenv("TRAJECTORY_HERMES_CAMOFOX_PLUGIN", str(tmp_path))
    monkeypatch.setenv("TRAJECTORY_HERMES_PYTHON", str(tmp_path / "python"))
    for name in ("run_agent.py", "plugin.yaml", "python"):
        (tmp_path / name).touch()
    monkeypatch.setattr(collection, "probe", lambda cfg: {"data": [{"id": "offline"}]})
    monkeypatch.setattr("trajectory_pipeline.executor.hermes_runtime._validate_installation",
                        lambda repo, plugin: None)
    calls = []

    @asynccontextmanager
    async def driver(kind, shared=None):
        calls.append("driver")
        yield object()

    async def execute(self, job):
        calls.append(job["node"])
        if job.get("probe"):
            return {"ready": job["node"]}
        trace = _trace()
        for stage in ("initial", "final"):
            trace["evidence"][stage] = dict(trace["evidence"][stage], page_title=job["title"],
                                            body_text=job["title"] + "正片")
        for message in trace["messages"]:
            for call in message.get("tool_calls", []):
                call["type"] = "function"
        trace.update(trajectory_id=job["trajectory_id"], task_id=job["task_id"], title=job["title"],
                     tool_surface="hermes-player-1",
                     tools=[{"type": "function", "function": {"name": "player_step",
                             "parameters": {"properties": {"action": {"type": "string"}}}}}])
        trace["messages"][0]["content"] += "\n\n" + job["env_block"]
        events = WorkerEvents(Path(job["event_path"]), job["trajectory_id"])
        for msg, reply in zip(trace["messages"][2:-1:2], trace["messages"][3::2], strict=True):
            call, = msg["tool_calls"]
            events.request(call["id"], "player_step", json.loads(call["function"]["arguments"]))
            events.enter()
            if call["id"] == "inspect":
                events.invoke("navigate", {"url": URL}, lambda: {"success": True})
            else:
                for key in ("first", "second"):
                    events.invoke("sample", {}, lambda: {"result": {"sample": trace["evidence"][key]}})
            events.reply(call["id"], "ok", reply["content"])
        return trace

    async def visit(self, task_id, title, **kwargs):
        assert self._mode == "agent" and self._hermes_target.allowed_hosts == {"video.test"}
        ledger = RunLedger(task_id=task_id)
        record = RunRecord(task_id, title, title, URL, driver="camofox", ledger=ledger,
                           executor_mode="agent", user_prompt=kwargs["user_prompt"], provenance=kwargs["provenance"],
                           run_config={"max_candidates": 1, "target_runtime": "hermes", "hermes_target_hosts": ["video.test"]})
        record.search_obs = Observation(URL, title, title)
        with action("search", {"url": URL}):
            record.steps.settle(record.steps.act(goto(URL)), record.search_obs)
        self._perceptor.decide = Mock(return_value=Decision(Q.PLAYER_OK, True, 1.0, "证据", "rule"))
        result = await self._visit_guarded(Candidate(URL, title, 1), ledger, record, title=title)
        assert result.success
        record.visits.append(result)
        return record

    monkeypatch.setattr(collection, "_driver", driver)
    monkeypatch.setattr(HermesRuntime, "_execute", execute)
    monkeypatch.setattr(Orchestrator, "run", visit)
    return calls


@pytest.mark.asyncio
async def test_agent_delivery_and_recovery(runtime, monkeypatch):
    initial = planner.plan(config.load("collect"))
    plan = planner.plan(config.load("collect_delivery"))
    result = await runner.execute(initial)
    assert result["decision"] == "go", result["stages"]
    assert (await runner.execute(plan, resume=True))["stages"]["evidence_review"]["status"] == "paused"
    approve(plan)
    result = await runner.execute(plan, resume=True)
    assert result["stages"]["audit"]["status"] == "passed", result["stages"]
    assert result["decision"] == "insufficient"
    assert result["stages"]["native"]["metrics"]["training"] == 1
    assert read(plan.layout.members("native_report"))["statuses"] == {"partial": 1}
    assert (await runner.execute(plan, resume=True))["stages"]["audit"]["reused"]
    assert not list((plan.layout.root / "orchestration/hermes").glob("*.json"))
    assert runtime.count("driver") == 5
    assert runtime.count("player") == 5
    monkeypatch.setenv("TRAJECTORY_HERMES_TARGET_HOSTS", "different.test")
    changed = await runner.execute(plan, resume=True)
    assert changed["stages"]["preflight"]["findings"][0]["code"] == "runtime_changed"
    assert changed["stages"]["run"]["status"] == "not_run"


@pytest.mark.asyncio
async def test_missing_scope_and_worker_failure_stop_before_browser(runtime, monkeypatch):
    monkeypatch.delenv("TRAJECTORY_HERMES_TARGET_HOSTS")
    plan = planner.plan(config.load("collect"))
    result = await runner.execute(plan)
    assert result["stages"]["preflight"]["findings"][0]["code"] == "hermes_hosts_required"
    monkeypatch.setenv("TRAJECTORY_HERMES_TARGET_HOSTS", "video.test")
    monkeypatch.setattr(HermesRuntime, "_execute", AsyncMock(side_effect=RuntimeError("bad worker")))
    result = await runner.execute(plan, resume=True)
    assert result["stages"]["preflight"]["findings"][0]["code"] == "hermes_unavailable"
    assert runtime == []


@pytest.mark.asyncio
async def test_aggregator_injection(runtime):
    cfg = config.load("collect")
    cfg.stages[2].params["discovery_path"] = "aggregator"
    params = planner.plan(cfg).steps[2].params
    await collection.preflight(layout.OUTPUT, params)
    assert runtime == ["player", "aggregator", "driver"]
    async with collection._runtime(params, collection.LLMConfig.from_env()) as clients:
        orch = clients["make_orchestrator"](None, "星河")
        assert orch._hermes_target is orch._hermes_pilot
        assert orch._hermes_target is not None and orch._mode == "agent"
