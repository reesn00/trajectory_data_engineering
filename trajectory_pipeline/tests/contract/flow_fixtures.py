"""Exercise collection through Scout delivery with local fixtures at the browser and model boundaries."""
import json
from contextlib import asynccontextmanager

import pytest

from trajectory_pipeline import collection
from trajectory_pipeline.executor.actions import goto
from trajectory_pipeline.executor.branches import RunLedger
from trajectory_pipeline.executor.orchestrator import RunRecord
from trajectory_pipeline.orchestration import config, layout, planner, runner
from trajectory_pipeline.perception.base import Observation
from trajectory_pipeline.refine import refiner


@pytest.fixture
def flow(tmp_path, monkeypatch):
    monkeypatch.setattr(layout, "OUTPUT", tmp_path)
    monkeypatch.setenv("TRAJECTORY_LLM_BASE_URL", "http://127.0.0.1:1/v1")
    monkeypatch.setenv("TRAJECTORY_LLM_MODEL", "offline")
    monkeypatch.setattr(collection.LLMConfig, "escalate_from_env", lambda **kw: None)
    monkeypatch.setattr(collection, "probe", lambda cfg: {"data": [{"id": "offline"}]})
    calls = []

    @asynccontextmanager
    async def driver(kind, shared=None):
        calls.append("open")
        try:
            yield object()
        finally:
            calls.append("close")

    class BrowserTask:
        def __init__(self, driver, perceptor, cfg, **kwargs):
            assert cfg.max_candidates == 20 and cfg.agent_max_steps == 22
            assert cfg.executor_mode == "scripted" and kwargs["hermes_target"] is None

        async def run(self, task_id, title, **kwargs):
            calls.append(task_id)
            ledger = RunLedger(task_id=task_id)
            ledger.record("https://example.test/movie", "subscription_wall", "需要订阅",
                          reached=True)
            record = RunRecord(task_id=task_id, title=title, query=kwargs["search_query"],
                               search_url="https://example.test", driver="camofox",
                               user_prompt=kwargs["user_prompt"], provenance=kwargs["provenance"],
                               ledger=ledger)
            record.search_obs = Observation(record.search_url, "搜索", "需要订阅")
            record.steps.settle(record.steps.act(goto(record.search_url)), record.search_obs)
            return record

    monkeypatch.setattr(collection, "_driver", driver)
    monkeypatch.setattr(collection, "Orchestrator", BrowserTask)
    cfg = config.load("collect")
    cfg.stages[2].params["executor_mode"] = "scripted"
    return cfg, calls


def read(path):
    return json.loads(path.read_text("utf-8"))


@pytest.fixture
def build(flow, monkeypatch):
    cfg, calls = flow

    def refine(*args, **kwargs):
        calls.append("refine")
        return refiner.RefineOutcome("llm", lines=("需要订阅",), call={"chunks": 1})

    monkeypatch.setattr(refiner, "refine_body", refine)
    return planner.plan(config.load("scripted_build")), calls


def approve(plan):
    path = plan.layout.members("review_record")
    sheet = read(path)
    for row in sheet["items"]:
        row.update(reviewer="fixture", reviewed_at="2026-12-15T09:30:00+08:00",
                   verdict="approved", evidence_ref="/outcomes/0/evidence")
    path.write_text(json.dumps(sheet), "utf-8")
    return sheet


@pytest.fixture
def delivery(build, monkeypatch):
    from trajectory_pipeline.evaluation import service
    from trajectory_pipeline.evaluation.scout import io
    from trajectory_pipeline.evaluation.scorers.code_scorer import D2Verdict

    _, calls = build

    def judge(unit, *, llm_client):
        calls.append("judge")
        return D2Verdict(2, "scored")

    monkeypatch.setitem(service.SCORERS, "d2", judge)
    monkeypatch.setitem(io._SCORERS, "d2", judge)
    return planner.plan(config.load("scripted_delivery")), calls


async def deliver(plan):
    result = await runner.execute(plan)
    assert result["stages"]["evidence_review"]["status"] == "paused"
    approve(plan)
    return await runner.execute(plan, resume=True)
