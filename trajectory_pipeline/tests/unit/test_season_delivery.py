import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from trajectory_pipeline.evaluation.trajectory_eval.native import evaluate_runs
from trajectory_pipeline.executor import orchestrator as orch
from trajectory_pipeline.executor.hermes_routes import select_entries
from trajectory_pipeline.executor.steps.search import Candidate
from trajectory_pipeline.native_traces import project_run, rejection
from trajectory_pipeline.outcomerules import task_conclusion
from trajectory_pipeline.outcomerules.seasons import season_number, season_targets
from trajectory_pipeline.perception.base import Decision, Observation, Q
from trajectory_pipeline.tests.unit.test_hermes_player import URL, _trace


@pytest.mark.parametrize("text,expected", [
    ("找《星河》全五季在线观看资源", (1, 2, 3, 4, 5)), ("第十季至第十二季", (10, 11, 12)),
    ("第2-4季", (2, 3, 4)), ("不需要全五季", ()), ("全季", ()), ("全集", ()),
    ("第3季到第1季", ()), ("全0季", ()), ("全二季和全三季", ()),
])
def test_targets(text, expected):
    assert season_targets(text) == expected


@pytest.mark.parametrize("text", ["星河全五季", "星河第1季至第5季", "星河外传第一季", "其他剧第一季", "星河第一季 第二季"])
def test_ambiguous_page(text):
    assert season_number("星河", text) is None


@pytest.mark.parametrize("per_host,expected", [(0, [1, 3]), (1, [1, 4])])
def test_distinct_targets_before_cap(per_host, expected):
    candidates = [
        Candidate("https://a.test/1", "星河第一季", 1),
        Candidate("https://b.test/1", "星河第一季", 2),
        Candidate("https://a.test/2", "星河第二季", 3),
        Candidate("https://c.test/2", "星河第二季", 4),
        Candidate("https://denied.test/3", "星河第三季", 5),
    ]
    stats = {}
    chosen = select_entries(candidates, {"a.test", "b.test", "c.test"}, "星河", 2, stats,
                            seasons=(1, 2, 3), per_host=per_host)
    assert [c.rank for c in chosen] == expected
    assert stats["hermes_out_of_scope"] == 1


async def _run(monkeypatch, prompt="找星河全两季在线观看资源", actual=(1, 1, 2), answers=(True, True, True),
               limit=3, minimum=1):
    candidates = [Candidate(f"https://s{i}.test/video", f"星河第{n}季", i + 1)
                  for i, n in enumerate((1, 1, 2))]
    driver = SimpleNamespace(goto=AsyncMock(), observe=AsyncMock(return_value=Observation(
        url="https://search.test", page_title="星河", body_text="星河")))
    monkeypatch.setattr(orch.search_step, "extract_candidates", lambda *a, **kw: candidates)
    perceptor = Mock()
    perceptor.decide.side_effect = [Decision(Q.PLAYER_OK, a, 1.0, "播放", "rule") for a in answers]
    jobs = []

    async def run(job):
        jobs.append(job)
        index = [c.url for c in candidates].index(job["url"])
        trace = json.loads(json.dumps(_trace()).replace(URL, job["url"]))
        for key in ("initial", "final"):
            trace["evidence"][key].update(page_title=f"《星河第{actual[index]}季》第1集")
        trace.update(task_id=job["task_id"], title=job["title"], trajectory_id=f"node-{index}",
                     tool_surface="hermes-player-1", tools=[dict(type="function", function=dict(name="player_step"))])
        for message in trace["messages"]:
            for call in message.get("tool_calls", []):
                call["type"] = "function"
        return trace

    runtime = SimpleNamespace(allowed_hosts={c.host for c in candidates}, run=run)
    cfg = orch.RunConfig(executor_mode="agent", stop_after_success=1, max_candidates=limit, max_per_host=1)
    controller = orch.Orchestrator(driver, perceptor, cfg, hermes_target=runtime)
    monkeypatch.setattr(controller, "_classify_candidates", lambda record, ledger: record.candidates)
    record = await controller.run("T", "星河", user_prompt=prompt,
                                  provenance={"task_scope": "single_title", "output_contract": {"min_urls": minimum}})
    return record, jobs


def _metrics(run):
    return evaluate_runs({"test.json": run}).model_metrics["native"]["runs"][0]


@pytest.mark.asyncio
async def test_cross_site_completion(monkeypatch):
    record, jobs = await _run(monkeypatch, minimum=2)
    assert record.succeeded and len(jobs) == 2
    assert all(j["minimum"] == 1 for j in jobs)
    assert "第1季" in jobs[0]["goal"] and "第2季" in jobs[1]["goal"]
    run = record.to_json()
    summary = run["ledger"]["season_delivery"]
    assert summary["complete"] and not summary["missing"]
    assert [s["trajectory_id"] for s in summary["sources"]] == ["node-0", "node-2"]
    assert not any(v["success"] for v in run["visits"])
    assert all(rejection(node) for node in project_run(run))
    assert task_conclusion(run).is_success
    assert len(task_conclusion(run).outcome["report"]["selected"]) == 2
    assert not task_conclusion(run, exclude=[0]).is_success
    metrics = _metrics(run)
    assert metrics["business_success"] and not metrics["training"]
    for field in ("url", "season", "trajectory_id"):
        invalid = dict(run, ledger=deepcopy(run["ledger"]))
        invalid["ledger"]["season_delivery"]["sources"][0][field] = "forged"
        assert not task_conclusion(invalid).is_success
        assert not _metrics(invalid)["business_success"]
    run["visits"][0]["hermes_trace"]["evidence"]["second"]["media"][0]["currentTime"] = 1
    assert not task_conclusion(run).is_success
    assert not _metrics(run)["business_success"]


@pytest.mark.asyncio
@pytest.mark.parametrize("kwargs,missing", [
    ({"actual": (1, 1, 1)}, [2]), ({"limit": 1}, [2]),
    ({"answers": (True, False, True)}, [2]), ({"prompt": "找星河全五季在线观看资源"}, [3, 4, 5]),
    ({"prompt": "星河全两季免费资源"}, []), ({"minimum": 3}, []),
])
async def test_insufficient_delivery(monkeypatch, kwargs, missing):
    record, jobs = await _run(monkeypatch, **kwargs)
    assert not record.succeeded
    assert len(jobs) <= kwargs.get("limit", 3)
    run = record.to_json()
    assert run["ledger"]["season_delivery"]["missing"] == missing
    assert not task_conclusion(run).is_success
    assert not _metrics(run)["business_success"]
