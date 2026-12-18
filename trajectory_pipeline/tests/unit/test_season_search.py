import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from trajectory_pipeline.evaluation.trajectory_eval.native import evaluate_runs
from trajectory_pipeline.executor import orchestrator as orch
from trajectory_pipeline.executor.browser.page_driver import DriverError, DriverSessionError
from trajectory_pipeline.executor.steps import search
from trajectory_pipeline.native_traces import project_run, verified_assessment
from trajectory_pipeline.outcomerules import task_conclusion
from trajectory_pipeline.perception.base import Decision, LinkItem, Observation, Q
from trajectory_pipeline.tests.unit.test_hermes_player import URL, _trace

FIRST = "https://one.test/video/1"
SECOND = "https://two.test/video/2"
A = ("星河第一季", FIRST)
B = ("星河第二季", SECOND)


async def _collect(pages, *, budget=5, cap=4, prompt="星河全两季在线观看资源", reject=False):
    driver = SimpleNamespace(goto=AsyncMock(), extract=AsyncMock(return_value={}))
    pending = iter(pages)
    jobs = []

    async def observe(**kwargs):
        rows = next(pending)
        if isinstance(rows, BaseException):
            raise rows
        url = driver.goto.await_args.args[0]
        if isinstance(rows, str):
            return Observation(url if rows != "redirect" else "https://other.test", rows, rows)
        return Observation(url, "搜索结果", "星河", links=tuple(LinkItem(text=t, href=u) for t, u in rows))

    driver.observe = observe

    def decide(question, obs):
        if question == Q.CLASSIFY_SEARCH_LINKS:
            category = "article_post" if reject else "video_site"
            return Decision(question, True, 1.0, "分类", "rule",
                            payload={category: [{"url": link.href} for link in obs.links]})
        assert question == Q.PLAYER_OK
        return Decision(question, "reject" not in obs.url, 1.0, "正片", "rule")

    async def run(job):
        jobs.append(job)
        trace = json.loads(json.dumps(_trace()).replace(URL, job["url"]))
        for key in ("initial", "final"):
            trace["evidence"][key].update(page_title=f"《星河第{job['url'][-1]}季》第1集")
        trace.update(task_id=job["task_id"], title="星河", trajectory_id=f"node-{len(jobs)}",
                     tool_surface="hermes-player-1", tools=[dict(type="function", function=dict(name="player_step"))])
        for message in trace["messages"]:
            for call in message.get("tool_calls", []):
                call["type"] = "function"
        return trace

    runtime = SimpleNamespace(allowed_hosts={"one.test", "two.test"}, run=run)
    cfg = orch.RunConfig(executor_mode="agent", max_candidates=cap, max_per_host=1,
                         season_search_limit=budget)
    controller = orch.Orchestrator(driver, SimpleNamespace(decide=decide, name="rule"), cfg, hermes_target=runtime)
    result = await controller.run("T", "星河", user_prompt=prompt, provenance={"task_scope": "single_title"})
    return result, jobs, driver.goto.await_count


@pytest.mark.asyncio
async def test_incremental_search_and_coverage():
    result, jobs, calls = await _collect([[A], [
        ("星河第二季", FIRST + "#fragment"), ("星河第二季", "https://other.test/2"),
        ("星河第二季", "https://one.test/video/2"), ("星河第二季预告片", SECOND + "x"),
        ("星河第三季", SECOND + "y"), B,
    ]])
    assert result.succeeded and calls == 2
    assert [job["url"] for job in jobs] == [FIRST, SECOND]
    run = result.to_json()
    row, = run["ledger"]["season_searches"]
    assert row["query"] == "星河 第2季 在线观看" and row["status"] == "queued"
    assert all(row["filters"][k] for k in ("duplicate", "host_budget", "out_of_scope", "season_mismatch"))
    assert run["search_observation"]["links"][0]["href"] == FIRST
    assert run["steps"][row["step"]]["action"]["params"]["url"] == search.search_url(row["query"])
    assert run["candidates"][1]["origin"] == "season_search"
    assert task_conclusion(run).is_success
    assert evaluate_runs({"test": run}).model_metrics["native"]["runs"][0]["business_success"]
    run["steps"][row["step"]]["observation"]["links"] = []
    assert verified_assessment(project_run(run)[1]) is None
    assert not task_conclusion(run).is_success
    assert not evaluate_runs({"test": run}).model_metrics["native"]["runs"][0]["business_success"]


@pytest.mark.asyncio
async def test_try_second_result_without_repeating_query():
    bad = ("星河第一季", "https://one.test/reject/1")
    backup = ("星河第一季", "https://two.test/video/1")
    record, jobs, calls = await _collect([[], [bad, backup], []])
    assert [job["url"] for job in jobs] == [bad[1], backup[1]]
    assert calls == 3 and len(record.season_searches[0]["added"]) == 2
    run = record.to_json()
    assert run["ledger"]["season_delivery"]["missing"] == [2]
    assert verified_assessment(project_run(run)[1])["judge_answer"] is True


@pytest.mark.asyncio
async def test_empty_first_search_and_query_bound():
    record, jobs, calls = await _collect([[], [A], [B]])
    assert record.succeeded and calls == 3 and len(jobs) == 2
    record, jobs, calls = await _collect([[], [], [B]], prompt="星河全五季资源", budget=2)
    assert not record.succeeded and calls == 3 and len(jobs) == 1
    assert record.to_json()["ledger"]["season_delivery"]["missing"] == [1, 3, 4, 5]


@pytest.mark.asyncio
@pytest.mark.parametrize("kwargs", [{"budget": 0}, {"cap": 1}, {"prompt": "星河第一季"}])
async def test_no_extra_search(kwargs):
    record, jobs, calls = await _collect([[A]], **kwargs)
    assert not record.season_searches and calls == 1 and len(jobs) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("response", ["redirect", "百度安全验证", DriverError("offline"), TimeoutError()])
async def test_stop_after_search_failure(response):
    record, jobs, calls = await _collect([[A], response], prompt="星河全五季资源")
    assert calls == 2 and len(jobs) == 1
    assert record.to_json()["ledger"]["season_delivery"]["missing"] == [2, 3, 4, 5]
    assert record.season_searches[0]["status"] in {"captcha", "unexpected_search_page", "search_error"}


@pytest.mark.asyncio
async def test_driver_failure_propagates():
    with pytest.raises(DriverSessionError):
        await _collect([[A], DriverSessionError("offline")])


@pytest.mark.asyncio
async def test_classification_rejection_cannot_enqueue():
    record, jobs, calls = await _collect([[], [A], [B]], reject=True)
    assert not jobs and calls == 3 and not record.succeeded
    assert [s["status"] for s in record.season_searches] == ["filtered", "filtered"]
