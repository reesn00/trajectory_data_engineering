import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from trajectory_pipeline.evaluation.trajectory_eval.acceptance import summarize
from trajectory_pipeline.evaluation.trajectory_eval.native import evaluate_runs
from trajectory_pipeline.executor import orchestrator as orch
from trajectory_pipeline.executor.hermes_routes import HermesRoutes
from trajectory_pipeline.executor.steps.search import Candidate
from trajectory_pipeline.executor.steps.visit import VisitResult
from trajectory_pipeline.executor.task_events import TaskEvents
from trajectory_pipeline.native_traces import project_run, rejection
from trajectory_pipeline.perception.base import Decision, Observation, Q
from trajectory_pipeline.tests.unit.test_hermes_initialization import _empty
from trajectory_pipeline.tests.unit.test_hermes_preview import _qq
from trajectory_pipeline.tests.unit.test_hermes_recovery import _call
from trajectory_pipeline.tests.unit.test_hermes_player import PAGE, URL, _trace


FIRST = "https://first.test/movie"
SECOND = "https://second.test/movie"
HOSTS = {"first.test", "second.test", "video.test"}


def _candidates(*urls):
    return [Candidate(url, "星河", i) for i, url in enumerate(urls, 1)]


def _failure(options, choice=2, error="player_not_mounted"):
    trace = _trace()
    trace["messages"][3]["content"] = json.dumps(dict(
        verified=False, decision=dict(stop=True, options=[], reason=error, alternatives=options)))
    trace["messages"][4:] = [dict(role="assistant", content=json.dumps(
        dict(reached=False, why="播放器加载失败", next_candidate=choice)))]
    trace["meta"].update(status="completed", calls=[["inspect", "error"]])
    trace["evidence"] = dict(initial=dict(PAGE, url=FIRST, video_tag_count=0), error=error)
    return trace


@pytest.mark.parametrize("guard", [False, True])
def test_only_recoverable_terminal_exposes_candidates(monkeypatch, guard):
    session, _ = _qq(monkeypatch)
    session.steps = 0
    options = [dict(id=1, host="video.test", text="星河", rank=2)]
    session.job["alternatives"] = options
    pages = [_empty() for _ in range(6)] + [_empty(2) for _ in range(6)]
    if guard:
        pages[0]["body_text"] = "开通会员后观看正片 VIP专享"
    session._eval = Mock(side_effect=pages)
    decision = _call(session, "inspect")["decision"]
    assert session.closed and decision["stop"] and not decision["options"]
    if guard:
        assert session.evidence["error"] == "paywall" and "alternatives" not in decision
    else:
        assert decision["reason"] == "player_not_mounted" and decision["alternatives"] == options


@pytest.mark.parametrize("choice", [False, True, 0, -1, 3, "2", URL, None, [2]])
def test_untrusted_selection_keeps_discovery_order(choice):
    candidates = _candidates(FIRST, SECOND, URL)
    routes = HermesRoutes(candidates, HOSTS, 3, 1)
    options = routes.options(0, {})
    result = VisitResult(candidate=candidates[0], hermes_trace=_failure(options, choice))
    routes.advance(0, result, options, {})
    assert routes.queue == candidates
    assert result.hermes_trace["meta"]["recovery"]["strategy"] == "original_order"


@pytest.mark.parametrize("choice,counts,reason", [
    (3, {}, "not_offered"), (2, {"video.test": 1}, "unavailable"), (2, {}, "accepted"),
])
def test_log_candidate_admission(tmp_path, choice, counts, reason):
    candidates = _candidates(FIRST, SECOND, URL)
    routes = HermesRoutes(candidates, HOSTS, 3, 1)
    options = routes.options(0, {})
    result = VisitResult(candidate=candidates[0], hermes_trace=_failure(options, choice))
    journal = TaskEvents(tmp_path, batch_id="b", task_id="t", run_id="r", trajectory_id="id")
    with journal.capture("播放星河", "星河", {}):
        routes.advance(0, result, options, counts)
    _, decision = map(json.loads, journal.path.read_bytes().splitlines())
    assert decision["kind"] == "guardrail" and decision["name"] == "next_candidate"
    assert decision["result"]["choice"] == choice and decision["result"]["reason"] == reason
    assert routes.queue[1].url == (URL if reason == "accepted" else SECOND)


@pytest.mark.parametrize("cause", ["paywall", "captcha", "timeout", "pair", "changed", "budget"])
def test_no_switch_on_guard_or_invalid_evidence(cause):
    candidates = _candidates(FIRST, SECOND, URL)
    routes = HermesRoutes(candidates, HOSTS, 3, 1)
    options = routes.options(0, {})
    trace = _failure(options)
    if cause == "pair":
        trace["messages"][3]["tool_call_id"] = "wrong"
    elif cause == "changed":
        trace["messages"][3]["content"] = "{}"
    elif cause == "timeout":
        trace["meta"]["status"] = cause
    elif cause != "budget":
        trace["evidence"]["error"] = cause
    result = VisitResult(candidate=candidates[0], hermes_trace=trace)
    routes.advance(0, result, options, {"video.test": 1} if cause == "budget" else {})
    assert routes.queue == candidates


def test_multiple_switches_do_not_return_to_attempted_urls():
    candidates = _candidates(FIRST, SECOND, URL, SECOND + "/alt")
    routes = HermesRoutes(candidates, HOSTS, 4, 0)
    for index, choice in [(0, 3), (1, 3)]:
        options = routes.options(index, {})
        result = VisitResult(candidate=routes.queue[index], hermes_trace=_failure(options, choice))
        routes.advance(index, result, options, {})
    assert [c.url for c in routes.queue] == [FIRST, SECOND + "/alt", URL, SECOND]
    assert routes.options(3, {}) == []


def test_limit_duplicates_hosts_and_redirect():
    routes = HermesRoutes(_candidates(FIRST, FIRST + "#top", FIRST + "/part",
                                     "https://other.test/movie", SECOND, URL, URL + "?other"),
                          HOSTS, 6, 1)
    assert [c.url for c in routes.queue] == [FIRST, FIRST + "/part", SECOND, URL]
    options = routes.options(0, {})
    assert [o["host"] for o in options] == ["second.test", "video.test"]
    result = VisitResult(candidate=routes.queue[0], landed_url=SECOND, hermes_trace=_failure(options, 3))
    routes.advance(0, result, options, {"second.test": 1})
    assert [c.url for c in routes.queue] == [FIRST, URL, FIRST + "/part"]


@pytest.mark.asyncio
async def test_agent_switch_then_independent_success(monkeypatch):
    candidates = _candidates(FIRST, SECOND, URL)
    driver = SimpleNamespace(goto=AsyncMock(), observe=AsyncMock(return_value=Observation(
        url="https://search.test", page_title="星河", body_text="星河")))
    monkeypatch.setattr(orch.search_step, "extract_candidates", lambda *a, **kw: candidates)
    perceptor = Mock()
    perceptor.decide.return_value = Decision(Q.PLAYER_OK, True, 1.0, "播放", "rule")
    jobs = []

    async def run(job):
        jobs.append(job)
        trace = _failure(job["alternatives"]) if job["url"] == FIRST else _trace()
        trace.update(task_id=job["task_id"], title=job["title"], trajectory_id=f"node-{len(jobs)}",
                     tool_surface="hermes-player-1", tools=[dict(type="function", function=dict(name="player_step"))])
        for message in trace["messages"]:
            for call in message.get("tool_calls", []):
                call["type"] = "function"
        return trace

    runtime = SimpleNamespace(allowed_hosts=HOSTS, run=run)
    cfg = orch.RunConfig(executor_mode="agent", stop_after_success=1, max_candidates=3, max_per_host=1)
    controller = orch.Orchestrator(driver, perceptor, cfg, hermes_target=runtime)
    monkeypatch.setattr(controller, "_classify_candidates", lambda record, ledger: candidates)
    record = await controller.run("T001", "星河")
    assert [j["url"] for j in jobs] == [FIRST, URL]
    assert [v.success for v in record.visits] == [False, True]
    assert [c.url for c in record.candidates] == [FIRST, SECOND, URL]
    assert record.ledger.outcomes[0].branch == "unresolved"
    failure = record.to_json()["visits"][0]["hermes_trace"]
    assert failure["meta"]["recovery"]["next_url"] == URL
    assert failure["evidence"]["error"] == "player_not_mounted"
    assert len(jobs[1]["alternatives"]) == 1
    failed, passed = project_run(record.to_json())
    assert rejection(failed) == "visit_rejected"
    assert rejection(passed) is None
    report = evaluate_runs({"sample": record.to_json()})
    summary = summarize({"problems": [], "started": 1}, report, [failed, passed])
    assert summary["targets"][0]["recovery"]["verified_after_switch"]
    assert summary["training"] == summary["rejected"] == 1
    assert "rejected_nodes" in summary["problems"]
    failed["meta"]["recovery"]["next_url"] = SECOND
    summary = summarize({"problems": [], "started": 1}, report, [failed, passed])
    assert summary["targets"][0]["recovery"]["switched"] is False
    assert summary["targets"][0]["recovery"]["verified_after_switch"] is False
