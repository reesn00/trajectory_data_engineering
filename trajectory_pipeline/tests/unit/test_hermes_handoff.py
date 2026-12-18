import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from trajectory_pipeline.executor import hermes_player as player
from trajectory_pipeline.executor import orchestrator as orch
from trajectory_pipeline.executor.hermes_routes import HermesRoutes, candidate_conflict
from trajectory_pipeline.executor.steps.search import Candidate
from trajectory_pipeline.executor.steps.visit import VisitResult
from trajectory_pipeline.perception.base import Decision, LinkItem, Observation, Q
from trajectory_pipeline.tests.unit.test_hermes_player import URL, _session, _trace
from trajectory_pipeline.tests.unit.test_hermes_recovery import _call, _snapshot

PARENT = "https://first.test/search?q=title"
HOSTS = {"first.test", "video.test"}
LINK = f'- link "星河第5季" [e11]:\n  - /url: {URL}'
PAGE = dict(url=PARENT, page_title="搜索结果", body_text="星河", video_tag_count=0)


def _player(snapshot=LINK, urls=(URL,), doc=1):
    session = _session()
    session.job.update(hosts=list(HOSTS), url=PARENT, discover=True)
    session.last = None
    session.steps = 0
    session.evidence.clear()
    _snapshot(session, snapshot)

    def evaluate(expression):
        if expression == player._HANDOFF:
            return dict(url=PARENT, document_id=doc, anchors=[[u, "星河第5季"] for u in urls])
        assert expression == player._PAGE
        return dict(PAGE, document_id=1)

    session._eval = evaluate
    return session


def _handoff():
    session = _player()
    receipt = _call(session, "inspect")
    assert session.closed and receipt["external_refs"] == ["e11"]
    assert receipt["decision"]["reason"] == "external_results"
    session.browser.browser_click.assert_not_called()
    trace = _trace()
    trace.update(title="星河", evidence=session.evidence)
    trace["messages"][3]["content"] = json.dumps(receipt)
    trace["messages"][4:] = [dict(role="assistant", content='{"reached":false,"why":"移交"}')]
    trace["meta"].update(status="completed", entry_url=PARENT, calls=[["inspect", "ok"]])
    return trace


@pytest.mark.parametrize("suffix", ["第5季", "第五季", "第1季第12集", "第十集", "原版"])
def test_consistent_titles(suffix):
    text = "星河" + suffix
    assert not candidate_conflict("星河", text)
    assert not player.wrong_content("星河", text, text)
    session = _session()
    assert session._action_for((f'- link "{text}" [e2]', '- /url: /watch')) == "click"
    for bad in ("星河女足", text + "讲解", text + "预告片"):
        assert candidate_conflict("星河", bad)
        assert player.wrong_content("星河", text, bad)


@pytest.mark.parametrize("href", ["javascript:alert(1)", "/movie", "https://a@video.test/movie",
                                  "https://video.test:9000/watch", "https://video.test/search?q=1",
                                  "https://video.test/", "https://video.test\\@first.test/watch"])
def test_invalid_destinations(href):
    assert not player.external_links(LINK.replace(URL, href), PARENT, "星河")


def test_snapshot_binding_and_no_direct_click():
    assert not player.external_links(LINK + "\n" + LINK, PARENT, "星河")
    for text in ["星河讲解", "开通会员 星河", "星河女足", "星河 预告", "其他电影"]:
        assert not player.external_links(LINK.replace("星河第5季", text), PARENT, "星河")
    session = _player(urls=[])
    assert not _call(session, "inspect").get("external_refs")
    assert _call(session, "click", ref="e11").get("error")
    session.browser.browser_click.assert_not_called()
    moved = _player(doc=2)
    assert _call(moved, "inspect")["decision"]["reason"] == "观察期间发生跳转"
    assert "handoff" not in moved.evidence


@pytest.mark.parametrize("case", ["host_budget", "out_of_scope", "task_budget", "duplicate",
                                  "unpaired", "forged_url", "timeout", "recursive", "changed_ref"])
def test_controller_revalidates(case):
    trace = _handoff()
    hosts = HOSTS if case != "out_of_scope" else {"first.test"}
    parent = Candidate(PARENT, "星河", 1, origin="hermes_search" if case == "recursive" else "search")
    entries = [parent]
    if case == "duplicate":
        entries.append(Candidate(URL + "#part", "星河", 2))
    if case == "unpaired":
        trace["messages"][3]["tool_call_id"] = "other"
    if case == "forged_url":
        trace["evidence"]["handoff"][0]["url"] = URL + "/forged"
    if case == "timeout":
        trace["meta"]["status"] = "timeout"
    if case == "changed_ref":
        trace["messages"][3]["content"] = trace["messages"][3]["content"].replace("[e11]", "[e12]")
    routes = HermesRoutes(entries, hosts, 1 if case == "task_budget" else 3, 1)
    result = VisitResult(candidate=parent, landed_url=PARENT, hermes_trace=trace)
    routes.discover(result, "星河", {"video.test": int(case == "host_budget")}, entries, 6)
    assert len(routes.queue) == len(entries) == (2 if case == "duplicate" else 1)
    if case != "recursive":
        reason = "invalid_evidence" if case in ("unpaired", "forged_url", "timeout", "changed_ref") else case
        assert trace["meta"]["discovery"][0]["status"] == reason


@pytest.mark.asyncio
async def test_authorized_handoff_runs_independent_target(monkeypatch):
    obs = Observation(url="https://www.bing.com/search", page_title="星河", body_text="星河",
                      links=(LinkItem("星河", PARENT),))
    driver = SimpleNamespace(goto=AsyncMock(), observe=AsyncMock(return_value=obs))
    perceptor = Mock()
    perceptor.name = "rule"
    perceptor.decide.return_value = Decision(Q.PLAYER_OK, True, 1.0, "播放", "rule")
    jobs = []

    async def run(job):
        jobs.append(job)
        return _handoff() if job["url"] == PARENT else _trace()

    runtime = SimpleNamespace(allowed_hosts=HOSTS, run=run)
    cfg = orch.RunConfig(engine="bing", executor_mode="agent", stop_after_success=1,
                         max_candidates=2, max_per_host=1)
    controller = orch.Orchestrator(driver, perceptor, cfg, hermes_target=runtime)
    monkeypatch.setattr(controller, "_result_titles", AsyncMock(return_value=({}, "test")))
    monkeypatch.setattr(controller, "_classify_candidates", lambda record, ledger: record.candidates)
    record = await controller.run("T001", "星河")
    assert [(j["url"], j["discover"]) for j in jobs] == [(PARENT, True), (URL, False)]
    assert [v.success for v in record.visits] == [False, True]
    candidate = record.to_json()["candidates"][1]
    assert candidate["parent"] == PARENT and candidate["origin"] == "hermes_search"
