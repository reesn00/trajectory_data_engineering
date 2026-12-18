import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from trajectory_pipeline.evaluation.trajectory_eval.agent_baseline import baseline
from trajectory_pipeline.executor import orchestrator as orch
from trajectory_pipeline.executor.hermes_routes import HermesRoutes, select_entries
from trajectory_pipeline.executor.steps.search import Candidate, extract_candidates
from trajectory_pipeline.executor.steps.visit import VisitResult
from trajectory_pipeline.perception.base import Decision, LinkItem, Observation, Q
from trajectory_pipeline.tests.unit.test_hermes_access import _terminal
from trajectory_pipeline.tests.unit.test_hermes_player import PAGE, URL, _trace
from trajectory_pipeline.tests.unit.test_hermes_routes import FIRST, HOSTS, SECOND, _failure


def _page():
    return Observation(url="https://www.bing.com/search", page_title="星河", body_text="星河",
                       links=tuple(LinkItem(text, url) for text, url in [
                           ("星河", "https://outside.test/movie"),
                           ("星河 预告", FIRST + "/trailer"),
                           ("星河", FIRST),
                           ("星河 会员专享", SECOND),
                           ("星河", URL),
                       ]))


def test_edition_and_season_preserve_original_entry():
    entries = [Candidate(FIRST, "功夫熊猫原版-电影", 1), Candidate(FIRST + "/tv", "功夫熊猫 第一季", 2)]
    assert select_entries(entries, HOSTS, "功夫熊猫", 1, {}) == entries[:1]
    entries = [Candidate("https://first.test/so/q_1", "星河第一季", 1),
               Candidate(FIRST, "星河第一季", 2), Candidate(FIRST + "/tv", "星河", 3)]
    assert select_entries(entries, HOSTS, "星河", 1, {}) == entries[1:2]


def test_late_allowed_entry_and_same_host_replacement():
    obs = _page()
    original = extract_candidates(obs, engine="bing", limit=2)
    assert [c.host for c in original] == ["outside.test", "first.test"]
    entries = extract_candidates(obs, engine="bing", limit=len(obs.links), defer_host_dedup=True)
    stats = {}
    kept = select_entries(entries, HOSTS, "星河", 2, stats)
    assert [(c.url, c.rank) for c in kept] == [(FIRST, 3), (URL, 5)]
    assert stats == dict(hermes_out_of_scope=1, duplicate_host=1, hermes_replaced_entry=1, over_limit=1)


@pytest.mark.parametrize("label,risk", [("仅限客户端", "environment"), ("免费试看", "payment")])
def test_risk_hints_never_remove_candidates(label, risk):
    items = [Candidate(FIRST, "星河", 1), Candidate(SECOND, "星河 " + label, 2), Candidate(URL, "星河", 3)]
    routes = HermesRoutes(items, HOSTS, 3, 1)
    menu = routes.options(0, {}, "星河")
    assert [m["id"] for m in menu] == [2, 1]
    assert menu[-1]["risk_hints"] == [risk]
    assert routes.queue == items
    assert routes.options(0, {"video.test": 1}, "星河") == menu[1:]


@pytest.mark.parametrize("branch", ["", "unresolved", "login_required", "broken"])
def test_unconfirmed_paywall_preserves_queue(branch):
    items = [Candidate(FIRST, "星河", 1), Candidate(SECOND, "星河 免费试看", 2), Candidate(URL, "星河", 3)]
    routes = HermesRoutes(items, HOSTS, 3, 1)
    menu = routes.options(0, {}, "星河")
    result = VisitResult(candidate=items[0], hermes_trace=_failure(menu, error="paywall"))
    routes.advance(0, result, menu, {}, confirmed_branch=branch)
    assert routes.queue == items


@pytest.mark.asyncio
@pytest.mark.parametrize("blocked", [False, True])
async def test_discovery_and_cross_order_recovery(monkeypatch, tmp_path, blocked):
    obs = _page()
    driver = SimpleNamespace(goto=AsyncMock(), observe=AsyncMock(return_value=obs))
    perceptor = Mock()
    perceptor.name = "rule"
    perceptor.decide.return_value = Decision(Q.PLAYER_OK, True, 1.0, "播放", "rule")
    jobs = []

    async def run(job):
        jobs.append(job)
        if job["url"] == FIRST:
            menu = job["alternatives"]
            assert [m["id"] for m in menu] == [2, 1]
            if blocked:
                trace = _terminal(dict(PAGE, body_text="开通会员后观看正片 VIP专享",
                                       video_tag_count=0, iframe_count=0, elements_total=0))
                trace = json.loads(json.dumps(trace).replace(URL, FIRST))
            else:
                trace = _failure(menu, menu[0]["id"])
        else:
            trace = _trace()
        trace.update(task_id=job["task_id"], title=job["title"], trajectory_id=f"node-{len(jobs)}",
                     tool_surface="hermes-player-1", tools=[dict(type="function", function=dict(name="player_step"))])
        for message in trace["messages"]:
            for call in message.get("tool_calls", []):
                call["type"] = "function"
        return trace

    runtime = SimpleNamespace(allowed_hosts=HOSTS, run=run)
    cfg = orch.RunConfig(engine="bing", executor_mode="agent", stop_after_success=1,
                         max_candidates=3, max_per_host=1)
    controller = orch.Orchestrator(driver, perceptor, cfg, hermes_target=runtime)
    monkeypatch.setattr(controller, "_result_titles", AsyncMock(return_value=({}, "test")))
    monkeypatch.setattr(controller, "_classify_candidates", lambda record, ledger: record.candidates)
    record = await controller.run("T001", "星河")
    assert [c.url for c in record.candidates] == [FIRST, SECOND, URL]
    assert [j["url"] for j in jobs] == [FIRST, URL]
    assert [v.success for v in record.visits] == [False, True]
    data = record.to_json()
    route = data["visits"][0]["hermes_trace"]["meta"]["recovery"]
    assert route["strategy"] == ("controller" if blocked else "agent")
    path = tmp_path / "T001__12345678.json"
    path.write_text(json.dumps(dict(data, run_id="12345678")), encoding="utf8")
    metrics = baseline(tmp_path)["history"]
    assert metrics["controller_recovered"]["n"] == int(blocked)
    assert metrics["nonfirst_recovered"]["n"] == int(not blocked)
    assert metrics["menu_changed"]["n"] == int(not blocked)
