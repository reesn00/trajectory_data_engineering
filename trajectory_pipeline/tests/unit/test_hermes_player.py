import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from trajectory_pipeline.executor.branches import RunLedger
from trajectory_pipeline.executor.hermes_player import PlayerSession, playback_progress
from trajectory_pipeline.executor.orchestrator import Orchestrator, RunConfig, RunRecord
from trajectory_pipeline.executor.steps.search import Candidate
from trajectory_pipeline.perception.base import Decision, Q

URL = "https://video.test/movie"
PAGE = dict(url=URL, page_title="星河", body_text="星河正片", video_tag_count=1)


def _sample(t, **extra):
    video = dict(tag="video", currentTime=t, readyState=4, paused=False, ended=False,
                 errorCode=0, videoWidth=256, videoHeight=144)
    video.update(extra)
    return {"count": 1, "media": [video]}


def _trace():
    messages = [{"role": "system", "content": "规则"}, {"role": "user", "content": "播放"}]
    calls = []
    for name in ("inspect", "verify"):
        call = {"id": name, "function": {
            "name": "player_step", "arguments": json.dumps({"action": name}),
        }}
        messages.append({"role": "assistant", "tool_calls": [call]})
        messages.append({"role": "tool", "tool_call_id": name, "content": json.dumps(
            {"url": URL, "verified": name == "verify"})})
        calls.append([name, "ok"])
    messages.append({"role": "assistant", "content": json.dumps(
        {"reached": True, "why": "播放", "selected": [{"url": URL, "why": "已播放"}]})})
    return {
        "messages": messages, "meta": {"calls": calls}, "llm_calls": [{"model": "test"}],
        "evidence": {"initial": PAGE, "final": PAGE, "first": _sample(1), "second": _sample(3)},
    }


async def _visit(trace, answer=True, counts=None, timeout=10):
    perceptor = Mock()
    perceptor.decide.return_value = Decision(Q.PLAYER_OK, answer, 1.0, "证据", "rule")
    pilot = SimpleNamespace(allowed_hosts={"video.test"}, run=AsyncMock(return_value=trace))
    if trace is None:
        async def wait(job):
            await asyncio.sleep(5)
        pilot.run.side_effect = wait
    config = RunConfig(executor_mode="agent", per_site_timeout_s=timeout)
    orch = Orchestrator(None, perceptor, config, hermes_target=pilot)
    ledger = RunLedger(task_id="t")
    record = RunRecord("t", "星河", "星河", URL, driver="camofox", ledger=ledger)
    result = await orch._visit_guarded(Candidate(URL, "星河", 1), ledger, record,
                                       title="星河", host_counts=counts, max_per_host=1)
    record.visits.append(result)
    return result, record, perceptor, pilot


@pytest.mark.asyncio
async def test_player_acceptance():
    result, record, perceptor, _ = await _visit(_trace())
    assert result.success
    perceptor.decide.assert_called_once_with(Q.PLAYER_OK, result.player_obs)
    assert record.llm_calls[0]["caller"] == "hermes_player"
    assert record.to_json()["visits"][0]["hermes_trace"]["evidence"]["second"] == _sample(3)


@pytest.mark.asyncio
@pytest.mark.parametrize("cause", [
    "absent", "stalled", "forged", "why", "selected_why", "receipt", "host", "give_up",
])
async def test_no_unverified_success(cause):
    trace = _trace()
    if cause == "absent":
        del trace["evidence"]["second"]
    if cause == "stalled":
        trace["evidence"]["second"] = _sample(1)
    if cause == "forged":
        last = trace["messages"][-1]
        last["content"] = last["content"].replace(URL, "https://other.test/")
    if cause in {"why", "selected_why"}:
        last = trace["messages"][-1]
        report = json.loads(last["content"])
        row = report if cause == "why" else report["selected"][0]
        row["why"] = "https://other.test/"
        last["content"] = json.dumps(report)
    if cause == "receipt":
        trace["messages"][-2]["tool_call_id"] = "forged"
    if cause == "host":
        trace["evidence"]["final"] = dict(PAGE, url="https://other.test/")
    if cause == "give_up":
        trace["messages"][-1]["content"] = '{"reached":false}'
    result, record, perceptor, _ = await _visit(trace)
    assert not result.success
    perceptor.decide.assert_not_called()
    assert record.ledger.outcomes[0].branch == "unresolved"
    assert record.gatekeeper_events


@pytest.mark.asyncio
async def test_player_decision_stays_with_perceptor():
    result, record, _, _ = await _visit(_trace(), answer=None)
    assert not result.success
    assert record.ledger.outcomes[0].branch == "player_unverified"


@pytest.mark.asyncio
async def test_host_budget():
    result, _, _, pilot = await _visit(_trace(), counts={"video.test": 1})
    assert result.skipped_reason
    pilot.run.assert_not_awaited()


@pytest.mark.asyncio
async def test_timeout():
    result, record, _, _ = await _visit(None, timeout=0.02)
    assert not result.success
    assert record.ledger.outcomes[0].exit_stage == "orchestrator.timeout"


@pytest.mark.parametrize("extra", [dict(paused=True), dict(tag="audio"), dict(errorCode=3),
                                   dict(ended=True), dict(videoWidth=0), dict(readyState=1)])
def test_media_guard(extra):
    assert not playback_progress(_sample(1), _sample(3, **extra))


def _session():
    session = PlayerSession(dict(hosts=["video.test"], excluded=[], title="星河", steps=4, url=URL), "id")
    browser = session.browser = Mock()
    browser.client.get_session.return_value = {"tab_id": "tab"}
    browser.browser_navigate.return_value = '{"success":true}'
    browser.browser_console.return_value = json.dumps({"success": True, "result": dict(PAGE, document_id=1)})
    browser.browser_snapshot.return_value = json.dumps({"success": True, "snapshot": '- button "播放" [e1]'})
    session.handle({"action": "inspect"}, task_id="id")
    return session


def test_stale_snapshot():
    session = _session()
    session.browser.browser_snapshot.return_value = '{"success":true,"snapshot":"changed"}'
    assert "error" in json.loads(session.handle({"action": "click", "ref": "e1"}, task_id="id"))
    session.browser.browser_click.assert_not_called()


def test_cross_tab():
    session = _session()
    session.browser.client.get_session.return_value = {"tab_id": "other"}
    session.handle({"action": "verify"}, task_id="id")
    assert session.closed and "final" not in session.evidence


@pytest.mark.asyncio
async def test_fenced_report_preserved():
    trace = _trace()
    final = trace["messages"][-1]
    final["content"] = "```json\n" + final["content"] + "\n```"
    result, _, _, _ = await _visit(trace)
    assert result.success
    assert result.hermes_trace["messages"][-1]["content"].startswith("```json")


@pytest.mark.asyncio
async def test_gatekeeper_blocks_before_player():
    trace = _trace()
    trace["evidence"].update(blocked=dict(PAGE, page_title="Just a moment...", body_text="验证码"),
                             error="拦截")
    result, record, perceptor, _ = await _visit(trace)
    assert not result.success
    perceptor.decide.assert_not_called()
    assert record.gatekeeper_events[0]["verdict"] in {"captcha", "blocked_cf"}


def test_iqiyi_directory_search_is_not_a_player():
    session = _session()
    session.job.update(node="retrieval", hosts=["www.iqiyi.com"])
    session.last = (1, "https://www.iqiyi.com/dianshiju/")
    session.snapshot = '- textbox "Search" [e1]\n- button "播放" [e2]'
    assert session._choices() == [dict(action="search", ref="e1")]
    page = dict(PAGE, url=session.last[1], page_title="爱奇艺-电视剧频道", document_id=1,
                body_text="请登录后继续观看", video_tag_count=2)
    session.browser.browser_console.return_value = json.dumps(dict(success=True, result=page))
    with pytest.raises(ValueError, match="login_wall"):
        session._page()


def test_search_only_submits_title():
    session = _session()
    snapshot = '- searchbox "搜索" [e2]'
    session.snapshot = snapshot
    browser = session.browser
    browser.browser_snapshot.return_value = json.dumps({"success": True, "snapshot": snapshot})
    browser.browser_type.return_value = browser.browser_press.return_value = '{"success":true}'
    session.handle({"action": "search", "ref": "e2"}, task_id="id")
    browser.browser_type.assert_called_once_with("e2", "星河", "id")
    browser.browser_press.assert_called_once_with("Enter", "id")


def test_plan_default_runtime_and_explicit_hosts(monkeypatch, tmp_path):
    from trajectory_pipeline.collection import CapabilityError, _target_runtime
    from trajectory_pipeline.orchestration import config, planner

    monkeypatch.chdir(tmp_path)
    cfg = config.load("collect")
    baseline = planner.plan(cfg)
    assert baseline.steps[2].params["agent_runtime"] == "hermes"
    assert not any("hermes_target_hosts" in s.params for s in baseline.steps)
    run = next(row for row in cfg.stages if row.id == "run")
    run.params["hermes_target_hosts"] = ["video.test"]
    selected = planner.plan(cfg)
    params = next(s.params for s in selected.steps if s.id == "preflight")
    assert params["hermes_target_hosts"] == ["video.test"]
    monkeypatch.delenv("TRAJECTORY_HERMES_REPO", raising=False)
    with pytest.raises(CapabilityError, match="hermes_unavailable"):
        _target_runtime(params, SimpleNamespace(model="test"))


@pytest.mark.asyncio
async def test_fullwidth_parenthesis_after_url():
    trace = _trace()
    final = trace["messages"][-1]
    report = json.loads(final["content"])
    report["why"] = URL + "（播放中）"
    final["content"] = json.dumps(report)
    result, _, _, _ = await _visit(trace)
    assert result.success
    assert json.loads(result.hermes_trace["messages"][-1]["content"]) == report


def test_changed_media_source_is_not_progress(monkeypatch):
    session = _session()
    monkeypatch.setattr("trajectory_pipeline.executor.hermes_player.time.sleep", lambda _: None)
    session.browser.browser_console.side_effect = [
        json.dumps({"success": True, "result": dict(PAGE, document_id=1)}),
        *[json.dumps({"success": True, "result": {
            "document_id": 1, "url": URL, "sources": [str(n)], "sample": _sample(n),
        }}) for n in (1, 3)],
    ]
    session.handle({"action": "verify"}, task_id="id")
    assert session.closed and "final" not in session.evidence


def test_exact_budget():
    session = _session()
    session.job["steps"] = 1
    with pytest.raises(ValueError, match="预算"):
        session.handle({"action": "click", "ref": "e1"}, task_id="id")
    session.browser.browser_click.assert_not_called()


def test_denied_control():
    session = _session()
    session.snapshot = '- button "购买后播放" [e1]'
    session.browser.browser_snapshot.return_value = json.dumps({
        "success": True, "snapshot": session.snapshot,
    })
    session.handle({"action": "click", "ref": "e1"}, task_id="id")
    assert session.closed
    session.browser.browser_click.assert_not_called()
