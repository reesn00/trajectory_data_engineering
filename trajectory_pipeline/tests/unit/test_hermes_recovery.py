import json
from unittest.mock import Mock

import pytest

from trajectory_pipeline.evaluation.trajectory_eval.native import constrain_blind_verdict
from trajectory_pipeline.executor import hermes_player as player
from trajectory_pipeline.native_traces import project_run, rejection
from trajectory_pipeline.tests.unit.test_hermes_player import PAGE, URL, _sample, _session
from trajectory_pipeline.tests.unit.test_native_traces import archive


def _call(session, action, **kwargs):
    return json.loads(session.handle(dict(action=action, **kwargs), task_id="id"))


def _snapshot(session, text):
    session.browser.browser_snapshot.return_value = json.dumps({"success": True, "snapshot": text})


def _simulate(monkeypatch, session, pages, *, sample_text=""):
    samples = iter([1, 3])
    pages = iter(pages)
    sleep = Mock()
    monkeypatch.setattr(player.time, "sleep", sleep)

    def evaluate(expression):
        if expression == player._PAGE:
            return dict(next(pages), document_id=1)
        assert expression == player._SAMPLE
        return dict(document_id=1, url=URL, sources=["source"], sample=_sample(next(samples)),
                    visible_text=sample_text)

    monkeypatch.setattr(session, "_eval", evaluate)
    return sleep


def test_dynamic_page_unchanged_link():
    session = _session()
    session.snapshot = '- link "正在播放 星河" [e28]:\n  - /url: /1'
    _snapshot(session, '热榜 10\n' + session.snapshot)
    session.browser.browser_click.return_value = '{"success":true}'
    assert "error" not in _call(session, "click", ref="e28")
    session.browser.browser_click.assert_called_once_with("e28", "id")


def test_truncated_link_cannot_be_confirmed():
    session = _session()
    session.snapshot = '- link "播放" [e1]:'
    _snapshot(session, session.snapshot)
    assert _call(session, "click", ref="e1")["error"] == "stale_ref"
    session.browser.browser_click.assert_not_called()


def test_changed_href_refreshes_before_retry():
    session = _session()
    session.snapshot = '- link "播放" [e1]:\n  - /url: /1'
    _snapshot(session, session.snapshot.replace("/1", "/2"))
    result = _call(session, "click", ref="e1")
    assert result["error"] == "stale_ref" and result["retryable"]
    assert not result["executed"] and "/2" in result["snapshot"]
    session.browser.browser_click.assert_not_called()
    assert not session.closed and "error" not in session.evidence


def test_invalid_ref_then_verify(monkeypatch):
    session = _session()
    result = _call(session, "search", ref="琅琊榜")
    assert result["error"] == "invalid_ref" and not result["executed"]
    session.browser.browser_type.assert_not_called()
    _simulate(monkeypatch, session, [PAGE, PAGE])
    assert _call(session, "verify")["verified"]
    assert session.steps == 3 and session.closed


def test_preroll_ends_before_sampling(monkeypatch):
    session = _session()
    ad = dict(PAGE, body_text="精彩即将开始", video_tag_count=2)
    sleep = _simulate(monkeypatch, session, [ad, ad, PAGE, PAGE])
    result = _call(session, "verify")
    assert result["verified"] and result["wait_polls"] == 2
    assert sleep.call_count == 3
    assert player.verified_playback(session.evidence, result)
    session.browser.browser_click.assert_not_called()


def test_inspect_waits_for_ad_snapshot(monkeypatch):
    session = _session()
    session.browser.browser_snapshot.side_effect = [
        json.dumps(dict(success=True, snapshot=text)) for text in ("关闭此广告", "正片")
    ]
    _simulate(monkeypatch, session, [PAGE, PAGE, PAGE])
    result = _call(session, "inspect")
    assert result["wait_polls"] == 1 and not result["preroll"]
    assert result["snapshot"] == "正片" and not result["verified"]


def test_persistent_ad_budget(monkeypatch):
    session = _session()
    session.wait_remaining = 30
    _snapshot(session, "了解详情 136 黄金关闭此广告 开通会员")
    sleep = _simulate(monkeypatch, session, [PAGE] * 17)
    result = _call(session, "verify")
    assert result["preroll"] and not result["verified"]
    assert result["wait_polls"] == sleep.call_count == 15
    assert "first" not in session.evidence and session.closed


def test_preroll_with_membership_banner_is_read_only(monkeypatch):
    session = _session()
    promo = "开通会员\n免费畅看VIP片\n立即购买"
    ad = dict(PAGE, body_text="了解详情\n131\n黄金关闭此广告\n" + promo)
    content = dict(PAGE, body_text="星河正片\n" + promo)
    sleep = _simulate(monkeypatch, session, [ad, content, content])
    result = _call(session, "verify")
    assert sleep.call_args_list[0].args == (5,)
    assert result["verified"] and "blocked" not in session.evidence
    session = _session()
    _simulate(monkeypatch, session, [ad])
    _call(session, "click", ref="e1")
    assert session.closed and "blocked" in session.evidence
    session.browser.browser_click.assert_not_called()


def test_explicit_subscription_still_blocks(monkeypatch):
    session = _session()
    wall = dict(PAGE, body_text="广告倒计时 开通会员后观看正片 VIP专享")
    sleep = _simulate(monkeypatch, session, [wall])
    _call(session, "verify")
    assert session.closed and "blocked" in session.evidence
    sleep.assert_not_called()


def test_deadline_no_probe(monkeypatch):
    session = _session()
    session.deadline = 0
    sleep = _simulate(monkeypatch, session, [PAGE, PAGE])
    assert not _call(session, "verify")["verified"]
    sleep.assert_not_called()


def test_ad_during_progress(monkeypatch):
    session = _session()
    _simulate(monkeypatch, session, [PAGE, PAGE], sample_text="广告倒计时")
    assert not _call(session, "verify")["verified"]
    assert "final" not in session.evidence


def test_late_video_mount(monkeypatch):
    session = _session()
    _simulate(monkeypatch, session, [dict(PAGE, video_tag_count=0), PAGE, PAGE])
    result = _call(session, "verify")
    assert result["verified"] and result["wait_polls"] == 1


def test_blind_review_cannot_infer_motion_or_navigation(archive):
    _, record = project_run(archive)
    verdict = dict(category="playable", playback="verified")
    assert constrain_blind_verdict(record, verdict)["decision"] == verdict
    evidence = record["meta"]["execution"]["evidence"]
    del evidence["final"], evidence["second"]
    evidence["initial"]["body_text"] = "正在播放 星河"
    result = constrain_blind_verdict(record, verdict)
    assert result["decision"]["playback"] == "unverified"
    assert result["raw"] == verdict
    evidence["initial"]["body_text"] = "精彩即将开始"
    result = constrain_blind_verdict(record, dict(verdict, category="nav_aggregator"))
    assert result["decision"]["category"] == "ambiguous"


def test_export_rechecks_ad_and_recovery(archive):
    _, record = project_run(archive)
    messages = record["messages"]
    last = json.loads(messages[-2]["content"])
    messages[-2]["content"] = json.dumps(dict(last, snapshot="关闭此广告"))
    assert rejection(record) == "playback_failed"
    messages[-2]["content"] = json.dumps(last)
    args = dict(action="search", ref="琅琊榜")
    receipt = dict(url=URL, error="invalid_ref", executed=False, retryable=True,
                   snapshot="星河", verified=False)
    messages[4:4] = [
        dict(role="assistant", tool_calls=[dict(id="bad", type="function", function=dict(
            name="player_step", arguments=json.dumps(args)))]),
        dict(role="tool", tool_call_id="bad", content=json.dumps(receipt)),
    ]
    record["meta"]["calls"].insert(1, ["bad", "ok"])
    assert rejection(record) is None
    messages[5]["content"] = json.dumps(dict(receipt, executed=True))
    assert rejection(record) == "invalid_recovery"
