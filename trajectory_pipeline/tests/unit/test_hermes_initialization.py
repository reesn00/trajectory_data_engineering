import json
from copy import deepcopy
from unittest.mock import Mock, call

import pytest

from trajectory_pipeline.tests.unit.test_hermes_media import _page, _probe
from trajectory_pipeline.tests.unit.test_hermes_player import PAGE, _trace, _visit
from trajectory_pipeline.tests.unit.test_hermes_preview import QQ_URL, _qq
from trajectory_pipeline.tests.unit.test_hermes_recovery import _call


def _empty(doc=1, frame=False):
    mount = dict(videos=0, placeholder=True, frame=frame)
    return dict(PAGE, document_id=doc, url=QQ_URL, body_text="VIP会员 特价优惠\n开通会员",
                iframe_count=3, video_tag_count=0, primary=dict(index=-1, mount=mount))


def _ready(doc=2, **kwargs):
    mount = dict(videos=1, placeholder=False, frame=False)
    return dict(_page("movie", 2633, 1, body="星河 第1集\n46分钟", mount=mount, **kwargs),
                url=QQ_URL, document_id=doc)


def _start(monkeypatch, pages, wait=60, navigation=None):
    session, _ = _qq(monkeypatch, wait)
    session.steps = 0
    session.browser.browser_navigate.reset_mock()
    if navigation:
        session.browser.browser_navigate.side_effect = [
            '{"success":true}', json.dumps(navigation)]
    session._eval = Mock(side_effect=[deepcopy(p) for p in pages])
    result = _call(session, "inspect")
    session.browser.browser_type.assert_not_called()
    session.browser.browser_click.assert_not_called()
    return session, result


def test_recover_once_and_verify_only_new_document(monkeypatch):
    loading = dict(_empty(), page_title="腾讯视频", body_text="00:00 / 00:00")
    probes = [dict(_probe("movie", t, t * 20), url=QQ_URL, document_id=2) for t in (2, 4)]
    session, result = _start(monkeypatch, [
        loading, *([_empty()] * 6), dict(loading, document_id=2), _ready(), _ready(),
        _ready(), *probes, _ready(),
    ])
    assert not result["verified"] and result["wait_polls"] == 7
    assert session.last == (2, QQ_URL)
    assert session.browser.browser_navigate.call_args_list == [call(QQ_URL, "id")] * 2
    assert _call(session, "verify")["verified"]
    states = [e["state"] for e in session.stats["events"]]
    assert states.count("player_reload") == session.stats["recoveries"] == 1
    assert {"page_loading", "player_empty", "media_ready", "player_reloaded"} <= set(states)
    assert session.evidence["media_proof"]["previous"] is None


def test_persistent_placeholder_is_not_an_ad_or_paywall(monkeypatch):
    session, result = _start(monkeypatch, [_empty()] * 6 + [_empty(2)] * 6)
    assert "error" in result and session.closed
    assert session.evidence["error"] == "player_not_mounted"
    assert session.stats["recoveries"] == 1 and session.stats["polls"] == 10
    assert session.browser.browser_navigate.call_count == 2
    assert "preroll" not in [e["state"] for e in session.stats["events"]]
    assert "first" not in session.evidence


@pytest.mark.parametrize("page,reason", [
    (_empty(frame=True), "player_frame_unverified"),
    (_ready(1, readyState=1), "media_not_ready"),
    (_ready(1, error=True), "media_not_ready"),
    (dict(_empty(), body_text="开通会员后观看正片 VIP专享"), "paywall"),
    (dict(_empty(), page_title="验证码"), "captcha"),
    (dict(_empty(), body_text="请输入验证码"), "access_restricted"),
    (dict(_empty(), page_title="星河讲解"), "wrong_content"),
    (dict(_empty(), body_text="广告播放中"), "player_not_mounted"),
])
def test_no_reload_over_guard_or_mounted_media(monkeypatch, page, reason):
    session, result = _start(monkeypatch, [page] * 6)
    assert "error" in result and session.evidence["error"] == reason
    assert session.browser.browser_navigate.call_count == 1


@pytest.mark.parametrize("page,reason", [
    (_empty(), "player_reload_unconfirmed"),
    (dict(_empty(2), url=QQ_URL + "?other"), "player_reload_unconfirmed"),
    (dict(_empty(2), page_title="其他影片"), "wrong_content"),
])
def test_recovery_requires_new_document_same_target(monkeypatch, page, reason):
    session, result = _start(monkeypatch, [_empty()] * 6 + [page])
    assert "error" in result and session.evidence["error"] == reason
    assert "first" not in session.evidence


def test_reload_rejects_redirect_before_sampling(monkeypatch):
    session, _ = _start(monkeypatch, [_empty()] * 6,
                        navigation=dict(success=True, url=QQ_URL + "?other"))
    assert session.evidence["error"] == "player_reload_redirected"


def test_reload_shares_wait_budget(monkeypatch):
    session, _ = _start(monkeypatch, [_empty()] * 6, wait=4)
    assert session.evidence["error"] == "player_not_mounted"
    assert session.stats["wait_ms"] == 4000 and session.stats["recoveries"] == 0


@pytest.mark.asyncio
async def test_failure_not_recorded_as_subscription(monkeypatch):
    session, _ = _start(monkeypatch, [_empty()] * 6 + [_empty(2)] * 6)
    trace = _trace()
    trace["evidence"].update(error=session.evidence["error"], blocked=session.evidence["blocked"])
    result, record, perceptor, _ = await _visit(trace)
    assert not result.success and record.ledger.outcomes[0].branch == "unresolved"
    perceptor.decide.assert_not_called()
