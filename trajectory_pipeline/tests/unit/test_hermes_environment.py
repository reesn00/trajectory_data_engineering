import json
from unittest.mock import Mock

import pytest

from trajectory_pipeline.executor import hermes_player as player
from trajectory_pipeline.executor.hermes_access import access_diagnosis, environment_signal
from trajectory_pipeline.tests.unit.test_hermes_media import _page
from trajectory_pipeline.tests.unit.test_hermes_player import PAGE, _sample, _session
from trajectory_pipeline.tests.unit.test_hermes_recovery import _call, _simulate
from trajectory_pipeline.tests.unit.test_hermes_wait import _loading_player


ERROR = ("播放异常 应版权方要求，该内容采用了DRM等数字版权管理技术进行加密。 "
         "当前浏览器可能因版本过低或系统不支持，导致无法播放，请尝试升级至最新版本或使用客户端观看。")
SNAPSHOT = '- text: 搜索\n- text: ' + ERROR + '\n- link "升级浏览器" [e32]'
MOVIE = dict(PAGE, url="https://www.iqiyi.com/v_1.html")
ALTERNATIVES = [dict(id=1, host="video.test", text="星河", rank=2)]


@pytest.mark.parametrize("source", ["body", "player", "snapshot"])
def test_environment_sources(source):
    page = dict(MOVIE)
    if source == "body":
        page["body_text"] += "\n" + ERROR
    signal = environment_signal(page, "星河", player_text=ERROR if source == "player" else "",
                                snapshot=SNAPSHOT if source == "snapshot" else "")
    assert signal == dict(source=source, rule="drm_browser_incompatible")


@pytest.mark.parametrize("change,snapshot", [
    (dict(page_title="其他影片"), SNAPSHOT),
    (dict(body_text="开通会员后观看正片 VIP专享"), SNAPSHOT),
    (dict(body_text="请输入验证码"), SNAPSHOT),
    (dict(degraded=["partial"]), SNAPSHOT),
    (dict(url="https://other.test/movie"), SNAPSHOT),
    ({}, "- text: DRM 数字版权管理"),
    ({}, "- text: 评论说 " + ERROR),
    ({}, "- text: 播放异常 DRM\n- text: 当前浏览器不支持，无法播放，请升级"),
    ({}, "- text: 当前浏览器不支持，无法播放，请升级"),
])
def test_no_generic_or_unrelated_environment_signal(change, snapshot):
    assert environment_signal(dict(MOVIE, **change), "星河", snapshot=snapshot) is None


def test_snapshot_ends_wait_and_preserves_nomination(monkeypatch):
    session, _ = _loading_player()
    session.job["alternatives"] = ALTERNATIVES
    ad = dict(MOVIE, body_text="广告播放中")
    sleep = _simulate(monkeypatch, session, [ad, ad])
    session.browser.browser_snapshot.side_effect = [
        json.dumps(dict(success=True, snapshot=s)) for s in ["", SNAPSHOT]]
    result = _call(session, "inspect")
    assert session.closed and session.stats["polls"] == sleep.call_count == 1
    assert session.stats["events"][-1]["source"] == "snapshot"
    assert result["decision"]["reason"] == "encrypted_playback_unsupported"
    assert result["decision"]["alternatives"] == ALTERNATIVES
    assert not result["verified"] and "access" not in result and "first" not in session.evidence
    assert access_diagnosis(session.evidence, "unresolved") == "environment_incompatible"
    session.browser.browser_click.assert_not_called()


def test_offline_progress_cannot_override_drm_snapshot():
    evidence = dict(final=MOVIE, first=_sample(1), second=_sample(3))
    assert not player.verified_playback(evidence, dict(verified=True, snapshot=SNAPSHOT), "星河")


def test_stalled_media_is_not_drm_or_a_business_negative(monkeypatch):
    session = _session()
    session.job["alternatives"] = ALTERNATIVES
    sleep = _simulate(monkeypatch, session, [_page("ad", 60, 1)] * 16)
    result = _call(session, "verify")
    assert sleep.call_count == 15 and session.stats["wait_ms"] == 30000
    assert result["decision"]["reason"] == "media_stalled"
    assert session.stats["events"][-1]["unchanged_ms"] == 30000
    assert access_diagnosis(session.evidence, "unresolved") == "playback_stalled"
    assert result["decision"]["alternatives"] == ALTERNATIVES
    assert "access" not in result and "first" not in session.evidence


@pytest.mark.parametrize("signal", ["position", "timer", "source", "ready"])
def test_changed_signal_preserves_long_wait(monkeypatch, signal):
    session = _session()
    pages = []
    for i in range(21):
        page = _page("ad", 90, 1)
        if signal == "position":
            page["primary"]["position"] = 2 * i
        if signal == "timer":
            page["body_text"] += f"\n{150 - 5 * i}秒后可跳过广告"
        if signal == "source":
            page["primary"]["source"] = f"ad-{i // 10}"
        if signal == "ready":
            page["primary"]["readyState"] = 1 + i // 10
        pages.append(page)
    pages.extend([_page("main", 2633, 1), _page("main", 2633, 2)])
    monkeypatch.setattr(player.time, "sleep", lambda _: None)
    session._eval = Mock(side_effect=pages)
    receipt = _call(session, "inspect")
    assert not session.closed and receipt["wait_polls"] == 21
    assert session.stats["wait_ms"] > 30000
    assert receipt["decision"]["options"] == [dict(action="verify")]
