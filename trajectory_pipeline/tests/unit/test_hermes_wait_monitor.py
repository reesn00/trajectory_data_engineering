from copy import deepcopy
from unittest.mock import Mock

import pytest

from trajectory_pipeline.executor import hermes_player as player
from trajectory_pipeline.executor.hermes_access import access_diagnosis
from trajectory_pipeline.executor.hermes_wait import WaitMonitor
from trajectory_pipeline.tests.unit.test_hermes_media import _page, _probe, _run
from trajectory_pipeline.tests.unit.test_hermes_player import _session
from trajectory_pipeline.tests.unit.test_hermes_recovery import _call


@pytest.mark.parametrize("change,reason,error", [
    ({"source": None}, "media_unknown", "media_unobservable"),
    ({"position": None}, "media_unknown", "media_unobservable"),
    ({"duration": None}, "media_unknown", "media_stalled"),
    ({"readyState": 1}, "buffering", "media_stalled"),
    ({"ended": True}, "ended", "media_stalled"),
    ({"error": True}, "media_error", "media_stalled"),
])
def test_inactive_player_stops_without_ad_or_business_label(monkeypatch, change, reason, error):
    page = _page("source", 2700, 0, body="星河", frames=4, networkState=2)
    page["primary"].update(change)
    session = _session()
    menu = [dict(id=1, host="other.test", rank=2, text="星河")]
    session.job["alternatives"] = menu
    monkeypatch.setattr(player.time, "sleep", lambda _: None)
    session._eval = Mock(side_effect=[deepcopy(page) for _ in range(16)])
    result = _call(session, "verify")
    assert session.stats["wait_ms"] == 30000 and session.stats["polls"] == 15
    assert not result["preroll"] and not result["verified"] and not result.get("access")
    assert result["decision"]["reason"] == error and result["decision"]["alternatives"] == menu
    assert result["wait_reason"] == reason and session.closed
    assert "first" not in session.evidence and "final" not in session.evidence
    assert access_diagnosis(session.evidence, None) in ("playback_stalled", "media_unobservable")
    assert all(e["state"] != "preroll" for e in session.stats["events"])
    sample = session.stats["last_wait"]
    assert sample["network_state"] == 2 and sample["frames"] == 4 and sample["stalled"]
    assert "source" not in sample and sample["idle_ms"] == 30000
    session.browser.browser_click.assert_not_called()


@pytest.mark.parametrize("change,reason", [
    ({"source": "ad", "position": 7}, "source_pending"),
    ({"paused": True}, "paused"),
])
def test_after_ad_wait_has_own_reason(monkeypatch, change, reason):
    ad = _page("ad", 30, 5, body="广告播放中")
    pending = _page("movie", 2700, 0, body="星河")
    pending["primary"].update(change)
    session, result = _run(monkeypatch, [ad, pending, pending], wait=2)
    assert result["wait_exhausted"] and not result["verified"]
    assert result["wait_reason"] == reason and not result["preroll"]
    assert session.stats["last_wait"]["reason"] == reason


def test_long_ad_then_real_playback(monkeypatch):
    ads = [_page("ad", 120, i * 2, body="广告播放中") for i in range(45)]
    content = _page("movie", 2633, 1, body="星河")
    a, b = _probe("movie", 2, 50), _probe("movie", 4, 100)
    a["visible_text"] = b["visible_text"] = "星河"
    session, receipt = _run(monkeypatch, ads + [content, a, b, content], wait=210)
    assert session.stats["wait_ms"] == 90000 and receipt["verified"]
    assert session.stats["last_wait"]["advanced"]
    assert player.verified_playback(session.evidence, receipt, "星河")


def test_countdown_without_media_is_progress(monkeypatch):
    ads = [_page(None, None, None, body=f"{130 - i * 5}秒后可跳过广告") for i in range(18)]
    session, receipt = _run(monkeypatch, ads + [ads[-1]], wait=85)
    assert session.stats["wait_ms"] == 85000
    assert receipt["preroll"] and receipt["wait_exhausted"] and not receipt["verified"]
    assert session.stats["last_wait"]["ticking"]


@pytest.mark.parametrize("signal", ["source", "readyState", "paused"])
def test_churn_cannot_reset_wait_forever(signal):
    monitor = WaitMonitor()
    for i in range(31):
        video = {"source": "x", "position": 1, signal: i % 2 + 1}
        sample = monitor.observe(video, None, i * 2000, i)
        assert sample["stalled"] == (i == 30)
    assert sample["idle_ms"] == 60000 and sample["unchanged_ms"] == 0


def test_countdown_can_span_media_replacements():
    monitor = WaitMonitor()
    for i in range(20):
        sample = monitor.observe({"source": str(i), "position": 0}, 120 - i * 5, i * 5000, i)
        assert not sample["stalled"]
    assert sample["ticking"] and sample["idle_ms"] == 0


def test_position_noise_is_not_progress():
    monitor = WaitMonitor()
    for i in range(16):
        sample = monitor.observe({"source": "x", "position": 1 + (i % 2) / 100}, None, i * 2000, i)
    assert sample["stalled"] and not sample["advanced"]
