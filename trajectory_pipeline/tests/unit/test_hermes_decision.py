import pytest

from trajectory_pipeline.tests.unit.test_hermes_player import PAGE, _session
from trajectory_pipeline.tests.unit.test_hermes_recovery import _call, _simulate, _snapshot


def test_refresh_then_choose_only_safe_controls(monkeypatch):
    session = _session()
    _simulate(monkeypatch, session, [dict(PAGE, video_tag_count=0)] * 4)
    _snapshot(session, '''- textbox [e9]
- button "购买播放" [e2]
- button "星河 讲解" [e3]
- button "星河正片" [ref=e4]
- link "星河" [e5]
  - /url: https://other.test/watch
- searchbox "搜索" [e6]''')
    result = _call(session, "click", ref="e1")
    assert result["executed"] is False
    assert result["decision"] == dict(
        reason="stale_ref", steps_left=2, stop=False,
        options=[dict(action="click", ref="e4"), dict(action="search", ref="e6")])
    session.browser.browser_click.assert_not_called()
    _simulate(monkeypatch, session, [PAGE, PAGE])
    assert _call(session, "verify")["decision"]["reason"] == "verified"


def test_no_progress_then_play_then_verify(monkeypatch):
    session = _session()
    _snapshot(session, '- button "播放" [e1]\n- button "播放速度" [e2]\n- link "星河" [e3]\n  - /url: /2')
    with monkeypatch.context() as patch:
        patch.setattr(session, "_verify", lambda key: False)
        decision = _call(session, "verify")["decision"]
    assert decision["reason"] == "no_progress"
    assert decision["options"] == [dict(action="click", ref="e1"), dict(action="verify")]
    session.browser.browser_click.return_value = '{"success":true}'
    follow = _call(session, **decision["options"][0])["decision"]
    assert follow["steps_left"] == 1 and follow["options"] == [dict(action="verify")]
    _simulate(monkeypatch, session, [PAGE, PAGE])
    result = _call(session, **follow["options"][0])
    assert result["verified"] and session.closed
    assert [d["reason"] for d in session.stats["decisions"]] == [
        "check_playback", "no_progress", "check_playback", "verified"]


def test_repeated_stall_stops_without_action(monkeypatch):
    session = _session()
    session.job["steps"] = 10
    _snapshot(session, '- textbox [e9]')
    monkeypatch.setattr(session, "_verify", lambda key: False)
    assert not _call(session, "verify")["decision"]["stop"]
    assert _call(session, "verify")["decision"]["stop"]
    assert session.evidence["error"] == "no_progress"
    assert "final" not in session.evidence


def test_ref_budget():
    session = _session()
    assert _call(session, "click", ref="x")["retryable"]
    result = _call(session, "click", ref="x")
    assert not result["retryable"] and not result["executed"]
    assert session.closed and result["decision"]["reason"] == "ref_retries_exhausted"
    session.browser.browser_click.assert_not_called()


def test_same_button_new_ref_cannot_be_replayed():
    session = _session()
    session.job["steps"] = 8
    session.browser.browser_click.return_value = '{"success":true}'
    _call(session, "click", ref="e1")
    _snapshot(session, '- button "播放" [e5]')
    assert _call(session, "inspect")["decision"]["options"] == [dict(action="verify")]
    assert _call(session, "click", ref="e5")["decision"]["stop"]
    session.browser.browser_click.assert_called_once()


def test_ambiguous_click_never_retried():
    session = _session()
    session.browser.browser_click.side_effect = TimeoutError()
    assert _call(session, "click", ref="e1")["decision"]["stop"]
    with pytest.raises(ValueError):
        _call(session, "click", ref="e1")
    session.browser.browser_click.assert_called_once()


@pytest.mark.parametrize("cause", ["verification_budget", "deadline_exhausted"])
def test_budget_before_side_effect(cause):
    session = _session()
    if cause == "verification_budget":
        session.job["steps"] = 2
    else:
        session.deadline = 0
    assert _call(session, "click", ref="e1")["decision"]["reason"] == cause
    session.browser.browser_click.assert_not_called()


def test_stop_repeated_inspection():
    session = _session()
    assert not _call(session, "inspect")["decision"]["stop"]
    assert _call(session, "inspect")["decision"]["stop"]
    assert session.evidence["error"] == "no_progress"
