from copy import deepcopy
from unittest.mock import Mock

import pytest

from trajectory_pipeline.executor import hermes_player as player
from trajectory_pipeline.tests.unit.test_hermes_player import PAGE, URL, _sample, _session
from trajectory_pipeline.tests.unit.test_hermes_recovery import _call


PROMO = "了解详情 可跳过广告\n跳过广告\n开通会员\n连续包年\n¥148\n了解详情 可跳过广告"
BODY = "星河 第1集\n46分钟\n" + PROMO


def _page(source, duration, position, body=BODY, **state):
    primary = dict(index=0, source=source, duration=duration, position=position,
                   readyState=4, paused=False, ended=False, error=False)
    primary.update(state)
    return dict(PAGE, body_text=body, document_id=1, primary=primary)


def _probe(source, position, frames, duration=2633, **state):
    sample = _sample(position, framesDecoded=frames, duration=duration, **state)
    sample["media"].append(_sample(0)["media"][0])
    sample["count"] = 2
    return dict(url=URL, document_id=1, sources=[source, f"background{frames}"],
                primary=_page(source, duration, position)["primary"],
                visible_text=BODY, sample=sample)


def _run(monkeypatch, responses, wait=30):
    session = _session()
    session.wait_remaining = wait
    monkeypatch.setattr(player.time, "sleep", lambda _: None)
    session._eval = Mock(side_effect=[deepcopy(row) for row in responses])
    result = _call(session, "verify")
    session.browser.browser_click.assert_not_called()
    return session, result


@pytest.mark.parametrize("source,event", [("movie", "source_changed"), ("ad2", "timeline_reset")])
def test_media_transition_with_unrelated_offers(monkeypatch, source, event):
    session, result = _run(monkeypatch, [
        _page("ad1", 60, 58, body="星河 第1集\n46分钟"),
        _page("ad2", 30, 25),
        _page(source, 2633, 1),
        _probe(source, 2, 50), _probe(source, 4, 100),
        _page(source, 2633, 5),
    ])
    assert result["verified"] and result["wait_polls"] == 2
    assert event in [e["state"] for e in session.stats["events"]]
    assert player.verified_playback(session.evidence, result)
    for field, value in [("end_source", "other"), ("expected_s", 30)]:
        invalid = deepcopy(session.evidence)
        invalid["media_proof"][field] = value
        assert not player.verified_playback(invalid, result)
    del session.evidence["media_proof"]
    assert not player.verified_playback(session.evidence, result)


@pytest.mark.parametrize("bad", [
    _probe("movie", 2, 100), _probe("movie", 4, 50), _probe("ad", 4, 100),
    _probe("movie", 4, 100, duration=30), _probe("movie", 4, 100, paused=True),
    _probe("movie", 4, 100, readyState=1),
])
def test_unstable_primary_cannot_prove_progress(monkeypatch, bad):
    session, result = _run(monkeypatch, [
        _page("movie", 2633, 1), _probe("movie", 2, 50), bad,
        _page("movie", 2633, 5),
    ])
    assert not result.get("verified") and "final" not in session.evidence


@pytest.mark.parametrize("next_page", [
    _page("next-ad", 30, 2), _page("same", 2633, 22),
    _page("movie", 2633, 1, paused=True), _page("movie", None, 1),
])
def test_only_ads_or_inactive_media_exhaust_budget(monkeypatch, next_page):
    session, result = _run(monkeypatch, [_page("same", 60, 20), next_page, next_page], wait=2)
    assert result["wait_exhausted"] and not result["verified"]
    assert "first" not in session.evidence


def test_explicit_gate_stops_even_active_player(monkeypatch):
    gate = _page("movie", 2633, 10, body=BODY + "\n开通会员后观看正片 VIP专享")
    session, result = _run(monkeypatch, [gate])
    assert "error" in result and session.evidence["error"] == "paywall"
    assert session.stats["polls"] == 0


def test_source_change_after_second_sample_invalidates_result(monkeypatch):
    session, result = _run(monkeypatch, [
        _page("movie", 2633, 1), _probe("movie", 2, 50), _probe("movie", 4, 100),
        _page("other", 2633, 5),
    ])
    assert not result["verified"] and "final" not in session.evidence


def test_unlabelled_duration_still_requires_source_transition(monkeypatch):
    content = _page("movie", 2633, 1, body="星河")
    first = _probe("movie", 2, 50)
    second = _probe("movie", 4, 100)
    first["visible_text"] = second["visible_text"] = "星河"
    session, result = _run(monkeypatch, [
        _page("ad", 30, 8, body="广告播放中"),
        _page("ad", 30, 10, body="星河"),
        content, first, second, content,
    ])
    assert result["wait_polls"] == 2
    assert player.verified_playback(session.evidence, result)
    assert session.evidence["media_proof"]["expected_s"] is None
