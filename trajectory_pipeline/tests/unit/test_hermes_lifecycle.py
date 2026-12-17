from copy import deepcopy

import pytest

from trajectory_pipeline.executor.hermes_lifecycle import lifecycle_snapshot, lifecycle_summary
from trajectory_pipeline.tests.unit.test_hermes_initialization import _empty, _start


def _event(kind, ms, **values):
    row = dict(kind=kind, ms=ms, id=1, source=0, ready=0, network=0, error=0, position_ms=0)
    return {**row, **values}


def _snapshot():
    return dict(since=10, dropped=0, events=[
        _event("added", 100),
        _event("playing", 350, source=2, ready=4),
        _event("removed", 800),
    ])


def test_transient_player_not_a_playback_receipt(monkeypatch):
    page = dict(_empty(), lifecycle=_snapshot())
    session, result = _start(monkeypatch, [page] * 6 + [dict(page, document_id=2)] * 6)
    assert session.evidence["error"] == "player_media_removed"
    assert session.stats["recoveries"] == 1
    assert len(session.stats["media_documents"]) == 2
    for doc in session.stats["media_documents"]:
        assert doc["summary"]["playing_event"] and doc["summary"]["removed"] == 1
        assert doc["summary"]["longest_observed_before_removal_ms"] == 700
    assert not result.get("verified") and "final" not in session.evidence


def test_reloaded_document_does_not_inherit_old_removal(monkeypatch):
    page = dict(_empty(), lifecycle=_snapshot())
    session, _ = _start(monkeypatch, [page] * 6 + [_empty(2)] * 6)
    assert session.evidence["error"] == "player_not_mounted"
    assert len(session.stats["media_documents"]) == 1


def test_reused_element_and_truncated_history():
    snap = _snapshot()
    snap["events"].insert(0, _event("removed", 20, id=2))
    snap["events"].extend([_event("added", 900), _event("error", 925, error=4),
                           _event("removed", 950)])
    snap["dropped"] = 9
    summary = lifecycle_summary(snap)
    assert summary["removed"] == 2 and summary["dropped"] == 9
    assert summary["media_errors"] == [4]
    assert summary["longest_observed_before_removal_ms"] == 700


@pytest.mark.parametrize("bad", [dict(kind="secret"), dict(id=True), dict(source="https://a/"),
                                  dict(ready=None), dict(error=[])])
def test_invalid_telemetry_is_discarded(bad):
    snap = _snapshot()
    snap["events"][0].update(bad)
    assert lifecycle_snapshot(snap) is None


def test_bounded_allowlist():
    snap = _snapshot()
    clean = deepcopy(snap)
    snap["events"][0]["url"] = "discard"
    snap["extra"] = "discard"
    assert lifecycle_snapshot(snap) == clean
    snap["events"] *= 22
    assert lifecycle_snapshot(snap) is None
