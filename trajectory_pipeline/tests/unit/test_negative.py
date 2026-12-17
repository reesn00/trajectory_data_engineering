import json
from unittest.mock import Mock

import pytest

from trajectory_pipeline.evaluation.trajectory_eval import blind, gold, negative
from trajectory_pipeline.tests.unit.test_native_traces import archive


@pytest.fixture
def selection(tmp_path, archive):
    archive.update(batch_id="batch", run_id="12345678",
                   provenance={"captured_at": "2026-12-17T04:00:00+00:00"})
    path = tmp_path / "t__12345678.json"
    path.write_text(json.dumps(archive), encoding="utf8")
    legacy = tmp_path / "old.json"
    visit = archive["visits"][0]
    visit.pop("hermes_trace")
    archive["run_id"] = "00000001"
    legacy.write_text(json.dumps(archive), encoding="utf8")
    a, = blind.review_cards([path])
    b = negative.historical_card(legacy, 0)
    human = dict(source_kind="human", signed_by="manual-review",
                 reviewed_at="2026-12-17T06:00:00+00:00",
                 rows=[dict(id=c["id"], category="playable", playback="failed",
                            reason="login_required", note="登录后观看") for c in (a, b)])
    return [path], [(legacy, 0)], human, [a, b]


def test_negative_is_bound_and_legacy_never_becomes_native(selection):
    paths, historical, human, cards = selection
    data = negative.negative_gold(paths, historical, human)
    assert len(data["historical"]) == len(data["hermes"]) == 1
    assert data["historical"][0]["visit_index"] == 0
    calibration = negative.calibration_gold(paths, historical, human)
    label, = gold.parse_gold(calibration).usable_rows()
    assert label.branch == "login_required" and label.pool == "negative"
    assert label.trajectory_id == cards[0]["trajectory_id"]
    human["rows"][0]["reason"] = "wrong_content"
    assert negative.calibration_gold(paths, historical, human) is None


@pytest.mark.parametrize("playback", ["verified", "unverified"])
def test_no_negative_without_explicit_barrier(selection, playback):
    paths, historical, human, _ = selection
    human["rows"][0].update(playback=playback, reason="none")
    result = negative.negative_gold(paths, historical, human)
    assert not result["hermes"] and len(result["excluded"]) == 1
    assert negative.calibration_gold(paths, historical, human) is None


@pytest.mark.parametrize("playback,reason", [
    ("failed", "none"), ("failed", "unresolved"), ("failed", "other"),
    ("verified", "broken"), ("unverified", "login_required"),
])
def test_inconsistent_label_rejected(selection, playback, reason):
    paths, historical, human, _ = selection
    human["rows"][0].update(playback=playback, reason=reason)
    with pytest.raises(ValueError):
        negative.negative_gold(paths, historical, human)


def test_blind_comparison_separates_generations(selection):
    paths, historical, human, cards = selection
    client = Mock()
    client.chat.return_value = json.dumps(dict(category="playable", playback="unverified",
                                                reason="none", note="无采样"))
    judges = [negative.judge_card(c, client, "model") for c in cards]
    assert json.loads(client.chat.call_args.args[1]) == cards[1]["evidence"]
    report = negative.compare_reviews(paths, historical, human, judges)
    for name in ("historical", "hermes"):
        assert report[name]["negative_reasons"] == {"n": 1, "hits": 0}
        assert report[name]["metrics"]["category"]["n"] == 1
    judges[0]["instruction_sha256"] = "different"
    with pytest.raises(ValueError):
        negative.compare_reviews(paths, historical, human, judges)


def test_changed_legacy_archive_rejected(selection):
    paths, historical, human, _ = selection
    legacy, _ = historical[0]
    legacy.write_bytes(legacy.read_bytes() + b" ")
    with pytest.raises(ValueError):
        negative.negative_gold(paths, historical, human)
    with pytest.raises(ValueError):
        negative.historical_card(paths[0], 0)


@pytest.mark.parametrize("access,state", [
    ("partial_free", "started"), ("wrong_content", "started"), ("broken", "unavailable"),
    ("unknown", "unknown"), ("full", "started"),
])
def test_revisit_isolated_from_historical_calibration(selection, access, state):
    paths, historical, human, _ = selection
    human["basis"] = "current"
    with pytest.raises(ValueError, match="basis"):
        negative.calibration_gold(paths, historical, human)
    with pytest.raises(ValueError, match="basis"):
        negative.compare_reviews(paths, historical, human, [])
    for row in human["rows"]:
        del row["playback"], row["reason"]
        row.update(access=access, player_state=state, note="</script>说明")
    result = negative.revisit_gold(paths, historical, human)
    assert len(result["excluded"]) == (0 if access in negative.REASONS else 2)
    html = negative.review_html(paths, historical, human)
    assert "</script>说明" not in html and "/*REVIEW_INPUT*/" not in html
    assert "basis:'current'" in html
    human["rows"][0].update(access="partial_free", player_state="unknown")
    with pytest.raises(ValueError):
        negative.revisit_gold(paths, historical, human)
