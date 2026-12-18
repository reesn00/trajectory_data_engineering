from copy import deepcopy

import pytest

from trajectory_pipeline.executor import hermes_player as player
from trajectory_pipeline.tests.unit.test_hermes_media import _page, _probe, _run

PRICE = "会员影院\n\n新用户首月仅9.9元\n\n院线大片\n\n观看免广\n\n热剧抢先看\n\n顶级画质\n\n开通会员"
TITLE = "《星河第一季》第1集 - 高清正版在线观看"


def _rows():
    page = dict(_page("movie", 2633, 1, PRICE), page_title=TITLE)
    rows = [page, _probe("movie", 2, 50), _probe("movie", 4, 100), deepcopy(page)]
    for sample in rows[1:3]:
        sample.update(visible_text=PRICE, heading=TITLE)
    for row in rows:
        row["primary"].update(scoped=True, text="", media_title="")
    return rows


def test_catalogue_price_requires_replayable_local_proof(monkeypatch):
    assert player.subscription_wall_evidence(PRICE) and not player.paywall_evidence(PRICE)
    session, result = _run(monkeypatch, _rows())
    assert result["verified"] and session.stats["polls"] == 0
    assert session.read_only_page and session.stats["price_review"]
    assert player.verified_playback(session.evidence, result, "星河")
    for field in ("price_samples", "price_final", "player_text", "media_title"):
        invalid = deepcopy(session.evidence)
        del invalid["media_proof"][field]
        assert not player.verified_playback(invalid, result)
    invalid = deepcopy(session.evidence)
    invalid["media_proof"]["price_samples"][0]["text"] = "会员专享"
    assert not player.verified_playback(invalid, result)
    del invalid["media_proof"], invalid["execution"]
    assert not player.verified_playback(invalid, result)


@pytest.mark.parametrize("change", ["scope", "title"])
def test_insufficient_context_has_bounded_wait(monkeypatch, change):
    page = _rows()[0]
    if change == "scope":
        del page["primary"]["scoped"]
    else:
        page["page_title"] = "星河"
    session, result = _run(monkeypatch, [page] * 3)
    assert not result.get("verified") and session.evidence["error"] == "offer_unverified"
    assert session.stats["polls"] == 2


@pytest.mark.parametrize("index,state", [
    (0, dict(text="VIP专享")), (1, dict(text="试看结束")), (2, dict(text=PRICE)),
    (1, dict(scoped=False)), (2, dict(media_title="其他影片")), (3, dict(scoped=False)),
    (3, dict(text="购买本片")), (2, dict(source="next")),
])
def test_player_restrictions_or_unstable_media_block_success(monkeypatch, index, state):
    rows = _rows()
    rows[index]["primary"].update(state)
    session, result = _run(monkeypatch, rows)
    assert not result.get("verified") and "final" not in session.evidence


def test_unchanged_frames_never_prove_entitlement(monkeypatch):
    rows = _rows()
    rows[2]["sample"]["media"][0]["framesDecoded"] = 50
    session, result = _run(monkeypatch, rows)
    assert not result.get("verified") and "final" not in session.evidence
