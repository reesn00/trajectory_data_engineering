import json
from copy import deepcopy
from unittest.mock import Mock

import pytest

from trajectory_pipeline.executor import hermes_player as player
from trajectory_pipeline.tests.unit.test_hermes_media import _page, _probe, _run
from trajectory_pipeline.tests.unit.test_hermes_player import PAGE, _session, _trace, _visit
from trajectory_pipeline.tests.unit.test_hermes_recovery import _call


OFFER = "正在试看，开通会员观看完整正片"


def _preview():
    page = _page("trial", 180, 1, body="星河 第1集\n46分钟\n" + OFFER, text=OFFER)
    probes = [_probe("trial", t, t * 20, duration=180) for t in (2, 4)]
    for probe in probes:
        probe["primary"]["text"] = OFFER
        probe["visible_text"] = OFFER
    return [page, *probes, deepcopy(page)]


@pytest.mark.asyncio
async def test_preview_receipt_requires_progress_and_local_offer(monkeypatch):
    session, result = _run(monkeypatch, _preview())
    assert result["access"] == "partial_free" and not result["verified"]
    assert session.closed and player.verified_preview(session.evidence, "星河")
    assert not player.verified_playback(session.evidence, dict(result, verified=True))
    trace = _trace()
    trace["evidence"] = session.evidence
    trace["messages"][-2]["content"] = json.dumps(result)
    trace["messages"][-1]["content"] = '{"reached":false}'
    visit, record, perceptor, _ = await _visit(deepcopy(trace))
    assert not visit.success and record.ledger.outcomes[0].branch == "partial_free"
    perceptor.decide.assert_not_called()
    trace["evidence"]["second"]["media"][0]["currentTime"] = 2
    _, record, _, _ = await _visit(trace)
    assert record.ledger.outcomes[0].branch == "unresolved"


@pytest.mark.parametrize("change", ["stalled", "ad", "wrong", "changed", "missing", "paused"])
def test_insufficient_preview_never_accepted(monkeypatch, change):
    rows = _preview()
    if change == "stalled":
        rows[2]["sample"]["media"][0]["currentTime"] = 2
    if change == "ad":
        rows[2]["primary"]["text"] += " 广告播放中"
    if change == "wrong":
        rows[2]["primary"]["media_title"] = "星河解说"
    if change == "changed":
        rows[-1]["primary"]["source"] = "next"
    if change == "missing":
        rows[2]["primary"]["text"] = ""
    if change == "paused":
        rows[2]["sample"]["media"][0]["paused"] = True
    session, result = _run(monkeypatch, rows)
    assert not result.get("verified") and result.get("access") != "partial_free"
    assert "final" not in session.evidence


@pytest.mark.parametrize("heading", ["星河 解说", "三分钟看完《星河》", "星河 Movie Reaction!",
                                     "星河预告片", "星河幕后花絮"])
def test_non_target_is_rejected_before_sampling(monkeypatch, heading):
    session, result = _run(monkeypatch, [dict(PAGE, document_id=1, page_title=heading)])
    assert result.get("error") and session.evidence["error"] == "wrong_content"
    assert "first" not in session.evidence


def test_recommendations_do_not_change_active_title(monkeypatch):
    page = _page("main", 2633, 1, body="星河 第1集\n46分钟\n推荐 星河解说")
    session, result = _run(monkeypatch, [
        page, _probe("main", 2, 50), _probe("main", 4, 100), page,
    ])
    assert player.verified_playback(session.evidence, result)
    session.evidence["final"]["page_title"] = "星河 解说"
    assert not player.verified_playback(session.evidence, result)


def test_weak_offer_waits_for_video_without_clicking(monkeypatch):
    loading = dict(PAGE, body_text="VIP会员 特价优惠\n开通会员", video_tag_count=0,
                   primary={"index": -1}, document_id=1)
    session, result = _run(monkeypatch, [loading, *_preview()])
    assert session.stats["polls"] == 1 and result["access"] == "partial_free"
    session, result = _run(monkeypatch, [loading] * 3)
    assert session.stats["polls"] == 2 and session.evidence["error"] == "offer_unverified"


@pytest.mark.parametrize("title,heading,media", [
    ("功夫", "功夫女足", ""),
    ("功夫", "功夫", "功夫 讲解"),
    ("功夫", "功夫", "另一部电影"),
    ("Kung Fu Hustle", "老外看《功夫》KUNG FU HUSTLE (2004) Movie Reaction!", ""),
])
def test_active_identity_conflicts(title, heading, media):
    assert player.wrong_content(title, heading, media)


@pytest.mark.asyncio
@pytest.mark.parametrize("heading", ["星河影评", "星河战队", "另一部影片"])
async def test_legacy_progress_cannot_override_content_identity(heading):
    trace = _trace()
    trace["evidence"]["final"] = dict(PAGE, page_title=heading)
    visit, record, perceptor, _ = await _visit(trace)
    assert not visit.success and record.ledger.outcomes[0].branch == "unresolved"
    perceptor.decide.assert_not_called()


def test_preview_only_language_cannot_authorize_playback(monkeypatch):
    page = _page("trial", 180, 1, body="星河", text="正在试看")
    rows = _preview()
    for row in rows[1:3]:
        row["primary"]["text"] = "正在试看"
        row["visible_text"] = "正在试看"
    session, result = _run(monkeypatch, [page, *rows[1:3]])
    assert "error" in result and session.evidence["error"] == "preview_unverified"


def test_offer_is_read_only(monkeypatch):
    page = _page("trial", 180, 1, body=OFFER, text=OFFER)
    session, result = _run(monkeypatch, [page, *_preview()[1:]])
    assert result.get("access") == "partial_free"
    session.browser.browser_type.assert_not_called()


LIMIT = "您可以免费观看前5分钟，升级会员 观看全片"
QQ_URL = "https://v.qq.com/x/cover/movie/episode.html"


def _limited(text=LIMIT, duration=300):
    page = _page("trial", duration, 1, body=text, text=text)
    probes = [_probe("trial", t, t * 20, duration=duration) for t in (4, 6)]
    for probe in probes:
        probe["primary"]["text"] = text
        probe["visible_text"] = text
    return [page, *probes, deepcopy(page)]


@pytest.mark.parametrize("text", [LIMIT, "前 300 秒免费，购买后观看全片", "试看5分钟，升级会员"])
def test_timed_offer_requires_matching_duration(monkeypatch, text):
    session, receipt = _run(monkeypatch, _limited(text))
    assert receipt["access"] == "partial_free" and not receipt["verified"]
    assert player.verified_preview(session.evidence, "星河")
    proof = session.evidence["preview_proof"]
    proof["players"][1]["text"] = "免费观看前10分钟，购买后看全片"
    assert not player.verified_preview(session.evidence, "星河")


@pytest.mark.parametrize("text,duration", [
    ("前5分钟免费，会员中心", 300), (LIMIT, 60), (LIMIT, 5400), ("免费观看前5分钟", 300), ("试看5分钟，购买全片", 30),
])
def test_inconsistent_limits_cannot_prove_preview_or_success(monkeypatch, text, duration):
    session, receipt = _run(monkeypatch, _limited(text, duration))
    assert not receipt.get("verified") and "access" not in receipt
    assert "final" not in session.evidence and not player.verified_preview(session.evidence, "星河")


def _qq(monkeypatch, wait=30):
    session = _session()
    session.last = None
    session.evidence.pop("initial")
    session.job.update(url=QQ_URL, hosts=["v.qq.com"])
    session.wait_remaining = wait
    monkeypatch.setattr(player.time, "sleep", lambda _: None)
    loading = dict(PAGE, url=QQ_URL, page_title="腾讯视频", body_text="00:00\n/\n00:00",
                   video_tag_count=0, primary={"index": -1}, document_id=1)
    return session, loading


def test_direct_player_waits_for_title_and_video(monkeypatch):
    session, loading = _qq(monkeypatch)
    ready = dict(_page("movie", 5400, 2, body="星河"), url=QQ_URL)
    session._eval = Mock(side_effect=[loading, dict(loading, page_title="星河"), ready, deepcopy(ready)])
    result = _call(session, "inspect")
    assert result["wait_polls"] == 2 and result["title"] == "星河"
    assert result["videos"] == 1 and not result["verified"]
    assert [e["state"] for e in session.stats["events"]][:2] == ["loading", "loading"]
    session.browser.browser_type.assert_not_called()
    session.browser.browser_click.assert_not_called()


@pytest.mark.parametrize("wait,polls", [(0, 0), (2, 1), (210, 5)])
def test_unready_cover_stops_before_agent_action(monkeypatch, wait, polls):
    session, loading = _qq(monkeypatch, wait)
    session._eval = Mock(side_effect=lambda _: deepcopy(loading))
    assert "error" in _call(session, "inspect")
    assert session.evidence["error"] == "player_load_timeout" and session.closed
    assert session.stats["polls"] == polls
    session.browser.browser_type.assert_not_called()


def test_page_returns_to_loading_before_search(monkeypatch):
    session, loading = _qq(monkeypatch)
    session.last = (1, QQ_URL)
    session._eval = Mock(return_value=loading)
    assert "error" in _call(session, "search", ref="e9")
    session.browser.browser_type.assert_not_called()
    assert session.evidence["error"] == "播放器加载期间仅允许观察"


def test_loading_cannot_follow_new_document(monkeypatch):
    session, loading = _qq(monkeypatch)
    session._eval = Mock(side_effect=[loading, dict(loading, document_id=2)])
    assert "error" in _call(session, "inspect")
    assert session.evidence["error"] == "等待期间页面已变化"
