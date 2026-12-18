from copy import deepcopy
from unittest.mock import Mock

import pytest

from trajectory_pipeline.executor import hermes_player as player
from trajectory_pipeline.executor.hermes_access import access_diagnosis, page_barrier
from trajectory_pipeline.tests.unit.test_hermes_initialization import _empty
from trajectory_pipeline.tests.unit.test_hermes_media import _page, _probe
from trajectory_pipeline.tests.unit.test_hermes_preview import QQ_URL, _qq
from trajectory_pipeline.tests.unit.test_hermes_recovery import _call
from trajectory_pipeline.tests.unit.test_hermes_wait import _loading_player


DRM = "该视频因版权方安全保密级别较高，当前浏览器不支持加密播放\n错误码：\n70013080.14"
PROMO = "会员中心\n双12特惠购\n黄金年卡低至5.4折\n立即购买"
MOVIE = dict(title="星河-电影-完整版视频在线观看-爱奇艺", seconds=6000)
OPTIONS = [dict(id=1, host="video.test", text="星河", rank=2)]


@pytest.mark.parametrize("version", ["国语版", "粤语版", "普通话版", "英语版", "原声版"])
def test_language_editions_keep_content_guards(version):
    name = "功夫" + version
    assert not player.wrong_content("功夫", name + "-电影-高清正版在线观看", name)
    for extra in ("女足", "2", "讲解", " 预告", "-影评"):
        assert player.wrong_content("功夫", name + extra)
    assert player.wrong_content("功夫", name, "功夫女足")
    assert player.wrong_content("功夫", "功夫大战")


def test_encrypted_playback_stops_before_reload(monkeypatch):
    session, _ = _qq(monkeypatch)
    session.steps = 0
    session.job["alternatives"] = OPTIONS
    session.browser.browser_navigate.reset_mock()
    session._eval = Mock(side_effect=[dict(_empty(), body_text=DRM)])
    receipt = _call(session, "inspect")
    error = session.evidence["error"]
    assert error == "encrypted_playback_unsupported"
    assert receipt["decision"]["alternatives"] == OPTIONS and "access" not in receipt
    assert access_diagnosis(session.evidence, "unresolved") == "environment_incompatible"
    assert session.stats["recoveries"] == session.stats["polls"] == 0
    session.browser.browser_navigate.assert_called_once_with(QQ_URL, "id")


@pytest.mark.parametrize("change", [
    dict(url="https://other.test/movie"), dict(page_title="其他影片"),
    dict(body_text="70013080.14"), dict(body_text=DRM + "\n开通会员后观看正片 VIP专享"),
])
def test_environment_diagnosis_requires_consistent_evidence(change):
    page = dict(_empty(), body_text=DRM)
    page.update(change)
    assert page_barrier(page, "星河") != "encrypted_playback_unsupported"


def _iqiyi(monkeypatch, *, movie=MOVIE, ad_count=3, offer_count=1, trial=False, bad_sample=False):
    session, loading = _loading_player()
    session.job["alternatives"] = OPTIONS
    url = loading["url"]
    ad = dict(_page("ad", 30, 15, body="广告播放中"), url=url)
    offer = dict(_page("ad", 30, 20, body=PROMO), url=url)
    text = "正在试看，开通会员观看完整正片" if trial else ""
    main = dict(_page("main", 6000, 1, body=PROMO, movie=movie, media_title="星河", text=text), url=url)
    samples = []
    for t in (2, 4):
        sample = dict(_probe("main", t, t * 20, duration=6000), url=url, visible_text=PROMO)
        sample["primary"].update(movie=movie, media_title="星河", text=text)
        samples.append(sample)
    if bad_sample:
        samples[-1]["primary"]["movie"] = dict(MOVIE, seconds=30)
    offers = [dict(offer, primary=dict(offer["primary"], position=20 + i)) for i in range(offer_count)]
    rows = [ad] * ad_count + offers + [main, main, main, *samples, main]
    session._eval = Mock(side_effect=[deepcopy(row) for row in rows])
    monkeypatch.setattr(player.time, "sleep", lambda _: None)
    receipt = _call(session, "inspect")
    if not session.closed:
        receipt = _call(session, "verify")
    session.browser.browser_click.assert_not_called()
    return session, receipt


def test_promo_polling_starts_after_preroll(monkeypatch):
    session, receipt = _iqiyi(monkeypatch)
    assert session.stats["polls"] == 4
    assert session.stats["offer_review"]
    assert player.verified_playback(session.evidence, receipt, "星河")
    assert session.evidence["media_proof"]["previous"]["source"] == "ad"
    forged = deepcopy(session.evidence)
    forged["media_proof"]["movie_players"][0]["movie"]["seconds"] = 30
    assert not player.verified_playback(forged, receipt, "星河")
    del session.evidence["media_proof"]["movie_players"]
    assert not player.verified_playback(session.evidence, receipt, "星河")


@pytest.mark.parametrize("movie", [None, dict(MOVIE, seconds=30), dict(MOVIE, title="星河战队-电影")])
def test_unverified_offer_can_nominate_but_cannot_pass(monkeypatch, movie):
    session, receipt = _iqiyi(monkeypatch, movie=movie)
    assert session.evidence["error"] == "offer_unverified"
    assert not receipt["verified"] and receipt["decision"]["alternatives"] == OPTIONS
    assert "first" not in session.evidence


def test_continuing_preroll_source_does_not_consume_offer_retries(monkeypatch):
    session, receipt = _iqiyi(monkeypatch, offer_count=5)
    assert session.stats["polls"] == 8
    assert player.verified_playback(session.evidence, receipt, "星河")
    assert session.evidence["media_proof"]["previous"]["position"] == 24


def test_movie_metadata_change_between_samples(monkeypatch):
    session, receipt = _iqiyi(monkeypatch, bad_sample=True)
    assert not receipt["verified"] and session.evidence["error"] == "offer_unverified"


def test_local_trial_overrides_movie_metadata(monkeypatch):
    session, receipt = _iqiyi(monkeypatch, trial=True)
    assert receipt["access"] == "partial_free" and "alternatives" not in receipt["decision"]
    assert not player.verified_playback(session.evidence, receipt, "星河")
