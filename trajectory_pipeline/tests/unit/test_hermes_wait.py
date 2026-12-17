from unittest.mock import Mock

import pytest

from trajectory_pipeline.evaluation.trajectory_eval.native import evaluate_runs
from trajectory_pipeline.executor import hermes_player as player
from trajectory_pipeline.orchestration.registry import Budget
from trajectory_pipeline.tests.unit.test_hermes_player import PAGE, URL, _sample, _session
from trajectory_pipeline.tests.unit.test_hermes_recovery import _call, _simulate
from trajectory_pipeline.tests.unit.test_native_traces import archive


def test_adaptive_countdown_and_checkpoint(monkeypatch):
    session = _session()
    session.checkpoint = Mock()
    ad = dict(PAGE, body_text="精彩即将开始")
    countdown = dict(PAGE, body_text="131\n黄金关闭此广告")
    sleep = _simulate(monkeypatch, session, [ad, countdown, PAGE, PAGE])
    result = _call(session, "verify")
    assert result["verified"] and session.steps == 2
    assert [c.args[0] for c in sleep.call_args_list] == [2, 5, player.PROBE_WAIT_S]
    assert session.stats["wait_ms"] == 7000
    assert session.stats["polls"] == 2
    assert session.stats["events"][1]["countdown"] == 131
    assert session.checkpoint.call_args.args == ("player_verified",)


def test_membership_prices_without_player_state_fail_closed(monkeypatch):
    promo = "97秒后可跳过广告\n黄金关闭此广告\n开通会员\n连续包年\n¥238\n立即购买"
    assert player.subscription_wall_evidence(promo)
    ad = dict(PAGE, body_text=promo)
    session = _session()
    _simulate(monkeypatch, session, [ad])
    assert "error" in _call(session, "verify")
    assert session.evidence["error"] == "paywall"
    session.browser.browser_click.assert_not_called()


@pytest.mark.parametrize("gate", ["开通会员后观看正片 VIP专享", "会员可跳过广告"])
def test_skip_timer_preserves_real_gate(monkeypatch, gate):
    session = _session()
    promo = "97秒后可跳过广告\n开通会员\n连续包年\n¥238\n立即购买\n"
    _simulate(monkeypatch, session, [dict(PAGE, body_text=promo + gate)])
    assert "error" in _call(session, "verify")
    assert session.evidence["error"] == "paywall"


def _loading_player():
    session = _session()
    session.job["hosts"] = ["www.iqiyi.com"]
    session.last = None
    ad = dict(PAGE, url="https://www.iqiyi.com/v_1.html",
              page_title="爱奇艺-在线视频网站-海量正版高清视频在线观看",
              body_text="了解详情\n106秒后可跳过广告\n会员关闭此广告\n首月特惠")
    session.job["url"] = ad["url"]
    return session, ad


@pytest.mark.parametrize("extra", ["", "\n会员可跳过广告", "\n开通会员后观看正片 VIP专享"])
@pytest.mark.parametrize("control,remaining", [("11秒后可跳过广告", 11), ("跳过广告", None)])
def test_skip_hint_during_title_load(monkeypatch, extra, control, remaining):
    session, ad = _loading_player()
    video = dict(source="main", position=2, duration=2633, readyState=4, index=0)
    ready = dict(PAGE, url=ad["url"], body_text="星河 第1集\n46分钟", primary=video)
    body = f"了解详情 可跳过广告\n{control}\n黄金关闭此广告\n开通会员\n连续包年\n¥148\n立即购买"
    late = dict(ready, body_text=body + extra + "\n星河 第1集\n46分钟",
                primary=dict(video, source="preroll", duration=30))
    _simulate(monkeypatch, session, [ad, late, ready, ready])
    result = _call(session, "inspect")
    if "观看正片" in extra:
        assert session.evidence["error"] == "paywall"
    else:
        assert result["wait_polls"] == 2 and not result["verified"]
        assert session.stats["events"][1]["countdown"] == remaining
        session.browser.browser_click.assert_not_called()


def test_loading_title_only_allows_passive_wait(monkeypatch):
    session, ad = _loading_player()
    ready = dict(PAGE, url=ad["url"])
    _simulate(monkeypatch, session, [ad, ready, ready])
    result = _call(session, "inspect")
    assert result["wait_polls"] == 1 and not result["verified"]
    assert result["title"] == "星河" and session.stats["events"][0]["countdown"] == 106
    session.browser.browser_click.assert_not_called()


@pytest.mark.parametrize("change", [
    dict(page_title="另一部影片"), dict(body_text="广告结束"),
    dict(url="https://www.iqiyi.com/v_2.html"),
    dict(body_text="106秒后可跳过广告\n开通会员后观看正片 VIP专享"),
])
def test_loading_title_cannot_authorize_other_content(monkeypatch, change):
    session, ad = _loading_player()
    _simulate(monkeypatch, session, [ad, dict(ad, **change)])
    assert "error" in _call(session, "inspect")
    assert session.closed and "blocked" in session.evidence
    assert "first" not in session.evidence


def test_pending_title_disallows_interaction_even_after_ad(monkeypatch):
    session, ad = _loading_player()
    _simulate(monkeypatch, session, [ad, dict(PAGE, url=ad["url"])])
    session._page(read_only=True)
    with pytest.raises(ValueError, match="目标片名未确认"):
        session._page(read_only=False)


def test_generic_title_exception_is_site_scoped(monkeypatch):
    session, ad = _loading_player()
    session.job.update(hosts=["video.test"], url=URL)
    _simulate(monkeypatch, session, [dict(ad, url=URL)])
    assert "error" in _call(session, "inspect")
    assert session.evidence["error"] == "paywall"


def test_loading_title_wait_is_bounded(monkeypatch):
    session, ad = _loading_player()
    session.wait_remaining = 2
    _simulate(monkeypatch, session, [ad, ad, ad])
    result = _call(session, "inspect")
    assert result["wait_exhausted"] and session.closed and not result["verified"]


def test_budget_is_shared_across_actions(monkeypatch):
    session = _session()
    session.wait_remaining = 4
    ad = dict(PAGE, body_text="精彩即将开始")
    sleep = _simulate(monkeypatch, session, [ad, PAGE, PAGE, ad, ad, ad])
    assert not _call(session, "inspect")["preroll"]
    result = _call(session, "verify")
    assert result["wait_exhausted"] and not result["verified"] and session.closed
    assert sleep.call_count == 2
    assert session.stats["polls"] == 2
    assert session.wait_remaining == 0


def test_read_timeout_does_not_replay_action(monkeypatch):
    session = _session()
    ad = dict(PAGE, body_text="精彩即将开始")
    _simulate(monkeypatch, session, [ad, PAGE, PAGE, PAGE])
    session.browser.browser_snapshot.side_effect = [
        '{"success":true,"snapshot":"ad"}', TimeoutError(),
        '{"success":true,"snapshot":"title"}', '{"success":true,"snapshot":"title"}',
    ]
    assert _call(session, "verify")["verified"]
    assert session.stats["recoveries"] == 1
    assert session.browser.browser_navigate.call_count == 1
    session.browser.browser_click.assert_not_called()


@pytest.mark.parametrize("source,position,expected", [
    ("ad", 25, False), ("ad", 1, True), ("movie", 25, True),
])
def test_ad_timeline(monkeypatch, source, position, expected):
    session = _session()
    session.ad_media = {"ad": 20}
    monkeypatch.setattr(player.time, "sleep", lambda _: None)
    samples = [
        dict(url=URL, document_id=1, sources=[source], sample=_sample(t),
             primary=dict(index=0, source=source, position=t))
        for t in (position, position + 2)
    ]
    monkeypatch.setattr(session, "_eval", Mock(side_effect=samples))
    assert session._verify((1, URL)) is expected
    assert ("first" in session.evidence) is expected


def test_other_video_cannot_prove_main_video_progress():
    first = dict(primary_index=1, media=[_sample(1)["media"][0], _sample(0)["media"][0]])
    second = dict(primary_index=1, media=[_sample(3)["media"][0], _sample(0)["media"][0]])
    assert not player.playback_progress(first, second)
    second["primary_index"] = 0
    assert not player.playback_progress(first, second)


def test_static_membership_offer_after_pre_roll(monkeypatch):
    session = _session()
    promo = "琅琊榜 第1集\n01:27\n42:25\n选集\n开通会员关闭此广告\n黄金VIP\n连续包年"
    ad = dict(PAGE, body_text="131\n黄金关闭此广告\n开通会员")
    content = dict(PAGE, body_text=promo)
    _simulate(monkeypatch, session, [ad, content, content], sample_text=promo)
    result = _call(session, "verify")
    assert result["verified"] and result["wait_polls"] == 1
    assert player.verified_playback(session.evidence, result)
    assert player.preroll_visible(content, "广告倒计时")
    assert player.preroll_visible(dict(PAGE, body_text="开通会员关闭此广告"))
    assert player.preroll_visible(dict(PAGE, body_text=promo + "\n12\n开通会员关闭此广告"))


def test_wait_budget_config():
    fields = dict(max_candidates=1, agent_max_steps=3, per_site_timeout_s=100)
    assert Budget(**fields).hermes_wait_s == 180
    assert Budget(**fields, hermes_wait_s=0).hermes_wait_s == 0
    with pytest.raises(ValueError):
        Budget(**fields, hermes_wait_s=-1)


def test_execution_metrics_include_rejected_nodes(archive):
    trace = archive["visits"][0]["hermes_trace"]
    trace["evidence"].update(error="paywall", execution=dict(wait_ms=7000, polls=2, recoveries=1))
    for node in archive["visits"] + archive["intermediates"]:
        node["hermes_trace"]["meta"].update(elapsed_ms=15000, usage=dict(
            requests=3, latency_ms=3000, prompt_tokens=100, completion_tokens=50))
    result = evaluate_runs({"a": archive})
    stats = result.model_metrics["native"]["execution"]
    assert stats["failures"] == {"paywall": 1}
    assert stats["wait_ms"] == 7000 and stats["requests"] == 6
    assert stats["prompt_tokens"] == 200 and stats["completion_tokens"] == 100
    assert stats["elapsed_ms"] == 30000 and stats["recoveries"] == 1
