from unittest.mock import Mock

import pytest

from trajectory_pipeline.executor.hermes_access import page_barrier, unavailable_redirect
from trajectory_pipeline.executor.hermes_routes import HermesRoutes
from trajectory_pipeline.executor.steps.visit import VisitResult
from trajectory_pipeline.tests.unit.test_hermes_player import PAGE, URL, _session
from trajectory_pipeline.tests.unit.test_hermes_recovery import _call, _snapshot
from trajectory_pipeline.tests.unit.test_hermes_routes import FIRST, HOSTS, SECOND, _candidates, _failure

MENU = [{"id": 2, "host": "second.test", "text": "星河", "rank": 3}]
PROMO = "开通会员·新客特惠\n首月12元\n外站付费播放"
DEAD = dict(PAGE, page_title="视频去哪了呢？", video_tag_count=0,
            body_text="视频不见了？\n3秒后为您自动跳转至首页")
SEARCH = dict(PAGE, page_title="搜索结果", url="https://video.test/so/q_1",
              video_tag_count=0, body_text=PROMO)


def _start(page, doc=1):
    session = _session()
    session.job["alternatives"] = MENU
    session._eval = Mock(side_effect=lambda expr: dict(page, document_id=doc))
    return session


def test_lost_page_keeps_only_next_site_decision():
    session = _start(DEAD)
    receipt = _call(session, "inspect")
    decision = receipt["decision"]
    assert decision["reason"] == "unavailable_redirect"
    assert decision["stop"] and not decision["options"] and decision["alternatives"] == MENU
    assert not receipt.get("access") and not receipt["verified"]
    with pytest.raises(ValueError):
        _call(session, "click", ref="e1")
    session.browser.browser_click.assert_not_called()


@pytest.mark.parametrize("change", [dict(video_tag_count=1), dict(page_title="星河"),
                                    dict(body_text="视频不见了？"), dict(degraded=["links"])])
def test_redirect_requires_combined_evidence(change):
    assert not unavailable_redirect(dict(DEAD, **change))


def test_changed_document_cannot_act_with_old_reference():
    session = _start(PAGE, 2)
    receipt = _call(session, "search", ref="e1")
    assert receipt["decision"]["reason"] == "页面已变化"
    assert receipt["decision"]["alternatives"] == MENU and session.closed
    session.browser.browser_type.assert_not_called()
    session.browser.browser_press.assert_not_called()


@pytest.mark.parametrize("reason", ["页面已变化", "搜索页已变化", "观察期间发生跳转",
                                    "等待期间页面已变化", "target_unconfirmed", "unavailable_redirect"])
def test_switch_requires_paired_nomination(reason):
    candidates = _candidates(FIRST, URL, SECOND)
    routes = HermesRoutes(candidates, HOSTS, 3, 1)
    menu = routes.options(0, {})
    trace = _failure(menu, 2, reason)
    result = VisitResult(candidate=candidates[0], hermes_trace=trace)
    routes.advance(0, result, menu, {})
    assert routes.queue[1].url == SECOND
    assert trace["meta"]["recovery"]["strategy"] == "agent"


def test_search_card_does_not_imply_player_gate():
    session = _start(SEARCH)
    _snapshot(session, '- textbox "搜索" [e1]\n- button "播放" [e2]\n'
                       '- link "星河" [e3]:\n  - /url: /movie\n'
                       '- link "星河 VIP专享" [e4]:\n  - /url: /vip\n'
                       '- link "星河" [e5]:\n  - /url: https://other.test/movie')
    receipt = _call(session, "inspect")
    assert not session.closed and session.search_only
    assert receipt["decision"]["options"] == [dict(action="click", ref="e3"), dict(action="search", ref="e1")]
    assert "error" in _call(session, "click", ref="e2")
    session.browser.browser_click.assert_not_called()


def test_search_rechecks_before_submit():
    session = _start(SEARCH)
    _snapshot(session, '- textbox "搜索" [e1]')
    session.browser.browser_type.return_value = '{"success":true}'
    session.browser.browser_press.return_value = '{"success":true}'
    _call(session, "inspect")
    assert "error" not in _call(session, "search", ref="e1")
    session.browser.browser_type.assert_called_once_with("e1", "星河", "id")
    session.browser.browser_press.assert_called_once_with("Enter", "id")


@pytest.mark.parametrize("body", ["开通会员后观看正片 VIP专享", "请输入验证码，访问过于频繁", "请登录后继续观看"])
def test_strong_gate_never_offers_navigation_or_model_switch(body):
    page = dict(SEARCH, body_text=body, page_title="星河 搜索")
    session = _start(page)
    receipt = _call(session, "inspect")
    assert session.closed and not receipt["decision"].get("alternatives")
    assert page_barrier(page, "星河") != "subscription_wall"
    session.browser.browser_click.assert_not_called()


@pytest.mark.parametrize("primary", [dict(index=0, duration=60), dict(text="开通会员后观看正片 VIP专享")])
def test_navigation_exception_requires_absent_player_and_no_gate(primary):
    session = _start(dict(SEARCH, primary=primary))
    result = _call(session, "inspect")
    assert session.closed and session.evidence["error"] == "paywall"
    assert not result["decision"].get("alternatives")


def test_unrelated_player_with_promotion_is_not_a_subscription_negative():
    session = _start(dict(PAGE, page_title="颁奖片段", body_text=PROMO))
    result = _call(session, "inspect")
    assert result["decision"]["reason"] == "target_unconfirmed"
    assert result["decision"]["alternatives"] == MENU
    assert "access" not in result
