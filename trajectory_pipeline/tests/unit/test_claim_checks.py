import pytest

from trajectory_pipeline.assembler.retrieval_view import ControlMismatch, _check_operations, _check_snapshot
from trajectory_pipeline.executor.claim_checks import claim_findings
from trajectory_pipeline.executor.hermes_player import playback_obstacle
from trajectory_pipeline.executor.retrieval import answer_issues


URL = "https://tv.test/play"
FACTS = [dict(url=URL, success=True, series_access="unknown")]


@pytest.mark.parametrize(("text", "issue"), [
    ("仅实测第1集，但无需登录即可观看", "unsupported_no_login"),
    ("免登录观看", "unsupported_no_login"),
    ("不登录也能看", "unsupported_no_login"),
    ("必须登录才能观看", "unsupported_login_required"),
    ("登录后才可播放", "unsupported_login_required"),
    ("前6集免费", "unsupported_free_scope"),
    ("第1集无需会员", "unsupported_free_scope"),
    ("必须购买本片", "unsupported_paid_access"),
    ("全 **80** 集均可以正常播放", "unsupported_series_access"),
    ("80集全部可看", "unsupported_series_access"),
    ("可以完整观看", "unsupported_full_playback"),
])
def test_sample_cannot_establish_access(text, issue):
    assert issue in answer_issues(f"{URL}。{text}", FACTS)
    assert claim_findings(text, FACTS)[0]["state"] == "unverified"


@pytest.mark.parametrize("text", [
    "本次未进行登录操作，无法确认是否免费或需要登录。",
    "仅实测第1集，未逐集验证，不代表全集可播。",
    "不保证每一集都可独立播放或完全免费。",
    "页面提示免费试看，实际未验证正片。",
    "其余集数是否免费尚不清楚。",
    "无法确认是否无需登录。",
    "目录共80集，其余未验证。",
    "不能据此断定全剧每集都可免费播放。",
    "> 单集验证 ≠ 全剧每集可播。",
])
def test_preserve_scope_limits(text):
    assert not claim_findings(text, FACTS)


def test_contradictions_remain_site_specific():
    failed = [dict(success=False, reason="login_required", url="https://other.test")]
    assert not claim_findings("需要登录，未能验证播放", failed)
    assert claim_findings("无需登录", failed)[0]["state"] == "conflicting"
    assert claim_findings("无需登录", failed + FACTS)[0]["state"] == "unverified"
    failed[0]["reason"] = "subscription_wall"
    assert claim_findings("免费观看", failed)[0]["state"] == "conflicting"


@pytest.mark.parametrize(("text", "media", "expected"), [
    ("广告剩余15秒", "武林外传 第1集", "preroll"),
    ("免费试看6分钟", "武林外传 第1集", "partial_free"),
    ("", "武林外传 第2集", "wrong_episode"),
    ("", "武林外传 预告片", "wrong_content"),
    ("", "武林外传 第1集", ""),
])
def test_active_player(text, media, expected):
    evidence = dict(
        final=dict(page_title="武林外传 第1集", body_text="登录 注册 推荐其他影片免费试看"),
        media_proof=dict(media_title=media, player_text=text),
    )
    assert playback_obstacle(evidence, {"verified": True}, "武林外传") == expected


def test_fresh_snapshot_must_still_bind_the_same_control():
    parent = dict(name="site_click", arguments={"ref": "e1"})
    snapshot = '- link "第1集" [e1]\n  - /url: /episode/1'
    previous = dict(snapshot=snapshot)
    _check_snapshot(parent, previous, snapshot + '\n- button "登录" [e2]')
    for changed in (None, snapshot.replace("第1集", "广告"), snapshot.replace("/1", "/2")):
        with pytest.raises(ControlMismatch):
            _check_snapshot(parent, previous, changed)


def test_check_browser_operations():
    search = dict(name="site_search", arguments={"ref": "e1"})
    click = dict(name="site_click", arguments={"ref": "e1"})
    typed = ("type", {"ref": "e1", "text": "武林外传"}, True)
    enter = ("press", {"key": "Enter"}, True)
    pressed = ("click", {"ref": "e1"}, True)
    _check_operations(search, "success", [typed, enter], "武林外传")
    _check_operations(click, "success", [pressed], "武林外传")
    _check_operations(click, "blocked", [], "武林外传")
    for ops in ([], [enter, typed], [typed], [pressed], [typed, (*enter[:2], False)]):
        with pytest.raises(ValueError):
            _check_operations(search, "success", ops, "武林外传")
    with pytest.raises(ValueError):
        _check_operations(search, "success", [typed, enter], "其他影片")
    with pytest.raises(ValueError):
        _check_operations(click, "blocked", [pressed], "武林外传")
    with pytest.raises(ValueError):
        _check_operations(click, "success", [("click", {"ref": "e2"}, True)], "武林外传")
