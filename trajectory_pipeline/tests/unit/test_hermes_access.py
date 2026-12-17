import json
from copy import deepcopy
from unittest.mock import Mock

import pytest

from trajectory_pipeline.evaluation.trajectory_eval.acceptance import _negative_audit
from trajectory_pipeline.executor.hermes_access import compare_environments, page_barrier
from trajectory_pipeline.executor.negative_rules import pool_member_keys
from trajectory_pipeline.tests.unit.test_hermes_player import PAGE, URL, _session, _trace, _visit
from trajectory_pipeline.tests.unit.test_hermes_recovery import _call


def _terminal(page):
    session = _session()
    session.evidence.clear()
    session._eval = Mock(return_value=dict(page, document_id=1))
    receipt = _call(session, "inspect")
    trace = _trace()
    trace["evidence"] = session.evidence
    trace.update(task_id="t", title="星河", trajectory_id="node", tool_surface="hermes-player-1")
    trace["messages"] = trace["messages"][:4] + [dict(role="assistant", content='{"reached":false}')]
    trace["messages"][3]["content"] = json.dumps(receipt)
    trace["meta"].update(status="completed", calls=[["inspect", "ok"]])
    return trace


@pytest.mark.asyncio
@pytest.mark.parametrize("heading,body,videos,branch", [
    ("星河", "请登录后继续观看", 0, "login_required"),
    ("星河", "开通会员后观看正片 VIP专享", 0, "subscription_wall"),
    ("404 Not Found", "404 Not Found", 0, "broken"),
    ("星河 影评 - 视频", "星河 影评", 1, "wrong_content"),
])
async def test_confirmed_barriers_and_tamper_rejection(heading, body, videos, branch):
    page = dict(PAGE, page_title=heading, body_text=body, video_tag_count=videos,
                iframe_count=0, elements_total=0)
    trace = _terminal(page)
    visit, record, _, _ = await _visit(trace)
    assert not visit.success and record.ledger.outcomes[0].branch == branch
    run = record.to_json()
    run["run_config"].update(target_runtime="hermes", hermes_target_hosts=["video.test"])
    assert pool_member_keys(run) == {(URL, branch)}
    for key, value in [("task_id", "other"), ("title", "unknown"), ("trajectory_id", "")]:
        changed = deepcopy(run)
        changed["visits"][0]["hermes_trace"][key] = value
        assert not pool_member_keys(changed)
    trace = run["visits"][0]["hermes_trace"]
    trace["messages"][3]["tool_call_id"] = "unpaired"
    assert not pool_member_keys(run)


@pytest.mark.asyncio
@pytest.mark.parametrize("body", ["本片因版权限制无法播放", "请输入验证码，访问过于频繁"])
async def test_contextual_restrictions_never_pooled(body):
    trace = _terminal(dict(PAGE, body_text=body))
    _, record, perceptor, _ = await _visit(trace)
    assert record.ledger.outcomes[0].branch in ("blocked", "unresolved")
    assert not pool_member_keys(record.to_json())
    perceptor.decide.assert_not_called()


@pytest.mark.parametrize("change", [
    dict(page_title="404 Not Found", body_text="404 Not Found"),
    dict(page_title="404 Not Found", body_text="404 Not Found", video_tag_count=0,
         elements_total=1, iframe_count=0),
    dict(page_title="星河 解说", body_text="推荐另一部电影"),
    dict(body_text="推荐 星河解说"),
    dict(body_text="VIP 特惠，开通会员"),
    dict(body_text="前5分钟免费，开通会员后观看正片"),
    dict(page_title="另一部电影", body_text="请登录后继续观看"),
])
def test_weak_or_conflicting_page_evidence(change):
    assert not page_barrier(dict(PAGE, **change), "星河")


def test_environment_contrast_requires_bound_evidence():
    a = dict(task="T012", url=URL, engine="camoufox", checks=[],
             requests=[dict(endpoint="vinfo_proxy", status=200, codes={"ret": 5001}, reason=[])])
    b = dict(a, engine="chrome", requests=[dict(endpoint="vinfo_proxy", status=200, codes={"ret": 0})])
    assert compare_environments(a, b)["observations"][0]["status"] == "business_error"
    a["requests"][0]["reason"] = ["版权"]
    report = compare_environments(a, b)
    assert report["environment_difference"] and not report["pool_eligible"]
    assert report["observations"][0]["status"] == "copyright_signal"
    for bad in [dict(url="other"), dict(engine=a["engine"]), dict(requests=[])]:
        with pytest.raises(ValueError):
            compare_environments(a, dict(b, **bad))

@pytest.mark.asyncio
async def test_pool_audit_requires_exact_evidence_keys(tmp_path):
    trace = _terminal(dict(PAGE, body_text="请登录后继续观看"))
    _, record, _, _ = await _visit(trace)
    run = record.to_json()
    run["run_config"].update(target_runtime="hermes", hermes_target_hosts=["video.test"])
    (tmp_path / "t__12345678.json").write_text(json.dumps(run), encoding="utf8")
    pool = tmp_path / "negative.jsonl"
    row = json.dumps(dict(task_id="t", url=URL, branch="login_required")) + chr(10)
    assert _negative_audit(tmp_path)["missing"] == 1
    pool.write_text(row, encoding="utf8")
    assert _negative_audit(tmp_path)["matches"]
    pool.write_text(row * 2, encoding="utf8")
    assert _negative_audit(tmp_path)["duplicates"] == 1
    pool.write_text(row.replace("login_required", "broken"), encoding="utf8")
    assert _negative_audit(tmp_path)["unexpected"] == 1
