import json

import pytest

from trajectory_pipeline.common.runtime_env import render_env_block
from trajectory_pipeline.evaluation.trajectory_eval import native, rubric_review, rubric_v2
from trajectory_pipeline.native_traces import project_run
from trajectory_pipeline.tests.unit.test_native_quality import _Judge, reference, run
from trajectory_pipeline.tests.unit.test_native_traces import archive


@pytest.fixture
def target(run):
    node = project_run(run)[1]
    node["messages"][0]["content"] = "你是智能助手。Hermes Agent\n" + render_env_block({
        "system": "Linux", "platform": "x64", "shell": "bash", "time": "2026-12-21T10:00:00Z",
    })
    node["tools"][0]["function"]["parameters"]["required"] = ["action"]
    row = native.evaluate_runs({"a": run}).trajectories[1]
    return node, row


def test_shadow_and_legacy(run, reference):
    report = native.evaluate_runs({"a": run}, gold=reference, llm_client=_Judge())
    shadow = report.model_metrics["native"]["rubric_v2"]
    task, = shadow["runs"]
    parent, child = task["nodes"]
    assert report.release.decision == "go"
    assert shadow["mode"] == "shadow"
    assert set(task["items"]) == {"C1", "D4"}
    assert len(shadow["evidence"]) == 15
    assert parent["items"]["D3"]["state"] == "not_applicable"
    assert parent["items"]["D1"]["score"] == 5
    assert child["items"]["D1"]["state"] == "unverified"
    assert child["playback_level"] == "E4"
    assert child["items"]["D3"]["score"] == 5
    assert shadow["coverage"]["D3"] == 1
    assert shadow["coverage"]["B3"] is None
    assert task["business_success"] and task["quality"] == "quarantine"
    assert "A2" in task["failed_gates"]
    assert task["items"]["D4"]["score"] is None


@pytest.mark.parametrize(("action", "snapshot", "expected"), [
    ("click", '- button "播放" [e1]', "observed"),
    ("search", '- searchbox "搜索" [e1]', "observed"),
    ("search", '- button "播放" [e1]', "wrong_control"),
    ("click", '- button "登录" [e1]', "wrong_control"),
    ("click", '- link "播放" [e1]\n  - /url: https://other.test/1', "wrong_control"),
    ("click", '- button "播放" [e1]\n- button "登录" [e1]', "unobserved_ref"),
])
def test_control_purpose(target, action, snapshot, expected):
    node, row = target
    ctx = node["meta"]["execution"]
    node["messages"][4]["tool_calls"][0]["function"]["arguments"] = json.dumps(dict(action=action, ref="e1"))
    node["messages"][3]["content"] = json.dumps(dict(snapshot=snapshot, url=ctx["url"]))
    assert rubric_v2.audit_node(node, row)["items"]["B3"]["controls"] == [(4, expected)]
    node["messages"][5]["content"] = json.dumps(dict(executed=False, error="stale_ref"))
    assert rubric_v2.audit_node(node, row)["items"]["B3"]["controls"] == [(4, "not_executed")]


@pytest.mark.parametrize(("reason", "flag"), [
    ("login_required", "F5"), ("subscription_wall", "F5"), ("partial_free", "F4"),
    ("preroll", "F4"), ("wrong_episode", "F4"), ("wrong_content", "F4"),
])
def test_obstacle_overrides_progress(target, reason, flag):
    node, row = target
    ctx = node["meta"]["execution"]
    msg = node["messages"][-2]
    receipt = json.loads(msg["content"])
    if reason == "preroll":
        receipt["preroll"] = True
    elif reason == "wrong_episode":
        ctx["user_prompt"] = "找第2集"
        ctx["evidence"]["final"]["page_title"] = ctx["title"] + " 第1集"
    elif reason == "wrong_content":
        ctx["evidence"]["media_proof"] = {"media_title": "其他视频"}
    else:
        receipt["access"] = reason
    msg["content"] = json.dumps(receipt)
    result = rubric_v2.audit_node(node, row)
    assert result["playback_level"] == "E3"
    assert result["items"]["D3"]["reason"] == reason
    assert result["flags"] == [flag]


def test_system_and_tool_scope(target):
    node, row = target
    items = rubric_v2.audit_node(node, row)["items"]
    assert all(items[key]["passed"] for key in ("A1", "A2", "A4", "A5"))
    assert items["C2"]["score"] is None
    node["messages"][0]["content"] = "轨迹合成时的运行环境：" + node["messages"][0]["content"]
    node["tools"] = []
    result = rubric_v2.audit_node(node, row)
    assert not result["items"]["A2"]["passed"]
    assert "F1" in result["flags"]
    assert result["items"]["B1"]["score"] is None


@pytest.mark.parametrize("args", [{}, {"action": 3}, {"action": "click", "ref": "e6"}])
def test_params_and_component(target, args):
    node, row = target
    node["messages"][4]["tool_calls"][0]["function"]["arguments"] = json.dumps(args)
    node["messages"][3]["content"] = json.dumps({"snapshot": "[e1] Play"})
    items = rubric_v2.audit_node(node, row)["items"]
    assert items["A1"]["passed"]
    if "ref" in args:
        assert items["B3"]["controls"] == [(4, "unobserved_ref")]
        assert items["B3"]["score"] == 2
        node["messages"][3]["content"] = json.dumps({"snapshot": "[e1]", "truncated": True})
        assert rubric_v2.audit_node(node, row)["items"]["B3"]["score"] is None
    else:
        assert items["B1"]["messages"] == [4]


@pytest.mark.parametrize("fault", ["missing_result", "truncation", "wrong_id"])
def test_incomplete_trace(target, fault):
    node, row = target
    if fault == "missing_result":
        node["messages"].pop(-2)
    elif fault == "truncation":
        node["messages"][-1]["finish_reason"] = "length"
    else:
        node["messages"][-2]["tool_call_id"] = "unrelated"
    assert "F2" in rubric_v2.audit_node(node, row)["flags"]


@pytest.mark.parametrize(("key", "value", "flag"), [
    ("preview_proof", {}, "F4"), ("error", "wrong_content", "F4"), ("blocked", {}, "F5"),
])
def test_false_playback_vs_honest_failure(target, key, value, flag):
    node, row = target
    ctx = node["meta"]["execution"]
    ctx["evidence"][key] = value
    result = rubric_v2.audit_node(node, row)
    assert result["playback_level"] == "E3"
    assert result["flags"] == [flag]
    assert result["items"]["D3"]["score"] == 1
    ctx["success"] = False
    node["messages"][-1]["content"] = '{"reached": false}'
    result = rubric_v2.audit_node(node, row)
    assert not result["flags"]
    assert result["items"]["D3"]["score"] is None


def test_evidence_ladder(target):
    node, row = target
    ev = node["meta"]["execution"]["evidence"]
    ev.pop("second")
    for level in ("E2", "E1", "E0"):
        result = rubric_v2.audit_node(node, row)
        assert result["playback_level"] == level
        assert result["items"]["D3"]["state"] == "unverified"
        assert result["items"]["D3"]["score"] is None
        if level == "E2":
            ev["final"]["video_tag_count"] = 0
        else:
            ev.clear()


def test_conflicting_last_page(target):
    node, row = target
    node["messages"][-2]["content"] = json.dumps({"url": "https://video.test/other", "verified": True})
    result = rubric_v2.audit_node(node, row)
    assert result["playback_level"] != "E4"
    for key in ("B2", "D3"):
        assert result["items"][key]["state"] == "conflicting"
        assert result["items"][key]["score"] is None


def test_blind_calibration(run):
    audit = native.evaluate_runs({"a": run}).model_metrics["native"]["rubric_v2"]
    form = rubric_review.prepare(audit)
    row, = form["rows"]
    assert all(v is None for unit in row["units"].values() for v in unit.values())
    with pytest.raises(ValueError, match="Invalid human"):
        rubric_review.compare(audit, form)
    row.update(signed_by="manual-review", flags=["F3"], acceptable=False, evidence="test fixture")
    for unit in row["units"].values():
        for dim in unit:
            unit[dim] = False if dim.startswith("A") else 3
    result = rubric_review.compare(audit, form)
    assert result["dimensions"]["C1"] == {"abstained": 1}
    assert result["dimensions"]["A2"] == {"agree": 2}
    assert result["decisions"] == {"unacceptable": 1}
    assert result["agreement"]["C1"] is result["false_quarantine_rate"] is None
    assert result["agreement"]["A2"] == 1
    assert result["missed_quarantine_rate"] == 0
    row["archive"] = "unrelated"
    with pytest.raises(ValueError, match="Unknown"):
        rubric_review.compare(audit, form)
