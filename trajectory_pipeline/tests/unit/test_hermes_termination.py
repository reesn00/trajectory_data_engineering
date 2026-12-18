import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from trajectory_pipeline.executor import _hermes_worker as worker
from trajectory_pipeline.tests.unit.test_hermes_initialization import _empty, _ready, _start
from trajectory_pipeline.tests.unit.test_hermes_preview import QQ_URL
from trajectory_pipeline.tests.unit.test_hermes_recovery import _call


def _pending(**fields):
    page = dict(_empty(2), page_title="腾讯视频", video_tag_count=2,
                body_text="会员专区\n00:00 / 00:00\n30 VIP可关闭该广告")
    page.update(fields)
    return page


def test_reload_waits_for_title_before_verification(monkeypatch):
    session, receipt = _start(monkeypatch, [_empty()] * 6 + [_pending(), _ready(), _ready()])
    assert receipt["decision"]["options"] == [{"action": "verify"}]
    assert not receipt["verified"] and session.loading_key is None
    states = [e["state"] for e in session.stats["events"]]
    assert states.count("await_target_title") == states.count("player_reload") == 1


@pytest.mark.parametrize("page, reason", [
    (_pending(), "player_load_timeout"),
    (_pending(body_text="开通会员后观看正片 VIP专享"), "paywall"),
    (_pending(page_title="其他电影"), "wrong_content"),
    (_pending(document_id=3), "加载期间仅允许同页观察"),
])
def test_pending_guard_stops(monkeypatch, page, reason):
    session, receipt = _start(monkeypatch, [_empty()] * 6 + [_pending()] + [page] * 5)
    assert receipt["decision"]["stop"] and session.evidence["error"] == reason
    assert "first" not in session.evidence and session.browser.browser_navigate.call_count == 2


def test_paused_player_switches_to_play_after_failed_probe(monkeypatch):
    session, _ = _start(monkeypatch, [_ready(paused=True)] * 4)
    monkeypatch.setattr(session, "_verify", Mock(return_value=False))
    decision = _call(session, "verify")["decision"]
    assert decision["reason"] == "resume_playback"
    assert decision["options"] == [{"action": "click", "ref": "e1"}]


def test_two_stalls_require_alternative(monkeypatch):
    session, _ = _start(monkeypatch, [_ready()] * 8)
    session.job["steps"] = 6
    monkeypatch.setattr(session, "_verify", Mock(return_value=False))
    _call(session, "verify")
    assert _call(session, "verify")["decision"]["options"] == [{"action": "click", "ref": "e1"}]
    assert _call(session, "verify")["decision"]["stop"]
    assert session._verify.call_count == 2


def test_terminal_request_removes_tools_but_preserves_schema(monkeypatch, tmp_path):
    hooks = {}
    browser = Mock()

    class Agent:
        def __init__(self, **kwargs):
            def register_tool(**kw):
                self.tools = [{"function": kw["schema"]}]
                self.handle = kw["handler"]

            worker._register(SimpleNamespace(register_tool=register_tool, register_hook=hooks.__setitem__))

        def run_conversation(self, task_id, **kwargs):
            for i in range(2):
                hooks["pre_api_request"](system_prompt="system", api_request_id=str(i),
                                         tool_count=len(self.tools))
                hooks["post_api_request"](assistant_message=SimpleNamespace(content="text"),
                                          model="test", api_request_id=str(i), api_duration=0)
                if not i:
                    result = self.handle({"action": "verify"}, task_id=task_id)
                    assert json.loads(result)["decision"]["stop"]
                    hooks["post_tool_call"](tool_call_id="x", result=result, status="error")
                    assert not self.tools
                    assert hooks["pre_tool_call"]("player_step", {})["action"] == "block"
            return {"messages": []}

    monkeypatch.setitem(sys.modules, "run_agent", SimpleNamespace(AIAgent=Agent))
    monkeypatch.setitem(sys.modules, "test.camofox_tools", browser)
    monkeypatch.setenv("TRAJECTORY_LLM_BASE_URL", "https://example.test")
    monkeypatch.setenv("TRAJECTORY_LLM_API_KEY", "test")
    trace = worker._run(dict(node="player", task_id="test", title="星河", goal="播放", minimum=1,
                             url=QQ_URL, steps=6, model="test", checkpoint=str(tmp_path / "node.json")))
    assert trace["tools"][0]["function"]["name"] == "player_step"
    assert trace["evidence"]["execution"]["request_tool_counts"] == [1, 0]
    browser.cleanup_task.assert_called_once()
