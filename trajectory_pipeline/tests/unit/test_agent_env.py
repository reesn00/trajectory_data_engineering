"""执行前环境快照与 system prompt 落盘回放的一致性。"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from trajectory_pipeline.assembler import schema, task_view
from trajectory_pipeline.executor.actions import StepLog
from trajectory_pipeline.executor.agent_env import (
    collect_runtime_env,
    detect_host_shell,
    render_env_block,
)
from trajectory_pipeline.executor.agent_loop import (
    AgentBudget,
    AgentTask,
    agent_loop,
    build_system_prompt,
)
from trajectory_pipeline.executor.orchestrator import RunRecord
from trajectory_pipeline.llm.schema_parse import extract_json, strip_think
from trajectory_pipeline.perception.base import Observation
from trajectory_pipeline.tests.fakes import FakeAgentLLM

FIXED_TIME = datetime(2026, 12, 21, 0, 0, 0, tzinfo=timezone.utc)


class _NoopDriver:
    name = "fake"

    async def observe(self, *, max_chars: int | None = None) -> Observation:
        raise AssertionError("不应再观察")


def _obs(url: str = "https://x.test/") -> dict:
    return {
        "url": url, "page_title": "页面", "body_text": "正文",
        "interactive_elements": [], "links": [], "degraded": [],
        "truncated": False, "video_tag_count": 0, "iframe_count": 0,
    }


def _archive(system_prompt: str | None) -> dict:
    doc = {
        "task_id": "T001", "title": "功夫", "user_prompt": "给个能看正片的",
        "driver": "camofox", "search_url": "https://s.test/?q=1",
        "search_observation": _obs("https://s.test/?q=1"),
        "steps": [], "candidates": [], "visits": [], "outcomes": [],
        "ledger": None, "warnings": [], "provenance": {},
    }
    if system_prompt is not None:
        doc["system_prompt"] = system_prompt
    return doc


def _prompt() -> str:
    env_block = render_env_block(collect_runtime_env(now=FIXED_TIME))
    return build_system_prompt(
        AgentTask(title="功夫", url=""), AgentBudget(), env_block
    )


def test_env_block_含系统平台终端时间():
    env = collect_runtime_env(now=FIXED_TIME)
    block = render_env_block(env)
    assert block.startswith("运行环境：\n")
    for label in ("系统", "平台", "终端", "时间"):
        assert f"- {label}：" in block
    assert env["time"] == "2026-12-21T00:00:00+00:00"
    assert env["system"] and env["platform"] and env["shell"]


def test_detect_host_shell_取宿主shell():
    assert detect_host_shell({"SHELL": "/bin/bash"}) == "bash"
    assert detect_host_shell({"SHELL": "/usr/bin/zsh"}) == "zsh"
    assert detect_host_shell({})


def test_build_system_prompt_末尾原样追加env块():
    env_block = render_env_block(collect_runtime_env(now=FIXED_TIME))
    task = AgentTask(title="功夫", url="")
    budget = AgentBudget()
    prompt = build_system_prompt(task, budget, env_block)
    assert prompt.endswith(f"\n{env_block}")
    assert build_system_prompt(task, budget) == build_system_prompt(task, budget, "")


def test_record_to_json_落盘system_prompt():
    prompt = _prompt()
    rec = RunRecord(
        task_id="T001", title="功夫", query="功夫 在线观看",
        search_url="https://s.test/?q=1", system_prompt=prompt,
    )
    assert rec.to_json()["system_prompt"] == prompt


def test_P2逐字回放P1的system_prompt(tmp_path):
    prompt = _prompt()
    p = tmp_path / "T001__abc123.json"
    p.write_text(
        json.dumps(_archive(prompt), ensure_ascii=False),
        encoding="utf-8",
    )
    sample = schema.split_archive(p)[0]
    assert sample.system_prompt == prompt


def test_T逐字回放P1的system_prompt():
    prompt = _prompt()
    archive = _archive(prompt)
    msgs = task_view.to_task_messages(archive)
    openai = task_view.to_task_openai_messages(archive)
    assert msgs[0] == {"role": "system", "content": prompt}
    assert openai[0] == {"role": "system", "content": prompt}


def test_T缺少system_prompt时回落旧常量():
    archive = _archive(None)
    msgs = task_view.to_task_messages(archive)
    assert msgs[0] == {"role": "system", "content": task_view._TASK_SYSTEM_PROMPT}


@pytest.mark.asyncio
async def test_agent_loop原样使用传入的system_prompt():
    prompt = _prompt()
    llm = FakeAgentLLM([
        {"done": True, "report": {"reached": False, "why": "没找到"}},
    ])
    await agent_loop(
        _NoopDriver(), llm, None,
        AgentTask(title="功夫", url="https://x.test/"),
        StepLog(), AgentBudget(),
        initial_obs=Observation(
            url="https://x.test/", page_title="首页", body_text="正文",
        ),
        json_of=lambda raw: extract_json(strip_think(raw)),
        system_prompt=prompt,
    )
    assert llm.calls
    assert llm.calls[0][0] == {"role": "system", "content": prompt}


def test_hermes_worker将env块带入system并原样落盘(monkeypatch, tmp_path):
    from trajectory_pipeline.executor import _hermes_worker as worker
    from trajectory_pipeline.tests.unit.test_hermes_preview import QQ_URL

    captured = {}
    hooks = {}
    browser = SimpleNamespace(cleanup_task=lambda uid: None)

    class Agent:
        def __init__(self, **kwargs):
            def register_tool(**kw):
                self.tools = [{"function": kw["schema"]}]

            worker._register(SimpleNamespace(register_tool=register_tool,
                                             register_hook=hooks.__setitem__))

        def run_conversation(self, task_id, **kwargs):
            captured.update(kwargs)
            actual = f"Hermes 默认提示词\n\n{kwargs['system_message']}"
            hooks["pre_api_request"](system_prompt=actual, api_request_id="0",
                                     tool_count=len(self.tools))
            hooks["post_api_request"](assistant_message=SimpleNamespace(content="text"),
                                      model="test", api_request_id="0", api_duration=0)
            return {"messages": [{"role": "assistant", "content": "{}"}]}

    monkeypatch.setitem(sys.modules, "run_agent", SimpleNamespace(AIAgent=Agent))
    monkeypatch.setitem(sys.modules, "test.camofox_tools", browser)
    monkeypatch.setenv("TRAJECTORY_LLM_BASE_URL", "https://example.test")
    monkeypatch.setenv("TRAJECTORY_LLM_API_KEY", "test")
    env_block = render_env_block(collect_runtime_env(now=FIXED_TIME))
    trace = worker._run(dict(
        node="player", task_id="test", title="星河", goal="播放", minimum=1,
        url=QQ_URL, steps=2, model="test", env_block=env_block,
        checkpoint=str(tmp_path / "node.json"),
    ))
    assert env_block in captured["system_message"]
    assert trace["messages"][0] == {
        "role": "system", "content": f"Hermes 默认提示词\n\n{captured['system_message']}",
    }
