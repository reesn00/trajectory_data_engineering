import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from trajectory_pipeline.evaluation.trajectory_eval.record import parse_record, validate_record
from trajectory_pipeline.executor.branches import RunLedger
from trajectory_pipeline.executor.orchestrator import Orchestrator, RunConfig, RunRecord
from trajectory_pipeline.executor.steps.search import Candidate
from trajectory_pipeline.perception.base import Observation

ENTRY = "https://agg.test/"
TARGET = "https://video.test/movie"


def _trace(ids):
    name = "read_aggregator"
    page = {"url": ENTRY, "links": [[TARGET, "电影"], ["https://other.test/", "广告"]]}
    return {
        "trajectory_id": "p1", "task_id": "T1", "title": "电影",
        "tool_surface": "hermes-aggregator-1",
        "tools": [{"type": "function", "function": {"name": name}}],
        "messages": [
            {"role": "system", "content": "规则"},
            {"role": "user", "content": "查找入口"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": name, "arguments": "{}"}},
            ]},
            {"role": "tool", "tool_call_id": "a", "content": json.dumps(page)},
            {"role": "assistant", "content": json.dumps({"selected": ids})},
        ],
        "meta": {"calls": [["a", "ok"]]},
        "llm_calls": [{"model": "test", "prompt_tokens": 10}],
    }


async def _visit(trace, landing=TARGET, limit=3):
    driver = AsyncMock()
    driver.observe.return_value = Observation(url=landing, page_title="影片", body_text="影片")
    pilot = SimpleNamespace(allowed_hosts={"agg.test", "video.test"}, run=AsyncMock(return_value=trace))
    cfg = RunConfig(executor_mode="agent", discovery_path="aggregator", max_referral_links=limit)
    orch = Orchestrator(driver, None, cfg, hermes_target=pilot, hermes_pilot=pilot)
    ledger = RunLedger(task_id="T1")
    record = RunRecord("T1", "影片", "导航", ENTRY, driver="camofox", ledger=ledger,
                       candidates=[Candidate(ENTRY, "导航", 1)])
    await orch._visit_intermediates(record, ledger)
    return record, driver


@pytest.mark.asyncio
async def test_node_to_queue_and_trace():
    record, driver = await _visit(_trace([2, 1, 1]))
    driver.new_tab.assert_awaited_once_with(TARGET)
    assert [(c.url, c.origin, c.parent) for c in record.candidates] == [(TARGET, "aggregator", ENTRY)]
    trace = record.to_json()["intermediates"][0]["hermes_trace"]
    assert validate_record(parse_record(trace)).ok
    assert trace["messages"][2]["tool_calls"][0]["id"] == "a"
    assert "llm_calls" not in trace
    assert record.llm_calls[0]["caller"] == "hermes_aggregator"
    assert record.llm_calls[0]["prompt_tokens"] == 10


@pytest.mark.asyncio
@pytest.mark.parametrize("ids", [[], [0], [True], [3], [2], [TARGET], [1, 1, 1, 1]])
async def test_invalid_nomination_never_opens_tab(ids):
    record, driver = await _visit(_trace(ids))
    driver.new_tab.assert_not_awaited()
    assert not record.candidates
    assert record.ledger.outcomes[0].branch == "unresolved"


@pytest.mark.asyncio
async def test_unpaired_receipt():
    trace = _trace([1])
    trace["messages"][3]["tool_call_id"] = "x"
    record, driver = await _visit(trace)
    driver.new_tab.assert_not_awaited()
    assert not record.candidates


@pytest.mark.asyncio
async def test_invalid_tool_arguments():
    trace = _trace([1])
    trace["messages"][2]["tool_calls"][0]["function"]["arguments"] = '{"url":"https://other.test"}'
    record, driver = await _visit(trace)
    driver.new_tab.assert_not_awaited()
    assert not record.candidates


@pytest.mark.asyncio
async def test_redirect_outside_scope():
    record, driver = await _visit(_trace([1]), "https://other.test/")
    driver.close_tab.assert_awaited_once()
    assert not record.candidates


def test_non_aggregator_rejected():
    with pytest.raises(ValueError, match="aggregator"):
        cfg = RunConfig(executor_mode="agent", discovery_path="article")
        Orchestrator(None, None, cfg, hermes_target=object())


def test_direct_rejects_aggregator_pilot():
    with pytest.raises(ValueError, match="aggregator"):
        Orchestrator(None, None, RunConfig(executor_mode="agent"),
                     hermes_target=object(), hermes_pilot=object())
