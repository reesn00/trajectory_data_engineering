import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from trajectory_pipeline.assembler.native import export_native
from trajectory_pipeline.assembler.native_views import render_native_views
from trajectory_pipeline.assembler.task_trajectory import task_record, task_view
from trajectory_pipeline.common.task_events import read_events
from trajectory_pipeline.executor.hermes_player import PLAYER_TOOL
from trajectory_pipeline.executor.orchestrator import Orchestrator, RunConfig
from trajectory_pipeline.executor.task_events import TaskEvents, WorkerEvents, action
from trajectory_pipeline.perception.base import Decision, LinkItem, Observation, Q
from trajectory_pipeline.tests.task_event_fixture import journal
from trajectory_pipeline.tests.unit.test_hermes_player import URL, _trace
from trajectory_pipeline.tests.unit.test_hermes_runtime import worker
from trajectory_pipeline.tests.unit.test_native_traces import archive


def _events(root):
    return TaskEvents(root, task_id="T001", run_id="abc", batch_id="test", trajectory_id="task")


@pytest.mark.asyncio
@pytest.mark.parametrize("empty", [True, False])
async def test_real_controller_to_replay(tmp_path, worker, empty):
    worker.allowed_hosts = frozenset({"video.test"})
    calls = []

    async def execute(job):
        calls.append(job["url"])
        trace = _trace()
        trace.update(trajectory_id=job["trajectory_id"], task_id="T001", title="星河",
                     tool_surface="hermes-player-1", tools=[dict(type="function", function=PLAYER_TOOL)])
        trace["messages"][0]["content"] += "\n\n" + job["env_block"]
        events = WorkerEvents(Path(job["event_path"]), job["trajectory_id"])
        for i in (2, 4):
            call, = trace["messages"][i]["tool_calls"]
            call["type"] = "function"
            events.request(call["id"], "player_step", json.loads(call["function"]["arguments"]))
            events.enter()
            if i == 2:
                events.invoke("navigate", {"url": job["url"]}, lambda: '{"success":true}')
            else:
                for field in ("first", "second"):
                    events.invoke("sample", {}, lambda: {"result": {"sample": trace["evidence"][field]}})
            events.reply(call["id"], "ok", trace["messages"][i + 1]["content"])
        return trace

    worker._execute = execute
    links = () if empty else (LinkItem(text="星河", href=URL),)
    page = Observation(url="https://www.baidu.com/s", page_title="星河", body_text="星河", links=links)
    driver = SimpleNamespace(name="camofox", goto=AsyncMock(), observe=AsyncMock(return_value=page),
                             extract=AsyncMock(return_value={}))
    perceptor = SimpleNamespace(name="llm", decide=Mock(side_effect=[
        Decision(Q.CLASSIFY_SEARCH_LINKS, True, 1, "正片", "llm", {"video_site": [{"url": URL}]}),
        Decision(Q.PLAYER_OK, True, 1, "播放", "rule"),
    ]))
    config = RunConfig(executor_mode="agent", max_candidates=3, stop_after_success=1)
    controller = Orchestrator(driver, perceptor, config, hermes_target=worker)
    log = _events(tmp_path)
    with log.capture("播放星河", "星河", {}):
        result = await controller.run("T001", "星河", user_prompt="播放星河", search_query="星河 播放")
    result.batch_id, result.run_id = "test", "abc"
    result.event_manifest = log.finish(result.to_json())
    path = tmp_path / "T001__abc.json"
    path.write_text(json.dumps(result.to_json()), encoding="utf-8")
    _, metrics = export_native([path], tmp_path / "native")
    views = render_native_views(tmp_path / "native")
    replay = views["views/task_openai.json"]["messages"]
    names = [m["tool_calls"][0]["function"]["name"] for m in replay if m.get("tool_calls")]
    assert names[:3] == ["controller_search", "controller_observe", "controller_search_gate"]
    assert replay[1]["content"] == "播放星河"
    assert json.loads(replay[2]["tool_calls"][0]["function"]["arguments"])["url"] == driver.goto.call_args.args[0]
    if empty:
        assert not calls and metrics["training"] == 0 and "player_step" not in names
        return
    assert calls == [URL] and metrics["training"] == 1
    assert names.index("perceptor_classify") < names.index("controller_dispatch")
    assert names.count("player_step") == 2
    meta = views["views/task_meta.json"]
    assert meta["coverage"]["covered_events"] == result.event_manifest["count"]
    nested = [r["name"] for r in meta["action_provenance"] if r["representation"] == "nested"]
    assert nested.count("navigate") == 1 and nested.count("sample") == 2
    training = json.loads((tmp_path / "native/training.jsonl").read_text("utf-8"))
    assert training["messages"] == result.visits[0].hermes_trace["messages"]
    assert "controller_" not in json.dumps(training)
    assert json.loads((tmp_path / "native/supervision.jsonl").read_text())["assistant_indices"] == [2, 4, 6]


def test_interruption_does_not_replay_unknown_side_effect(tmp_path):
    events = _events(tmp_path)
    path = tmp_path / "checkpoint.json"
    with events.capture("任务", "星河", {}):
        with action("search", {"url": URL}):
            pass
        with events.worker({"trajectory_id": "w", "url": URL}, path) as result:
            worker_log = WorkerEvents(path.with_suffix(".events.jsonl"), "w")
            worker_log.request("a", "player_step", {"action": "inspect"})
            worker_log.enter()
            trace = _trace()
            trace["messages"] = trace["messages"][:3]
            trace["messages"][2]["tool_calls"][0]["id"] = "a"
            result["trace"] = dict(trace, trajectory_id="w", meta={"status": "timeout"},
                                   tools=[dict(type="function", function=PLAYER_TOOL)])
    run = dict(task_id="T001", batch_id="test", run_id="abc", title="星河", user_prompt="任务",
               provenance={}, steps=[dict(action=dict(tool="goto", params=dict(url=URL)))],
               ledger={}, search_blocked=None, gatekeeper_events=[], warnings=[], candidates=[],
               outcomes=[], intermediates=[], visits=[])
    run["event_manifest"] = events.finish(run)
    view = task_view(task_record(tmp_path / "run.json", run))
    row, = [r for r in view["meta"]["action_provenance"] if r["actor"] == "hermes"]
    assert view["meta"]["nodes"]["w"]["role"] == "uncommitted"
    assert row["status"] == "interrupted" and row["closed_by"] == "orchestrator"
    receipt = json.loads(view["openai"]["messages"][row["message_index"]]["content"])
    assert receipt["raw_result"]["effect_unknown"] is True


def test_reject_missing_changed_and_unpaired_events(archive, tmp_path):
    path = tmp_path / "t__a.json"
    with pytest.raises(ValueError, match="manifest"):
        task_record(path, archive)
    journal(tmp_path, archive)
    record = task_record(path, archive)
    next(e for e in record["events"] if e["actor"] == "hermes")["arguments"]["fake"] = True
    with pytest.raises(ValueError, match="arguments"):
        task_view(record)
    log = tmp_path / archive["event_manifest"]["path"]
    log.write_bytes(log.read_bytes().replace(b'"actor":"hermes"', b'"actor":"browser_tool"', 1))
    with pytest.raises(ValueError, match="Incomplete"):
        read_events(tmp_path, archive)


@pytest.mark.parametrize("operation,reason", [
    ("sample", "Playback samples"), ("navigate", "Missing worker entry navigation"),
])
def test_missing_operation_even_if_journal_resealed(archive, tmp_path, operation, reason):
    journal(tmp_path, archive)
    rows = read_events(tmp_path, archive)
    missing = next(row["action_id"] for row in rows if row["name"] == operation)
    kept = [row for row in rows if row.get("action_id") != missing]
    positions = {}
    for i, row in enumerate(kept, 1):
        row.update(seq=i, event_id=f"e{i}")
        if "local_seq" in row:
            uid = row["node_id"]
            positions[uid] = positions.get(uid, 0) + 1
            row["local_seq"] = positions[uid]
    raw = "".join(json.dumps(row, separators=(",", ":"), ensure_ascii=False) + "\n"
                  for row in kept).encode()
    manifest = archive["event_manifest"]
    manifest.update(count=len(kept), sha256=hashlib.sha256(raw).hexdigest())
    (tmp_path / manifest["path"]).write_bytes(raw)
    with pytest.raises(ValueError, match=reason):
        task_view(task_record(tmp_path / "t__a.json", archive))


def test_rejected_nodes_still_in_replay_and_index_checked(archive, tmp_path):
    journal(tmp_path, archive)
    archive["judgement_trustworthy"] = False
    path = tmp_path / "t__a.json"
    path.write_text(json.dumps(archive), "utf-8")
    folder = tmp_path / "native"
    _, metrics = export_native([path], folder)
    assert metrics["rejected"] == 2 and not (folder / "training.jsonl").read_bytes()
    view = render_native_views(folder)["task_views/task_1.json"]
    assert list(view["meta"]["nodes"]) == ["p1", "p2"]
    records = folder / "records.jsonl"
    task = json.loads(records.read_text("utf-8"))
    assert task["openai"] == view["openai"] and task["meta"] == view["meta"]
    task["meta"]["action_provenance"][0]["actor"] = "hermes"
    records.write_text(json.dumps(task), "utf-8")
    with pytest.raises(ValueError, match="projection changed"):
        render_native_views(folder)


def test_retry_and_blocked_request_keep_separate_receipts(tmp_path):
    log = WorkerEvents(tmp_path / "events.jsonl", "node")
    log.request("one", "player_step", {"action": "inspect"})
    log.enter()
    log.reply("one", "error", '{"retryable":true}')
    log.request("two", "player_step", {"action": "inspect"})
    log.reply("two", "error", "{incomplete")
    original, admitted, failed, retry, blocked = map(json.loads, log.path.read_bytes().splitlines())
    assert admitted["parent_action_id"] == retry["retry_of"] == original["action_id"]
    assert retry["action_id"] != original["action_id"]
    assert failed["status"] == "failed" and blocked["status"] == "blocked"
    assert blocked["result"] == "{incomplete"


def test_event_failure_stops_browser(tmp_path):
    worker_log = WorkerEvents(tmp_path / "events.jsonl", "node")
    with pytest.raises(ValueError, match="Unsafe"):
        worker_log.request("a", "player_step", {"action": "set-cookie: secret"})
    with pytest.raises(RuntimeError):
        worker_log.enter()
    assert b"secret" not in worker_log.path.read_bytes()
