import asyncio
import json
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from trajectory_pipeline.assembler.native import export_native
from trajectory_pipeline.assembler.native_views import render_native_views
from trajectory_pipeline.assembler.task_trajectory import task_view
from trajectory_pipeline.common.action_summaries import PREFIX, sample_digest
from trajectory_pipeline.evaluation.golden_ls.exporter import render_sft_block, render_trajectory_block
from trajectory_pipeline.evaluation.ls_bridge.exporter import ProjectionMismatch, export_trajectory_one
from trajectory_pipeline.evaluation.scout.native import select_targets, write_native_scout
from trajectory_pipeline.evaluation.trajectory_eval import native
from trajectory_pipeline.evaluation.trajectory_eval.native import evaluate_paths, evaluate_runs
from trajectory_pipeline.executor import _hermes_worker, hermes_player, retrieval_worker
from trajectory_pipeline.executor.integrity import check_archive
from trajectory_pipeline.executor.orchestrator import Orchestrator, RunConfig
from trajectory_pipeline.executor.task_events import TaskEvents
from trajectory_pipeline.native_traces import rejection
from trajectory_pipeline.perception.base import Decision, LinkItem, Observation, Q
from trajectory_pipeline.projection import message_digest
from trajectory_pipeline.retrieval_traces import session_steps
from trajectory_pipeline.tests.retrieval_fixture import HOSTS, OTHER, PAGE, PROMPT, SAMPLES, TITLE, URL
from trajectory_pipeline.tests.unit.test_hermes_runtime import worker

DISCOVERY = ["tool_search", "tool_describe"]
SEARCH = ["search", "observe", "extract_candidates", "filter_candidates"]


@pytest.fixture
def lookup(tmp_path, monkeypatch, worker):
    browser = Mock()
    browser.client.get_session.return_value = {"tab_id": "tab"}
    browser.browser_navigate.return_value = '{"success":true}'
    browser.browser_snapshot.return_value = json.dumps({"success": True, "snapshot": '- button "暂停" [e1]'})
    samples = iter(SAMPLES * 2)

    def observe(script, uid):
        page = dict(PAGE, document_id=1, url=browser.browser_navigate.call_args.args[0])
        if script == hermes_player._SAMPLE:
            page.update(sources=["video"], sample=next(samples))
        return json.dumps({"success": True, "result": page})

    browser.browser_console.side_effect = observe
    monkeypatch.setattr(hermes_player, "PROBE_WAIT_S", 0)
    monkeypatch.setitem(sys.modules, "test.camofox_tools", browser)
    monkeypatch.setitem(sys.modules, "_hermes_worker", _hermes_worker)
    monkeypatch.setattr(_hermes_worker, "_register", None, raising=False)
    proposals = []
    interactions = []

    class Agent:
        def __init__(self, **kw):
            self.tools, self.hooks, self.handlers = [], {}, {}
            _hermes_worker._register(self)

        def register_tool(self, name, handler, schema, **kw):
            self.tools.append(dict(type="function", function=schema))
            self.handlers[name] = handler

        def register_hook(self, name, fn):
            self.hooks[name] = fn

        def run_conversation(self, task_id, user_message, system_message):
            messages = [dict(role="system", content=self._build_system_prompt(system_message)),
                        dict(role="user", content=user_message)]
            last = {}
            answer = f"《武林外传》{URL} 有1–80集选集目录，仅验证第1集，其他剧集未验证。"
            for i in range(8):
                self.hooks["pre_api_request"](system_prompt=system_message, api_request_id=f"{task_id}_{i}",
                                              request_messages=messages)
                names = [t["function"]["name"] for t in self.tools]
                args = {}
                if proposals:
                    action = proposals.pop(0)
                    if isinstance(action, tuple):
                        name, args = action
                    else:
                        name, answer = None, action
                elif not names:
                    name = None
                elif "recommend_candidates" in names:
                    name = names[0]
                    args = dict(search_id=last["search_id"], candidate_ids=[last["candidates"][0]["candidate_id"]],
                                reason="电视剧")
                elif "site_navigate" in names:
                    name = names[0]
                    args = dict(url=last.get("authorization", last)["url"])
                    answer = answer.replace(URL, args["url"])
                elif "site_click" in names and last.get("url") == URL + "/list":
                    name, args = "site_click", {"ref": "e1"}
                    answer = answer.replace(URL + "/list", URL)
                elif "verify_playback" in names:
                    name = "verify_playback"
                elif "report_site_result" in names:
                    name = "report_site_result"
                    args = dict(matched=not failures, reason="剧集匹配检查")
                    failures.clear()
                else:
                    name = names[0]
                interactions.append(name)
                cid = f"real_{i}"
                msg = SimpleNamespace(content="" if name else answer, tool_calls=[])
                if name:
                    assert name in names or name == "site_playback"
                    msg.tool_calls = [SimpleNamespace(id=cid, function=SimpleNamespace(
                        name=name, arguments=json.dumps(args)))]
                self.hooks["post_api_request"](assistant_message=msg, api_request_id=f"{task_id}_{i}",
                                               model="test", api_duration=0)
                messages.append(retrieval_worker.assistant_message(msg))
                if not name:
                    return {"messages": messages}
                if name == "site_playback":
                    messages.append(dict(role="tool", content="Unknown tool: site_playback", tool_call_id=cid))
                    continue
                self.hooks["pre_tool_call"](tool_name=name, args=args, tool_call_id=cid)
                response = self.handlers[name](args, task_id=task_id)
                self.hooks["post_tool_call"](tool_call_id=cid, status="ok", result=response)
                messages.append(dict(role="tool", content=response, tool_call_id=cid))
                last = json.loads(response)
            raise AssertionError("no final answer")

    monkeypatch.setitem(sys.modules, "run_agent", SimpleNamespace(AIAgent=Agent))
    monkeypatch.setenv("TRAJECTORY_LLM_API_KEY", "local")
    monkeypatch.setenv("TRAJECTORY_LLM_BASE_URL", "http://localhost:1")
    monkeypatch.setattr(retrieval_worker.sys, "stdin", SimpleNamespace(buffer=None))

    async def execute(job):
        if proposals and proposals[0] == "timeout":
            proposals.pop(0)
            raise TimeoutError("model unavailable")
        loop = asyncio.get_running_loop()

        def exchange(channel, call, name, data):
            return asyncio.run_coroutine_threadsafe(job["_handler"](call, name, data), loop).result(5)

        monkeypatch.setattr(retrieval_worker.WorkerChannel, "request", exchange)
        return await asyncio.to_thread(retrieval_worker.run_retrieval,
                                       dict(job, model="test", hosts=sorted(HOSTS)), None)

    worker._execute = execute
    worker.allowed_hosts = HOSTS
    perceptor = Mock(name="review", decide=Mock(return_value=Decision(Q.PLAYER_OK, True, 1, "播放", "rule")))
    perceptor.name = "llm"
    perceptor.llm_calls = []
    page = Observation("https://www.baidu.com/s", TITLE, TITLE, links=(LinkItem(text=TITLE, href=URL),))
    driver = SimpleNamespace(name="camofox", goto=AsyncMock(), observe=AsyncMock(return_value=page),
                             extract=AsyncMock(return_value={}))
    log = TaskEvents(tmp_path, task_id="T001", batch_id="b", run_id="r", trajectory_id="t")

    async def run():
        cfg = RunConfig(executor_mode="agent", max_per_host=1, hermes_retrieval=True)
        orch = Orchestrator(driver, perceptor, cfg, hermes_target=worker)
        with log.capture(PROMPT, TITLE, {}):
            record = await orch.run("T001", TITLE, user_prompt=PROMPT, search_query=TITLE)
        record.batch_id, record.run_id = "b", "r"
        record.event_manifest = log.finish(record.to_json())
        archive = record.to_json()
        path = tmp_path / "T001__r.json"
        path.write_text(json.dumps(archive, ensure_ascii=False), encoding="utf8")
        _, metrics = export_native([path], tmp_path / "native")
        view = render_native_views(tmp_path / "native")["task_views/t.json"]
        assert view["openai"]["messages"][-1]["content"] == archive["retrieval"]["answer"]
        assert len(view["openai"].get("previous_sessions", [])) + 1 == len(archive["retrieval"]["sessions"])
        if "site_playback" in interactions:
            assert metrics["training"] == 0
        elif any(v["success"] for v in archive["visits"]):
            assert metrics["training"] == 1, (tmp_path / "native/quality.json").read_text("utf8")
            row = json.loads((tmp_path / "native/training.jsonl").read_text("utf8"))
            original = archive["visits"][-1]["hermes_trace"]
            assert _calls(row)[:3] == DISCOVERY + ["search"]
            assert "get_search_results" not in json.dumps(row)
            assert row["messages"][1] == original["messages"][1]
            labels = json.loads((tmp_path / "native/supervision.jsonl").read_text("utf8"))
            assert PREFIX not in json.dumps(row, ensure_ascii=False)
            assert "action_summaries" not in labels
            assert row["messages"][-len(original["messages"][4:]):] == original["messages"][4:]
            assert labels["assistant_indices"] == [
                i for i, msg in enumerate(row["messages"]) if msg["role"] == "assistant"
            ]
            assert all(c["trainable"] for c in labels["search_projection"]["calls"].values())
            assert "controller_" not in json.dumps(row)
        return archive

    failures = []
    return SimpleNamespace(run=run, log=log, driver=driver, browser=browser, perceptor=perceptor, failures=failures,
                           proposals=proposals, interactions=interactions)


def _calls(session):
    return [c["function"]["name"] for m in session["messages"] for c in m.get("tool_calls", [])]


@pytest.mark.asyncio
async def test_single_site(lookup, tmp_path):
    archive = await lookup.run()
    assert lookup.interactions == ["get_search_results", "recommend_candidates", "site_navigate",
                                   "verify_playback", "report_site_result", None]
    assert archive["visits"][0]["success"]
    assert archive["retrieval"]["issues"] == []
    assert archive["retrieval"]["facts"][0]["coverage"] == "episode_directory"
    assert URL in archive["retrieval"]["answer"]
    lookup.driver.goto.assert_awaited_once()
    lookup.browser.browser_navigate.assert_called_once()
    rows = [json.loads(line) for line in lookup.log.path.read_text("utf8").splitlines()]
    names = [e["name"] for e in rows]
    assert names.index("recommend_candidates") < names.index("select_target") < names.index("navigate")
    assert names.index("verify_playback") < names.index("sample") < names.index("report_site_result")
    records = [json.loads((tmp_path / "native/nodes.jsonl").read_text("utf8"))]
    view = render_native_views(tmp_path / "native")["task_views/t.json"]
    assert view["schema_version"] == "task-view.v4"
    opened = view["openai"]
    assert _calls(opened) == DISCOVERY + SEARCH + [
        "recommend_candidates", "site_navigate", "verify_playback", "report_site_result"]
    assert "get_search_results" not in json.dumps(opened)
    training = json.loads((tmp_path / "native/training.jsonl").read_text("utf8"))
    label = json.loads((tmp_path / "native/supervision.jsonl").read_text("utf8"))
    turns = training["messages"]
    assert [m["role"] for m in turns] == ["system", "user"] + ["assistant", "tool"] * 10 + ["assistant"]
    assert "浏览器工具" in turns[2]["content"]
    assert "Camofox" in turns[4]["content"]
    assert "Camofox" in turns[6]["content"]
    assert json.loads(turns[3]["content"])["total_available"] == 29
    assert len(json.loads(turns[5]["content"])["tools"]) == 10
    assert PREFIX not in json.dumps(training, ensure_ascii=False)
    assert "action_summaries" not in label
    assert training["messages"][1:] == opened["messages"][1:]
    assert "再使用 Camofox 搜索" in training["messages"][0]["content"]
    assert "编排器" not in json.dumps(training, ensure_ascii=False)
    assert [tool["function"]["name"] for tool in training["tools"]] == [
        tool["function"]["name"] for tool in opened["tools"]
    ]
    assert opened["messages"][1] == records[0]["messages"][1]
    assert opened["messages"][0]["content"].startswith(training["messages"][0]["content"] + "\n\n轨迹合成")
    assert "先读取已取得的搜索结果" in records[0]["messages"][0]["content"]
    assert "Agent应用：Hermes Agent\n运行环境：" in records[0]["messages"][0]["content"]
    assert "Agent应用：Hermes Agent\n运行环境：" in training["messages"][0]["content"]
    assert view["messages"][0] == opened["messages"][0]
    assert opened["messages"][14:] == records[0]["messages"][4:]
    assert view["meta"]["coverage"]["calls"] == 5
    assert view["meta"]["coverage"]["view_calls"] == 10
    receipt = json.loads(opened["messages"][13]["content"])
    assert receipt.pop("counts") == {"extracted": 1, "accepted": 1, "delivered": 1}
    assert receipt == json.loads(records[0]["messages"][3]["content"])
    path = tmp_path / "T001__r.json"
    assert not any(f.code == "steps_missing" for f in check_archive(path).findings)
    evaluated = evaluate_paths([path], records=records, training_root=tmp_path / "native")
    summary = evaluated.model_metrics["native"]
    assert summary["training_hash"] == sample_digest([training])
    assert summary["target_hashes"] == {records[0]["trajectory_id"]: sample_digest(training)}
    result = summary["runs"][0]
    assert result["business_success"] and result["answer_quality"]["urls"] == [URL]
    for answer in ("", "免费全集，全80集均可播放", "地址 https://unverified.test/bad"):
        archive["retrieval"]["answer"] = answer
        row = evaluate_runs({path.name: archive}).model_metrics["native"]["runs"][0]
        assert not row["business_success"] and row["blocked"] and row["answer_quality"]["issues"]
    path.write_text(json.dumps(archive), encoding="utf8")
    with pytest.raises(ValueError, match="Changed task conclusion"):
        evaluate_paths([path], records=records)


@pytest.mark.asyncio
async def test_synthesis_environment_replays_across_hosts(lookup, tmp_path, monkeypatch):
    env = dict(system="Windows 11", platform="win32 (AMD64)", shell="PowerShell",
               time="2026-12-22T08:00:00+00:00")
    snapshot = Mock(return_value=env)
    monkeypatch.setattr("trajectory_pipeline.assembler.native.collect_runtime_env", snapshot)
    lookup.failures.append(True)
    lookup.driver.observe.side_effect = lambda **kw: Observation(
        lookup.driver.goto.call_args.args[0], TITLE, TITLE,
        links=(LinkItem(text=TITLE, href=URL), LinkItem(text=TITLE, href=OTHER)))
    await lookup.run()
    snapshot.assert_called_once_with()
    snapshot.side_effect = AssertionError("Audit must reuse the archived environment")
    folder = tmp_path / "native"
    task = json.loads((folder / "records.jsonl").read_text("utf8"))
    assert task["synthesis_env"] == env
    views = render_native_views(folder)
    opened = views["views/t_openai.json"]
    assert opened["previous_sessions"]
    for session in [*opened["previous_sessions"], opened]:
        system = session["messages"][0]["content"]
        if "tool_search" in _calls(session):
            assert "再使用 Camofox 搜索" in system
        else:
            assert system.startswith(retrieval_worker.SYSTEM + "\n\nAgent应用：Hermes Agent\n运行环境：")
        assert system.endswith("\n\n轨迹合成时的运行环境：\n"
                          "- 系统：Windows 11\n- 平台：win32 (AMD64)\n"
                          "- 终端：PowerShell\n- 时间：2026-12-22T08:00:00+00:00\n")
    assert opened["messages"] == task["openai"]["messages"] == views["task_views/t.json"]["openai"]["messages"]
    rebuilt = tmp_path / "rebuilt"
    files, _ = export_native([tmp_path / "T001__r.json"], rebuilt, audit_reference=folder)
    assert all(p.read_bytes() == (folder / p.name).read_bytes() for p in files)
    task["synthesis_env"]["shell"] = "bash"
    (folder / "records.jsonl").write_text(json.dumps(task), "utf8")
    with pytest.raises(ValueError, match="projection changed"):
        render_native_views(folder)


@pytest.mark.asyncio
async def test_legacy_rebuild_and_supervision(lookup, tmp_path):
    await lookup.run()
    folder = tmp_path / "native"
    records = folder / "records.jsonl"
    task = json.loads(records.read_text("utf8"))
    task.pop("synthesis_env")
    task.pop("view_version")
    legacy = task_view(task)
    task.update(openai=legacy["openai"], meta=legacy["meta"])
    records.write_text(json.dumps(task, ensure_ascii=False) + "\n", "utf8")
    assert render_native_views(folder)["task_views/t.json"] == legacy
    assert legacy["schema_version"] == "task-view.v3"
    assert _calls(legacy["openai"])[0] == "get_search_results"
    files, _ = export_native([tmp_path / "T001__r.json"], tmp_path / "rebuilt", audit_reference=folder)
    assert all(p.read_bytes() == (folder / p.name).read_bytes() for p in files)
    index = folder / "supervision.jsonl"
    row = json.loads(index.read_text("utf8"))
    row["assistant_indices"].append(18)
    index.write_text(json.dumps(row) + "\n", "utf8")
    with pytest.raises(ValueError, match="training row"):
        render_native_views(folder)


@pytest.mark.asyncio
@pytest.mark.parametrize("version", ["search.v1", "search.v3"])
async def test_legacy_training_keeps_original_content(lookup, tmp_path, version):
    await lookup.run()
    records = tmp_path / "native/records.jsonl"
    task = json.loads(records.read_text("utf8"))
    task.pop("browser_discovery_version")
    task["training_version"] = version
    records.write_text(json.dumps(task) + "\n", "utf8")
    path = tmp_path / "T001__r.json"
    old = tmp_path / "old"
    export_native([path], old, audit_reference=records.parent)
    assert PREFIX not in (old / "training.jsonl").read_text("utf8")
    assert "action_summaries" not in (old / "supervision.jsonl").read_text("utf8")
    assert _calls(render_native_views(old)["views/t_openai.json"])[:4] == SEARCH
    assert _calls(json.loads((old / "training.jsonl").read_text("utf8")))[:4] == SEARCH
    files, _ = export_native([path], tmp_path / "again", audit_reference=old)
    assert all(p.read_bytes() == (old / p.name).read_bytes() for p in files)


@pytest.mark.asyncio
async def test_hermes_strips_tool_preamble_only_on_next_request(lookup, tmp_path):
    await lookup.run()
    node = json.loads((tmp_path / "native/nodes.jsonl").read_text("utf8"))
    messages = node["messages"]
    messages[2]["content"] = "读取已有候选。"
    inputs = node["meta"]["inputs"]
    for request in inputs:
        request["digest"] = message_digest(messages[:request["length"]])
    messages[2]["content"] += "\n\n"
    assert len(session_steps(messages, node["tools"], inputs)) == 5
    assert messages[2]["content"].endswith("\n\n")
    messages[3]["content"] += " "
    with pytest.raises(ValueError, match="Model input"):
        session_steps(messages, node["tools"], inputs)


@pytest.mark.asyncio
async def test_follow_observed_episode_in_current_tab(lookup):
    lookup.driver.observe.return_value = Observation(
        "https://www.baidu.com/s", TITLE, TITLE, links=(LinkItem(text=TITLE, href=URL + "/list"),))
    snap = f'- link "《{TITLE}》 第1集" [e1]:\n  - /url: {URL}'
    lookup.browser.browser_snapshot.return_value = json.dumps({"success": True, "snapshot": snap})
    archive = await lookup.run()
    assert [call.args[0] for call in lookup.browser.browser_navigate.call_args_list] == [URL + "/list", URL]
    assert "site_click" in lookup.interactions
    assert archive["visits"][0]["player_obs"]["url"] == URL
    assert archive["retrieval"]["issues"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("alter", ["sample", "request", "answer", "grant", "tools"])
async def test_tampered_session_is_not_admitted(lookup, tmp_path, alter):
    await lookup.run()
    node = json.loads((tmp_path / "native/nodes.jsonl").read_text("utf8"))
    if alter == "sample":
        node["meta"]["execution"]["evidence"]["second"]["media"][0]["currentTime"] = 0
    elif alter == "request":
        node["meta"]["inputs"][0]["tools"].append("site_navigate")
    elif alter == "answer":
        node["messages"][-1]["content"] += "全80集均可播放。"
    elif alter == "grant":
        node["messages"][5]["content"] = node["messages"][5]["content"].replace(URL, OTHER)
    else:
        node["tools"][0]["function"]["description"] = "伪造声明"
    assert rejection(node)


@pytest.mark.asyncio
async def test_hermes_rejects_unknown_tool_before_plugins(lookup):
    lookup.proposals.extend([("get_search_results", {}), ("site_playback", {})])
    archive = await lookup.run()
    trace = archive["visits"][0]["hermes_trace"]
    assert trace["messages"][5]["content"] == "Unknown tool: site_playback"
    assert trace["meta"]["calls"][1] == ["real_1", "blocked"]
    assert archive["visits"][0]["success"]
    lookup.browser.browser_navigate.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("cause", ["无法研判候选", "timeout"])
async def test_refusal_starts_new_authorized_session(lookup, cause):
    lookup.proposals.append(cause)
    lookup.perceptor.decide.side_effect = [
        Decision(Q.CLASSIFY_SEARCH_LINKS, True, 1, "播放站点", "llm", {"video_site": [{"url": URL}]}),
        Decision(Q.PLAYER_OK, True, 1, "播放", "rule"),
    ]
    archive = await lookup.run()
    assert len(archive["retrieval"]["sessions"]) == 2
    assert archive["visits"][0]["success"]
    assert archive["candidate_source"] == "perceptor"
    assert archive["retrieval"]["issues"] == []
    lookup.browser.browser_navigate.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("cause", ["search", "observe", "captcha"])
async def test_search_stopped(lookup, tmp_path, cause):
    if cause == "captcha":
        lookup.driver.observe.return_value = Observation("https://www.baidu.com/s", "百度安全验证", "")
    elif cause == "search":
        lookup.driver.goto.side_effect = TimeoutError()
    else:
        lookup.driver.observe.side_effect = TimeoutError()
    lookup.proposals.extend([("get_search_results", {}), "搜索未完成，没有找到可验证的网址。"])
    await lookup.run()
    opened = render_native_views(tmp_path / "native")["views/t_openai.json"]
    assert _calls(opened) == DISCOVERY + (["search"] if cause == "search" else ["search", "observe"])
    receipt = json.loads(opened["messages"][-2]["content"])
    assert receipt["finish"] and not receipt["candidates"]
    if cause == "captcha":
        assert receipt["blocked"] == "captcha" and receipt["reason"] == "search_blocked"
    else:
        assert receipt["error"] == "TimeoutError" and receipt["reason"] == "search_failed"


@pytest.mark.asyncio
async def test_fallback_after_read_does_not_repeat_search(lookup, tmp_path):
    lookup.proposals.extend([("get_search_results", {}), "拒绝推荐"])
    lookup.perceptor.decide.side_effect = [
        Decision(Q.CLASSIFY_SEARCH_LINKS, True, 1, "电视剧", "llm", {"video_site": [{"url": URL}]}),
        Decision(Q.PLAYER_OK, True, 1, "播放", "rule"),
    ]
    await lookup.run()
    opened = render_native_views(tmp_path / "native")["views/t_openai.json"]
    first, second, *_ = [*opened["previous_sessions"], opened]
    assert _calls(first) == DISCOVERY + SEARCH
    assert _calls(second)[:2] == ["load_retrieval_context", "site_navigate"]
    assert json.loads(second["messages"][3]["content"])["authorization"]["source"] == "fallback"


@pytest.mark.asyncio
async def test_no_candidate(lookup, tmp_path):
    lookup.driver.observe.return_value = Observation("https://www.baidu.com/s", TITLE, TITLE)
    lookup.proposals.extend([("get_search_results", {}), "没有找到可验证的网址。"])
    archive = await lookup.run()
    assert archive["visits"] == [] and archive["retrieval"]["issues"] == []
    opened = render_native_views(tmp_path / "native")["views/t_openai.json"]
    assert _calls(opened) == DISCOVERY + SEARCH
    assert json.loads(opened["messages"][-2]["content"])["reason"] == "no_candidates"
    row = evaluate_runs({"test.json": archive}).model_metrics["native"]["runs"][0]
    assert not row["business_success"] and row["answer_quality"]["complete"]
    assert row["answer_quality"]["issues"] == []
    lookup.browser.browser_navigate.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("refill", [False, True])
async def test_failure_requires_new_grant(lookup, refill, tmp_path):
    def search(**kw):
        url = lookup.driver.goto.call_args.args[0]
        urls = (URL, OTHER) if not refill else (URL,) if lookup.driver.goto.await_count == 1 else (OTHER,)
        return Observation(url, TITLE, TITLE, links=tuple(LinkItem(text=TITLE, href=u) for u in urls))
    lookup.driver.observe.side_effect = search
    lookup.failures.append(True)
    archive = await lookup.run()
    assert [v["success"] for v in archive["visits"]] == [False, True]
    assert [c.args[0] for c in lookup.browser.browser_navigate.call_args_list] == [URL, OTHER]
    assert lookup.driver.goto.await_count == 1 + int(refill)
    assert lookup.interactions.count("recommend_candidates") == 2
    assert archive["retrieval"]["issues"] == []
    assert OTHER in archive["retrieval"]["answer"]
    opened = render_native_views(tmp_path / "native")["views/t_openai.json"]
    assert _calls(opened["previous_sessions"][0])[:6] == DISCOVERY + SEARCH
    assert "tool_search" not in _calls(opened)
    if refill:
        assert _calls(opened)[:3] == ["search", "observe", "filter_candidates"]
        assert "engine" not in json.loads(opened["messages"][2]["tool_calls"][0]["function"]["arguments"])
        assert "extracted" not in json.loads(opened["messages"][7]["content"])["counts"]
    else:
        assert _calls(opened)[0] == "load_retrieval_context"
        assert json.loads(opened["messages"][3]["content"])["previous"]


@pytest.mark.asyncio
async def test_offline_consumers(lookup, tmp_path):
    lookup.proposals.append("拒绝推荐")
    lookup.perceptor.decide.side_effect = [
        Decision(Q.CLASSIFY_SEARCH_LINKS, True, 1, "电视剧", "llm", {"video_site": [{"url": URL}]}),
        Decision(Q.PLAYER_OK, True, 1, "播放", "rule"),
    ]
    await lookup.run()
    folder = tmp_path / "native"
    path = tmp_path / "task_views/t.json"
    path.parent.mkdir()
    view = render_native_views(folder)["task_views/t.json"]
    path.write_text(json.dumps(view), encoding="utf8")
    targets = select_targets(folder, [path])
    assert len(targets) == 1
    target, = targets
    assert target.training_sample == json.loads((folder / "training.jsonl").read_text("utf8"))
    assert PREFIX not in json.dumps(target.to_json(), ensure_ascii=False)
    assert PREFIX not in json.dumps(target.training_sample, ensure_ascii=False)
    _, _, sample = native._node_sample(target)
    assert all(PREFIX not in (r.text or "") for r in sample.rationales)
    scout = tmp_path / "scout"
    scout.mkdir()
    stats = write_native_scout(targets, scout, llm_client=None)
    assert stats["score_scope"] == "admitted_targets"
    assert stats["target_hashes"] == {target.trajectory_id: sample_digest(target.training_sample)}
    record = json.loads((scout / "trajectory_candidates.jsonl").read_text("utf8"))
    task, _, _ = export_trajectory_one(record, "quarantine", task_views_root=tmp_path)
    data = task["data"]
    assert "仅评估入选站点" in data["scorecard_text"]
    training = folder / "training.jsonl"
    assert json.loads(data["openai_text"]) == json.loads(training.read_text("utf8"))
    assert PREFIX not in data["openai_text"]
    assert "get_search_results" not in data["openai_text"]
    assert "编排器 → tool_call" not in data["openai_text"]
    original = training.read_bytes()
    try:
        changed = json.loads(original)
        changed["messages"][13]["content"] = "{}"
        training.write_text(json.dumps(changed), encoding="utf8")
        with pytest.raises(ProjectionMismatch, match="training.jsonl"):
            export_trajectory_one(record, "quarantine", task_views_root=tmp_path)
    finally:
        training.write_bytes(original)
    assert "编排器 → tool_call" in render_trajectory_block(view, tid="t")
    sample = render_sft_block(view, tid="t")
    assert "编排器 → tool_call" in sample and "训练样本见 native/training.jsonl" in sample
    sessions = [*view["openai"]["previous_sessions"], view["openai"]]
    assert sum(_calls(s).count("search") for s in sessions) == 1
    assert _calls(sessions[1])[:6] == DISCOVERY + SEARCH
    assert json.loads(sessions[1]["messages"][13]["content"])["authorization"]["url"] == URL
    if len(sessions) > 2:
        assert _calls(sessions[-1]) == ["load_retrieval_context"]
        assert json.loads(sessions[-1]["messages"][3]["content"])["corrections"]
    first_call = next(m["tool_calls"][0] for m in view["openai"]["messages"] if m.get("tool_calls"))
    first_call["id"] = "changed"
    path.write_text(json.dumps(view), encoding="utf8")
    with pytest.raises(ProjectionMismatch):
        export_trajectory_one(record, "quarantine", task_views_root=tmp_path)
