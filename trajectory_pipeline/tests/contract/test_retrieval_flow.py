import asyncio
import json
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from trajectory_pipeline.assembler.native import export_native
from trajectory_pipeline.assembler.native_views import render_native_views
from trajectory_pipeline.evaluation.ls_bridge.exporter import ProjectionMismatch, export_trajectory_one
from trajectory_pipeline.evaluation.scout.native import select_targets, write_native_scout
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
            assert row["messages"] == view["openai"]["messages"]
            assert "controller_" not in json.dumps(row)
        return archive

    failures = []
    return SimpleNamespace(run=run, log=log, driver=driver, browser=browser, perceptor=perceptor, failures=failures,
                           proposals=proposals, interactions=interactions)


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
    path = tmp_path / "T001__r.json"
    assert not any(f.code == "steps_missing" for f in check_archive(path).findings)
    result = evaluate_paths([path], records=records).model_metrics["native"]["runs"][0]
    assert result["business_success"] and result["answer_quality"]["urls"] == [URL]
    for answer in ("", "免费全集，全80集均可播放", "地址 https://unverified.test/bad"):
        archive["retrieval"]["answer"] = answer
        row = evaluate_runs({path.name: archive}).model_metrics["native"]["runs"][0]
        assert not row["business_success"] and row["blocked"] and row["answer_quality"]["issues"]
    path.write_text(json.dumps(archive), encoding="utf8")
    with pytest.raises(ValueError, match="Changed task conclusion"):
        evaluate_paths([path], records=records)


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
async def test_no_candidate(lookup):
    lookup.driver.observe.return_value = Observation("https://www.baidu.com/s", TITLE, TITLE)
    lookup.proposals.extend([("get_search_results", {}), "没有找到可验证的网址。"])
    archive = await lookup.run()
    assert archive["visits"] == [] and archive["retrieval"]["issues"] == []
    row = evaluate_runs({"test.json": archive}).model_metrics["native"]["runs"][0]
    assert not row["business_success"] and row["answer_quality"]["complete"]
    assert row["answer_quality"]["issues"] == []
    lookup.browser.browser_navigate.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("refill", [False, True])
async def test_failure_requires_new_grant(lookup, refill):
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
    scout = tmp_path / "scout"
    scout.mkdir()
    assert write_native_scout(targets, scout, llm_client=None)["score_scope"] == "admitted_targets"
    record = json.loads((scout / "trajectory_candidates.jsonl").read_text("utf8"))
    task, _, _ = export_trajectory_one(record, "quarantine", task_views_root=tmp_path)
    data = task["data"]
    assert "仅评估入选站点" in data["scorecard_text"]
    assert "拒绝推荐" in data["openai_text"] and "独立会话 2" in data["openai_text"]
    assert data["openai_text"].endswith(view["meta"]["retrieval"]["answer"])
    assert "controller_" not in data["openai_text"]
    view["openai"]["messages"][2]["tool_calls"][0]["id"] = "changed"
    path.write_text(json.dumps(view), encoding="utf8")
    with pytest.raises(ProjectionMismatch):
        export_trajectory_one(record, "quarantine", task_views_root=tmp_path)
