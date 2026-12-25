import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from trajectory_pipeline.collection import _runtime_identity
from trajectory_pipeline.executor.hermes_player import PlayerSession, playback_progress
from trajectory_pipeline.executor.hermes_routes import search_results
from trajectory_pipeline.executor.orchestrator import RunConfig, RunRecord
from trajectory_pipeline.executor.retrieval import Retrieval, _restore_answer_urls, answer_issues
from trajectory_pipeline.executor.task_events import TaskEvents, WorkerEvents
from trajectory_pipeline.outcomerules.seasons import episode_matches
from trajectory_pipeline.perception.base import Decision, Observation, Q
from trajectory_pipeline.tests.retrieval_fixture import CANDIDATES, CASES, HOSTS, OTHER, URL
from trajectory_pipeline.tests.unit.test_hermes_runtime import worker
from trajectory_pipeline.executor.playback_assessment import coverage, requested_scope
from trajectory_pipeline.tests.retrieval_fixture import PAGE, PROMPT, SAMPLES, TITLE


def test_directory_and_episode_are_different_proofs():
    assert playback_progress(*SAMPLES)
    assert coverage(PAGE, TITLE, requested_scope(PROMPT)) == "episode_directory"
    assert coverage(PAGE, TITLE, requested_scope("要求每集免费，全集可播")) == "partial"
    assert not playback_progress(SAMPLES[0], SAMPLES[0])
    assert episode_matches("只看第一集", PAGE["page_title"])
    assert not episode_matches("找第 2 集", PAGE["page_title"])
    assert not episode_matches("找第 2 集", "剧集总目录")


def test_verified_query_and_path_must_be_copied_exactly():
    url = "https://video.test/2014/07/27/page?from=search&index=5"
    facts = [dict(url=url, success=True, title=PAGE["page_title"], directory_size=80,
                  requested_scope="directory")]
    text = f"[武林外传]({url})，选集目录共80集，仅实测第1集，其余未逐集验证。"
    assert not answer_issues(text, facts)
    for changed in (url.replace("2014/07/27", "2014-07-27"), url.split("?")[0]):
        assert "unverified_url" in answer_issues(text.replace(url, changed), facts)
    assert "wrong_directory_size" in answer_issues(text.replace("80集", "81集"), facts)
    assert "missing_verified_episode" in answer_issues(text.replace("第1集", "第2集"), facts)
    assert "unsupported_series_access" in answer_issues(text + "全集免费。", facts)
    assert "unsupported_series_access" in answer_issues(text + "每集独立链接可点击跳转观看。", facts)


@pytest.mark.asyncio
async def test_correction_session_separator_typo_is_reverted_to_fact_url():
    url = "https://video.test/2014/07/27/page?from=search&index=5"
    mangled = url.replace("2014/07/27", "2014-07-27")
    flow = _controller([])
    flow.facts.append(dict(url=url, success=True))
    answers = iter([
        f"{url}。全集可播。",
        f"{mangled}。仅实测第1集，其余未逐集验证，不能保证每集都能播放。",
    ])
    requests = []

    async def run(job):
        requests.append(job)
        return dict(trajectory_id=f"t{len(requests)}", meta=dict(status="completed"),
                    messages=[dict(role="assistant", content=next(answers))])

    flow.runtime.run = run
    flow.runtime.circuit_open = False
    await flow.run()
    assert len(requests) == 2 and requests[1]["results"]["corrections"]
    assert mangled not in flow.state["answer"]
    assert url in flow.state["answer"]
    assert flow.state["issues"] == []


def test_correction_session_does_not_rewrite_unrelated_url():
    url = "https://video.test/2014/07/27/page?from=search&index=5"
    facts = [dict(url=url, success=True)]
    wrong = url.replace("/27/", "/28/")
    text = f"{wrong}。仅实测第1集，其余未逐集验证。"
    assert _restore_answer_urls(text, facts) == text
    assert "unverified_url" in answer_issues(_restore_answer_urls(text, facts), facts)


def test_reordered_search_results_keep_original_ids():
    rows = search_results("s1", TITLE, list(reversed(CANDIDATES)), HOSTS)["candidates"]
    assert [c["candidate_id"] for c in rows] == [9, 5]
    assert rows[-1]["title"] == ""
    with pytest.raises(ValueError):
        search_results("s1", TITLE, list(CANDIDATES), {"video.test"})


def test_search_engine_change_prevents_batch_reuse():
    params = dict(executor_mode="agent", hermes_target_hosts=sorted(HOSTS))
    assert _runtime_identity(params) != _runtime_identity(dict(params, engine="bing"))
    assert _runtime_identity(dict(params, engine="bing"))["engine"] == "bing"


@pytest.mark.asyncio
async def test_authorization_during_unbound_session(tmp_path, worker):
    events = TaskEvents(tmp_path, task_id="T001", run_id="r", batch_id="b", trajectory_id="t")

    async def handle(uid, action, data):
        assert action["arguments"] == data and action["node_id"] == uid
        events.append(dict(kind="decision", name="select_target", result={"authorized": False}))
        return {"authorized": False}

    async def execute(job):
        assert "url" not in job
        channel = WorkerEvents(Path(job["event_path"]), job["trajectory_id"])
        channel.request("call", "recommend_candidates", {})
        channel.enter()
        reply = await job["_handler"]("call", "recommend_candidates", {})
        channel.reply("call", "ok", json.dumps(reply))
        return dict(trajectory_id=job["trajectory_id"], task_id="T001", title=TITLE,
                    tool_surface="hermes-retrieval-1", llm_calls=[], meta={},
                    messages=[dict(tool_calls=[{}])])

    worker._execute = execute
    with events.capture(PROMPT, TITLE, {}):
        await worker.run(dict(node="retrieval", title=TITLE, task_id="T001", _handler=handle))
    rows = [json.loads(s) for s in events.path.read_text("utf8").splitlines()]
    assert [r["kind"] for r in rows[2:6]] == [
        "action_start", "observation", "decision", "action_end"]


def _controller(choices):
    record = RunRecord("T001", TITLE, TITLE, "https://www.baidu.com/s", user_prompt=PROMPT)
    record.candidates = list(choices)
    record.search_obs = Observation(record.search_url, TITLE, TITLE)
    reviewer = Mock()
    reviewer.decide.return_value = Decision(Q.CLASSIFY_SEARCH_LINKS, True, 1, "正片", "llm",
                                            {"video_site": [{"url": URL}]})
    return Retrieval(record, SimpleNamespace(allowed_hosts=HOSTS), reviewer, RunConfig(max_per_host=1))


@pytest.mark.asyncio
@pytest.mark.parametrize("name", CASES)
async def test_controller_decides_entry(name):
    choices, ids, expected = CASES[name]
    flow = _controller(choices)
    if name == "interrupted":
        flow.config.max_candidates = 0
    reply = await flow.recommend(dict(search_id=flow.search_id, candidate_ids=ids, reason="剧名匹配"),
                                 "refused" if ids is None else "")
    assert reply.get("url") == expected
    assert flow.perceptor.decide.called == (name == "refused")
    with pytest.raises(ValueError):
        await flow.recommend({})


@pytest.mark.asyncio
@pytest.mark.parametrize("change", [dict(search_id="old"), dict(url="https://other.test/"),
                                    dict(candidate_ids=[99]), dict(candidate_ids=[]), dict(candidate_ids=[True])])
async def test_invalid_recommendation_requires_independent_review(change):
    flow = _controller(CANDIDATES)
    args = dict(search_id=flow.search_id, candidate_ids=[9], reason="剧名匹配")
    reply = await flow.recommend({**args, **change})
    assert reply["url"] == URL and reply["source"] == "fallback"
    flow.perceptor.decide.assert_called_once()


def _browser():
    session = PlayerSession(dict(node="retrieval", url=URL, hosts=["video.test"], excluded=[],
                                 steps=8, title=TITLE), "worker")
    browser = session.browser = Mock()
    browser.client.get_session.return_value = {"tab_id": "tab"}
    browser.browser_navigate.return_value = '{"success":true}'
    browser.browser_console.return_value = json.dumps({"success": True, "result": dict(PAGE, document_id=1)})
    browser.browser_snapshot.return_value = json.dumps({"success": True, "snapshot": '- button "播放" [e1]'})
    return session


def test_inspect_cannot_navigate_and_grant_is_exact():
    for args in (dict(action="inspect"), dict(action="navigate", url=OTHER)):
        session = _browser()
        assert "error" in json.loads(session.handle(args, task_id="worker"))
        session.browser.browser_navigate.assert_not_called()
    session = _browser()
    for args in (dict(action="navigate", url=URL), dict(action="inspect")):
        assert json.loads(session.handle(args, task_id="worker"))["url"] == URL
    session.browser.browser_navigate.assert_called_once_with(URL, "worker")
    assert "error" in json.loads(session.handle(dict(action="navigate", url=URL), task_id="worker"))
    session.browser.browser_navigate.assert_called_once()


def test_site_search_types_only_the_requested_title():
    session = _browser()
    browser = session.browser
    browser.browser_snapshot.return_value = json.dumps(
        {"success": True, "snapshot": '- textbox "Search" [e2]'})
    browser.browser_type.return_value = browser.browser_press.return_value = '{"success":true}'
    session.handle(dict(action="navigate", url=URL), task_id="worker")
    result = json.loads(session.handle(dict(action="search", ref="e2"), task_id="worker"))
    assert not result.get("error")
    browser.browser_type.assert_called_once_with("e2", TITLE, "worker")
    browser.browser_press.assert_called_once_with("Enter", "worker")
