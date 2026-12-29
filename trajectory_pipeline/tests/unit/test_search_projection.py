import json
from copy import deepcopy
from pathlib import Path

import pytest

from trajectory_pipeline.assembler.search_projection import project_search
from trajectory_pipeline.projection import BROWSER_DISCOVERY_VERSION, LEGACY_BROWSER_DISCOVERY, restore_search_session

QUERY = "武林外传 在线观看"
PAGE = "https://www.baidu.com/s?wd=test"
URL = "https://tv.cctv.com/show"


def _round(uid="one", sid="s1"):
    raw = [dict(rank=1, text="搜索", url="https://www.baidu.com/link?url=abc", opaque_redirect=True),
           dict(rank=12, text="", url=URL)]
    delivered = dict(query=QUERY, search_id=sid, candidates=[
        dict(candidate_id=12, title="", url=URL, host="tv.cctv.com", eligible=True)])
    events = []

    def push(kind, name, actor="orchestrator", **data):
        seq = len(events) + 1
        events.append(dict(kind=kind, name=name, actor=actor, seq=seq, event_id=f"{uid}_{seq}",
                           node_id=uid if seq > 7 else f"search_{uid}", trajectory_id="task",
                           decision_source="fixed_rule", **data))

    push("action_start", "search", arguments=dict(query=QUERY, url=PAGE, engine="baidu"), action_id="s")
    push("action_end", "search", status="success", result=dict(requested_url=PAGE), action_id="s")
    push("action_start", "observe", arguments=dict(url=PAGE), action_id="o")
    push("action_end", "observe", status="success", action_id="o",
         result=dict(url=PAGE, page_title=QUERY, body_text="网页", links_total=2, truncated=True, links=raw))
    push("guardrail", "search_gate", result=dict(url=PAGE, blocked=""))
    push("decision", "extract_candidates", result=dict(candidates=raw))
    push("guardrail", "filter_candidates", result=dict(
        allowed_hosts=["tv.cctv.com"], filters=dict(hermes_out_of_scope=1), accepted=deepcopy(raw[1:])))
    push("node_start", "dispatch", arguments=dict(results=delivered))
    push("action_start", "get_search_results", "hermes", original_call_id="raw", action_id="a")
    push("observation", "admitted", "browser_tool", parent_action_id="a")
    push("action_end", "get_search_results", "hermes", original_call_id="raw", action_id="a",
         status="success", result=json.dumps(delivered))
    push("node_end", "node_result")
    call = dict(id="raw", type="function", function=dict(name="get_search_results", arguments="{}"))
    session = dict(session_id=uid, status="completed", inputs=[],
                   tools=[dict(type="function", function=dict(name="get_search_results"))],
                   messages=[dict(role="system", content="视频助手"), dict(role="user", content=QUERY),
                             dict(role="assistant", content=None, tool_calls=[call]),
                             dict(role="tool", tool_call_id="raw", content=json.dumps(delivered)),
                             dict(role="assistant", content="完成")])
    return events, session


def test_round_trip_and_sources():
    events, original = _round()
    before = deepcopy(original)
    (view,), sources = project_search(events, [original])
    info = sources["one"]
    assert project_search(events, [original]) == ([view], sources)
    assert restore_search_session(view, info) == before == original
    calls = [m["tool_calls"][0] for m in view["messages"] if m.get("tool_calls")]
    assert [c["id"] for c in calls] == list(info["calls"])
    assert all(c["actor"] == "orchestrator" and c["projected"] and not c["trainable"]
               for c in info["calls"].values())
    assert [eid for c in info["calls"].values() for eid in c["source_event_ids"]] == [
        e["event_id"] for e in events[:-1]]
    search, observe, extract, guard = [json.loads(c["function"]["arguments"]) for c in calls]
    assert search == dict(query=QUERY, engine="baidu")
    assert observe == {"url": PAGE}
    assert extract["source_call_id"] == calls[1]["id"]
    assert guard == dict(source_call_id=calls[2]["id"], allowed_hosts=["tv.cctv.com"])
    page, raw, selected = [json.loads(view["messages"][i]["content"]) for i in (5, 7, 9)]
    assert "links" not in page and page["truncated"]
    assert raw["candidates"][0]["host"] == ""
    assert raw["candidates"][1] == dict(candidate_id=12, title="", url=URL, host="tv.cctv.com")
    assert selected["counts"] == dict(extracted=2, accepted=1, out_of_scope=1, delivered=1)


@pytest.mark.parametrize("field", ["id", "reply", "source", "original", "tools", "counts", "candidate"])
def test_changed_standalone_view_rejected(field):
    events, session = _round()
    (view,), provenance = project_search(events, [session])
    info = provenance["one"]
    if field == "id":
        view["messages"][2]["tool_calls"][0]["id"] = "another"
    elif field == "reply":
        view["messages"][3]["tool_call_id"] = "another"
    elif field == "source":
        next(iter(info["calls"].values()))["source_event_ids"].pop()
    elif field == "original":
        info["original_messages"][1]["content"] = "{}"
    elif field == "tools":
        view["tools"].pop()
    elif field == "counts":
        view["messages"][9]["content"] = view["messages"][9]["content"].replace('"extracted":2', '"extracted":3')
    else:
        view["messages"][7]["content"] = view["messages"][7]["content"].replace(URL, PAGE)
    with pytest.raises(ValueError, match="projection changed"):
        restore_search_session(view, info)


@pytest.mark.parametrize("field,value", [
    ("shell", "bash\nexample"), ("shell", "/bin/zsh"), ("system", ""),
    ("time", "2026-12-22T12:00:00"), ("platform", None),
])
def test_invalid_synthesis_environment_rejected(field, value):
    events, session = _round()
    env = dict(system="Linux", platform="linux (x86_64)", shell="bash", time="2026-12-22T12:00:00Z")
    env[field] = value
    with pytest.raises(ValueError, match="Invalid synthesis environment"):
        project_search(events, [session], synthesis_env=env)


def test_historical_accessible_receipt_is_preserved():
    events, session = _round()
    delivered = events[7]["arguments"]["results"]
    row, = delivered["candidates"]
    row["accessible"] = row.pop("eligible")
    session["messages"][3]["content"] = events[10]["result"] = json.dumps(delivered)
    (view,), sources = project_search(events, [session])
    assert json.loads(view["messages"][9]["content"])["candidates"] == [row]
    assert restore_search_session(view, sources["one"]) == session
    row["eligible"] = False
    session["messages"][3]["content"] = events[10]["result"] = json.dumps(delivered)
    with pytest.raises(ValueError, match="candidate delivery"):
        project_search(events, [session])


def test_same_query_is_grouped_by_real_search():
    first, one = _round()
    second, two = _round("two", "s2")
    views, sources = project_search(first + second, [one, two])
    assert not set(sources["one"]["calls"]).intersection(sources["two"]["calls"])
    assert [json.loads(s["messages"][9]["content"])["search_id"] for s in views] == ["s1", "s2"]
    second[7]["arguments"]["results"]["search_id"] = "s1"
    with pytest.raises(ValueError, match="Conflicting search"):
        project_search(first + second, [one, two])


@pytest.mark.parametrize("alter", ["query", "url", "actor", "candidate", "missing", "admission", "delivery"])
def test_conflicting_events_rejected(alter):
    events, session = _round()
    if alter == "query":
        events[0]["arguments"]["query"] = "其他"
    elif alter == "url":
        events[2]["arguments"]["url"] = URL
    elif alter == "actor":
        events[5]["actor"] = "hermes"
    elif alter == "candidate":
        events[5]["result"]["candidates"][1]["url"] = PAGE
    elif alter == "missing":
        events.pop(5)
    elif alter == "admission":
        events.pop(9)
    else:
        events[10]["result"] = "{}"
    with pytest.raises(ValueError):
        project_search(events, [session])


@pytest.mark.parametrize("status", ["blocked", "failed", "interrupted", "unbound"])
def test_unavailable_receipt_not_expanded(status):
    events, session = _round()
    if status == "unbound":
        events = events[7:]
    else:
        events[10].update(status=status, result="error")
        session["messages"][3]["content"] = "error"
    (view,), sources = project_search(events, [session], discovery_version=BROWSER_DISCOVERY_VERSION)
    assert view == session
    assert sources["one"]["reason"] and not sources["one"]["calls"]


@pytest.mark.parametrize("version", [BROWSER_DISCOVERY_VERSION, LEGACY_BROWSER_DISCOVERY])
def test_camofox_reference_keeps_tool_exchanges_and_original_search(version):
    events, original = _round()
    original["messages"][2]["content"] = "读取已有候选。"
    (baseline,), _ = project_search(events, [original])
    (view,), sources = project_search(events, [original], discovery_version=version)
    info = sources["one"]
    assert restore_search_session(view, info) == original
    assert view["messages"][:2] == baseline["messages"][:2]
    assert view["tools"][2:] == baseline["tools"]
    path = Path(__file__).parents[2] / "assembler/session-camofox.json"
    reference = json.loads(path.read_text(encoding="utf-8"))
    assert view["tools"][:2] == reference["tools"]
    expected = reference["messages"]
    if version == BROWSER_DISCOVERY_VERSION:
        expected = expected[1:3] + expected[5:7]
        expected[0]["content"] = "先查看当前有哪些可用的浏览器工具。"
        expected[2]["content"] = "已找到 Camofox 浏览器插件，查看它提供的全部工具及使用说明。"
        assert [m["role"] for m in view["messages"]] == ["system", "user"] + ["assistant", "tool"] * 6 + ["assistant"]
    end = 2 + len(expected)
    assert view["messages"][end:] == baseline["messages"][2:]
    copied = deepcopy(view["messages"][2:end])
    for index, source in enumerate(expected):
        if not source.get("tool_calls"):
            continue
        call, = copied[index]["tool_calls"]
        cid = call["id"]
        assert cid == copied[index + 1]["tool_call_id"]
        assert info["calls"][cid]["synthetic"] and not info["calls"][cid]["source_event_ids"]
        assert not info["calls"][cid]["trainable"]
        original_id = expected[index + 1]["tool_call_id"]
        assert original_id != cid
        call["id"] = copied[index + 1]["tool_call_id"] = original_id
    assert copied == expected
    for index in range(2, end):
        changed = deepcopy(view)
        changed["messages"][index]["content"] += "!"
        with pytest.raises(ValueError, match="projection changed"):
            restore_search_session(changed, info)


@pytest.mark.parametrize("training", [False, True])
def test_camofox_reference_once_per_task_or_independent_training_row(training):
    first, one = _round()
    second, two = _round("two", "s2")
    sessions, sources = project_search(first + second, [one, two], training=training,
                                       discovery_version=BROWSER_DISCOVERY_VERSION)
    ids = set()
    for view, original in zip(sessions, (one, two), strict=True):
        info = sources[view["session_id"]]
        assert restore_search_session(view, info) == original
        copied = [cid for cid, c in info["calls"].items() if c.get("synthetic")]
        assert len(copied) == (2 if training or original is one else 0)
        assert all(info["calls"][cid]["trainable"] == training for cid in copied)
        assert not ids.intersection(copied)
        ids.update(copied)


def test_unknown_browser_discovery_version_rejected():
    events, session = _round()
    with pytest.raises(ValueError, match="Unknown browser discovery"):
        project_search(events, [session], discovery_version="unknown")
