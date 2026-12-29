"""Build search trajectories from validated task events and Hermes receipts."""
import hashlib
import json
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

from trajectory_pipeline.common.runtime_env import render_env_block
from trajectory_pipeline.common.task_events import allowed_entry
from trajectory_pipeline.projection import (
    BROWSER_DISCOVERY_VERSION,
    LEGACY_BROWSER_DISCOVERY,
    restore_search_session,
    search_projection_digest,
)

_READ = "get_search_results"
_DESCRIPTIONS = {
    "search": "编排器使用搜索引擎检索视频网址。",
    "observe": "编排器读取搜索结果页面。",
    "extract_candidates": "编排器从搜索结果页提取候选网址。",
    "filter_candidates": "编排器按授权域名及访问条件筛选候选，返回本轮交付结果。",
    "load_retrieval_context": "读取本轮已有的候选、授权或验证结果。",
}
_SEARCH_EVENTS = {"search", "observe", "search_gate", "extract_titles", "extract_candidates",
                  "filter_candidates", "supplement_blocked"}


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _tool(name, args):
    properties = {key: {"type": "string"} for key in args}
    if "allowed_hosts" in args:
        properties["allowed_hosts"] = {"type": "array", "items": {"type": "string"}}
    if "supplemental" in args:
        properties["supplemental"] = {"type": "boolean"}
    return dict(type="function", function=dict(
        name=name, description=_DESCRIPTIONS[name],
        parameters=dict(type="object", properties=properties, required=list(args), additionalProperties=False)))


def _candidate(item):
    # 百度不透明中转链接的目标站未知，不能把中转域名当成视频网站。
    try:
        host = "" if item.get("opaque_redirect") else urlsplit(item["url"]).hostname or ""
    except ValueError:
        host = ""
    return dict(candidate_id=item["rank"], title=item["text"], host=host, url=item["url"])


def _filter(extraction, guard, delivered):
    selected = guard["accepted"]
    counts = {}
    if extraction:
        raw = extraction["result"]["candidates"]
        by_rank = {c["rank"]: c for c in raw}
        if len(raw) != len(by_rank) or any(by_rank.get(c["rank"]) != c for c in selected):
            raise ValueError("Accepted candidate outside extraction")
        counts["extracted"] = len(raw)
    if "hermes_out_of_scope" in guard["filters"]:
        counts["out_of_scope"] = guard["filters"]["hermes_out_of_scope"]
        if extraction and counts["out_of_scope"] != sum(
                c.get("opaque_redirect") or not allowed_entry(c["url"], guard["allowed_hosts"]) for c in raw):
            raise ValueError("Inconsistent search filter count")
    allowed = {c["rank"]: _candidate(c) for c in selected}
    rows = delivered["candidates"]
    if (len(allowed) != len(selected) or len({c["candidate_id"] for c in rows}) != len(rows)
            or any(not allowed_entry(c["url"], guard["allowed_hosts"]) for c in selected)):
        raise ValueError("Inconsistent candidate selection")
    for row in rows:
        expected = allowed.get(row["candidate_id"])
        # 早期回执用 accessible 记录准入，保留原字段才能还原模型实际读取的内容。
        flags = [row[key] for key in ("eligible", "accessible") if key in row]
        if (not expected or not flags or any(flag is not True for flag in flags)
                or any(row.get(k) != v for k, v in expected.items())):
            raise ValueError("Inconsistent candidate delivery")
    counts.update(accepted=len(selected), delivered=len(rows))
    return dict(delivered, counts=counts)


def _search_steps(events, delivered, delivery_events, emit):
    groups = {}
    for event in events:
        if (event["node_id"] != events[0]["node_id"] or event["actor"] != "orchestrator"
                or event["decision_source"] != "fixed_rule"):
            raise ValueError("Invalid search origin")
        groups.setdefault(event["name"], []).append(event)
    for name in ("search", "observe", "extract_titles"):
        if name in groups:
            request, reply = groups[name]
            if (request["kind"] != "action_start" or reply["kind"] != "action_end"
                    or request["action_id"] != reply["action_id"]):
                raise ValueError("Unpaired search action")
    start, end = groups["search"]
    args = start["arguments"]
    search = {k: args[k] for k in ("engine", "query", "supplemental") if k in args}
    result = {k: end["result"][k] for k in ("requested_url", "error") if k in end["result"]}
    result["status"] = end["status"]
    if args["query"] != delivered["query"]:
        raise ValueError("Search query changed")
    if end["status"] == "success" and result["requested_url"] != args["url"]:
        raise ValueError("Search URL changed")
    if "observe" not in groups:
        if end["status"] == "success" or delivered["candidates"] or not delivered.get("finish"):
            raise ValueError("Missing search observation")
        emit("search", search, dict(result, **delivered), events + delivery_events)
        return
    emit("search", search, result, groups["search"])
    observe, page = groups["observe"]
    if (end["status"] != "success" or observe["arguments"]["url"] != args["url"]
            or observe["seq"] <= end["seq"]):
        raise ValueError("Unbound search observation")
    fields = ("url", "page_title", "body_text", "truncated", "links_total", "error")
    data = {k: page["result"][k] for k in fields if k in page["result"]}
    data["status"] = page["status"]
    sources = groups["observe"] + groups.get("search_gate", [])
    if "search_gate" in groups:
        gate, = groups["search_gate"]
        if gate["kind"] != "guardrail" or gate["seq"] <= page["seq"] or gate["result"]["url"] != data["url"]:
            raise ValueError("Search gate URL changed")
        if gate["result"]["blocked"]:
            data["blocked"] = gate["result"]["blocked"]
    if page["status"] != "success" or data.get("blocked"):
        if "filter_candidates" in groups or delivered["candidates"] or not delivered.get("finish"):
            raise ValueError("Unexpected delivery after search stopped")
        emit("observe", {"url": args["url"]}, dict(data, **delivered), sources + delivery_events)
        return
    if "filter_candidates" not in groups or ("search_gate" not in groups and not args.get("supplemental")):
        raise ValueError("Missing search guardrail")
    guard, = groups["filter_candidates"]
    if guard["kind"] != "guardrail" or guard["seq"] <= sources[-1]["seq"]:
        raise ValueError("Unbound search filter")
    ref = emit("observe", {"url": args["url"]}, data, sources)
    extraction = None
    if "extract_candidates" in groups:
        extraction, = groups["extract_candidates"]
        if (extraction["kind"] != "decision"
                or not sources[-1]["seq"] < extraction["seq"] < guard["seq"]):
            raise ValueError("Unbound candidate extraction")
        candidates = [_candidate(c) for c in extraction["result"]["candidates"]]
        ref = emit("extract_candidates", dict(source_call_id=ref),
                   dict(total=len(candidates), candidates=candidates),
                   groups.get("extract_titles", []) + [extraction])
    elif not args.get("supplemental"):
        raise ValueError("Missing candidate extraction")
    emit("filter_candidates", dict(source_call_id=ref, allowed_hosts=guard["result"]["allowed_hosts"]),
         _filter(extraction, guard["result"], delivered), [guard] + delivery_events)


def _project_session(session, worker, search):
    dispatch = worker[0]
    uid = session["session_id"]
    delivered = dispatch["arguments"]["results"]
    blocked = [e["original_call_id"] for e in worker if e["kind"] == "action_end"
               and e["actor"] == "hermes" and e["status"] == "blocked"]
    info = dict(calls={}, blocked=blocked, status=session["status"])
    reads = [e for e in worker if e["kind"] == "action_end" and e["actor"] == "hermes"
             and e["name"] == _READ and e["status"] == "success"]
    if not reads or session["status"] != "completed":
        info["reason"] = "no_successful_read" if not reads else "incomplete_session"
        return session, info
    end, = reads
    receipt = [e for e in worker if e.get("action_id") == end["action_id"]
               or e.get("parent_action_id") == end["action_id"]]
    if ([e["name"] for e in receipt] != [_READ, "admitted", _READ]
            or receipt[1]["actor"] != "browser_tool" or json.loads(end["result"]) != delivered):
        raise ValueError("Invalid search delivery events")
    if search is None and delivered.get("search_id"):
        info["reason"] = "unbound_search"
        return session, info
    messages = session["messages"]
    cid = end["original_call_id"]
    index, = [i for i, m in enumerate(messages) for c in m.get("tool_calls") or [] if c["id"] == cid]
    info.update(message_index=index, original_messages=messages[index:index + 2], original_call_id=cid)
    replay, declarations = [], []

    def emit(name, arguments, result, sources):
        event_ids = [e["event_id"] for e in sources]
        key = [dispatch["trajectory_id"], uid, name, event_ids]
        projected_id = "call_search_" + hashlib.sha256(_json(key).encode()).hexdigest()[:24]
        info["calls"][projected_id] = dict(
            name=name, actor="hermes" if name == "load_retrieval_context" else "orchestrator",
            source_event_ids=event_ids, projected=True, trainable=False)
        declarations.append(_tool(name, arguments))
        call = dict(id=projected_id, type="function", function=dict(name=name, arguments=_json(arguments)))
        content = messages[index].get("content") if not replay else None
        replay.append(dict(role="assistant", content=content, tool_calls=[call]))
        payload = end["result"] if name == "load_retrieval_context" else _json(result)
        replay.append(dict(role="tool", tool_call_id=projected_id, content=payload))
        return projected_id

    delivery_events = [dispatch, *receipt]
    if search:
        _search_steps(search, delivered, delivery_events, emit)
    else:
        args = {"search_id": delivered["search_id"]} if delivered.get("search_id") else {"session_id": uid}
        emit("load_retrieval_context", args, delivered, delivery_events)
    projected = messages[:index] + replay + messages[index + 2:]
    return dict(session, messages=projected, tools=declarations + session["tools"]), info


def browser_reference(session_id: str, version: str = BROWSER_DISCOVERY_VERSION) -> dict:
    """Build discovery turns from the original tool calls and matching receipts."""
    reference = json.loads(Path(__file__).with_name("session-camofox.json").read_text(encoding="utf-8"))
    messages = reference["messages"]
    pairs = ((messages[1], messages[2]), (messages[5], messages[6]))
    for action, reply in pairs:
        call, = action["tool_calls"]
        if call["id"] != reply["tool_call_id"]:
            raise ValueError("Unpaired browser discovery reference")
        key = [session_id, version, call["id"]]
        cid = "call_discovery_" + hashlib.sha256(_json(key).encode()).hexdigest()[:24]
        call["id"] = reply["tool_call_id"] = cid
    if version == BROWSER_DISCOVERY_VERSION:
        messages[1]["content"] = "先查看当前有哪些可用的浏览器工具。"
        messages[5]["content"] = "已找到 Camofox 浏览器插件，查看它提供的全部工具及使用说明。"
        reference["messages"] = [message for pair in pairs for message in pair]
    elif version != LEGACY_BROWSER_DISCOVERY:
        raise ValueError("Unknown browser discovery version")
    return reference


def _prepend_discovery(view, info, version):
    reference = browser_reference(view["session_id"], version)
    messages = reference["messages"]
    calls = {
        call["id"]: dict(name=call["function"]["name"], actor="orchestrator", source_event_ids=[],
                         projected=True, synthetic=True, trainable=False)
        for m in messages for call in m.get("tool_calls", [])
    }
    info["browser_discovery_version"] = version
    info["calls"] = calls | info["calls"]
    index = info["message_index"]
    search = view["messages"][index]
    if version == BROWSER_DISCOVERY_VERSION and not (search.get("content") or "").strip():
        search = dict(search, content="使用 Camofox 浏览器搜索目标视频的在线观看地址。")
    return dict(view, messages=view["messages"][:index] + messages + [search] + view["messages"][index + 1:],
                tools=reference["tools"] + view["tools"])


def _environment_suffix(env):
    if env is None:
        return ""
    if (not isinstance(env, dict) or set(env) != {"system", "platform", "shell", "time"}
            or not all(isinstance(v, str) and v.strip() and v.isprintable() for v in env.values())
            or "/" in env["shell"] or "\\" in env["shell"]
            or datetime.fromisoformat(env["time"]).tzinfo is None):
        raise ValueError("Invalid synthesis environment")
    return "\n\n轨迹合成时的" + render_env_block(env)


def project_search(events: list[dict], sessions: list[dict], *,
                   synthesis_env: dict[str, str] | None = None,
                   discovery_version: str | None = None,
                   training: bool = False) -> tuple[list[dict], dict]:
    """Expand each search once per task replay or independently for each training session."""
    if discovery_version not in (None, LEGACY_BROWSER_DISCOVERY, BROWSER_DISCOVERY_VERSION):
        raise ValueError("Unknown browser discovery version")
    discovery_pending = discovery_version is not None
    suffix = _environment_suffix(synthesis_env)
    rounds, provenance, projected = {}, {}, []
    pending, worker = [], []
    current = sid = None
    for event in events:
        kind = event["kind"]
        if kind == "node_start":
            if event["actor"] != "orchestrator" or event["name"] != "dispatch":
                raise ValueError("Invalid search dispatch")
            worker = [event]
            delivered = event["arguments"]["results"]
            sid = delivered.get("search_id")
            if pending and sid:
                if sid in rounds or pending[0]["arguments"]["query"] != delivered["query"]:
                    raise ValueError("Conflicting search dispatch")
                current = (sid, delivered["query"])
                rounds[sid] = pending
            elif sid and current is not None and (sid, delivered["query"]) != current:
                raise ValueError("Unexpected search ID or query")
            pending = []
        elif kind == "node_end":
            session = sessions[len(projected)]
            uid = session["session_id"]
            if uid != event["node_id"] or uid != worker[0]["node_id"]:
                raise ValueError("Unbound search session")
            view, info = _project_session(session, worker, rounds.get(sid))
            has_search = any(c["name"] == "search" for c in info["calls"].values())
            if discovery_pending and has_search:
                view = _prepend_discovery(view, info, discovery_version)
                discovery_pending = training
            if suffix and view["messages"] and view["messages"][0]["role"] == "system":
                system = view["messages"][0]
                info["system_suffix"] = suffix
                view = dict(view, messages=[dict(system, content=system["content"] + suffix), *view["messages"][1:]])
            # 训练行独立消费，前序会话可能未入选，不能消耗掉后续会话需要的搜索事件。
            if has_search and (training or "browser_discovery_version" in info):
                system, *tail = view["messages"]
                info["original_system"] = system
                instruction = "先搜索并观察结果页，提取候选并按授权域名过滤"
                if "browser_discovery_version" in info:
                    instruction = "先查看浏览器工具及其说明，再使用 Camofox 搜索并观察结果页，提取候选并按授权域名过滤"
                prompt = system["content"].replace("先读取已取得的搜索结果", instruction)
                view = dict(view, messages=[dict(system, content=prompt), *tail])
            if training and has_search:
                for call in info["calls"].values():
                    call["trainable"] = True
                for tool in view["tools"][:len(info["calls"])]:
                    function = tool["function"]
                    function["description"] = function["description"].removeprefix("编排器")
            if not training and info["calls"] and sid in rounds:
                rounds[sid] = []
            if view["status"] == "completed" and not any(
                    c["function"]["name"] == _READ for m in view["messages"] for c in m.get("tool_calls") or []):
                pos, = [i for i, t in enumerate(session["tools"]) if t["function"]["name"] == _READ]
                info["removed_tool"] = [pos, session["tools"][pos]]
                view = dict(view, tools=[t for t in view["tools"] if t["function"]["name"] != _READ])
            info["digest"] = search_projection_digest(view, info)
            if restore_search_session(view, info) != session:
                raise ValueError("Search projection lost original conversation")
            projected.append(view)
            provenance[uid] = info
            worker = []
        elif worker:
            worker.append(event)
        elif event["name"] == "search" and kind == "action_start":
            pending = [event]
        elif event["name"] == "stop":
            pending = []
        elif pending and event["name"] in _SEARCH_EVENTS:
            pending.append(event)
    if len(projected) != len(sessions):
        raise ValueError("Missing search session")
    return projected, provenance
