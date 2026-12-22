"""Render model conversations separately from the multi-actor execution audit."""
import json
import re
from typing import Any
from urllib.parse import urljoin, urlsplit

from trajectory_pipeline.assembler.search_projection import project_search
from trajectory_pipeline.common.task_events import allowed_entry as _allowed
from trajectory_pipeline.projection import SEARCH_VIEW, retrieval_plain
from trajectory_pipeline.retrieval_traces import session_steps


def _validate_session(node, dispatched, calls):
    if node["status"] != "completed":
        return
    messages = node["messages"]
    blocked = {start["original_call_id"] for start, end in calls if end["status"] == "blocked"}
    steps = session_steps(messages, node["tools"], node["inputs"], blocked=blocked)
    if messages[1]["content"] != dispatched["goal"]:
        raise ValueError("Worker lost the task prompt")
    for i, (step, (start, end)) in enumerate(zip(steps, calls, strict=True)):
        cid, name, args, receipt = step
        if (start["original_call_id"] != cid or start["name"] != name
                or start["api_request_id"] != node["inputs"][i]["request_id"]
                or start["arguments"] != args or end["original_call_id"] != cid
                or end["result"] != messages[3 + 2*i]["content"]):
            raise ValueError("Worker exchange changed")
        if name == "get_search_results" and cid not in blocked and receipt != dispatched["results"]:
            raise ValueError("Search result receipt changed")


def _check_link(parent, action, previous, grant):
    ref = action["arguments"]["ref"]
    target = action["arguments"]["url"]
    lines = previous.get("snapshot", "").splitlines()
    found = [i for i, line in enumerate(lines) if re.search(rf"\[(?:ref=)?{re.escape(ref)}\]", line)]
    if (parent["name"] != "site_click" or parent["arguments"] != {"ref": ref}
            or len(found) != 1 or found[0] + 1 >= len(lines)
            or not _allowed(target, {urlsplit(grant["url"]).hostname})):
        raise ValueError("Unbound episode link")
    href = lines[found[0] + 1].strip()
    if not href.startswith("- /url:") or target != urljoin(previous["url"], href[len("- /url:"):].strip()):
        raise ValueError("Changed episode link")


def retrieval_view(record: dict) -> dict[str, Any]:
    events = record["events"]
    state = events[-1]["result"]["retrieval"]
    sessions, mapping, calls = [], [], []
    pending, seen, candidates = {}, set(), {}
    hosts = set()
    active = grant = navigation = fallback = None
    dispatched = {}
    for e in events[1:-1]:
        kind, name, actor = e["kind"], e["name"], e["actor"]
        uid = e["node_id"]
        if actor in ("browser_tool", "hermes") and (active != uid or not active):
            raise ValueError("Worker operation outside session")
        if kind == "node_start":
            if active or pending or uid in seen:
                raise ValueError("Overlapping retrieval sessions")
            active = uid
            seen.add(uid)
            calls = []
            navigation = None
            previous = {}
            dispatched = e["arguments"]
            results = dispatched["results"]
            if dispatched["goal"] != events[0]["user_prompt"] or results.get("authorization") != grant:
                raise ValueError("Changed task or unissued fallback authorization")
            for row in results["candidates"]:
                candidate = candidates.get(row["candidate_id"])
                if (not candidate or candidate["url"] != row["url"] or candidate["text"] != row["title"]
                        or not _allowed(row["url"], hosts)):
                    raise ValueError("Unobserved retrieval candidate")
        elif kind == "node_end":
            if active != uid or pending:
                raise ValueError("Unclosed retrieval session")
            _validate_session(e, dispatched, calls)
            sessions.append(dict(session_id=uid, messages=e["messages"], tools=e["tools"],
                                 status=e["status"], inputs=e["inputs"]))
            active = grant = None
        elif name == "filter_candidates":
            hosts = set(e["result"]["allowed_hosts"])
            candidates = {c["rank"]: c for c in e["result"]["accepted"]}
        elif name == "fallback_site":
            fallback = e["result"]
        elif name == "select_target":
            if actor != "orchestrator" or grant:
                raise ValueError("Repeated or foreign authorization")
            grant = e["result"]
            candidate = candidates.get(grant["candidate_id"])
            if (not candidate or grant["url"] != candidate["url"] or not _allowed(grant["url"], hosts)
                    or grant["search_id"] != dispatched["results"]["search_id"]
                    or not any(c["candidate_id"] == grant["candidate_id"] and c["url"] == grant["url"]
                               for c in dispatched["results"]["candidates"])):
                raise ValueError("Target outside observed candidates")
            if grant["source"] == "fallback":
                if (not fallback or fallback["site"] != urlsplit(candidate["url"]).hostname
                        or fallback["search_id"] != grant["search_id"]):
                    raise ValueError("Missing independent fallback")
                fallback = None
            else:
                proposal, = pending.values()
                if (proposal["name"] != "recommend_candidates"
                        or proposal["arguments"]["search_id"] != grant["search_id"]
                        or grant["candidate_id"] not in proposal["arguments"]["candidate_ids"]):
                    raise ValueError("Authorization without recommendation")
        elif kind == "action_start":
            key = e["action_id"]
            if key in seen:
                raise ValueError("Repeated action")
            seen.add(key)
            pending[key] = e
            if actor == "browser_tool":
                parent = pending.get(e.get("parent_action_id"))
                if not parent or parent["actor"] != "hermes":
                    raise ValueError("Unbound browser action")
                if name == "navigate" and not e["arguments"].get("recovery"):
                    if (navigation or not grant or parent["name"] != "site_navigate"
                            or parent["arguments"] != {"url": grant["url"]}
                            or e["arguments"]["url"] != grant["url"]):
                        raise ValueError("Missing, stale or altered navigation grant")
                    navigation = key
                elif not navigation or (name == "sample" and parent["name"] != "verify_playback"):
                    raise ValueError("Browser operation outside authorized visit")
                elif name == "follow_link":
                    _check_link(parent, e, previous, grant)
        elif kind == "action_end":
            start = pending.pop(e["action_id"], None)
            if (not start or name != start["name"] or uid != start["node_id"]
                    or (actor != start["actor"] and e["status"] != "interrupted")):
                raise ValueError("Unpaired retrieval event")
            if start["actor"] == "hermes":
                calls.append((start, e))
                if name in ("site_navigate", "site_inspect", "site_search", "site_click",
                            "site_scroll", "site_back", "verify_playback") and e["status"] == "success":
                    previous = json.loads(e["result"])
                if e["status"] == "success" and name == "recommend_candidates":
                    result = json.loads(e["result"])
                    if result.get("authorized") and result != grant:
                        raise ValueError("Unissued authorization")
                if (name == "site_navigate" and e["status"] == "success" and not navigation
                        and json.loads(e["result"]).get("executed") is not False):
                    raise ValueError("Missing browser navigation")
        if kind in ("action_start", "guardrail", "decision", "observation"):
            mapping.append(dict(event_id=e["event_id"], actor=actor, name=name, node_id=uid,
                                call_id=e.get("original_call_id"), decision_source=e["decision_source"]))
    if (pending or active or not sessions or [s["session_id"] for s in sessions] != state["sessions"]
            or state["sessions"] != record["event_manifest"]["workers"]):
        raise ValueError("Incomplete retrieval sessions")
    final = sessions[-1]
    messages = final["messages"]
    answer = ""
    if final["status"] == "completed" and messages:
        answer = messages[-1].get("content") or ""
    if state["answer"] != answer:
        raise ValueError("Answer was not produced by Hermes")
    tid = record["trajectory_id"]
    version = record.get("view_version", "task-view.v3")
    if version == SEARCH_VIEW:
        sessions, provenance = project_search(events, sessions, synthesis_env=record.get("synthesis_env"))
        final = sessions[-1]
        messages = final["messages"]
    elif version != "task-view.v3":
        raise ValueError("Unknown retrieval view version")
    openai = dict(trajectory_id=tid, messages=messages, tools=final["tools"])
    if len(sessions) > 1:
        openai["previous_sessions"] = sessions[:-1]
    meta = {key: record[key] for key in ("trajectory_id", "task_id", "run_id", "batch_id",
                                          "source_archive", "nodes", "event_manifest", "outcomes")}
    meta.update(scope="task", role="task", final_actor="hermes" if answer else None,
                retrieval=state, action_provenance=mapping, inputs=final["inputs"],
                coverage=dict(events=len(events), covered_events=len(events), actions=len(mapping),
                              calls=sum(row["actor"] == "hermes" for row in mapping),
                              internal=sum(row["actor"] == "browser_tool" for row in mapping)))
    if version == SEARCH_VIEW:
        meta["search_projection"] = provenance
        meta["coverage"]["view_calls"] = sum(len(m.get("tool_calls") or [])
                                             for s in sessions for m in s["messages"])
    return dict(schema_version=version, trajectory_id=tid, task_id=record["task_id"],
                run_id=record["run_id"], title=record["title"], messages=retrieval_plain(messages),
                openai=openai, meta=meta)
