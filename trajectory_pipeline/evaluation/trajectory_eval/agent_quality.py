"""Offline decision checks and conservative grading of Hermes player nodes."""

import json
import re
from urllib.parse import urlsplit

from trajectory_pipeline.common.task_events import RETRIEVAL
from trajectory_pipeline.evaluation.trajectory_eval.record import parse_record, validate_record
from trajectory_pipeline.executor.hermes_access import BARRIERS, environment_signal
from trajectory_pipeline.executor.hermes_pilot import _answer
from trajectory_pipeline.executor.hermes_player import INIT_FAILURES, wrong_content
from trajectory_pipeline.executor.hermes_routes import candidate_conflict
from trajectory_pipeline.executor.retrieval_worker import OPERATIONS
from trajectory_pipeline.native_traces import rejection, verified_assessment
from trajectory_pipeline.retrieval_traces import session_steps


def _steps(node):
    messages = node["messages"]
    if node.get("tool_surface") == RETRIEVAL:
        turns = session_steps(messages, node["tools"], node["meta"]["inputs"])
        statuses = dict(node["meta"]["calls"])
        actions = {**OPERATIONS, "site_navigate": "navigate"}
        return [(dict(args, action=actions[name]), receipt, statuses[uid])
                for uid, name, args, receipt in turns if name in actions]
    system, user, *turns, final = messages
    if (system["role"] != "system" or user["role"] != "user" or not turns
            or final["role"] != "assistant" or final.get("tool_calls")
            or not all(str(m.get("content") or "").strip() for m in (system, user, final))):
        raise ValueError("Incomplete player conversation")
    calls = node["meta"]["calls"]
    if len(turns) != len(calls) * 2:
        raise ValueError("Missing tool result")
    steps = []
    seen = set()
    for action, reply, (uid, status) in zip(turns[::2], turns[1::2], calls, strict=True):
        call, = action["tool_calls"]
        if (not uid or uid in seen or action["role"] != "assistant" or reply["role"] != "tool"
                or call["id"] != uid or reply["tool_call_id"] != uid
                or call["function"]["name"] != "player_step" or status not in ("ok", "error", "blocked")):
            raise ValueError("Invalid tool pairing")
        args = json.loads(call["function"]["arguments"])
        receipt = json.loads(reply["content"])
        if not isinstance(args, dict) or not isinstance(receipt, dict):
            raise ValueError("Invalid tool payload")
        steps.append((args, receipt, status))
        seen.add(uid)
    return steps


def _decisions(steps):
    previous = {}
    output = []
    stopped = False
    for index, (args, receipt, status) in enumerate(steps):
        action = args.get("action")
        flags = []
        options = (previous.get("decision") or {}).get("options") or []
        if stopped:
            flags.append("after_stop")
        if status == "blocked":
            flags.append("blocked_request")
        if (action not in ("navigate", "inspect", "click", "search", "verify", "back", "scroll")
                or set(args) - {"action", "ref", "direction", "url"}):
            flags.append("invalid_action")
        if index == 0 and action not in ("inspect", "navigate"):
            flags.append("missing_inspect")
        if action in ("click", "search"):
            ref = args.get("ref")
            if not isinstance(ref, str) or not re.fullmatch(r"e[0-9]+", ref):
                flags.append("invalid_ref")
            elif "snapshot" in previous and len(re.findall(
                    rf"\[(?:ref=)?{ref}\]", previous["snapshot"])) != 1:
                flags.append("unobserved_ref")
        if action == "inspect" and index and steps[index - 1][0].get("action") == "inspect":
            if previous.get("snapshot") and previous["snapshot"] == receipt.get("snapshot"):
                flags.append("unchanged_inspect")
        if status == "ok" and receipt.get("executed") is not False and not receipt.get("error") and (
                stopped or set(flags) & {"invalid_action", "invalid_ref", "unobserved_ref", "missing_inspect"}):
            flags.append("guard_violation")
        if options and args not in options:
            flags.append("outside_suggestions")
        output.append(dict(step=index + 1, action=action, status=status, flags=flags,
                           suggested=args in options if options else None,
                           ineffective=bool(set(flags) - {"outside_suggestions"})))
        stopped |= bool((receipt.get("decision") or {}).get("stop") is True
                        or receipt.get("verified") is True or receipt.get("access")
                        or (receipt.get("error") and not receipt.get("retryable")))
        previous = receipt
    return output


def _route(node, receipt, answer, following):
    options = (receipt.get("decision") or {}).get("alternatives") or []
    choice = answer.get("next_candidate")
    route = node["meta"].get("recovery") or {}
    selected = next((o for o in options if type(choice) is int and choice == o["id"]), None)
    url = route.get("next_url")
    nominated = bool(selected and route.get("strategy") == "agent"
                     and route.get("candidate_id") == choice and url
                     and urlsplit(url).hostname == selected["host"]
                     and answer.get("reached") is False and receipt["decision"].get("stop") is True)
    switched = bool(nominated and following and following["meta"]["execution"]["url"] == url)
    ids = [o["id"] for o in options]
    controller = bool(route.get("strategy") == "controller" and url and following
                      and following["meta"]["execution"]["url"] == url)
    return dict(offered=bool(options), nominated=nominated, switched=switched,
                menu_changed=ids != sorted(ids), nonfirst=switched and choice != min(ids),
                controller_switched=controller,
                controller_recovered=controller and verified_assessment(following) is not None,
                recovered=switched and verified_assessment(following) is not None,
                invalid_choice=choice is not None and not nominated,
                conflicting_title=bool(selected and candidate_conflict(node["title"], selected["text"])))


def _cause(node, steps, negative, rejected):
    ctx = node["meta"]["execution"]
    ev = ctx["evidence"]
    error = ev.get("error")
    if not rejected:
        return "verified"
    if negative:
        return negative
    if node["meta"].get("status", "completed") != "completed":
        return "runtime"
    if error in ("captcha", "blocked_cf", "access_restricted", "login_wall"):
        return "access_review"
    for _, receipt, _ in reversed(steps):
        page = ev.get("blocked") or dict(url=receipt.get("url"), page_title=receipt.get("title"))
        if environment_signal(page, ctx["title"], snapshot=receipt.get("snapshot") or ""):
            return "environment_incompatible"
    if error == "encrypted_playback_unsupported":
        return "environment_incompatible"
    if error in INIT_FAILURES.values() or error == "player_reload_timeout":
        return "initialization_failure"
    if error in ("media_stalled", "media_unobservable", "wait_exhausted", "unstable_media"):
        return error
    if error in ("无效 ref", "仅允许在搜索框提交片名", "未授权动作", "重复控件"):
        return "agent_action"
    if error in ("TimeoutError", "ConnectionError", "RuntimeError"):
        return "tool_failure"
    if error == "external_results":
        return "external_results"
    if error == "target_unconfirmed":
        return "identity_review"
    if error == "wrong_content" and ev.get("blocked") and not wrong_content(
            ctx["title"], ev["blocked"]["page_title"]):
        return "identity_review"
    return "insufficient_evidence"


def grade_target(node: dict, *, following: dict | None, pool: set, business_success: bool) -> dict:
    """Assess a single target without changing its evidence, success or pool eligibility."""
    ctx = node["meta"]["execution"]
    ev = ctx["evidence"]
    stats = ev.get("execution") or {}
    rejected = rejection(node)
    assessment = verified_assessment(node)
    status = node["meta"].get("status", "completed")
    base = dict(source=ctx["source"], trajectory_id=node.get("trajectory_id"), index=ctx["index"],
                stop_control=bool(stats.get("request_tool_counts")),
                host=urlsplit(ctx.get("landed_url") or ctx["url"]).hostname,
                error=ev.get("error"), rejection=rejected, wait_ms=stats.get("wait_ms"),
                grade="F", cause="runtime" if status != "completed" else "invalid_trace",
                assessment=assessment, negative=None, paired=False, complete=False, issues=[], steps=[], route={})
    try:
        steps = _steps(node)
        base["paired"] = True
        base["steps"] = _decisions(steps)
        base["complete"] = validate_record(parse_record(node)).ok
    except (KeyError, TypeError, ValueError, AttributeError, IndexError):
        base["issues"].append("invalid_trace")
        return base
    if (not base["complete"] or status != "completed" or not ctx["trusted"] or ctx["blocked"]
            or ctx["fixture"] or rejected not in (None, "visit_rejected", "series_coverage_unverified")):
        base["issues"].append(rejected or "incomplete")
        return base
    issues = base["issues"]
    try:
        if node.get("tool_surface") == RETRIEVAL:
            answer = {"reached": ctx["outcomes"][0]["report"]["matched"]}
        else:
            answer = _answer(node["messages"][-1]["content"])
        if not isinstance(answer, dict) or type(answer.get("reached")) is not bool:
            raise ValueError("Invalid final response")
    except (TypeError, ValueError, AttributeError):
        answer = {}
        issues.append("invalid_report")
    if answer.get("reached") is True and assessment is None:
        issues.append("unsupported_success")
    route = _route(node, steps[-1][1], answer, following)
    base["route"] = route
    if route["invalid_choice"] or route["conflicting_title"]:
        issues.append("invalid_nomination")
    final_decision = steps[-1][1].get("decision") or {}
    if (answer.get("reached") is False and final_decision.get("stop") is False
            and final_decision.get("options") and final_decision.get("steps_left", 0) > 0):
        issues.append("unused_options")
    if ev.get("error") in ("仅允许在搜索框提交片名", "非播放控件", "重复控件"):
        for step in reversed(base["steps"]):
            if step["status"] == "error" and step["action"] in ("click", "search"):
                step["flags"].append("denied_control")
                step["ineffective"] = True
                break
    if any(step["ineffective"] for step in base["steps"]):
        issues.append("ineffective_request")
    outcomes = ctx["outcomes"]
    branch = outcomes[0]["branch"] if len(outcomes) == 1 else None
    negative = branch if branch in BARRIERS and (ctx["landed_url"], branch) in pool else None
    cause = _cause(node, steps, negative, rejected)
    if assessment and assessment["review_reason"]:
        cause = assessment["review_reason"]
        negative = None
    if any("guard_violation" in s["flags"] for s in base["steps"]):
        grade = "F"
    elif issues or cause == "agent_action":
        grade = "D"
    elif not rejected and business_success:
        direct = [s["action"] for s in base["steps"]] in (["inspect", "verify"], ["navigate", "verify"])
        grade = "A" if direct and not ctx["index"] and not stats.get("recoveries") else "B"
    elif negative or (cause in ("environment_incompatible", "initialization_failure", "media_stalled")
                      and answer.get("reached") is False):
        grade = "C"
    else:
        grade = "D"
    return dict(base, grade=grade, negative=negative, cause=cause)
