"""Hermes v2.0 shadow audit over archived, source-reconciled records."""

import json
import re
from collections import Counter
from datetime import datetime
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from jsonschema import Draft202012Validator, SchemaError

from trajectory_pipeline.common.browser_controls import observed_control
from trajectory_pipeline.common.task_events import RETRIEVAL
from trajectory_pipeline.evaluation.trajectory_eval.record import parse_record, validate_record
from trajectory_pipeline.executor.hermes_pilot import _answer
from trajectory_pipeline.executor.hermes_player import (
    control_action,
    playback_obstacle,
    playback_progress,
)
from trajectory_pipeline.executor.retrieval_worker import TOOLS
from trajectory_pipeline.native_traces import verified_assessment
from trajectory_pipeline.outcomerules.seasons import episode_matches
from trajectory_pipeline.retrieval_traces import valid_system

if TYPE_CHECKING:
    from trajectory_pipeline.evaluation.trajectory_eval.gold import GoldRow
    from trajectory_pipeline.evaluation.trajectory_eval.report import TrajectoryReport


def _item(reason, score=None, *, state="verified"):
    return dict(state=state, score=score, reason=reason)


def _pending(reason="semantic_review"):
    return _item(reason, state="unverified")


def _gate(errors):
    return dict(state="verified", passed=not errors, reasons=sorted(set(errors)))


def _environment(prompt):
    prompt = prompt.partition("轨迹合成时的运行环境")[0]
    missing = []
    for label in ("系统", "终端", "时间"):
        match = re.search(rf"(?m)^- {label}：[ \t]*(\S[^\n]*)$", prompt)
        if not match:
            missing.append(label)
        elif label == "时间":
            try:
                datetime.fromisoformat(match[1].strip())
            except ValueError:
                missing.append("invalid_time")
    if not re.search(r"(?i)Hermes (?:Agent|runtime environment)|(?:Agent应用|智能体应用)[:：]\s*\S", prompt):
        missing.append("agent_app")
    return _gate(missing)


def _control_status(previous, ref, action, ctx, result):
    try:
        outcome = json.loads(result.get("content") or "{}")
    except (TypeError, ValueError):
        outcome = {}
    if isinstance(outcome, dict) and outcome.get("executed") is False:
        return "not_executed"
    try:
        receipt = json.loads(previous.get("content") or "{}")
    except (TypeError, ValueError):
        return "missing_snapshot"
    snapshot = receipt.get("snapshot") if isinstance(receipt, dict) else None
    if (not isinstance(snapshot, str) or not snapshot or previous.get("role") != "tool"
            or receipt.get("truncated")):
        return "missing_snapshot"
    if (not isinstance(ref, str) or not re.fullmatch(r"e[0-9]+", ref)
            or len(re.findall(rf"\[(?:ref=)?{ref}\]", snapshot)) != 1):
        return "unobserved_ref"
    control = observed_control(snapshot, ref)
    url = receipt.get("url")
    if not control or not isinstance(url, str) or not url:
        return "missing_control_context"
    try:
        hosts = {urlsplit(ctx.get("url") or url).hostname}
        if urlsplit(url).hostname not in hosts or control_action(control, ctx["title"], url, hosts) != action:
            return "wrong_control"
    except (ValueError, KeyError):
        return "missing_control_context"
    return "observed"


def _tools(node, record):
    ctx = node["meta"]["execution"]
    allowed = (TOOLS if node.get("tool_surface") == RETRIEVAL else
               {"player_step"} if ctx["role"] == "target" else {"read_aggregator"})
    schemas = {}
    errors, invalid, controls = [], [], []
    for tool in record.tools:
        fn = tool.get("function")
        if not isinstance(fn, dict):
            errors.append("invalid_declaration")
            continue
        name, schema = fn.get("name"), fn.get("parameters")
        if (tool.get("type") != "function" or not isinstance(name, str) or not name.strip()
                or name in schemas or not isinstance(schema, dict) or schema.get("type") != "object"
                or not isinstance(schema.get("properties"), dict)):
            errors.append("invalid_declaration")
            continue
        # Archived schemas must never initiate network lookups during an offline audit.
        if re.search(r'"\$(?:dynamicRef|ref)"\s*:', json.dumps(schema)):
            errors.append("unsupported_reference")
            continue
        try:
            Draft202012Validator.check_schema(schema)
        except SchemaError:
            errors.append("invalid_schema")
            continue
        schemas[name] = Draft202012Validator(schema)
    calls = 0
    inputs = node["meta"].get("inputs") or []
    messages = record.messages
    for i, msg in enumerate(messages):
        entries = msg.get("tool_calls") or []
        if not isinstance(entries, list):
            errors.append("invalid_calls")
            continue
        for call in entries:
            if not isinstance(call, dict) or not isinstance(call.get("function"), dict):
                errors.append("invalid_call")
                continue
            calls += 1
            fn = call["function"]
            name = fn.get("name")
            if not isinstance(name, str) or name not in schemas:
                errors.append(f"undeclared:{i}")
                continue
            if node.get("tool_surface") == RETRIEVAL:
                offered = inputs[calls - 1] if isinstance(inputs, list) and calls <= len(inputs) else {}
                if not isinstance(offered, dict) or name not in (offered.get("tools") or []):
                    errors.append(f"not_offered:{i}")
            raw = fn.get("arguments")
            try:
                args = json.loads(raw) if isinstance(raw, str) else raw
            except ValueError:
                args = None
            if not isinstance(args, dict):
                invalid.append(i)
                continue
            action = args.get("action")
            invalid_player = name == "player_step" and (
                action not in ("inspect", "click", "search", "verify")
                or ("ref" in args) != (action in ("click", "search")))
            if name not in allowed or invalid_player or not schemas[name].is_valid(args):
                invalid.append(i)
            if name in ("site_click", "site_search") or args.get("action") in ("click", "search"):
                previous = messages[i - 1] if i else {}
                outcome = messages[i + 1] if i + 1 < len(messages) else {}
                kind = name.removeprefix("site_") if name != "player_step" else action
                controls.append((i, _control_status(previous, args.get("ref"), kind, ctx, outcome)))
    params = (_item("invalid_arguments", 2) if invalid else
              _pending("invalid_declaration") if errors else
              _item("schema_valid", 5) if calls else _item("no_calls", state="not_applicable"))
    component = _item("no_controls", state="not_applicable")
    if controls:
        if any(status == "unobserved_ref" for _, status in controls):
            component = _item("unobserved_ref", 2)
        elif any(status == "wrong_control" for _, status in controls):
            component = _item("wrong_control", 2)
        elif any(status != "observed" for _, status in controls):
            component = _pending(next(s for _, s in controls if s != "observed"))
        else:
            component = _item("purpose_verified", 5)
    return _gate(errors), dict(params, messages=invalid), dict(component, controls=controls)


def _structure(record):
    messages = record.messages
    codes = validate_record(record).codes()
    protocol = [c for c in codes if c.startswith(("tool_", "duplicate_tool", "orphan_tool",
                                                "multiple_tool", "message_role", "system_", "user_"))
                and c != "tool_undeclared"]
    incomplete = [c for c in codes if c.startswith("final_")]
    if (len(messages) < 3 or [m.get("role") for m in messages[:2]] != ["system", "user"]
            or messages[-1].get("role") != "assistant"
            or any(not str(m.get("content") or "").strip() for m in messages[:2])):
        incomplete.append("missing_boundary")
    if record.meta.get("status", "completed") != "completed":
        incomplete.append("incomplete_runtime")
    pending = set()
    for msg in messages:
        if msg.get("role") == "tool":
            pending.discard(str(msg.get("tool_call_id")))
            if not str(msg.get("content") or "").strip():
                incomplete.append("empty_receipt")
        elif pending:
            protocol.append("interleaved_call")
        entries = msg.get("tool_calls") or []
        if isinstance(entries, list):
            pending.update(str(c.get("id")) for c in entries if isinstance(c, dict))
        else:
            protocol.append("invalid_calls")
        if msg.get("finish_reason") == "length" or msg.get("truncated") is True:
            incomplete.append("truncated")
    return _gate(protocol), _gate(incomplete)


def _playback(node):
    ctx = node["meta"]["execution"]
    if ctx["role"] != "target":
        na = _item("navigation_only", state="not_applicable")
        return None, na, na, []
    ev = ctx.get("evidence") or {}
    page = ev.get("final") or ev.get("initial") or {}
    level = "E2" if page.get("video_tag_count") else "E1" if page.get("url") else "E0"
    try:
        if ev.get("first") and ev.get("second") and playback_progress(ev["first"], ev["second"]):
            level = "E3"
    except (TypeError, ValueError, KeyError, AttributeError, IndexError):
        return level, _pending(), _pending("invalid_media_samples"), []
    receipt = {}
    if node.get("tool_surface") == RETRIEVAL:
        messages = node["messages"]
        for i in range(len(messages) - 1, 0, -1):
            msg = messages[i]
            calls = messages[i - 1].get("tool_calls") or []
            if msg.get("role") == "tool" and any(
                isinstance(c, dict) and c.get("id") == msg.get("tool_call_id")
                and (c.get("function") or {}).get("name") == "verify_playback" for c in calls
            ):
                try:
                    value = json.loads(msg["content"])
                    receipt = value if isinstance(value, dict) else {}
                except (TypeError, ValueError, KeyError):
                    return level, _pending(), _pending("missing_receipt"), []
                break
    elif ev.get("final"):
        try:
            receipt = json.loads(node["messages"][-2]["content"])
        except (KeyError, IndexError, ValueError, TypeError):
            return level, _pending(), _pending("missing_receipt"), []
        if not isinstance(receipt, dict) or not receipt.get("url"):
            return level, _pending(), _pending("missing_receipt_url"), []
        if receipt["url"] != page.get("url"):
            return level, _pending(), _item("page_mismatch", state="conflicting"), []
    obstacle = playback_obstacle(ev, receipt, ctx["title"])
    heading = page.get("page_title", "")
    if (heading and re.search(r"第\s*[一二三四五六七八九十百零两〇0-9]+\s*集", heading)
            and not episode_matches(ctx.get("user_prompt", ""), heading)):
        obstacle = "wrong_episode"
    assessment = None if obstacle else verified_assessment(node)
    if assessment and not assessment["review_reason"] and not ctx.get("fixture"):
        return "E4", _item("target_verified", 5), _item("playback_verified", 5), []
    reason = obstacle or ("fixture" if ctx.get("fixture") else (
        (assessment or {}).get("review_reason") or "insufficient_proof"))
    identity = _pending(reason)
    if reason in ("judge_conflict", "wrong_content", "wrong_episode"):
        identity = _item(reason, state="conflicting")
    claimed = ctx.get("success") is True
    if node.get("tool_surface") != RETRIEVAL:
        try:
            answer = _answer(node["messages"][-1]["content"])
        except (ValueError, TypeError, KeyError, IndexError, AttributeError):
            answer = None
        claimed |= isinstance(answer, dict) and answer.get("reached") is True
    if claimed:
        if obstacle in ("partial_free", "wrong_content", "wrong_episode", "preroll"):
            return level, identity, _item(obstacle, 1), ["F4"]
        if "blocked" in ev or obstacle in ("subscription_wall", "login_required"):
            return level, identity, _item(obstacle or "false_access_claim", 1), ["F5"]
    return level, identity, _pending(obstacle or ("unsupported_claim" if claimed else reason)), []


def audit_node(node: dict, row: "TrajectoryReport", label: "GoldRow | None" = None) -> dict:
    """Evaluate one native node, preserving its independent legacy verdict."""
    record = parse_record(node)
    messages = record.messages
    prompt = str(messages[0].get("content") or "") if messages else ""
    a1, b1, b3 = _tools(node, record)
    a4, a5 = _structure(record)
    level, d2, d3, flags = _playback(node)
    if not a1["passed"]:
        flags.append("F1")
    if not a4["passed"] or not a5["passed"]:
        flags.append("F2")
    check = row.run_asserts.get("native_evidence", {})
    if d3["state"] == "conflicting" or check.get("reason") == "evidence_mismatch":
        b2 = _item("evidence_mismatch", state="conflicting")
    elif not check.get("reason") and check and not node["meta"]["execution"].get("fixture"):
        b2 = _item("archive_reconciled", 5)
    else:
        b2 = _pending(check.get("reason") or "missing_execution")
    continuity = row.sample_items.get("D-2")
    c3 = (_item("observed_sequence", continuity.score)
          if continuity and continuity.state == "scored" else _pending("sequence_review"))
    d1 = _pending("missing_category_reference")
    if label and label.category and check.get("category"):
        d1 = _item("category_comparison", 5 if label.category == check["category"] else 2)
    items = dict(A1=a1, A2=_environment(prompt), A3=_pending("prompt_review"),
                 A4=a4, A5=a5, B1=b1, B2=b2, B3=b3, C2=_pending(), C3=c3,
                 D1=d1, D2=d2, D3=d3)
    if node.get("tool_surface") == RETRIEVAL and valid_system(prompt):
        items["A3"] = _gate([])
    return dict(trajectory_id=record.trajectory_id, role=node["meta"]["execution"]["role"],
                legacy_status=row.status, items=items, playback_level=level, flags=flags)


def audit_run(metrics: dict, nodes: list, rows: tuple, labels: dict) -> dict:
    """Keep task goals and final answer separate from site-level evidence."""
    results = [audit_node(node, row, labels.get(row.run_asserts.get("native_evidence", {}).get("gold_id")))
               for node, row in zip(nodes, rows, strict=True)]
    quality = metrics["answer_quality"]
    issues = quality["issues"] if quality else []
    flags = sorted({flag for result in results for flag in result["flags"]})
    answer = _pending("answer_review")
    if quality and (not quality["complete"] or "missing_answer" in issues):
        flags.append("F2")
        answer = _pending("missing_answer")
    elif issues:
        answer = _item("answer_issues", 2)
        if "unsupported_success" in issues and any(f in flags for f in ("F4", "F5")):
            flags.append("F6")
            answer = _item("contradicted_answer", 1)
    claims = quality.get("claims", []) if quality else []
    if any(c["state"] == "conflicting" for c in claims):
        flags.append("F6")
        answer = _item("contradicted_answer", 1)
    elif claims and not issues:
        answer = _pending("unverified_claim")
    items = dict(C1=_pending("goal_review"), D4=dict(answer, issues=issues, claims=claims))
    failed_gates = sorted({dim for result in results for dim, item in result["items"].items()
                           if item.get("passed") is False})
    return dict(task_id=metrics["task_id"], run_id=metrics["run_id"], source=metrics["source"],
                business_success=metrics["business_success"], items=items, nodes=results,
                failed_gates=failed_gates, flags=sorted(set(flags)),
                quality="quarantine" if flags or failed_gates else "review")


def summarize(runs: list[dict]) -> dict:
    """Count evidence by dimension without mixing task and node denominators."""
    counts = {}
    for run in runs:
        for unit in [run, *run["nodes"]]:
            for dim, item in unit["items"].items():
                counts.setdefault(dim, Counter())[item["state"]] += 1
    coverage = {}
    for dim, c in counts.items():
        total = sum(c.values()) - c["not_applicable"]
        coverage[dim] = c["verified"] / total if total else None
    return dict(version="2.0", mode="shadow", runs=runs, coverage=coverage,
                gate_failures=dict(Counter(d for r in runs for d in r["failed_gates"])),
                evidence={dim: dict(c) for dim, c in counts.items()},
                quality=dict(Counter(r["quality"] for r in runs)),
                flags=dict(Counter(f for r in runs for f in r["flags"])))
