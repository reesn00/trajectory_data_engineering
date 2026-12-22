"""Project Hermes nodes from the authoritative RunRecord without replaying scripts."""
from __future__ import annotations

import json
import re
from typing import Any
from urllib.parse import urlsplit

from trajectory_pipeline.common.task_events import RETRIEVAL
from trajectory_pipeline.executor.archive import scan_credentials
from trajectory_pipeline.executor.hermes_pilot import _allowed, _player_report, _selection
from trajectory_pipeline.executor.hermes_player import verified_playback
from trajectory_pipeline.executor.hermes_routes import same_search_page
from trajectory_pipeline.executor.steps import search as search_step
from trajectory_pipeline.executor.playback_assessment import assess_playback, coverage, requested_scope
from trajectory_pipeline.outcomerules import minimum_output_urls
from trajectory_pipeline.outcomerules.seasons import search_reference, season_number
from trajectory_pipeline.perception.base import LinkItem, Observation
from trajectory_pipeline.sample_gate import search_not_decided_reason

_SURFACES = {"intermediate": "hermes-aggregator-1", "target": "hermes-player-1"}


def _visit_evidence(node, trace):
    if not isinstance(trace.get("evidence"), dict):
        return {}
    evidence = dict(trace["evidence"])
    for key, field in (("initial", "site_obs"), ("final", "player_obs")):
        ref = evidence.get(key)
        if isinstance(ref, dict) and ref.get("observation") == field:
            obs = node.get(field) or {}
            fields = ref.get("fields")
            if not isinstance(fields, list) or not all(isinstance(k, str) and k in obs for k in fields):
                return {}
            evidence[key] = {k: obs[k] for k in fields}
    return evidence


def project_run(run: dict, source: str = "") -> list[dict[str, Any]]:
    cfg = run.get("run_config") or {}
    provenance = run.get("provenance") or {}
    steps = cfg.get("agent_max_steps")
    records = []
    for group, role in (("intermediates", "intermediate"), ("visits", "target")):
        for index, node in enumerate(run.get(group) or []):
            trace = node.get("hermes_trace")
            if not isinstance(trace, dict):
                trace = {}
            if "hermes_trace" not in node and cfg.get(role + "_runtime") != "hermes":
                continue
            meta = dict(trace["meta"]) if isinstance(trace.get("meta"), dict) else {}
            context = {
                "task_trajectory_id": (run.get("event_manifest") or {}).get("trajectory_id"),
                "source": source, "role": role, "index": index, "driver": run.get("driver"),
                "task_id": run.get("task_id"), "title": run.get("title"),
                "batch_id": run.get("batch_id"), "run_id": run.get("run_id"),
                "fixture": bool(provenance.get("fixture") or meta.get("fixture")),
                "trusted": run.get("judgement_trustworthy") is True,
                "blocked": bool(search_not_decided_reason(run)),
                "hosts": cfg.get(f"hermes_{role}_hosts"),
                "limit": (cfg.get("max_referral_links", 5) if role == "intermediate"
                          else 22 if steps is None else steps),
                "minimum": minimum_output_urls(provenance.get("output_contract")) or 0,
                **{k: node.get(k) for k in ("url", "landed_url", "success", "candidates",
                                             "referrals")},
            }
            if role == "target":
                if run.get("retrieval", {}).get("flow") == RETRIEVAL:
                    context.update(flow=RETRIEVAL, user_prompt=run["user_prompt"],
                                   facts=run["retrieval"]["facts"], issues=run["retrieval"]["issues"])
                if meta.get("season_target") in (cfg.get("season_targets") or []):
                    context["minimum"] = 1
                reference = search_reference(run, node)
                if reference is not None:
                    context["season_search"] = reference
                    context["engine"] = cfg.get("engine")
                context["player_url"] = (node.get("player_obs") or {}).get("url")
                context["outcomes"] = [o for o in run.get("outcomes", [])
                                       if o.get("site_url") == node.get("url")]
                context["evidence"] = _visit_evidence(node, trace)
                scope = requested_scope(run.get("user_prompt") or "")
                page = context["evidence"].get("final")
                # 保持已交付旧记录的字节一致。旧档仅在需要拦截覆盖缺口时补充范围。
                if "playback_assessment" in meta or (
                        isinstance(page, dict) and scope != "playback"
                        and coverage(page, context["title"], scope) == "partial"):
                    context["requested_scope"] = scope
            records.append({
                **{k: v for k, v in trace.items() if k not in ("evidence", "meta")},
                "meta": {**meta, "execution": context},
            })
    return records


def _check_selection(record, ctx, hosts):
    parent, picks = _selection(record, hosts, ctx["limit"])
    if parent != ctx["landed_url"] or not ctx["candidates"]:
        return "missing_candidates"
    resolved = {(r["source_href"], r["url"]) for r in ctx["referrals"]
                if r["status"] in ("direct", "redirected")}
    for candidate in ctx["candidates"]:
        if (candidate["parent"] != parent or candidate["origin"] != "aggregator"
                or not _allowed(candidate["url"], hosts)
                or not any((url, candidate["url"]) in resolved for url, _ in picks)):
            return "unverified_referral"
    return None


def _check_player(record, ctx, hosts, playback_only):
    evidence = ctx["evidence"]
    if "season_search" in ctx:
        ref = ctx["season_search"]
        if not ref:
            return "invalid_season_search"
        query = search_step.build_query(f"{ctx['title']} 第{ref['season']}季")
        if (query != ref["query"] or ref["parent"] != search_step.search_url(query, ctx["engine"])
                or not same_search_page(ref["parent"], ref["landed"])
                or season_number(ctx["title"], ref["text"]) != ref["season"]
                or search_step._unwrap_redirect(ref["href"]) != ctx["url"]):
            return "invalid_season_search"
    if not playback_only and ctx["success"] is not True:
        return "visit_rejected"
    if (evidence.get("error") or "blocked" in evidence
            or evidence["initial"]["url"] != ctx["landed_url"]
            or not verified_playback(evidence, json.loads(record["messages"][-2]["content"]), ctx["title"])):
        return "playback_failed"
    turns = record["messages"][2:-1]
    snapshot = ""
    for index, (action, reply) in enumerate(zip(turns[::2], turns[1::2])):
        args = json.loads(action["tool_calls"][0]["function"]["arguments"])
        receipt = json.loads(reply["content"])
        if (set(args) - {"action", "ref"} or args["action"] not in
                ("inspect", "click", "search", "verify")
                or (index == 0 and args["action"] != "inspect")
                or not _allowed(receipt["url"], hosts)):
            return "invalid_action"
        if "error" in receipt or "executed" in receipt or "retryable" in receipt:
            if (args["action"] not in ("click", "search")
                    or receipt.get("error") not in ("invalid_ref", "stale_ref")
                    or receipt.get("executed") is not False or receipt.get("retryable") is not True
                    or receipt.get("verified") is not False or not isinstance(receipt.get("snapshot"), str)):
                return "invalid_recovery"
        elif args["action"] in ("click", "search"):
            ref = args.get("ref", "")
            if (not re.fullmatch(r"e[0-9]+", ref)
                    or len(re.findall(rf"\[(?:ref=)?{ref}\]", snapshot)) != 1):
                return "unobserved_control"
        snapshot = receipt.get("snapshot", "")
    last = json.loads(record["messages"][-2]["content"])
    links = tuple(LinkItem(text=text, href=url) for url, text in last.get("links", [])
                  if _allowed(url, hosts))
    obs = Observation(**evidence["final"], links=links)
    report = _player_report(record, obs, ctx["limit"], ctx["minimum"])
    outcome, = ctx["outcomes"]
    if ((not playback_only and outcome["branch"] is not None) or outcome["question"] != "player.ok"
            or outcome["reached_play_page"] is not True or obs.url != ctx["player_url"]
            or outcome["play_page_url"] != obs.url or outcome["report"] != report):
        return "outcome_mismatch"
    if not playback_only:
        if coverage(evidence["final"], ctx["title"], ctx.get("requested_scope", "legacy")) == "partial":
            return "series_coverage_unverified"
        if ("playback_assessment" in record["meta"]
                and record["meta"]["playback_assessment"].get("judge_answer") is not True):
            return "outcome_mismatch"
    return None


def verified_assessment(record: dict) -> dict[str, Any] | None:
    """Revalidate the tool path independently of the business decision."""
    ctx = record["meta"]["execution"]
    if ctx["role"] != "target" or _validate(record, playback_only=True):
        return None
    outcome, = ctx["outcomes"]
    stored = record["meta"].get("playback_assessment")
    if isinstance(stored, dict):
        answer = stored.get("judge_answer")
    else:
        # 旧档仅保留业务分支，无法从未决分支反推出裁判肯定或否定。
        branch = outcome["branch"]
        answer = None if branch in ("unresolved", "player_unverified") else branch is None
    return assess_playback(ctx["evidence"], scope=ctx.get("requested_scope", "legacy"), title=ctx["title"],
                           answer=answer, quotes=outcome.get("page_quotes"))


def rejection(record: dict) -> str | None:
    return _validate(record, playback_only=False)


def _validate(record, *, playback_only):
    from trajectory_pipeline.evaluation.trajectory_eval.record import parse_record, validate_record

    try:
        if not isinstance(record.get("trajectory_id"), str) or not record["trajectory_id"].strip():
            return "missing_trajectory_id"
        if not validate_record(parse_record(record)).ok:
            return "invalid_record"
        if record["meta"].get("status", "completed") != "completed":
            return "incomplete_runtime"
        ctx = record["meta"]["execution"]
        role = ctx["role"]
        if not ctx["trusted"] or ctx["blocked"]:
            return "untrusted_run"
        surface = ctx.get("flow", _SURFACES[role])
        if (record["task_id"] != ctx["task_id"] or record["title"] != ctx["title"]
                or record["tool_surface"] != surface):
            return "identity_mismatch"
        if surface == RETRIEVAL:
            from trajectory_pipeline.retrieval_traces import check_site

            if not _allowed(ctx["url"], ctx["hosts"]):
                return "host_scope"
            return check_site(record, ctx, [urlsplit(ctx["url"]).hostname], playback_only)
        tool, = record["tools"]
        expected = "player_step" if role == "target" else "read_aggregator"
        if (tool["type"] != "function" or tool["function"]["name"] != expected
                or not all(m["content"].strip() for m in record["messages"][:2])):
            return "invalid_contract"
        hosts = ctx["hosts"]
        if hosts is None and ctx["fixture"]:
            urls = [ctx["url"], ctx["landed_url"], ctx.get("player_url")]
            urls.extend(c["url"] for c in ctx["candidates"] or [])
            hosts = [urlsplit(u).hostname for u in urls if u]
        if (not isinstance(hosts, list) or not _allowed(ctx["url"], hosts)
                or not _allowed(ctx["landed_url"], hosts)):
            return "host_scope"
        if role == "intermediate":
            return _check_selection(record, ctx, hosts)
        return _check_player(record, ctx, hosts, playback_only)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, OverflowError):
        return "invalid_evidence"


def check_credentials(payload: str) -> None:
    if scan_credentials(payload):
        raise ValueError("Credentials detected in native records")
