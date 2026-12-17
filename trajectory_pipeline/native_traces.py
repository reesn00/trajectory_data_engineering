"""Project Hermes nodes from the authoritative RunRecord without replaying scripts."""
from __future__ import annotations

import json
import re
from typing import Any
from urllib.parse import urlsplit

from trajectory_pipeline.executor.archive import scan_credentials
from trajectory_pipeline.executor.hermes_pilot import _allowed, _player_report, _selection
from trajectory_pipeline.executor.hermes_player import verified_playback
from trajectory_pipeline.outcomerules import minimum_output_urls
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
                context["player_url"] = (node.get("player_obs") or {}).get("url")
                context["outcomes"] = [o for o in run.get("outcomes", [])
                                       if o.get("site_url") == node.get("url")]
                context["evidence"] = _visit_evidence(node, trace)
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


def _check_player(record, ctx, hosts):
    evidence = ctx["evidence"]
    if ctx["success"] is not True:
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
    if (outcome["branch"] is not None or outcome["question"] != "player.ok"
            or outcome["reached_play_page"] is not True or obs.url != ctx["player_url"]
            or outcome["play_page_url"] != obs.url or outcome["report"] != report):
        return "outcome_mismatch"
    return None


def rejection(record: dict) -> str | None:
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
        if (record["task_id"] != ctx["task_id"] or record["title"] != ctx["title"]
                or record["tool_surface"] != _SURFACES[role]):
            return "identity_mismatch"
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
        return _check_player(record, ctx, hosts)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, OverflowError):
        return "invalid_evidence"


def check_credentials(payload: str) -> None:
    if scan_credentials(payload):
        raise ValueError("Credentials detected in native records")
