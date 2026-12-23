"""Score observed Hermes actions and reconcile them with their source runs."""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from trajectory_pipeline.assembler.task_trajectory import task_record, task_view
from trajectory_pipeline.common.task_events import RETRIEVAL
from trajectory_pipeline.evaluation.batch.asserts import STATUS_FAIL, STATUS_UNTESTABLE, assert_run
from trajectory_pipeline.evaluation.golden.signatures import is_human_signature
from trajectory_pipeline.evaluation.scorers import thresholds
from trajectory_pipeline.evaluation.scorers.d10_scorer import D10Case
from trajectory_pipeline.evaluation.trajectory_eval import bridge, gold as goldmod, parse, report, rubric_v2, states
from trajectory_pipeline.evaluation.trajectory_eval.record import TrajectoryRecord, parse_record
from trajectory_pipeline.executor.hermes_player import preroll_visible, verified_playback
from trajectory_pipeline.executor.claim_checks import claim_findings
from trajectory_pipeline.executor.retrieval import answer_issues, answer_urls
from trajectory_pipeline.executor.retrieval_worker import OPERATIONS
from trajectory_pipeline.native_traces import project_run, rejection, verified_assessment
from trajectory_pipeline.outcomerules.seasons import season_summary
from trajectory_pipeline.outcomerules import minimum_output_urls, reported_urls, task_conclusion
from trajectory_pipeline.sample_gate import has_native
from trajectory_pipeline.storage.read_training import training_rows


def constrain_blind_verdict(record: dict, verdict: Mapping[str, str]) -> dict:
    """Apply the recorded player evidence after blind judging, preserving the raw verdict."""
    ctx = record["meta"]["execution"]
    if ctx["role"] != "target":
        raise ValueError("Expected target evidence")
    evidence = ctx["evidence"]
    receipts = [json.loads(m["content"]) for m in record["messages"] if m["role"] == "tool"]
    last = next((r for r in reversed(receipts) if "url" in r), {})
    page = evidence.get("final") or evidence.get("initial") or {}
    observed = next((r for r in reversed(receipts) if "snapshot" in r), {})
    reasons = []
    result = dict(verdict)
    if (preroll_visible(page, observed.get("snapshot", "")) and not evidence.get("final")
            and verdict["category"] == "nav_aggregator" and not observed.get("links")):
        result["category"] = "ambiguous"
        reasons.append("广告画面不足以证明页面为导航聚合页")
    if verdict["playback"] == "verified" and (
            evidence.get("error") or "blocked" in evidence or not evidence.get("first")
            or not evidence.get("second") or last.get("url") != page.get("url")
            or not verified_playback(evidence, last, ctx.get("title", ""))):
        result["playback"] = "unverified"
        reasons.append("缺少同页非广告视频连续推进的验收证据")
    if reasons:
        result["evidence"] = "。".join(reasons)
    return {"raw": dict(verdict), "decision": result, "reasons": reasons}


def _observation(step):
    receipt = json.loads(step.observation_text)
    links = [{"href": url, "text": text} for url, text in receipt.get("links", [])]
    body = receipt.get("snapshot") or "\n".join(f"{x['text']} {x['href']}" for x in links)
    return {
        "url": receipt["url"], "page_title": receipt.get("title", ""),
        "body_text": body, "links": links, "video_tag_count": receipt.get("videos", 0),
    }


def _site_view(record, ctx):
    outcome, = ctx["outcomes"]
    evidence = ctx["evidence"]
    final = dict(evidence["final"], media_sample_first=evidence["first"],
                 media_sample_second=evidence["second"])
    return {"title": record.title, "outcome": outcome, "observations": [evidence["initial"], final]}


def _site_verdicts(view):
    return {dim: scorer(view) for dim, scorer in (
        ("D-4", bridge.score_d4), ("D-5", bridge.score_d5), ("D-6", bridge.score_d6),
    )}


def _site(record, ctx, match, llm_client):
    view = _site_view(record, ctx)
    outcome = view["outcome"]
    final = view["observations"][-1]
    items = {dim: states.item_of_verdict(dim, verdict)
             for dim, verdict in _site_verdicts(view).items()}
    if match.usable:
        label = match.row
        case = D10Case(
            state=bridge._d10_state(label, outcome["branch"]), site_url=ctx["url"],
            code_branch=outcome["branch"] or "", code_branch_label=outcome.get("branch_label", ""),
            code_evidence=outcome.get("evidence", ""), code_question=outcome["question"],
            gold_label=label.branch_or_success, gold_label_label=label.label_of_branch(),
            gold_note=label.note, observation=final, observation_expected=label.observation_expected,
        )
        items["D-10"] = states.item_of_verdict("D-10", bridge.score_d10(case, llm_client=llm_client))
    else:
        items["D-10"] = states.ItemState("D-10", states.UNTESTABLE, None, (match.reason,))
    return report.SiteReport(
        unit_id=record.trajectory_id, site_url=ctx["url"], play_page_url=ctx["player_url"],
        trajectory_branch=outcome["branch"], track_a=items, gold_state=match.state,
        gold_id=match.row.gold_id if match.usable else "",
    )


def _node_sample(record):
    if record.training_sample is not None:
        record = replace(record, messages=tuple(record.training_sample["messages"]),
                         tools=tuple(record.training_sample["tools"]))
    steps = parse.steps_of(record.messages)
    if record.surface == RETRIEVAL:
        steps = tuple(replace(s, index=i) for i, s in enumerate(
            s for s in steps if s.tool == "site_navigate" or s.tool in OPERATIONS))
    observations = tuple(_observation(step) for step in steps)
    sample = bridge._trajectory_sample(record, steps, record.surface, native_observations=observations)
    return steps, observations, sample


def scout_verdicts(record: TrajectoryRecord, *, llm_client: Any,
                   judge_d2: bool = True) -> dict[str, Any]:
    """Apply the four Scout scorers to one admitted Hermes target."""
    ctx = record.meta["execution"]
    if ctx["role"] != "target" or rejection(record.to_json()):
        raise ValueError("Expected an admitted Hermes target")
    verdicts = {}
    if judge_d2:
        _, _, sample = _node_sample(record)
        verdicts["D-2"] = bridge.score_d2(sample, llm_client=llm_client)
    verdicts.update(_site_verdicts(_site_view(record, ctx)))
    return verdicts


def _reference(gold, task_id, ctx, trajectory_id):
    match = goldmod.match_gold(gold, task_id=task_id, url=ctx["landed_url"],
                               site_url=ctx["url"], trajectory_id=trajectory_id)
    if not match.usable:
        return match
    label = match.row
    if gold.split != "calibration":
        reason = "非校准集"
    elif label.source_kind != "human" or not is_human_signature(label.signed_by):
        reason = "缺少独立人工署名"
    elif match.basis == "host_path":
        reason = "仅主机和路径相同，无法确认页面一致"
    else:
        return match
    return goldmod.GoldMatch(goldmod.GOLD_UNMATCHED, task_id, reason=reason)


def score_node(record: TrajectoryRecord, *, findings: tuple, gold: goldmod.GoldSet | None,
               llm_client: Any) -> report.TrajectoryReport:
    reason = rejection(record.to_json())
    checks = {"native_evidence": {"status": STATUS_FAIL if reason else "通过", "reason": reason or ""}}
    if reason:
        return report.TrajectoryReport(
            trajectory_id=record.trajectory_id, task_id=record.task_id,
            status=states.STATUS_FAILED, findings=findings, fatal=True, run_asserts=checks,
            sample_items={dim: states.ItemState(dim, states.UNTESTABLE, None, (reason,))
                          for dim in bridge.SAMPLE_DIMENSIONS},
        )
    ctx = record.meta["execution"]
    steps, observations, sample = _node_sample(record)
    d3 = bridge.score_d3({"observations": observations, "outcome": {"site_url": ctx["url"]}},
                         llm_client=llm_client)
    items = {
        "D-2": states.item_of_verdict("D-2", bridge.score_d2(sample, llm_client=llm_client)),
        "D-3": states.item_of_verdict("D-3", d3),
        "D-9": bridge._d9_item(bridge.score_d9(sample, llm_client=llm_client)),
    }
    match = _reference(gold, record.task_id, ctx, record.trajectory_id)
    checks["native_evidence"].update(
        role=ctx["role"], actions=len(steps), category=d3.category or "",
        gold_id=match.row.gold_id if match.usable else "", gold_reason=match.reason,
    )
    sites = (_site(record, ctx, match, llm_client),) if ctx["role"] == "target" else ()
    scores = [*items.values(), *(v for site in sites for v in site.track_a.values())]
    status = states.trajectory_status(scores)
    return report.TrajectoryReport(
        trajectory_id=record.trajectory_id, task_id=record.task_id, status=status,
        findings=findings, run_asserts=checks, sample_items=items, sites=sites,
        veto=any(item.is_veto for item in scores),
        notes=("聚合页仅评估导航决策，播放验收归目标站。",) if not sites else (),
    )


def _execution_totals(nodes, reasons):
    values = []
    failures = Counter()
    for node, reason in zip(nodes, reasons, strict=True):
        meta = node["meta"]
        ctx = meta["execution"]
        evidence = ctx.get("evidence") or {}
        stats = evidence.get("execution")
        stats = stats if isinstance(stats, dict) else {}
        usage = meta.get("usage")
        usage = usage if isinstance(usage, dict) else {}
        if reason:
            status = meta.get("status")
            if status and status != "completed":
                reason = status
            elif evidence.get("error"):
                reason = evidence["error"]
            elif isinstance(stats.get("events"), list) and any(
                    isinstance(e, dict) and e.get("state") == "wait_exhausted"
                    for e in stats["events"]):
                reason = "wait_exhausted"
            elif reason == "visit_rejected":
                assessment = verified_assessment(node)
                if assessment and assessment["review_reason"]:
                    reason = assessment["review_reason"]
            failures[str(reason)] += 1
        values.append({
            "elapsed_ms": meta.get("elapsed_ms"), "requests": usage.get("requests"),
            "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
            "latency_ms": usage.get("latency_ms"),
            **{k: stats.get(k) if ctx["role"] == "target" else 0
               for k in ("wait_ms", "polls", "recoveries")},
        })
    totals = {}
    for key in values[0] if values else ():
        column = [v[key] for v in values]
        totals[key] = sum(column) if all(type(v) is int and v >= 0 for v in column) else None
    return {**totals, "failures": dict(failures)}


def _run_metrics(source, run, nodes, rows, gold, split, reasons):
    labels = {g.gold_id: g for g in gold.usable_rows()} if gold and gold.valid else {}
    pairs, conclusions = [], []
    actions = 0
    for row in rows:
        check = row.run_asserts.get("native_evidence", {})
        actions += check.get("actions", 0)
        label = labels.get(check.get("gold_id"))
        if label and label.category and check.get("category"):
            pairs.append((label.category, check["category"]))
        if label and row.sites:
            conclusions.append({"golden": {"label": label.branch_or_success},
                                "code": {"branch": row.sites[0].trajectory_branch or "success"}})
    assertions = assert_run(run, run_id=run.get("run_id", ""), archive_name=source,
                            d3_pairs=pairs, gold_rows=conclusions, split=split)
    checks = {reading.clause: reading.to_json() for reading in assertions.readings}
    checks["B-1"]["native_actions"] = actions
    accepted = [node["meta"]["execution"] for node, reason in zip(nodes, reasons, strict=True)
                if not reason]
    accepted_targets = sum(ctx["role"] == "target" for ctx in accepted)
    assessments = [verified_assessment(node) for node in nodes if node["meta"]["execution"]["role"] == "target"]
    passed = sum(a is not None for a in assessments)
    conclusion = task_conclusion(run)
    contract = (run.get("provenance") or {}).get("output_contract")
    minimum = minimum_output_urls(contract)
    business_success = bool(accepted_targets and conclusion.is_success) and (
        minimum is None or len(reported_urls(conclusion.outcome.get("report") or {})) >= minimum
    )
    quality = None
    state = run.get("retrieval") or {}
    if state.get("flow") == RETRIEVAL:
        answer = state.get("answer") or ""
        # Keep retrospective entitlement reviews separate from historical execution failures.
        structural = answer_issues(answer, state["facts"], check_claims=False)
        issues = list(dict.fromkeys(state["issues"] + structural))
        verified = {node["meta"]["execution"]["player_url"]
                    for node, assessment in zip(nodes, assessments, strict=True)
                    if node["meta"]["execution"]["success"] and assessment and not assessment["review_reason"]}
        if answer_urls(answer) - verified:
            issues.append("unconfirmed_link")
        claims = claim_findings(answer, state["facts"])
        # A correction session can change the task answer without rewriting a training row.
        for node, reason in zip(nodes, reasons, strict=True):
            original = node["messages"][-1].get("content") if not reason else None
            if original and original != answer:
                claims.extend(dict(c, trajectory_id=node["trajectory_id"])
                              for c in claim_findings(original, state["facts"]))
        quality = dict(complete=bool(answer.strip()), sessions=len(state["sessions"]),
                       claims=claims,
                       termination=state["termination"], issues=issues, urls=sorted(answer_urls(answer)))
        business_success = bool(verified and conclusion.is_success and not issues
                                and len(quality["urls"]) >= (minimum or 1))
    delivery = None
    if (run.get("run_config") or {}).get("season_targets"):
        verified = {node["meta"]["execution"]["index"] for node in nodes
                    if node["meta"]["execution"]["role"] == "target" and verified_assessment(node)}
        delivery = season_summary(run, verified)
        business_success = bool(conclusion.is_success and delivery.get("complete")
                                and delivery == (run.get("ledger") or {}).get("season_delivery"))
    preview = any(node["meta"]["execution"]["fixture"] for node in nodes)
    blocked = any(v["status"] == STATUS_FAIL for v in checks.values()) or bool(quality and quality["issues"])
    incomplete = (not passed or not business_success or preview
                  or any(v["status"] == STATUS_UNTESTABLE for v in checks.values()))
    return {"source": source, "task_id": run["task_id"], "run_id": run.get("run_id", ""),
            "nodes": len(rows), "preview": preview, "verified_targets": passed, "answer_quality": quality,
            "accepted_targets": accepted_targets, "season_delivery": delivery,
            "training": sum(not ctx["fixture"] for ctx in accepted),
            "rejected": len(nodes) - len(accepted), "business_success": business_success,
            "task_branch": conclusion.branch, "execution": _execution_totals(nodes, reasons),
            "assertions": checks, "blocked": blocked, "incomplete": incomplete}


def _calibration(nodes, rows, gold):
    labels = {g.gold_id: g for g in gold.usable_rows()} if gold else {}
    counts = Counter()
    review = []
    seen = set()
    for node, row in zip(nodes, rows, strict=True):
        ctx = node["meta"]["execution"]
        if ctx["role"] != "target" or ctx["fixture"]:
            continue
        check = row.run_asserts.get("native_evidence", {})
        label = labels.get(check.get("gold_id"))
        if not row.sites:
            reason = check.get("reason") or row.status
        elif not label:
            reason = check.get("gold_reason") or "missing_gold"
        elif label.gold_id in seen:
            reason = "reused_gold"
        else:
            seen.add(label.gold_id)
            state = bridge._d10_state(label, row.sites[0].trajectory_branch)
            counts[state] += 1
            if state == "agree":
                continue
            reason = state
        review.append({"source": ctx["source"], "trajectory_id": row.trajectory_id,
                       "reason": reason})
    denominator = counts["agree"] + counts["disagree"]
    n = sum(counts.values())
    ratio = counts["agree"] / denominator if denominator else None
    line = thresholds.value("d10_min_agreement")
    return {
        "n": n, "agree": counts["agree"], "disagree": counts["disagree"],
        "undetermined": counts["undetermined"], "denominator": denominator, "ratio": ratio,
        "abstention_rate": counts["undetermined"] / n if n else None,
        "threshold": line, "below_threshold": ratio is not None and ratio < line,
        "review": review, "incomplete": not denominator or len(review) > counts["disagree"],
    }


def evaluate_paths(paths: Sequence[Path], *, records: Sequence[dict],
                   gold: goldmod.GoldSet | None = None, llm_client: Any = None,
                   training_root: Path | None = None) -> report.EvalReport:
    archives = {}
    for path in paths:
        run = json.loads(path.read_text("utf-8"))
        if has_native(run):
            if run.get("retrieval", {}).get("flow") == RETRIEVAL:
                task_view(task_record(path, run))
            archives[path.name] = run
    return evaluate_runs(archives, records=records, gold=gold, llm_client=llm_client,
                         training_root=training_root)


def evaluate_runs(archives: Mapping[str, dict], *, records: Sequence[dict] | None = None,
                  gold: goldmod.GoldSet | Mapping | None = None, llm_client: Any = None,
                  split: str = "calibration", training_root: Path | None = None) -> report.EvalReport:
    """Evaluate the complete set of nodes in each archive, counting each run once."""
    if isinstance(gold, Mapping):
        gold = goldmod.parse_gold(gold)
    if split != "calibration" or (gold and gold.split != split):
        raise ValueError('Gold split does not match evaluation split')
    groups = []
    projected = []
    for source, run in archives.items():
        if not has_native(run):
            raise ValueError("Expected a Hermes archive")
        nodes = project_run(run, source)
        groups.append((source, run, len(projected), len(nodes)))
        projected.extend(nodes)
    if records is not None and list(records) != projected:
        raise ValueError("Native records do not match selected archives")
    scoring = projected
    delivery = {}
    if training_root is not None:
        admitted = [n for n in projected if not n["meta"]["execution"]["fixture"] and not rejection(n)]
        pairs = list(training_rows(training_root))
        if [n for n, _ in pairs] != admitted:
            raise ValueError("Scoring selection differs from training rows")
        samples = {n["trajectory_id"]: sample for n, sample in pairs}
        scoring = [replace(parse_record(n), training_sample=samples.get(n.get("trajectory_id")))
                   for n in projected]
        delivery = dict(training_hash=report.fingerprint(list(samples.values())),
                        target_hashes={n["trajectory_id"]: report.fingerprint(sample) for n, sample in pairs
                                       if n["meta"]["execution"]["role"] == "target"})
    result = bridge.evaluate_trajectories(scoring, gold=gold, llm_client=llm_client, split=split)
    runs = []
    shadow = []
    labels = {g.gold_id: g for g in gold.usable_rows()} if gold and gold.valid else {}
    reasons = [rejection(node) for node in projected]
    for name, run, start, count in groups:
        span = slice(start, start + count)
        runs.append(_run_metrics(name, run, projected[span], result.trajectories[span],
                                 gold, split, reasons[span]))
        audit = rubric_v2.audit_run(runs[-1], projected[span], result.trajectories[span], labels)
        shadow.append(dict(audit, archive=report.fingerprint(run)))
    dimensions = {}
    for row in result.trajectories:
        for item in row.items():
            counts = dimensions.setdefault(item.dimension, Counter())
            counts[item.state] += 1
    calibration = _calibration(projected, result.trajectories, gold)
    summary = {
        **delivery,
        "rubric_v2": rubric_v2.summarize(shadow),
        "d10_calibration": calibration, "execution": _execution_totals(projected, reasons),
        "runs": runs, "run_count": len(runs),
        "successful_runs": sum(r["business_success"] for r in runs),
        "training": sum(r["training"] for r in runs),
        "rejected": sum(r["rejected"] for r in runs),
        "dimension_states": {dim: dict(counts) for dim, counts in dimensions.items()},
        "nodes": len(projected), "statuses": dict(Counter(t.status for t in result.trajectories)),
        "blocked": any(r["blocked"] for r in runs),
        "incomplete": calibration["incomplete"] or any(r["incomplete"] for r in runs),
    }
    return replace(result, model_metrics={"native": summary},
                   input_fingerprint=report.fingerprint({"inputs": result.input_fingerprint,
                                                         "archives": archives, **delivery}))
