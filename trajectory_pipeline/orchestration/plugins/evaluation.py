"""Batch scoring, Scout classification and deterministic trajectory aggregation."""
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from trajectory_pipeline.evaluation import judge_backend, service
from trajectory_pipeline.evaluation.scout import aggregate, io, policy
from trajectory_pipeline.evaluation.scout import native as hermes_scout
from trajectory_pipeline.judgement_causes import CAUSE_LLM, CAUSE_NO_CLIENT
from trajectory_pipeline.synthesis import selected_paths

from ..contracts import Finding, StageContext, StageResult
from ..layout import RunLayout, confined
from ..ledger import save
from ..transaction import checked


def native_audit(ctx: StageContext) -> StageResult:
    from trajectory_pipeline.assembler.native import export_native
    from trajectory_pipeline.assembler.native_views import task_views
    from trajectory_pipeline.evaluation.golden.signatures import is_human_signature
    from trajectory_pipeline.evaluation.trajectory_eval import acceptance, gold, inputs
    from trajectory_pipeline.evaluation.trajectory_eval.native import evaluate_paths

    use_judge = ctx.params.get("use_judge")
    if use_judge and ctx.previous.get("attempt"):
        return _pending(ctx, "native_audit")
    layout = RunLayout(ctx.root)
    path = layout.members("native_report")
    event_path = layout.members("event_audit")
    trajectory_path = layout.members("trajectory_audit")
    if any(p.exists() for p in (path, event_path, trajectory_path)):
        raise ValueError("Unregistered native audit")
    sources = selected_paths(ctx.root)
    archive = ctx.inputs["p1_root"]
    native = ctx.inputs["native_root"]
    if set(sources) != {ctx.root / f for f in archive.files}:
        raise ValueError("P1 selection changed")
    folder = layout.members("native_set")
    with TemporaryDirectory() as tmp:
        expected, metrics = export_native(sources, Path(tmp), audit_reference=folder)
        files = {folder / p.name for p in expected}
        if (not files or files != {ctx.root / f for f in native.files}
                or files != set(folder.iterdir())
                or any(p.read_bytes() != (folder / p.name).read_bytes() for p in expected)):
            return StageResult("failed", findings=(Finding("invalid_output", "FATAL"),))

    event_checks, projection_checks = [], []
    for view in task_views(folder):
        meta = view["meta"]
        provenance = meta["action_provenance"]
        target_ids = [uid for uid, node in meta["nodes"].items() if node["role"] == "target"]
        event_checks.append(meta["event_manifest"])
        projection_checks.append(dict(
            trajectory_id=view["trajectory_id"], target_ids=target_ids,
            actors=dict(Counter(item["actor"] for item in provenance)), **meta["coverage"],
        ))
    quality = json.loads((folder / "quality.json").read_text("utf-8"))
    rows = quality["nodes"]
    eligible = {row["trajectory_id"] for row in rows
                if row.get("dataset") == "training" and row["role"] == "target"}
    for check in projection_checks:
        units = [uid for uid in check["target_ids"] if uid in eligible]
        check.update(scoring_units=units, scoring_status="eligible" if units else "no_eligible_target")
    records = inputs.load_records(folder / "nodes.jsonl").records if rows else []
    calibration = None
    if use_judge:
        reference = ctx.inputs.get("gold")
        if reference is None:
            pending = confined(ctx.root, Path("orchestration/native_audit_gold_pending.json"))
            save(pending, {"batch_id": ctx.batch_id, "expected": "inbox/gold.json"})
            return StageResult("paused", findings=(Finding("missing_input", "INFO"),), pending=pending)
        raw = checked(reference.path)
        if sha256(raw).hexdigest() != reference.fingerprint:
            raise ValueError("Native calibration input changed")
        labels = gold.parse_gold(json.loads(raw))
        if (not labels.valid or labels.split != "calibration"
                or len(labels.usable_rows()) != len(labels.rows)
                or any(row.source_kind != "human" or not is_human_signature(row.signed_by)
                       for row in labels.rows)):
            raise ValueError("Expected valid human calibration data")
        with judge_backend.required_judge() as client:
            ctx.checkpoint({"attempt": 1})
            report = evaluate_paths(sources, records=records, gold=labels, llm_client=client,
                                    training_root=folder)
            calibration = {"gold_fingerprint": reference.fingerprint,
                           "gold_version": labels.gold_version, "judge_model": client.cfg.model,
                           "evaluation_fingerprint": report.input_fingerprint}
    else:
        report = evaluate_paths(sources, records=records, training_root=folder)
    summary = acceptance.summarize(acceptance.collection_summary(ctx.root), report, records)
    statuses = Counter(t.status for t in report.trajectories)
    review = []
    sampled = set()
    for row, result in zip(rows, report.trajectories, strict=True):
        if row["rejection"] or result.veto or result.fatal or row["role"] not in sampled:
            review.append(dict(row, status=result.status))
            if not row["rejection"]:
                sampled.add(row["role"])
    audit = {
        "batch_id": ctx.batch_id, "p1_fingerprint": archive.fingerprint,
        "native_fingerprint": native.fingerprint, "metrics": metrics,
        "statuses": dict(statuses), "review": review,
        "acceptance": summary,
        "native": report.model_metrics["native"],
        "trajectories": [t.to_json() for t in report.trajectories],
        "release_decision": report.release.to_json(),
    }
    if calibration is not None:
        audit["calibration_input"] = calibration
    vetoes = (acceptance.reviewable_d5_vetoes(audit)
              if ctx.params.get("allow_quality_veto_for_review") else ())
    if vetoes:
        audit["reviewable_d5_vetoes"] = list(vetoes)
    if calibration is not None and sha256(checked(reference.path)).hexdigest() != reference.fingerprint:
        raise ValueError("Native calibration input changed during evaluation")
    save(event_path, dict(batch_id=ctx.batch_id, p1_fingerprint=archive.fingerprint, runs=event_checks))
    save(trajectory_path, dict(batch_id=ctx.batch_id, native_fingerprint=native.fingerprint,
                               runs=projection_checks))
    save(path, audit)
    failed = (bool(metrics["rejected"]) or (report.release.decision == "pause" and not vetoes)
              or (use_judge and summary["execution_acceptance"] != "passed"))
    undetermined = max(statuses["partial"], int(report.release.decision == "insufficient"))
    findings = (Finding("quality_veto_for_review", "DEGRADED"),) if vetoes else ()
    if vetoes:
        metrics["quality_vetoes"] = len(vetoes)
    outputs = {"report": (path,), "events": (event_path,), "trajectories": (trajectory_path,)}
    return StageResult("failed" if failed else "passed", outputs,
                       findings=findings, metrics=dict(checked=len(rows), undetermined=undetermined, **metrics))


def _pending(ctx, stage):
    # The attempt marker is durable before the first paid call. No implicit retry.
    path = confined(ctx.root, Path("orchestration") / f"{stage}_pending.json")
    save(path, {"batch_id": ctx.batch_id, "stage": stage,
                "inputs": {k: ref.fingerprint for k, ref in ctx.inputs.items()}})
    return StageResult("paused", pending=path)


def native_scout(ctx: StageContext) -> StageResult:
    if ctx.previous.get("attempt"):
        return _pending(ctx, "native_scout")
    layout = RunLayout(ctx.root)
    folder = layout.members("scout_dir")
    if folder.exists():
        raise ValueError("Unregistered Scout output")
    source = ctx.inputs["native_root"]
    if set(source.path.iterdir()) != {ctx.root / name for name in source.files}:
        raise ValueError("Native selection changed")
    targets = hermes_scout.select_targets(
        source.path, [confined(ctx.root, Path(name)) for name in ctx.inputs["task_views_root"].files],
    )
    if not targets:
        return StageResult("not_run")
    with TemporaryDirectory(dir=layout.ledger.parent) as tmp:
        staged = Path(tmp) / "scout"
        with judge_backend.required_judge() as client:
            ctx.checkpoint({"attempt": 1})
            meta = hermes_scout.write_native_scout(targets, staged, llm_client=client)
            quota = bool(getattr(getattr(client, "breaker", None), "quota_exhausted", False))
        staged.rename(folder)
    outputs = {
        "scout_dir": tuple(folder / name for name in hermes_scout.BUCKET_ARTIFACTS),
        "candidates": (layout.members("candidates"),),
        "stats": (layout.members("scout_stats"),),
    }
    metrics = dict(meta["counters"], units=len(targets))
    if not meta["judgement_trustworthy"]:
        code = "untrusted"
        if meta["llm_circuit_open"]:
            code = "quota_exhausted" if quota else "circuit_open"
        return StageResult("failed", outputs, (Finding(code, "FATAL"),), metrics)
    findings = (Finding("incomplete", "DEGRADED"),) if metrics["quarantine"] else ()
    return StageResult("passed", outputs, findings, metrics)


def scorers(ctx: StageContext, *, cache=None) -> StageResult:
    if ctx.previous.get("attempt"):
        return _pending(ctx, "scorers")
    source = ctx.inputs["p1_root"]
    if set(selected_paths(ctx.root)) != {ctx.root / f for f in source.files}:
        raise ValueError("P1 selection changed")
    if not source.files:
        return StageResult("not_run")
    path = RunLayout(ctx.root).members("scores")
    if path.exists():
        raise ValueError("Unregistered scores")
    dims = list(service.SCORERS)
    with judge_backend.required_judge() as client:
        ctx.checkpoint({"attempt": 1})
        options = {"cached_d2": cache} if cache is not None else {}
        summary, rows = service.evaluate(ctx.root, dims, llm_client=client, **options)
        quota = bool(getattr(getattr(client, "breaker", None), "quota_exhausted", False))
        opened = bool(getattr(getattr(client, "breaker", None), "open", False))
    failures = sum(d["undetermined_by_cause"].get(k, 0)
                   for d in summary["dimensions"].values() for k in (CAUSE_LLM, CAUSE_NO_CLIENT))
    incomplete = (summary["archives"] != len(source.files) or summary["samples"] != len(source.files)
                  or {r["archive"] for r in rows} != set(source.files)
                  or not rows or len(rows) != summary["units"]
                  or len({r["sample_id"] for r in rows}) != len(rows))
    trustworthy = not (opened or failures or incomplete)
    # Keep only structured verdicts. Reasons may contain raw page text or model errors.
    scores = [{"archive": r["archive"], "sample_id": r["sample_id"], **{
        dim: {k: r[dim].get(k) for k in ("score", "cause", "is_veto")} for dim in dims
    }} for r in rows]
    save(path, {"batch_id": ctx.batch_id, "p1_fingerprint": source.fingerprint,
                "judgement_trustworthy": trustworthy, "dimensions": summary["dimensions"],
                "rows": scores})
    findings = ()
    if not trustworthy:
        if opened:
            code = "quota_exhausted" if quota else "circuit_open"
        else:
            code = "incomplete" if incomplete else "untrusted"
        findings = (Finding(code, "FATAL"),)
    elif any(d["undetermined"] for d in summary["dimensions"].values()):
        findings = (Finding("incomplete", "DEGRADED"),)
    return StageResult("passed" if trustworthy else "failed", {"report": (path,)},
                       findings=findings, metrics=dict(total=len(source.files), units=len(rows),
                                                       reused=len(cache or {}), llm_failure_total=failures))


def _rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def _check_buckets(folder, expected, stats, meta):
    seen = set()
    reasons = Counter()
    overview = _rows(folder / "scout.jsonl")
    for kind, filename in (("positive", "positive_candidates.jsonl"),
                           ("negative", "negative_candidates.jsonl"),
                           ("quarantine", "quarantine.jsonl")):
        count = 0
        for row in _rows(folder / filename):
            key = row["sample_id"], row["unit_id"]
            if (key in seen or policy.classify(row) != kind or next(overview, None) != row
                    or row["sample_id"] != f"{row['task_id']}__{row['run_id']}"):
                return False
            if kind == "quarantine":
                reason = policy.quarantine_reason(row)
                if row.get("quarantine_reason") != reason:
                    return False
                reasons[reason] += 1
            seen.add(key)
            count += 1
        if count != stats[kind]:
            return False
    return (next(overview, None) is None and seen == expected
            and sum(stats[k] for k in io.UNIT_COUNTER_KEYS) == len(expected)
            and dict(reasons) == meta.get("quarantine_reasons")
            and reasons["llm"] == stats["quarantine_llm"] and reasons["data"] == stats["quarantine_data"]
            and stats["quarantine_data"] + stats["quarantine_llm"]
            + stats.get("quarantine_branch", 0) == stats["quarantine"])


def scout_run(ctx: StageContext) -> StageResult:
    if ctx.previous.get("attempt"):
        return _pending(ctx, "scout_run")
    folder = RunLayout(ctx.root).members("scout_dir")
    if folder.exists():
        raise ValueError("Unregistered Scout output")
    expected = io.expected_units(ctx.root)
    if not expected:
        return StageResult("not_run")
    if {sid for sid, _ in expected} != {Path(f).stem for f in ctx.inputs["p2_root"].files}:
        return StageResult("failed", findings=(Finding("incomplete", "FATAL"),))
    with judge_backend.required_judge() as client:
        ctx.checkpoint({"attempt": 1})
        stats = io.run_scout(ctx.root, folder, llm_client=client, include_reasons=False)
        quota = bool(getattr(getattr(client, "breaker", None), "quota_exhausted", False))
        opened = bool(getattr(getattr(client, "breaker", None), "open", False))
    paths = tuple(confined(ctx.root, folder / f) for f in (
        "positive_candidates.jsonl", "negative_candidates.jsonl", "quarantine.jsonl",
        "scout.jsonl", io.BATCH_META_FILE))
    meta = json.loads(paths[-1].read_text("utf-8"))
    code = None
    if opened or io.circuit_failure(folder, stats):
        code = "quota_exhausted" if quota else "circuit_open"
    elif meta.get("judgement_trustworthy") is not True or stats["quarantine_llm"] == len(expected):
        code = "untrusted"
    elif (meta.get("counters") != stats or set(folder.iterdir()) != set(paths)
          or not _check_buckets(folder, expected, stats, meta)):
        code = "invalid_output"
    findings = (Finding(code, "FATAL"),) if code else ()
    if not code and stats["quarantine"]:
        findings = (Finding("incomplete", "DEGRADED"),)
    return StageResult("failed" if code else "passed", {"scout_dir": paths},
                       metrics=dict(stats, units=len(expected)), findings=findings)


def scout_aggregate(ctx: StageContext) -> StageResult:
    folder = ctx.inputs["scout_dir"].path
    layout = RunLayout(ctx.root)
    candidates, stats_path = layout.members("candidates"), layout.members("scout_stats")
    if not ctx.previous.get("attempt"):
        if candidates.exists() or stats_path.exists():
            raise ValueError("Unregistered aggregate")
        ctx.checkpoint({"attempt": 1})
    # Recompute in isolation. A crash between the two publishes is recoverable only
    # when each already published file is byte-identical to the expected result.
    with TemporaryDirectory(dir=ctx.root / "orchestration") as tmp:
        target = Path(tmp) / candidates.name
        rows, stats = aggregate.aggregate_from_buckets(folder, output_path=target)
        if not rows:
            return StageResult("failed", findings=(Finding("incomplete", "FATAL"),))
        for path in (candidates, stats_path):
            staged = Path(tmp) / path.name
            if path.exists():
                if not ctx.recovering or path.read_bytes() != staged.read_bytes():
                    raise ValueError("Unexpected aggregate")
            else:
                staged.replace(path)
    return StageResult("passed", {"candidates": (candidates,), "stats": (stats_path,)},
                       metrics=dict(stats, total=len(rows)))
