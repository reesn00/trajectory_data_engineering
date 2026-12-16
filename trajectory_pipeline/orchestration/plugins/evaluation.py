"""Batch scoring, Scout classification and deterministic trajectory aggregation."""
import json
from collections import Counter
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from trajectory_pipeline.evaluation import judge_backend, service
from trajectory_pipeline.evaluation.scout import aggregate, io, policy
from trajectory_pipeline.judgement_causes import CAUSE_LLM, CAUSE_NO_CLIENT
from trajectory_pipeline.synthesis import selected_paths

from ..contracts import Finding, StageContext, StageResult
from ..layout import RunLayout, confined
from ..ledger import save


def _judge():
    client = judge_backend.judge_client_from_env()
    if client is None:
        raise ValueError("Missing judge")
    return closing(client)


def _pending(ctx, stage):
    # The attempt marker is durable before the first paid call. No implicit retry.
    path = confined(ctx.root, Path("orchestration") / f"{stage}_pending.json")
    save(path, {"batch_id": ctx.batch_id, "stage": stage,
                "inputs": {k: ref.fingerprint for k, ref in ctx.inputs.items()}})
    return StageResult("paused", pending=path)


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
    with _judge() as client:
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
    with _judge() as client:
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
