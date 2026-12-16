"""Read-only diagnostics. Never copy raw page evidence into the summary."""
import json
from collections import Counter
from pathlib import Path

from trajectory_pipeline import storage
from trajectory_pipeline.evaluation import service
from trajectory_pipeline.evaluation.scout.verify import verify_from_dir
from trajectory_pipeline.executor.report import summarize
from trajectory_pipeline.perception.questions import all_branches
from trajectory_pipeline.projection import projection_problems, tool_declaration_problems
from trajectory_pipeline.storage.read_p3 import read_views

from ..contracts import Finding, StageContext, StageResult
from ..layout import RunLayout
from ..ledger import save


def p1_report(ctx: StageContext) -> StageResult:
    source = ctx.inputs["p1_root"]
    files = [ctx.root / name for name in source.files]
    if not files:
        return StageResult("not_run")
    summary = summarize(files, emit=lambda _: None)
    metrics = dict(total=len(files), sites=summary.total_sites, blocked=sum(summary.blocked.values()))
    path = RunLayout(ctx.root).members("p1_report")
    save(path, {
        "batch_id": ctx.batch_id,
        "p1_fingerprint": source.fingerprint,
        **metrics,
        "usable": summary.usable,
        "by_branch": summary.counts,
        "missing_branches": sorted(all_branches() - summary.counts.keys()),
        "candidate_filter": summary.filters,
    })
    return StageResult("passed", {"report": (path,)}, metrics=metrics)


def _gate(total, invalid):
    metrics = {"checked": total, "invalid": invalid}
    if invalid:
        return StageResult("failed", findings=(Finding("invalid_output", "FATAL"),), metrics=metrics)
    return StageResult("passed" if total else "not_run", metrics=metrics)


def delivery_consistency(ctx: StageContext) -> StageResult:
    ids = {Path(f).stem for f in ctx.inputs["p2_root"].files}
    views = {Path(f).name for f in ctx.inputs["p3_root"].files}
    tasks = {Path(f).stem for f in ctx.inputs["task_views_root"].files}
    expected = {f"{sid}_{name}.json" for sid in ids for name in storage.VIEW_NAMES}
    invalid = len(tasks ^ ids) + len(views ^ expected)
    layout = RunLayout(ctx.root)
    if invalid:
        return _gate(len(ids), invalid)
    for sid in ids:
        sample = json.loads((layout.members("p2_set") / f"{sid}.json").read_text("utf-8"))
        task = json.loads((layout.members("t_set") / f"{sid}.json").read_text("utf-8"))
        p3 = read_views(sid, root=ctx.root)
        if (not p3 or not isinstance(p3.get("meta"), dict) or not isinstance(p3.get("openai"), dict)
                or p3["openai"].get("sample_id") != sid
                or any(p3["meta"].get(k) != sample.get(k) for k in (
                    "sample_id", "task_id", "source_archive", "delivery_gate"))
                or sample.get("sample_id") != sid or task.get("trajectory_id") != sid
                or sample.get("source_archive") != f"{sid}.json"
                or sample.get("task_id") != task.get("task_id")
                or f"{task.get('task_id')}__{task.get('run_id')}" != sid
                or not isinstance(task.get("messages"), list)
                or not isinstance(task.get("meta"), dict)
                or not isinstance(task.get("openai"), dict)
                or task["openai"].get("trajectory_id") != sid
                or not isinstance(task["openai"].get("messages"), list)
                or not isinstance(task["openai"].get("tools"), list)
                or projection_problems(task["messages"], task["openai"]["messages"])
                or tool_declaration_problems(task["openai"]["tools"], task["openai"]["messages"])):
            invalid += 1
    return _gate(len(ids), invalid)


def p3_views(ctx: StageContext) -> StageResult:
    report = service.check_p3(ctx.root)
    return _gate(report["checked"], report["invalid"] + abs(
        report["checked"] - len(ctx.inputs["p2_root"].files)))


def scout_verify(ctx: StageContext) -> StageResult:
    folder = ctx.inputs["scout_dir"].path
    report = verify_from_dir(folder, task_views_root=ctx.root)
    if report.issues:
        return _gate(report.record_count, len(report.issues))
    layout = RunLayout(ctx.root)
    candidates = [json.loads(line) for line in layout.members("candidates").read_text("utf-8").splitlines()]
    expected = Counter(Path(f).stem for f in ctx.inputs["task_views_root"].files)
    actual = Counter(r["trajectory_id"] for r in candidates)
    units = Counter((r["trajectory_id"], u) for r in candidates for u in r["unit_outcomes"])
    raw = Counter()
    reasons = {}
    with (folder / "scout.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            raw[row["sample_id"], row["unit_id"]] += 1
            if row.get("quarantine_reason"):
                reasons.setdefault(row["sample_id"], Counter())[row["quarantine_reason"]] += 1
    states = Counter(r["status"] for r in candidates)
    invalid = (actual != expected or units != raw or any(n != 1 for n in raw.values())
               or any(r.get("quarantine_reasons", {}) != reasons.get(r["trajectory_id"], {})
                      for r in candidates)
               or any(states[k] != report.stats[k] for k in ("scored", "undetermined", "not_run")))
    return _gate(report.record_count, int(invalid))
