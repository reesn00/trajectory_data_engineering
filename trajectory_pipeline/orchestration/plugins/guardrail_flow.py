import json
import re
from datetime import datetime
from typing import Literal

from pydantic import Field

from trajectory_pipeline.collection import pool_matches_commit
from trajectory_pipeline.executor.archive import scan_credentials, select_archives
from trajectory_pipeline.executor.integrity import check_root
from trajectory_pipeline.toolcatalog import surface_of_driver

from ..config import Strict
from ..contracts import Finding, StageContext, StageResult
from ..layout import RunLayout
from ..ledger import save


def archives_gate(ctx: StageContext) -> StageResult:
    files = ctx.inputs["p1_root"].files
    selected = {p.name for p, _ in select_archives(ctx.root)}
    if not files:
        return StageResult("not_run")
    if set(files) != selected or ctx.root.joinpath("negative.jsonl").is_symlink():
        return StageResult("failed", findings=(Finding("invalid_output", "FATAL"),))
    report = check_root(ctx.root)
    findings = [Finding(f.code, f.severity.value) for f in report.findings]
    if not pool_matches_commit(ctx.root, ctx.batch_id, files):
        findings.append(Finding("pool_changed", "FATAL"))
    for name in files:
        try:
            data = json.loads((ctx.root / name).read_text("utf-8"))
        except (ValueError, OSError):
            findings.append(Finding("invalid_output", "FATAL"))
            continue
        if (not isinstance(data, dict) or data.get("batch_id") != ctx.batch_id
                or name != f"{data.get('task_id')}__{data.get('run_id')}.json"):
            findings.append(Finding("invalid_output", "FATAL"))
            continue
        if not data.get("driver"):
            return StageResult("error", findings=(Finding("invalid_output", "FATAL"),))
        surface_of_driver(data["driver"])
        if data.get("judgement_trustworthy") is not True:
            findings.append(Finding("untrusted", "FATAL"))
    return StageResult("passed" if report.ok else "failed", findings=tuple(findings),
                       metrics={"checked": len(report.archives)})


class ReviewItem(Strict):
    path: str
    run_id: str
    reviewer: str = Field(default="", max_length=80)
    reviewed_at: str = ""
    verdict: Literal["", "approved", "rejected"] = ""
    evidence_ref: str = ""


class Worksheet(Strict):
    batch_id: str
    fingerprint: str
    items: list[ReviewItem]


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate worksheet key")
    return obj


def _check_pointer(doc, pointer):
    """Resolve a local JSON pointer without accepting paths to other files."""
    if not re.fullmatch(r"/(?:(?:steps|outcomes|visits|intermediates)/(?:0|[1-9][0-9]*)|search_observation|search_blocked)(/[^/]+)*", pointer):
        raise ValueError("Invalid evidence pointer")
    node = doc
    for key in pointer[1:].split("/"):
        if isinstance(node, list) and key.isdecimal():
            node = node[int(key)]
        elif isinstance(node, dict):
            node = node[key]
        else:
            raise ValueError("Invalid evidence pointer")
    if node is None or node in ("", [], {}):
        raise ValueError("Empty evidence")


def evidence_review(ctx: StageContext) -> StageResult:
    source = ctx.inputs["p1_root"]
    path = RunLayout(ctx.root).members("review_record")
    records = {name: json.loads((ctx.root / name).read_text("utf-8")) for name in source.files}
    if not records:
        return StageResult("not_run")
    if not path.exists():
        sheet = Worksheet(batch_id=ctx.batch_id, fingerprint=source.fingerprint, items=[
            ReviewItem(path=name, run_id=doc["run_id"]) for name, doc in records.items()
        ])
        save(path, sheet.model_dump())
        return StageResult("paused", pending=path, metrics={"total": len(records), "checked": 0})

    raw = json.loads(path.read_text("utf-8-sig"), object_pairs_hook=_unique)
    if scan_credentials(json.dumps(raw, ensure_ascii=False)):
        raise ValueError("Unsafe review")
    sheet = Worksheet.model_validate(raw)
    if sheet.batch_id != ctx.batch_id:
        raise ValueError("Wrong batch")
    if sheet.fingerprint != source.fingerprint:
        return StageResult("paused", pending=path, findings=(Finding("review_stale", "INFO"),))
    seen = set()
    checked = rejected = 0
    for item in sheet.items:
        if item.path in seen or item.path not in records:
            raise ValueError("Duplicate or unknown archive")
        seen.add(item.path)
        doc = records[item.path]
        if item.run_id != doc["run_id"]:
            raise ValueError("Wrong run")
        if not all((item.reviewer.strip(), item.reviewed_at, item.verdict, item.evidence_ref)):
            continue
        stamp = datetime.fromisoformat(item.reviewed_at.replace("Z", "+00:00"))
        if stamp.utcoffset() is None:
            raise ValueError("Review requires timezone")
        _check_pointer(doc, item.evidence_ref)
        checked += 1
        rejected += item.verdict == "rejected"
    metrics = {"total": len(records), "checked": checked, "failed": rejected}
    if rejected:
        return StageResult("failed", findings=(Finding("evidence_rejected", "FATAL"),),
                           metrics=metrics)
    if checked != len(records):
        return StageResult("paused", pending=path, metrics=metrics)
    return StageResult("passed", {"review": (path,)}, metrics=metrics)
