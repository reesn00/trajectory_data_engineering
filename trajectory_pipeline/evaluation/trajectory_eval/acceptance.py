"""Offline batch acceptance derived from the collection journal and Hermes evidence."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Mapping, Sequence

from trajectory_pipeline.assembler.native import export_native
from trajectory_pipeline.collection import pool_matches_commit
from trajectory_pipeline.evaluation.trajectory_eval import inputs, native, states
from trajectory_pipeline.evaluation.trajectory_eval.report import EvalReport
from trajectory_pipeline.executor.archive import select_archives
from trajectory_pipeline.executor.hermes_access import access_diagnosis
from trajectory_pipeline.executor.integrity import check_root
from trajectory_pipeline.executor.negative_rules import pool_member_keys
from trajectory_pipeline.executor.plan import load_plan
from trajectory_pipeline.native_traces import rejection, verified_assessment
from trajectory_pipeline.storage.manifest import ArtifactManifest


def reviewable_d5_vetoes(audit: Mapping[str, Any]) -> tuple[str, ...]:
    """Identify a quality pause attributable only to D-5 vetoes on accepted targets."""
    metrics = audit["native"]
    if (audit["release_decision"]["decision"] != "pause"
            or audit["acceptance"]["execution_acceptance"] != "passed"
            or audit["metrics"]["rejected"] != 0 or metrics["blocked"] is not False
            or metrics["d10_calibration"]["below_threshold"] is not False):
        return ()
    targets = {node["trajectory_id"] for node in audit["acceptance"]["targets"]
               if node["rejection"] is None}
    vetoes = []
    for row in audit["trajectories"]:
        tid = row["trajectory_id"]
        if (row["validation"]["fatal"] or row["status"] in {
            states.STATUS_INVALID, states.STATUS_ARBITRATION,
        } or any(reading.get("status") == "不通过" for reading in row["run_asserts"].values())):
            return ()
        if row["status"] != states.STATUS_FAILED and not row["veto"]:
            continue
        sites = row["sites"]
        if (tid not in targets or row["status"] != states.STATUS_FAILED or row["veto"] is not True
                or len(sites) != 1 or sites[0]["unit_id"] != tid):
            return ()
        scores = sites[0]["track_a"]
        dimensions = {dim for dim in states.VETO_DIMENSIONS
                      if scores.get(dim, {}).get("state") == states.SCORED
                      and scores[dim]["score"] == 1}
        if dimensions != {"D-5"}:
            return ()
        vetoes.append(tid)
    return tuple(vetoes)


def _read(path):
    if path.is_symlink():
        raise ValueError("Unexpected symlink")
    return json.loads(path.read_text(encoding="utf-8"))


def _negative_audit(root):
    expected = set()
    for path, _ in select_archives(root):
        if path.is_symlink():
            raise ValueError("Unexpected archive symlink")
        run = _read(path)
        if run.get("judgement_trustworthy"):
            expected.update((run["task_id"], url, branch) for url, branch in pool_member_keys(run))
    pool = root / "negative.jsonl"
    if pool.is_symlink():
        raise ValueError("Unexpected negative pool symlink")
    rows = [json.loads(line) for line in pool.read_text("utf8").splitlines()
            if line.strip()] if pool.exists() else []
    actual = {(r["task_id"], r["url"], r["branch"]) for r in rows}
    return dict(eligible=len(expected), stored=len(rows), missing=len(expected - actual),
                unexpected=len(actual - expected), duplicates=len(rows) - len(actual),
                matches=expected == actual and len(actual) == len(rows))


def collection_summary(root: Path) -> dict[str, Any]:
    """Read task coverage and observed concurrency without inferring missing legacy metrics."""
    folder = root / "orchestration"
    if folder.is_symlink():
        raise ValueError("Invalid collection directory")
    journal = _read(folder / "collection.json")
    identity = journal["identity"]
    if identity["execution"]["runtime"] != "hermes":
        raise ValueError("Expected Hermes collection")
    rows = list(journal["tasks"].values())
    states = Counter(row["state"] for row in rows)
    expected = journal.get("planned")
    workers = identity["execution"].get("workers", 1)
    peak = journal.get("peak_active")
    problems = []
    plan_path = root / "plan.json"
    if plan_path.is_symlink():
        raise ValueError("Invalid plan path")
    if plan_path.exists():
        plan = load_plan(plan_path)
        plan.require_batch(identity["batch_id"])
        manifest = ArtifactManifest.capture(root, [plan_path.absolute()], batch_id=plan.batch_id,
                                            kind="plan", schema_version="1")
        if manifest.fingerprint != identity["plan"]:
            problems.append("plan_changed")
        if expected is None:
            expected = len(plan.tasks)
        if len(plan.tasks) != expected or any(
            row["path"] != f"{task.task_id}__{row['run_id']}.json"
            for task in plan.tasks if (row := journal["tasks"].get(str(task.index))) is not None
        ):
            problems.append("plan_mismatch")
        if set(journal["tasks"]) != {str(task.index) for task in plan.tasks[:len(rows)]}:
            problems.append("task_sequence_mismatch")
    if not rows or (expected is not None and expected != len(rows)):
        problems.append("incomplete_batch")
    if states["complete"] != len(rows):
        problems.append("uncommitted_tasks")
    if (type(workers) is not int or not 1 <= workers <= 4
            or (peak is not None and (type(peak) is not int or not 0 <= peak <= min(workers, len(rows))))
            or (rows and peak == 0)):
        problems.append("invalid_concurrency")
    negative = None
    if not problems:
        negative = _negative_audit(root)
        if not negative["matches"]:
            problems.append("negative_evidence_mismatch")
    return {
        "negative_pool": negative,
        "batch_id": identity["batch_id"], "planned": expected, "started": len(rows),
        "scope": "planned_tasks" if expected is not None else "recorded_tasks",
        "states": dict(states), "workers": workers, "peak_active": peak,
        "launch_failures": dict(Counter(r["failure_code"] for r in rows if r.get("failure_code"))),
        "problems": problems,
    }


def _playback(evidence):
    proof = evidence.get("media_proof")
    if not isinstance(proof, dict):
        return None
    media = []
    for name in ("first", "second"):
        sample = evidence.get(name) or {}
        index = sample.get("primary_index")
        videos = sample.get("media") or []
        if type(index) is not int or not 0 <= index < len(videos):
            return None
        media.append(videos[index])
    return {
        "expected_s": proof.get("expected_s"),
        "duration_s": media[1].get("duration"),
        "positions_s": [m.get("currentTime") for m in media],
        "frames": [m.get("framesDecoded") for m in media],
    }


def summarize(collection: dict, report: EvalReport, records: Sequence[dict]) -> dict[str, Any]:
    """Keep execution, usable training data and independent release decisions separate."""
    summary = report.model_metrics["native"]
    targets = []
    transitions = Counter()
    visits = {}
    for record in records:
        ctx = record["meta"]["execution"]
        if ctx["role"] != "target":
            continue
        evidence = ctx["evidence"]
        stats = evidence.get("execution")
        stats = stats if isinstance(stats, dict) else {}
        events = [e.get("state") for e in (stats.get("events") or []) if isinstance(e, dict)]
        transitions.update(set(events) & {
            "source_changed", "timeline_reset", "wait_exhausted", "media_stalled", "media_unobservable",
            "encrypted_playback_unsupported", "price_review_passed",
        })
        outcomes = ctx.get("outcomes") or []
        branch = outcomes[0].get("branch") if len(outcomes) == 1 else None
        rejected = rejection(record)
        assessment = verified_assessment(record)
        diagnosis = (assessment["review_reason"] or "verified") if assessment else access_diagnosis(evidence, branch)
        targets.append({
            "source": ctx["source"], "trajectory_id": record.get("trajectory_id"),
            "task_id": ctx["task_id"], "run_id": ctx["run_id"],
            "assessment": assessment, "media_tracking": bool(stats.get("media_tracking")),
            "media_proof": bool(evidence.get("media_proof")), "playback": _playback(evidence),
            "wait_ms": stats.get("wait_ms"), "polls": stats.get("polls"),
            "last_wait": stats.get("last_wait"),
            "media_lifecycle": [doc["summary"] for doc in stats.get("media_documents", [])
                                if isinstance(doc, dict) and "summary" in doc],
            "rejection": rejected, "access_diagnosis": diagnosis,
        })
        route = record["meta"].get("recovery")
        if isinstance(route, dict):
            targets[-1]["recovery"] = {key: route[key] for key in (
                "strategy", "reason", "candidate_id", "next_url") if key in route}
        visits[(ctx["source"], ctx["run_id"], ctx["task_id"], ctx["index"])] = (ctx["url"], targets[-1])
    for (source, run_id, task_id, index), (_, target) in visits.items():
        recovery = target.get("recovery")
        if not recovery or recovery.get("strategy") not in ("agent", "controller"):
            continue
        following = visits.get((source, run_id, task_id, index + 1))
        switched = bool(following and following[0] == recovery.get("next_url"))
        recovery["switched"] = switched
        recovery["verified_after_switch"] = switched and following[1]["assessment"] is not None
    runs = [
        {key: run[key] for key in ("source", "task_id", "run_id", "verified_targets",
                                   "business_success", "task_branch", "training", "rejected", "accepted_targets")}
        | {"failures": run["execution"]["failures"]}
        | ({"answer_quality": run["answer_quality"]} if run.get("answer_quality") else {})
        | ({"season_delivery": run["season_delivery"]} if run.get("season_delivery") else {})
        for run in summary["runs"]
    ]
    problems = list(collection["problems"])
    if not runs or len(runs) != collection["started"]:
        problems.append("missing_runs")
    if any(not run["verified_targets"] for run in runs):
        problems.append("unverified_playback")
    if any(not run["business_success"] for run in runs):
        problems.append("business_failure")
    if any(run.get("answer_quality", {}).get("issues") for run in runs):
        problems.append("invalid_task_answer")
    if any(run["preview"] for run in summary["runs"]):
        problems.append("preview_present")
    if summary["rejected"]:
        problems.append("rejected_nodes")
    if not summary["training"]:
        problems.append("no_training_data")
    return {
        "collection": collection, "problems": problems,
        "execution_acceptance": "failed" if problems else "passed",
        "quality_decision": report.release.decision,
        "successful_runs": summary["successful_runs"], "training": summary["training"],
        "rejected": summary["rejected"], "execution": summary["execution"],
        "access_counts": dict(Counter(t["access_diagnosis"] for t in targets)),
        "transitions": dict(sorted(transitions.items())), "runs": runs, "targets": targets,
    }


def inspect_batch(root: Path) -> dict[str, Any]:
    """Check an existing batch without collecting, judging online or updating its ledger."""
    root = root.resolve(strict=True)
    collection = collection_summary(root)
    problems = list(collection["problems"])
    failure = {"collection": collection, "problems": problems,
               "execution_acceptance": "failed", "quality_decision": "not_run"}
    if problems:
        return failure
    paths = sorted(p for p, _ in select_archives(root))
    batch_id = collection["batch_id"]
    if (not paths or any(p.is_symlink() for p in paths)
            or (root / "negative.jsonl").is_symlink()
            or not pool_matches_commit(root, batch_id, [p.name for p in paths])):
        problems.append("commit_mismatch")
        return failure
    for path in paths:
        run = _read(path)
        if (run["batch_id"] != batch_id or run.get("judgement_trustworthy") is not True
                or path.name != f"{run['task_id']}__{run['run_id']}.json"):
            problems.append("invalid_archive")
            return failure
    health = check_root(root)
    if not health.ok:
        problems.append("integrity_failure")
        failure["findings"] = sorted({f.code for f in health.findings})
        return failure
    folder = root / "native"
    with TemporaryDirectory() as tmp:
        files, metrics = export_native(paths, Path(tmp), audit_reference=folder)
        if not files or metrics["runs"] != len(paths):
            problems.append("missing_native_traces")
            return failure
        if folder.is_symlink() or (folder.exists() and (
                not folder.is_dir() or set(folder.iterdir()) != {folder / p.name for p in files}
                or any((folder / p.name).is_symlink() or not (folder / p.name).is_file()
                       or (folder / p.name).read_bytes() != p.read_bytes() for p in files))):
            problems.append("export_mismatch")
            return failure
        records = inputs.load_records(Path(tmp) / "nodes.jsonl").records if metrics["nodes"] else []
        report = native.evaluate_paths(paths, records=records, training_root=Path(tmp))
    result = summarize(collection, report, records)
    result["export"] = "verified" if folder.exists() else "projected_only"
    return result
