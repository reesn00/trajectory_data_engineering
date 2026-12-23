import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from trajectory_pipeline.assembler.native_views import task_views as validated_views
from trajectory_pipeline.common.atomic import write_json_atomic, write_text_atomic
from trajectory_pipeline.evaluation.scout import io, policy
from trajectory_pipeline.evaluation.scout.aggregate import aggregate_to_trajectory
from trajectory_pipeline.evaluation.scout.types import DimensionScore, ScoutRecord
from trajectory_pipeline.evaluation.trajectory_eval import states
from trajectory_pipeline.evaluation.trajectory_eval.native import scout_verdicts
from trajectory_pipeline.evaluation.trajectory_eval.record import TrajectoryRecord, parse_record
from trajectory_pipeline.evaluation.trajectory_eval.report import fingerprint
from trajectory_pipeline.judgement_causes import CAUSE_DATA, CAUSE_LLM, CAUSE_NO_CLIENT, CAUSE_SCORED
from trajectory_pipeline.native_traces import check_credentials
from trajectory_pipeline.storage.read_training import training_rows

BUCKET_FILES = {
    "positive": "positive_candidates.jsonl",
    "negative": "negative_candidates.jsonl",
    "quarantine": "quarantine.jsonl",
}
BUCKET_ARTIFACTS = (*BUCKET_FILES.values(), "scout.jsonl", io.BATCH_META_FILE)


def select_targets(folder: Path, task_views: Sequence[Path]) -> list[TrajectoryRecord]:
    """Bind eligible scoring units to the exact task replay before calling the judge."""
    views = {path.stem: path for path in task_views}
    if len(views) != len(task_views):
        raise ValueError("Duplicate T view identity")
    tasks = {}
    for expected in validated_views(folder):
        tid = expected["trajectory_id"]
        path = views.pop(tid, None)
        if not path or json.loads(path.read_text("utf-8")) != expected:
            raise ValueError("T view identity or projection changed")
        tasks[tid] = expected["meta"]["nodes"]
    if views:
        raise ValueError("Unexpected T view identity")
    targets = []
    for raw, sample in training_rows(folder):
        ctx = raw["meta"]["execution"]
        if ctx["role"] != "target":
            continue
        node = tasks.get(ctx["task_trajectory_id"], {}).get(raw["trajectory_id"])
        if node != {key: ctx[key] for key in ("role", "index", "url")}:
            raise ValueError("T view identity does not match Hermes target")
        targets.append(replace(parse_record(raw), training_sample=sample))
    return targets


def _scores(record, llm_client, circuit_open) -> list[DimensionScore]:
    verdicts = scout_verdicts(record, llm_client=llm_client, judge_d2=not circuit_open)
    scores = []
    for dimension in ("d2", "d4", "d5", "d6"):
        key = "D-" + dimension[1:]
        if dimension == "d2" and circuit_open:
            scores.append(DimensionScore(dimension=dimension, score=None, is_veto=False,
                                         reasons=[], cause=CAUSE_LLM))
            continue
        verdict = verdicts[key]
        item = states.item_of_verdict(key, verdict)
        # D-2 can return a data-side score without a judge call. It must not reset the failure streak.
        cause = getattr(verdict, "cause", "") or (CAUSE_DATA if item.score is None else CAUSE_SCORED)
        scores.append(DimensionScore(dimension=dimension, score=item.score,
                                     is_veto=item.is_veto, reasons=[], cause=cause))
    return scores


def _write_rows(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    payload = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows)
    check_credentials(payload)
    write_text_atomic(path, payload)


def write_native_scout(records: Sequence[TrajectoryRecord], folder: Path, *,
                       llm_client: Any) -> dict[str, Any]:
    """Score admitted targets and write the Scout artifacts for one batch."""
    if not records or len({record.trajectory_id for record in records}) != len(records):
        raise ValueError("Expected distinct Hermes targets")
    buckets: dict[str, list[ScoutRecord]] = {kind: [] for kind in BUCKET_FILES}
    counter = Counter(dict.fromkeys(io.UNIT_COUNTER_KEYS, 0))
    counter.update(dict.fromkeys(("quarantine_llm", "quarantine_data", "quarantine_branch"), 0))
    threshold = io._failure_threshold_of(llm_client, None)
    breaker = getattr(llm_client, "breaker", None)
    streak = streak_max = failures = 0
    circuit_open = False
    groups = {}
    for record in records:
        ctx = record.meta["execution"]
        circuit_open = circuit_open or bool(getattr(breaker, "open", False))
        scores = _scores(record, llm_client, circuit_open)
        if not circuit_open and scores[0]["cause"] == CAUSE_LLM:
            failures += 1
            streak += 1
            streak_max = max(streak_max, streak)
        elif scores[0]["cause"] == CAUSE_SCORED:
            streak = 0
        circuit_open = circuit_open or streak >= threshold or bool(getattr(breaker, "open", False))

        outcome, = ctx["outcomes"]
        row = ScoutRecord(
            sample_id=ctx["task_trajectory_id"], unit_id=record.trajectory_id,
            site_index=ctx["index"] + 1, url=ctx["url"], task_id=ctx["task_id"],
            run_id=ctx["run_id"], status=io._status_of(scores), scores=scores, tags=[],
            evidence_supplement={}, undetermined_cause=io._unit_cause(scores),
            outcome_branch=outcome["branch"],
        )
        kind = policy.classify(row)
        if kind == "quarantine":
            reason = policy.quarantine_reason(row)
            row["quarantine_reason"] = reason
            counter[policy.quarantine_counter(reason)] += 1
        elif kind == "negative":
            row["tags"] = list(policy.tags_for(row))
        buckets[kind].append(row)
        groups.setdefault(row["sample_id"], []).append(row)
        counter[kind] += 1

    overview = [row for rows in buckets.values() for row in rows]
    expected = Counter(record.meta["execution"]["task_trajectory_id"] for record in records)
    candidates = [
        dict(aggregate_to_trajectory(units, expected_unit_count=expected[tid]), trajectory_id=tid)
        for tid, units in groups.items()
    ]
    stats = Counter(dict.fromkeys(("scored", "undetermined", "not_run"), 0))
    stats.update(row["status"] for row in candidates)
    for cause in (CAUSE_DATA, CAUSE_LLM):
        stats[f"quarantine_{cause}"] = sum(
            row["status"] == "undetermined" and row["undetermined_cause"] == cause
            for row in candidates
        )
    for kind, filename in BUCKET_FILES.items():
        _write_rows(folder / filename, buckets[kind])
    _write_rows(folder / "scout.jsonl", overview)
    _write_rows(folder / "trajectory_candidates.jsonl", candidates)
    write_json_atomic(folder / "trajectory_stats.json", dict(stats))

    counter.update(llm_failure_total=failures, llm_circuit_open=int(circuit_open))
    meta = {
        "target_hashes": {r.trajectory_id: fingerprint(r.training_sample) for r in records
                          if r.training_sample is not None},
        "score_scope": "admitted_targets",
        "judgement_trustworthy": (
            not circuit_open and counter["quarantine_llm"] != len(records)
            and all(row["scores"][0]["cause"] != CAUSE_NO_CLIENT for row in overview)
        ),
        "llm_circuit_open": circuit_open,
        "llm_failure_threshold": threshold,
        "llm_failure_streak_max": streak_max,
        "llm_failure_total": failures,
        "counters": dict(counter),
        "quarantine_reasons": dict(Counter(row["quarantine_reason"]
                                           for row in buckets["quarantine"])),
    }
    write_json_atomic(folder / io.BATCH_META_FILE, meta)
    return meta
