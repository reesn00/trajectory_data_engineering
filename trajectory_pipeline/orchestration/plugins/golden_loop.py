"""Adapters for golden, feedback, calibration and validation services."""
from contextlib import nullcontext

from trajectory_pipeline.evaluation import judge_backend
from trajectory_pipeline.evaluation.batch import report as batch
from trajectory_pipeline.evaluation.calibration import (
    d10_judge, d10_readout, disagreement, gate, goldwork, judge_pairs, sampling,
    snapshot, triage, triggers, verify, worklist,
)
from trajectory_pipeline.evaluation.golden import builder, signatures
from trajectory_pipeline.evaluation.golden_ls import dataset, diff, reflow
from trajectory_pipeline.evaluation.scorers import rubric_changelog as rubric
from trajectory_pipeline.evaluation.scorers import thresholds
from trajectory_pipeline.evaluation.trajectory_eval import bridge, inputs, report

from ..golden_io import frozen, lines, rows
from ..ledger import save


def read_snapshot(root, version):
    snap = snapshot.load_snapshot(root / f"v{version}/snapshot.json")
    if snap["meta"]["golden_version"] != version or not snap["entries"]:
        raise ValueError("Invalid snapshot")
    return snap


def reflow_stage(name, p, gold, feedback, inbox):
    v, scope = p["version"], p["scope"]
    key = f"v{v}_{scope}"
    refs = {r["golden_id"]: r for r in frozen(gold, v, scope)}
    annotations = {r["golden_id"]: r for r in rows(gold / "annotations.jsonl") if r.get("round", 1) == 1}
    sheet, summary = reflow.build_worksheet(rows(feedback / f"{key}_export.jsonl"),
                                            gold_rows=refs, ann_rows=annotations, source_version=v)
    if name == "reflow_worksheet":
        if (feedback / f"{key}_worksheet.jsonl").exists():
            return 2
        lines(feedback / f"{key}_worksheet.jsonl", sheet)
        save(feedback / f"{key}_summary.json", summary)
        return 0 if sheet else 2
    supplied = rows(inbox / "reflow.jsonl")
    original = rows(feedback / f"{key}_worksheet.jsonl")
    editable = {"submit", "access_surface", "observed_at", "reviewed_by", "confirm_label_change", "note"}

    def binding(records):
        return [{k: v for k, v in row.items() if k not in editable} for row in records]

    if binding(supplied) != binding(original) or binding(sheet) != binding(original):
        raise ValueError("Worksheet evidence changed")
    if any(not signatures.is_human_signature(r.get("reviewed_by")) for r in reflow.submitted(supplied)):
        raise ValueError("Human signature required")
    if reflow.validate(supplied, gold_rows=refs, ann_rows=annotations, expected_version=v):
        return 2
    reflow.write_annotations(reflow.submitted(supplied), golden_root=str(gold))
    return 0


def run(step, root, inbox, data):
    name, p = step.spec.stage, step.params
    gold, cal, feedback = root / "golden", root / "calibration", root / "feedback"
    v = p.get("version")
    out = cal / f"v{v}" if v else feedback
    out.mkdir(exist_ok=True)
    result = out / f"{name}.json"
    common = dict(golden_root=gold, p2_root=data, version=v or 0)
    options = builder.BuildOptions
    if name == "from_scout":
        code = builder.run_from_scout(options(**common, scout_dir=data / "scout"))
        return code or (0 if rows(gold / "candidates.jsonl") else 2)
    if name == "overlay_scout":
        code = builder.run_overlay_scout(options(**common, no_llm=True))
        candidates = rows(gold / "candidates.jsonl")
        scored = any(unit.get("status") == "scored" for row in candidates
                     for unit in (row.get("site_outcomes") or [row]))
        return code or (0 if scored else 2)
    if name == "annotate":
        path = inbox / "annotations.jsonl"
        annotations = rows(path)
        if not annotations or any(r.get("force") for r in annotations):
            raise ValueError("Invalid annotation input")
        fills = builder.group_fills(annotations) if p["dimensions_only"] else annotations
        if not fills or any(not signatures.is_human_signature(r.get("reviewed_by")) for r in fills):
            raise ValueError("Invalid annotation input")
        if not p["dimensions_only"] and len({(r["golden_id"], int(r.get("round", 1)))
                                             for r in annotations}) != len(annotations):
            raise ValueError("Invalid annotation input")
        return builder.run_annotate(options(**common, input=path, dimensions_only=p["dimensions_only"]))
    if name == "freeze":
        params = {k: val for k, val in p.items() if k not in ("apply", "source", "data_batch", "version")}
        if any(n >= v for n in dataset.frozen_versions(root=gold)):
            raise ValueError("Version must advance")
        return builder.run_freeze(options(**common, **params))
    if name == "golden_consistency":
        result.unlink(missing_ok=True)
        code = builder.run_consistency(options(**common, json_out=result))
        return code or (0 if result.exists() else 2)
    if name.startswith("reflow_"):
        return reflow_stage(name, p, gold, feedback, inbox)
    if name == "trajectory_eval":
        from trajectory_pipeline.evaluation.trajectory_eval.native import evaluate_paths
        from trajectory_pipeline.synthesis import selected_paths

        folder = data / "native" if p["format"] == "native" else data
        loaded = (inputs.load_views(data / "views", data) if p["format"] == "views"
                  else inputs.load_records(folder / ("nodes.jsonl" if p["format"] == "native" else "records.jsonl")))
        ids = [r["trajectory_id"] for r in loaded.records]
        if not ids or not all(ids) or len(ids) != len(set(ids)):
            raise ValueError("Duplicate or missing trajectories")
        labels = inbox / "gold.json"
        reference = inputs.load_gold(labels if labels.exists() else None)
        with judge_backend.required_judge() if p.get("use_judge") else nullcontext() as client:
            if p["format"] == "native":
                evaluation = evaluate_paths(selected_paths(data), records=loaded.records, training_root=folder,
                                            gold=reference, llm_client=client)
            else:
                evaluation = bridge.evaluate_trajectories(loaded.records, gold=reference,
                                                          llm_client=client)
        payload = evaluation.to_json()
        save(result, payload)
        decision = payload["release_decision"]["decision"]
        return 1 if decision == report.DECISION_PAUSE else 2 if decision == report.DECISION_INSUFFICIENT else 0
    if name.startswith("rubric_changelog_"):
        entries = rubric.parse_entries()
        rubric.validate_entries(entries)
        rubric.check_current(entries)
        if name.endswith("_check"):
            missing = rubric.verify_card_ids(entries, root=cal) if p["verify_cards"] else None
            save(result, dict(entries=len(entries), versions=list(rubric.versions(entries)),
                              verify_cards=p["verify_cards"],
                              unresolved_cards=len(missing) if missing is not None else None))
            return 2 if missing else 0
        before, after = read_snapshot(cal, p["baseline"]), read_snapshot(cal, v)
        old, new = (s["meta"]["rubric_version"] for s in (before, after))
        if not old or not new or old == new or before.get("schema_version") != after.get("schema_version"):
            return 2
        audit = rubric.clause_invariance(before, after, changed=rubric.changed_clauses_between(entries, old, new))
        save(result, audit)
        return (0 if audit["ok"] else 1) if audit["measurable"] else 2

    records = frozen(gold, v)
    if name == "golden_provenance":
        return builder.run_provenance(options(**common))
    if name == "golden_diff":
        changes = diff.mark_changes(records, frozen(gold, p["baseline"]))
        save(result, dict(changes=changes, summary=diff.summarize_markers(records, changes)))
        return 0
    if name in ("agreement", "snapshot"):
        emit = name == "snapshot" or p["emit_disagreements"]
        code = builder.run_agreement(options(**common, json_out=out / "agreement.json",
                                             emit_disagreements=cal if emit else None))
        if emit:
            read_snapshot(cal, v)
        return code
    if name == "batch_asserts":
        payload = batch.build_batch_asserts(records, version=v, p2_root=data)
        save(result, payload)
        summary = payload["summary"]
        if not summary["run_count"] or summary["missing_archive_runs"]:
            return 2
        return int(bool(summary["failed_runs"]))
    if name == "d10_judge":
        path = out / "d10_judge.jsonl"
        code = d10_judge.run(version=v, golden_root=gold, p2_root=data, out=path, limit=p["limit"])
        return code or (0 if any(r.get("score") is not None for r in rows(path)) else 2)
    if name == "judge_pairs":
        conversion = judge_pairs.convert(judge_pairs.read_report(inbox / "judge.json"),
                                         *judge_pairs.build_index(records))
        lines(out / judge_pairs.PAIRS_FILE, conversion.pairs)
        save(out / judge_pairs.REPORT_FILE, dict(version=v, **conversion.summary(),
                                                 unmatched=list(conversion.unmatched),
                                                 no_score=list(conversion.no_score)))
        return 0 if conversion.pairs else 2
    if name == "goldwork_worksheet":
        if (out / goldwork.GOLD_WORKSHEET_FILE).exists():
            return 2
        selected = [r for r in records if r["__split__"] == "calibration"]
        scenes = worklist.build_scenes([dict(golden_id=r["golden_id"], dimension=goldwork.GOLD_DIMS[0])
                                         for r in selected], selected, p2_root=data)
        sheet, stats = goldwork.build_gold_worksheet(records, annotations=goldwork.load_annotations(gold),
                                                     scenes=scenes,
                                                     split="calibration", pipeline_root=data)
        lines(out / goldwork.GOLD_WORKSHEET_FILE, sheet)
        save(result, stats)
        return 0 if sheet else 2
    if name == "goldwork_status":
        sheet = rows(inbox / "goldwork.jsonl" if (inbox / "goldwork.jsonl").exists()
                     else out / goldwork.GOLD_WORKSHEET_FILE)
        save(result, goldwork.summarize(sheet))
        return 0 if sheet else 2

    triage_path = out / "triage.jsonl"
    if name in ("triage_import", "triage_check"):
        path = inbox / "triage.jsonl"
        submitted = rows(path)
        ids = {r["golden_id"] for r in records if r["__split__"] == "calibration"}
        if not submitted or any(r.get("golden_id") not in ids for r in submitted):
            return 2
        stats = triage.import_worksheet(path, target=triage_path, apply=name == "triage_import")
        save(result, {k: val for k, val in stats.items() if k not in ("rows", "path")})
        return 0
    labels = triage.load_triage([str(triage_path)]) if triage_path.exists() else None
    if name == "worklist_status":
        stats = worklist.summarize_worklist(worklist.load_worklist(worklist.worklist_path(cal, v)), labels)
        save(result, stats)
        return 0 if stats["fully_triaged"] else 1
    if name == "worklist_build":
        source = out / "disagreements.jsonl"
        if not source.is_file() or worklist.worksheet_path(cal, v).exists():
            return 2
        cards = disagreement.read_cards(source)
        items = worklist.build_worklist(cards, records)
        scenes = worklist.build_scenes(cards, records, p2_root=data)
        lines(worklist.worklist_path(cal, v), items)
        lines(worklist.worksheet_path(cal, v), worklist.build_worksheet(items, scenes))
        return 0
    if name == "calibration_gate":
        frozen(gold, p["baseline"])
        def emit(version, *, golden_root, calibration_root):
            code = builder.run_agreement(options(golden_root=golden_root, p2_root=data, version=version,
                                                 emit_disagreements=calibration_root, force_snapshot=True))
            if code:
                raise ValueError("Snapshot generation failed")
            read_snapshot(calibration_root, version)
            return calibration_root / f"v{version}/snapshot.json"

        payload, code = gate.run(golden_root=gold, calibration_root=out / "gate", current_version=v,
                                 baseline_version=p["baseline"], triage=labels, emitter=emit,
                                 class_tolerance=thresholds.value("class_regression_tolerance"))
        for key in ("baseline_snapshot", "current_snapshot"):
            payload["gate_meta"][key] = payload["gate_meta"][key].replace(str(root), ".")
        save(result, payload)
        return code
    snap = read_snapshot(cal, v)
    if name == "disagreement":
        cards, accounts = disagreement.cards_and_accounts_from_snapshot(snap)
        disagreement.write_cards(out / "disagreements.jsonl", cards)
        disagreement.write_accounts(out / builder.COLLECTION_ACCOUNTS_FILE, accounts)
        return 0
    if name == "d10_readout":
        facts = d10_readout.snapshot_facts(snap, version=v)
        summary = d10_readout.summarize(d10_readout.classify_rows(records, snap), version=v,
                                        snapshot_path=out / "snapshot.json", golden_root=gold,
                                        rows=records, success_label=facts["success_label"])
        summary["meta"]["golden_root"] = "golden"
        summary["meta"]["snapshot"] = f"calibration/v{v}/snapshot.json"
        save(result, summary)
        return 0
    if name in ("sampling", "triggers"):
        path = out / judge_pairs.PAIRS_FILE
        pairs = triggers.load_judge_pairs(path) if path.exists() else None
        if name == "sampling":
            samples, summary = sampling.build_sample(snap, judge_pairs=pairs or ())
            sampling.write_sample(cal, v, samples)
            save(result, summary)
            return 0 if samples else 2
        save(result, triggers.evaluate(snap, judge_pairs=pairs))
        return 0
    if name == "calibration_verify":
        baseline = read_snapshot(cal, p["baseline"])
        frozen(gold, p["baseline"])
        gate.assert_gold_comparable(gold, v)
        path = out / "batch_asserts.json"
        payload = verify.analyze(baseline, snap, triage=labels,
                                 class_tolerance=thresholds.value("class_regression_tolerance"),
                                 batch_asserts_report=batch.load_batch_asserts(path) if path.exists() else None)
        save(result, payload)
        return int(payload["gate"] != verify.GATE_PASS)
    raise ValueError("Unknown golden operation")
