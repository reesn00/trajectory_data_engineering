"""Export training and evaluation views from the same validated Hermes records."""
import json
from pathlib import Path

from trajectory_pipeline.common.atomic import write_json_atomic, write_text_atomic
from trajectory_pipeline.native_traces import check_credentials, project_run, rejection
from trajectory_pipeline.sample_gate import has_native


def export_native(paths: list[Path], folder: Path) -> tuple[tuple[Path, ...], dict[str, int]]:
    records, training, preview, rows = [], [], [], []
    seen = set()
    runs = 0
    for path in paths:
        run = json.loads(path.read_text(encoding="utf-8"))
        if not has_native(run):
            continue
        runs += 1
        for record in project_run(run, path.name):
            ctx = record["meta"]["execution"]
            tid = record.get("trajectory_id")
            if not isinstance(tid, str):
                tid = None
            if tid and tid in seen:
                raise ValueError("Duplicate Hermes trajectory_id")
            if tid:
                seen.add(tid)
            reason = rejection(record)
            row = {key: ctx[key] for key in ("source", "task_id", "run_id", "role", "index")}
            row.update(trajectory_id=tid, rejection=reason)
            records.append(record)
            if not reason:
                target = preview if ctx["fixture"] else training
                target.append({k: record[k] for k in ("tools", "messages")})
                row.update(dataset="preview" if ctx["fixture"] else "training", line=len(target))
            rows.append(row)
    metrics = dict(runs=runs, nodes=len(rows), training=len(training), preview=len(preview),
                   rejected=sum(bool(row["rejection"]) for row in rows))
    if not runs and not (folder / "quality.json").exists():
        return (), metrics
    payloads = {name: "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n"
                              for r in data)
                for name, data in (("records", records), ("training", training), ("preview", preview))}
    check_credentials(payloads["records"])
    folder.mkdir(parents=True, exist_ok=True)
    files = [write_text_atomic(folder / f"{name}.jsonl", data) for name, data in payloads.items()]
    files.append(write_json_atomic(folder / "quality.json", {"metrics": metrics, "nodes": rows}))
    return tuple(files), metrics
