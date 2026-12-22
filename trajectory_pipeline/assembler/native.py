"""Export training and evaluation views from the same validated Hermes records."""
import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from trajectory_pipeline.assembler.task_trajectory import task_record, task_view
from trajectory_pipeline.common.atomic import write_json_atomic, write_text_atomic
from trajectory_pipeline.common.runtime_env import collect_runtime_env
from trajectory_pipeline.native_traces import check_credentials, project_run, rejection
from trajectory_pipeline.sample_gate import has_native


def _audit_views(reference):
    if reference is None:
        return {}
    records = reference / "records.jsonl"
    if reference.is_symlink() or records.is_symlink() or not records.is_file():
        return {}
    snapshots = {}
    with records.open(encoding="utf-8") as stream:
        for line in stream:
            try:
                task = json.loads(line)
            except ValueError:
                # 损坏的参考档仍由调用方按字节比对报错，不能用于选择旧版格式。
                return {}
            if (isinstance(task, dict) and task.get("schema_version") == "task-trajectory.v2"
                    and isinstance(task.get("trajectory_id"), str)):
                snapshots[task["trajectory_id"]] = (task.get("view_version"), task.get("synthesis_env"))
    return snapshots


def export_native(paths: list[Path], folder: Path, *,
                  audit_reference: Path | None = None) -> tuple[tuple[Path, ...], dict[str, int]]:
    """Export task and training records, preserving historical view versions during audit."""
    snapshots = _audit_views(audit_reference)
    environment = None
    records, training, preview, rows = [], [], [], []
    tasks, supervision = [], []
    seen = set()
    runs = 0
    for path in paths:
        run = json.loads(path.read_text(encoding="utf-8"))
        if not has_native(run):
            continue
        runs += 1
        task = task_record(path, run)
        if task["trajectory_id"] in snapshots:
            version, archived_env = snapshots[task["trajectory_id"]]
            if version is None:
                task.pop("view_version", None)
            elif archived_env is not None:
                task["synthesis_env"] = archived_env
        elif "view_version" in task:
            # 批内只读一次时钟。审计必须重用首轮合成快照，否则同一份归档会产生不同字节。
            if environment is None:
                environment = collect_runtime_env()
            task["synthesis_env"] = environment
        if task["trajectory_id"].casefold() in seen:
            raise ValueError("Duplicate task trajectory_id")
        seen.add(task["trajectory_id"].casefold())
        tasks.append(task)
        view = task_view(task)
        task.update(openai=view["openai"], meta=view["meta"])
        for record in project_run(run, path.name):
            ctx = record["meta"]["execution"]
            tid = record.get("trajectory_id")
            if not isinstance(tid, str):
                tid = None
            if tid and tid.casefold() in seen:
                raise ValueError("Duplicate Hermes trajectory_id")
            if tid:
                seen.add(tid.casefold())
            reason = rejection(record)
            row = {key: ctx[key] for key in ("source", "task_id", "run_id", "role", "index")}
            row.update(trajectory_id=tid, rejection=reason)
            records.append(record)
            if not reason:
                target = preview if ctx["fixture"] else training
                target.append({k: record[k] for k in ("tools", "messages")})
                if target is training:
                    supervision.append(_supervision(record, len(training)))
                row.update(dataset="preview" if ctx["fixture"] else "training", line=len(target))
            rows.append(row)
    metrics = dict(runs=runs, nodes=len(rows), training=len(training), preview=len(preview),
                   rejected=sum(bool(row["rejection"]) for row in rows))
    if not runs and not (folder / "quality.json").exists():
        return (), metrics
    datasets = {"nodes": records, "training": training, "preview": preview,
                "records": tasks, "supervision": supervision}
    payloads = {name: "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in data)
                for name, data in datasets.items()}
    for payload in payloads.values():
        check_credentials(payload)
    folder.mkdir(parents=True, exist_ok=True)
    files = [write_text_atomic(folder / f"{name}.jsonl", data) for name, data in payloads.items()]
    files.append(write_json_atomic(folder / "quality.json", {"metrics": metrics, "nodes": rows}))
    return tuple(files), metrics


def _supervision(record, line):
    ctx = record["meta"]["execution"]
    return dict(line=line, node_trace_id=record["trajectory_id"], trajectory_id=ctx["task_trajectory_id"],
                assistant_indices=[i for i, msg in enumerate(record["messages"]) if msg["role"] == "assistant"])


def training_records(folder: Path) -> Iterator[dict[str, Any]]:
    """Yield the native records referenced by the verified training selection."""
    quality = json.loads((folder / "quality.json").read_text("utf-8"))
    seen = set()
    line = 0
    with (
        (folder / "nodes.jsonl").open(encoding="utf-8") as records,
        (folder / "supervision.jsonl").open(encoding="utf-8") as supervision,
        (folder / "training.jsonl").open(encoding="utf-8") as training,
    ):
        for row, raw in zip(quality["nodes"], records, strict=True):
            record = json.loads(raw)
            ctx = record["meta"]["execution"]
            trajectory_id = record.get("trajectory_id")
            if (row["trajectory_id"] != trajectory_id
                    or any(row[key] != ctx[key] for key in (
                        "task_id", "run_id", "source", "role", "index",
                    ))):
                raise ValueError("Native record does not match its quality row")
            if row["rejection"] is not None or row.get("dataset") != "training":
                continue
            if (ctx["fixture"] or not isinstance(trajectory_id, str)
                    or not re.fullmatch(r"[A-Za-z0-9_-]+", trajectory_id)
                    or trajectory_id.casefold() in seen):
                raise ValueError("Invalid or duplicate Hermes training node")
            seen.add(trajectory_id.casefold())
            line += 1
            payload = {key: record[key] for key in ("messages", "tools")}
            if (row["line"] != line or json.loads(next(training, "null")) != payload
                    or json.loads(next(supervision, "null")) != _supervision(record, line)
                    or rejection(record)):
                raise ValueError("Native record does not match its training row")
            yield record
        if (next(training, None) is not None or next(supervision, None) is not None
                or quality["metrics"]["training"] != line):
            raise ValueError("Incomplete Hermes training selection")
