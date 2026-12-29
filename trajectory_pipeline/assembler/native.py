"""Export training and evaluation views from the same validated Hermes records."""
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from trajectory_pipeline.assembler.search_projection import project_search
from trajectory_pipeline.assembler.task_trajectory import task_record, task_view
from trajectory_pipeline.common.action_summaries import CURRENT, VERSION, enrich
from trajectory_pipeline.common.atomic import write_json_atomic, write_text_atomic
from trajectory_pipeline.common.runtime_env import collect_runtime_env
from trajectory_pipeline.native_traces import check_credentials, project_run, rejection
from trajectory_pipeline.projection import BROWSER_DISCOVERY_VERSION
from trajectory_pipeline.sample_gate import has_native
from trajectory_pipeline.storage.read_training import supervision_row, training_rows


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
                snapshots[task["trajectory_id"]] = (task.get("view_version"), task.get("synthesis_env"),
                                                   task.get("training_version"), task.get("browser_discovery_version"))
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
            version, archived_env, training_version, discovery = snapshots[task["trajectory_id"]]
            if training_version not in (None, "search.v1", VERSION, CURRENT):
                raise ValueError("Unknown retrieval training version")
            if training_version:
                task["training_version"] = training_version
            if discovery is not None:
                task["browser_discovery_version"] = discovery
            if version is None:
                task.pop("view_version", None)
            elif archived_env is not None:
                task["synthesis_env"] = archived_env
        elif "view_version" in task:
            task["training_version"] = CURRENT
            if run.get("executor_mode") == "agent" and run.get("driver") == "camofox" and not task["fixture"]:
                task["browser_discovery_version"] = BROWSER_DISCOVERY_VERSION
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
        projected, provenance = {}, {}
        if task.get("training_version") in ("search.v1", VERSION, CURRENT) and not task["fixture"]:
            sessions = [
                dict(session_id=e["node_id"], messages=e["messages"], tools=e["tools"],
                     status=e["status"], inputs=e["inputs"])
                for e in task["events"] if e["kind"] == "node_end"
            ]
            expanded, provenance = project_search(
                task["events"], sessions, training=True, discovery_version=task.get("browser_discovery_version"),
            )
            projected = {session["session_id"]: session for session in expanded}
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
                source = projected[tid] if projected else record
                sample = {k: source[k] for k in ("tools", "messages")}
                notes = None
                if target is training and task.get("training_version") == VERSION:
                    sample, notes = enrich(sample, tid)
                    row["training_version"] = VERSION
                elif target is training and task.get("training_version") == CURRENT:
                    row["training_version"] = CURRENT
                target.append(sample)
                if target is training:
                    info = provenance.get(tid)
                    if projected and (not info or not any(
                        call["name"] == "search" for call in info["calls"].values()
                    )):
                        raise ValueError("Missing training search events")
                    supervision.append(supervision_row(record, len(training), sample, info, notes))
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


def training_records(folder: Path) -> Iterator[dict[str, Any]]:
    """Yield the native records referenced by the verified training selection."""
    for record, _ in training_rows(folder):
        if rejection(record):
            raise ValueError("Native record does not match its training row")
        yield record
