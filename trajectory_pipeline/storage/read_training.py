"""Read and cross-check native training rows against their node and task IDs."""
import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from trajectory_pipeline.common.action_summaries import CURRENT, VERSION, restore
from trajectory_pipeline.projection import restore_search_session


def supervision_row(record: dict[str, Any], line: int, sample: dict[str, Any],
                    projection: dict[str, Any] | None = None, notes: dict | None = None) -> dict[str, Any]:
    ctx = record["meta"]["execution"]
    return dict(line=line, node_trace_id=record["trajectory_id"], trajectory_id=ctx["task_trajectory_id"],
                **({"search_projection": projection} if projection else {}),
                **({"action_summaries": notes} if notes else {}),
                assistant_indices=[i for i, msg in enumerate(sample["messages"]) if msg["role"] == "assistant"])


def training_rows(folder: Path) -> Iterator[tuple[dict[str, Any], dict[str, Any]]]:
    """Yield each verified node alongside its original training.jsonl object."""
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
            sample = json.loads(next(training, "null"))
            labels = json.loads(next(supervision, "null"))
            if not isinstance(sample, dict) or set(sample) != set(payload) or not isinstance(labels, dict):
                raise ValueError("Invalid training row")
            info = labels.get("search_projection")
            notes = labels.get("action_summaries")
            restored = sample
            version = row.get("training_version")
            if version == VERSION:
                if not info or not isinstance(notes, dict):
                    raise ValueError("Missing training action summaries")
                restored = restore(sample, trajectory_id, notes)
            elif version == CURRENT:
                if notes is not None:
                    raise ValueError("Unexpected training action summaries")
            elif notes is not None or "training_version" in row:
                raise ValueError("Unknown training version")
            if info:
                session = dict(restored, session_id=trajectory_id, status="completed", inputs=record["meta"]["inputs"])
                original = restore_search_session(session, info)
                restored = {key: original[key] for key in payload}
            if (row["line"] != line or restored != payload
                    or labels != supervision_row(record, line, sample, info, notes)):
                raise ValueError("Native record does not match its training row")
            yield record, sample
        if (next(training, None) is not None or next(supervision, None) is not None
                or quality["metrics"]["training"] != line):
            raise ValueError("Incomplete Hermes training selection")
