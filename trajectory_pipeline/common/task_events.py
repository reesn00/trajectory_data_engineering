"""Shared task event file contract."""
import hashlib
import json
import re
from pathlib import Path

VERSION = "task-event.v1"


def read_events(root: Path, run: dict) -> list[dict]:
    """Load a run-bound, ordered and sealed action journal."""
    manifest = run.get("event_manifest")
    if not manifest or manifest.get("schema_version") != VERSION:
        raise ValueError("Missing task event manifest")
    key = {k: run[k] for k in ("batch_id", "task_id", "run_id")}
    key["trajectory_id"] = manifest["trajectory_id"]
    if any(not re.fullmatch(r"[A-Za-z0-9_-]+", key[k]) for k in ("task_id", "run_id", "trajectory_id")):
        raise ValueError("Invalid task event identity")
    path = root / "events" / f"{key['task_id']}__{key['run_id']}.jsonl"
    if (path.is_symlink() or path.parent.is_symlink() or manifest["path"] != "events/" + path.name
            or any(manifest[k] != v for k, v in key.items())):
        raise ValueError("Task event path or identity mismatch")
    raw = path.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    if (hashlib.sha256(raw).hexdigest() != manifest["sha256"] or len(rows) != manifest["count"]
            or not rows or rows[0]["kind"] != "task_start" or rows[-1]["kind"] != "task_end"):
        raise ValueError("Incomplete task event stream")
    positions = {}
    for i, row in enumerate(rows, 1):
        if (row["schema_version"] != VERSION or row["seq"] != i or row["event_id"] != f"e{i}"
                or any(row[k] != v for k, v in key.items())):
            raise ValueError("Task event identity or order mismatch")
        if row["actor"] in ("hermes", "browser_tool"):
            uid = row["node_id"]
            positions[uid] = positions.get(uid, 0) + 1
            if row.get("local_seq") != positions[uid]:
                raise ValueError("Worker event gap")
    return rows
