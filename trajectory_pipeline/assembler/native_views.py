"""Derive all delivery views from task runs independently of training admission."""
import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from trajectory_pipeline.assembler.native import training_records
from trajectory_pipeline.assembler.task_trajectory import task_view
from trajectory_pipeline.common.task_events import RETRIEVAL
from trajectory_pipeline.native_traces import check_credentials


def task_views(folder: Path) -> Iterator[dict[str, Any]]:
    """Validate training provenance and yield the non-fixture task views."""
    selected = {node["trajectory_id"]: node for node in training_records(folder)}
    seen = set()
    with (folder / "records.jsonl").open(encoding="utf-8") as records:
        for line in records:
            task = json.loads(line)
            tid = task["trajectory_id"]
            if not re.fullmatch(r"[A-Za-z0-9_-]+", tid) or tid.casefold() in seen:
                raise ValueError("Invalid or duplicate task trajectory")
            seen.add(tid.casefold())
            for event in task["events"]:
                if event["kind"] != "node_end" or event["node_id"] not in selected:
                    continue
                node = selected.pop(event["node_id"])
                if node["tool_surface"] != RETRIEVAL and not re.search(
                        r"(?:^|\n)运行环境：\n- 系统：[^\n]+\n- 平台：[^\n]+"
                        r"\n- 终端：[^\n]+\n- 时间：[^\n]+", node["messages"][0]["content"]):
                    raise ValueError("Missing Hermes runtime environment")
                if (node["meta"]["execution"]["task_trajectory_id"] != tid
                        or event["messages"] != node["messages"] or event["tools"] != node["tools"]):
                    raise ValueError("Training row outside worker context")
            view = task_view(task)
            if task["openai"] != view["openai"] or task["meta"] != view["meta"]:
                raise ValueError("Task OpenAI projection changed")
            if not task["fixture"]:
                yield view
    quality = json.loads((folder / "quality.json").read_text("utf-8"))
    if selected or len(seen) != quality["metrics"]["runs"]:
        raise ValueError("Incomplete task or training coverage")


def render_native_views(folder: Path) -> dict[str, Any]:
    """Emit the same task projection for P3 and T."""
    views = {}
    for view in task_views(folder):
        tid = view["trajectory_id"]
        openai = view["openai"]
        views[f"views/{tid}_messages.json"] = view["messages"]
        views[f"views/{tid}_openai.json"] = {"sample_id": tid, "messages": openai["messages"],
                                            "tools": openai["tools"]}
        if "previous_sessions" in openai:
            views[f"views/{tid}_openai.json"]["previous_sessions"] = openai["previous_sessions"]
        views[f"views/{tid}_meta.json"] = view["meta"]
        views[f"task_views/{tid}.json"] = view
        check_credentials(json.dumps(view, ensure_ascii=False, allow_nan=False))
    return views
