"""Durable, incomplete Hermes node snapshots shared by the worker and parent."""
from __future__ import annotations

import json
from pathlib import Path
from threading import Lock
from typing import Any

from trajectory_pipeline.common.atomic import write_text_atomic
from trajectory_pipeline.executor.archive import scan_credentials


def write_snapshot(path: Path, trace: dict[str, Any]) -> None:
    payload = json.dumps(trace, ensure_ascii=False, allow_nan=False)
    if scan_credentials(payload):
        raise ValueError("Unsafe Hermes snapshot")
    write_text_atomic(path, payload)


class NodeCheckpoint:
    def __init__(self, path: Path, trace: dict[str, Any]) -> None:
        self.path = path
        self.trace = trace
        self.failed = False
        self._lock = Lock()

    def request(self, request_id: str, messages: list[dict], tools: list[str]) -> None:
        from trajectory_pipeline.projection import message_digest

        inputs = self.trace["meta"]["inputs"]
        inputs.append(dict(request_id=request_id, tools=list(tools), length=len(messages),
                           digest=message_digest(messages)))
        self.save("request", requests=len(inputs), api_request_id=request_id)

    def save(self, event: str, message: dict | None = None, **metadata: Any) -> None:
        # Hermes treats observer exceptions as nonfatal. A failed snapshot must still
        # prevent dispatch of another browser action and acceptance of this node.
        with self._lock:
            if self.failed:
                raise RuntimeError("Hermes checkpoint unavailable")
            self.failed = True
            if message is not None:
                self.trace["messages"].append(message)
            self.trace["meta"].update(metadata, status="interrupted", last_event=event)
            write_snapshot(self.path, self.trace)
            self.failed = False


def assistant_message(message: Any) -> dict[str, Any]:
    row = {"role": "assistant", "content": message.content}
    if getattr(message, "tool_calls", None):
        row["tool_calls"] = [
            {"id": call.id, "type": "function",
             "function": {"name": call.function.name, "arguments": call.function.arguments}}
            for call in message.tool_calls
        ]
    return row
