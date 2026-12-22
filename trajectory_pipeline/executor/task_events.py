"""Ordered action receipts for one task run and its isolated Hermes workers."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from trajectory_pipeline.common.task_events import VERSION

_CURRENT: ContextVar[TaskEvents | None] = ContextVar("task_events", default=None)


def _encode(obj):
    if is_dataclass(obj):
        return asdict(obj)
    raise TypeError(type(obj).__name__)


def _dump(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, default=_encode,
                      separators=(",", ":"))


def _check(data):
    from .archive import scan_credentials

    if scan_credentials(data):
        raise ValueError("Unsafe task event")


def _now():
    return datetime.now(timezone.utc).isoformat()


class _Journal:
    def __init__(self, path, identity):
        if path.parent.is_symlink() or path.is_symlink():
            raise ValueError("Invalid event path")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch(exist_ok=False)
        self.path = path
        self.identity = identity
        self.seq = 0
        self.failed = False
        self.lock = threading.RLock()
        self.digest = hashlib.sha256()

    def append(self, event: dict) -> str:
        with self.lock:
            if self.failed:
                raise RuntimeError("Event recorder unavailable")
            # Hermes may suppress hook errors. Latch failures before dispatching another action.
            self.failed = True
            self.seq += 1
            row = {"at": _now(), "actor": "orchestrator", "decision_source": "fixed_rule",
                   "node_id": "root", **event, **self.identity, "seq": self.seq,
                   "event_id": f"e{self.seq}", "schema_version": VERSION}
            payload = _dump(row) + "\n"
            _check(payload)
            raw = payload.encode("utf-8")
            with self.path.open("ab") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            self.digest.update(raw)
            self.failed = False
            return row["event_id"]


class WorkerEvents(_Journal):
    def __init__(self, path: Path, uid: str) -> None:
        super().__init__(path, {"node_id": uid})
        self.pending = None
        self.call_id = None
        self.tool_name = None
        self.request_id = None
        self.executed = False
        self.retry_of = None
        self.last_navigation = None

    def request(self, call_id: str, name: str, args: dict) -> None:
        with self.lock:
            if self.pending or not call_id:
                self.failed = True
                raise ValueError("Overlapping or unidentified Hermes calls")
            self.pending = f"{self.identity['node_id']}.{self.seq + 1}"
            self.executed = False
            self.call_id = call_id
            self.tool_name = name
            self.append(dict(kind="action_start", action_id=self.pending, name=name, actor="hermes",
                             decision_source="agent", arguments=args, original_call_id=call_id,
                             api_request_id=self.request_id, retry_of=self.retry_of))

    def enter(self) -> None:
        if not self.pending or self.failed:
            raise RuntimeError("Missing durable tool request")
        self.executed = True
        self.note("admitted", {})

    def note(self, name: str, result: dict) -> None:
        self.append(dict(kind="observation", name=name, parent_action_id=self.pending,
                         actor="browser_tool", decision_source="tool_internal", result=result))

    def reply(self, call_id: str, status: str, content: str) -> None:
        if not self.pending or self.call_id != call_id:
            self.failed = True
            raise ValueError("Missing Hermes request")
        outcome = {}
        if isinstance(content, str) and content.lstrip().startswith("{"):
            try:
                outcome = json.loads(content)
            except json.JSONDecodeError:
                # A truncated error receipt must still close its request with the original text.
                status = "error"
        blocked = not self.executed or outcome.get("executed") is False
        self.retry_of = self.pending if outcome.get("retryable") is True else None
        self.append(dict(kind="action_end", action_id=self.pending, name=self.tool_name,
                         original_call_id=call_id,
                         status="blocked" if blocked else "failed" if status != "ok" or outcome.get("error") else "success",
                         actor="hermes", decision_source="agent", result=content))
        self.pending = None

    def invoke(self, name: str, args: dict, fn: Any, *values: Any) -> Any:
        if not self.pending or not self.executed:
            raise RuntimeError("Browser operation outside tool handler")
        action = f"{self.identity['node_id']}.{self.seq + 1}"
        data = dict(action_id=action, parent_action_id=self.pending, name=name,
                    actor="browser_tool", decision_source="tool_internal")
        if name == "navigate":
            if args.get("recovery"):
                data["retry_of"] = self.last_navigation
            self.last_navigation = action
        self.append(dict(data, kind="action_start", arguments=args))
        start = time.monotonic()
        try:
            raw = fn(*values)
            result = json.loads(raw) if isinstance(raw, str) else raw
            ok = not isinstance(result, dict) or result.get("success") is not False
            if isinstance(result, dict) and ok:
                if name == "snapshot":
                    result = {"snapshot": result.get("snapshot", "")[:8000]}
                elif name in {"console", "sample", "page"} and isinstance(result.get("result"), dict):
                    page = result["result"]
                    result = {key: page[key] for key in ("url", "page_title", "sample", "primary", "links")
                              if key in page}
        except BaseException as exc:
            self.append(dict(data, kind="action_end", status="failed", result={"error": type(exc).__name__}))
            raise
        self.append(dict(data, kind="action_end", status="success" if ok else "failed",
                         duration_ms=round((time.monotonic() - start) * 1000), result=result))
        return raw


class TaskEvents(_Journal):
    def __init__(self, root: Path, *, batch_id: str, task_id: str, run_id: str,
                 trajectory_id: str) -> None:
        if not all(re.fullmatch(r"[A-Za-z0-9_-]+", key) for key in (task_id, run_id, trajectory_id)):
            raise ValueError("Invalid task event identity")
        super().__init__(root / "events" / f"{task_id}__{run_id}.jsonl",
                         dict(batch_id=batch_id, task_id=task_id, run_id=run_id,
                              trajectory_id=trajectory_id))
        self.nodes = []
        self.phase = "root"
        self.search_count = 0
        self.dispatch_count = 0
        self.last_decision = None
        self.stop_reason = None

    def append(self, event: dict) -> str:
        name = event.get("name")
        if event["kind"] == "action_start" and name in ("search", "season_search"):
            self.search_count += 1
            self.phase = f"search_{self.search_count}"
        elif name == "select_target":
            self.dispatch_count += 1
            self.phase = f"route_{self.dispatch_count}"
        elif event["kind"] == "task_end":
            self.phase = "root"
        if name == "stop" and event["kind"] == "decision":
            self.stop_reason = event["result"]["reason"]
        if event["kind"] == "node_start":
            event["cause_event_id"] = self.last_decision
        eid = super().append({"node_id": self.phase, **event})
        if event["kind"] in ("decision", "guardrail", "node_end"):
            self.last_decision = eid
        return eid

    @contextmanager
    def capture(self, prompt: str, title: str, provenance: dict) -> Iterator[None]:
        token = _CURRENT.set(self)
        try:
            self.append(dict(kind="task_start", name="task", user_prompt=prompt, title=title,
                             provenance=provenance, decision_source="caller"))
            yield
        finally:
            _CURRENT.reset(token)

    @contextmanager
    def worker(self, job: dict, checkpoint: Path) -> Iterator[dict]:
        uid = job["trajectory_id"]
        fragment = checkpoint.with_suffix(".events.jsonl")
        if uid in self.nodes or fragment.exists() or fragment.is_symlink():
            raise ValueError("Duplicate worker identity")
        self.nodes.append(uid)
        params = {k: v for k, v in job.items() if k not in ("checkpoint", "env_block", "trajectory_id")}
        self.append(dict(kind="node_start", node_id=uid, name="dispatch", arguments=params))
        # Worker 在等待授权时暂停写入。先合并请求，再让父进程记录决定。
        merged = 0
        pending = {}
        count = 0

        def flush():
            nonlocal merged, count
            if fragment.is_symlink():
                raise ValueError("Unsafe worker fragment")
            rows = fragment.read_bytes().splitlines() if fragment.exists() else []
            if len(rows) < merged:
                raise ValueError("Worker event fragment truncated")
            for i, raw in enumerate(rows[merged:], merged + 1):
                row = json.loads(raw)
                if row["node_id"] != uid or row.pop("seq") != i or row.pop("event_id") != f"e{i}":
                    raise ValueError("Worker event sequence mismatch")
                row["local_seq"] = i
                if row["kind"] == "action_start":
                    pending[row["action_id"]] = row
                    count += row["actor"] == "hermes"
                elif row["kind"] == "action_end":
                    pending.pop(row["action_id"])
                self.append(row)
                merged = i
            return list(pending.values())

        result = {"flush": flush}
        try:
            yield result
        finally:
            try:
                trace = result.get("trace")
                if trace is None and checkpoint.is_file():
                    trace = json.loads(checkpoint.read_text("utf-8"))
                flush()
                self._close_worker(uid, trace or {}, pending, count)
            except BaseException:
                self.failed = True
                raise

    def _close_worker(self, uid, trace, pending, count):
        if trace and trace.get("trajectory_id") != uid:
            raise ValueError("Worker event identity mismatch")
        status = trace.get("meta", {}).get("status", "interrupted")
        messages = trace.get("messages") or []
        expected = sum(len(m.get("tool_calls") or []) for m in messages)
        if status == "completed" and (pending or count != expected):
            raise ValueError("Incomplete worker events")
        for action, start in reversed(pending.items()):
            self.append(dict(kind="action_end", node_id=uid, name=start["name"], action_id=action,
                             status="interrupted", result={"reason": status, "effect_unknown": True}))
        # A skipped landing may never enter visits. Keep the original conversation independently.
        self.append(dict(kind="node_end", node_id=uid, name="node_result", status=status,
                         messages=messages, tools=trace.get("tools", []),
                         inputs=trace.get("meta", {}).get("inputs", []),
                         requests=trace.get("llm_calls", []),
                         last_event=trace.get("meta", {}).get("last_event"),
                         error=trace.get("meta", {}).get("error_type")))

    def finish(self, run: dict) -> dict:
        assessments = [(v.get("hermes_trace") or {}).get("meta", {}).get("playback_assessment")
                       for v in run["visits"]]
        self.append(dict(kind="task_end", name="finalize", result={
            **({"retrieval": run["retrieval"]} if run.get("retrieval") else {}),
            "playback_assessments": [item for item in assessments if item],
            "outcomes": run["outcomes"], "ledger": run["ledger"],
            "search_blocked": run["search_blocked"], "gatekeeper_events": run["gatekeeper_events"],
            "warnings": run["warnings"], "candidate_count": len(run["candidates"]),
            "termination": self.stop_reason or "completed",
        }))
        return {**self.identity, "schema_version": VERSION, "path": "events/" + self.path.name,
                **({"flow": run["retrieval"]["flow"]} if run.get("retrieval") else {}),
                "count": self.seq, "sha256": self.digest.hexdigest(), "workers": self.nodes}


def current() -> TaskEvents | None:
    return _CURRENT.get()


def record(kind: str, name: str, **data: Any) -> None:
    if events := current():
        events.append(dict(kind=kind, name=name, **data))


@contextmanager
def action(name: str, arguments: dict, *, actor: str = "orchestrator") -> Iterator[dict]:
    result = {}
    events = current()
    if not events:
        yield result
        return
    with events.lock:
        key = f"a{events.seq + 1}"
        data = dict(name=name, action_id=key, actor=actor)
        events.append(dict(data, kind="action_start", arguments=arguments))
    start = time.monotonic()
    try:
        yield result
    except BaseException as exc:
        events.append(dict(data, kind="action_end", result={"error": type(exc).__name__},
                           duration_ms=round((time.monotonic() - start) * 1000),
                           status="interrupted" if isinstance(exc, (asyncio.CancelledError, TimeoutError)) else "failed"))
        raise
    else:
        events.append(dict(data, kind="action_end", status="success",
                           duration_ms=round((time.monotonic() - start) * 1000), **result))


def decide(perceptor: Any, question: str, obs: Any) -> Any:
    if not current():
        return perceptor.decide(question, obs)
    with action("classify" if question == "classify.search_links" else "judge",
                {"question": question, "url": obs.url, "page_title": obs.page_title,
                 "links": obs.links}, actor="perceptor") as receipt:
        calls = getattr(perceptor, "llm_calls", None)
        index = len(calls) if isinstance(calls, list) else None
        verdict = perceptor.decide(question, obs)
        evidence = verdict.to_dict()
        if index is not None:
            evidence["requests"] = [row for row in calls[index:] if row.get("caller") == "percept"]
        receipt.update(result=evidence,
                       decision_source="llm" if verdict.source in ("llm", "model") else "fixed_rule")
        return verdict
