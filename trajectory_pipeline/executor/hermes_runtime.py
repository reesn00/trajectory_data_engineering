"""Isolated Hermes runtime with bounded execution and durable node checkpoints."""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from uuid import uuid4

from trajectory_pipeline.common.task_events import RETRIEVAL, allowed_entry as _allowed
from trajectory_pipeline.executor import task_events
from trajectory_pipeline.executor.agent_env import collect_runtime_env, render_env_block
from trajectory_pipeline.executor.hermes_checkpoint import write_snapshot
from trajectory_pipeline.executor.hermes_channel import serve_worker

HERMES_REVISION = "b692dd169daf51821ea42d57d12e4f5aa5402f41"
PLUGIN_VERSION = "1.2.2"
PLUGIN_SHA256 = "6548d66e543b055819011673162eb4e3d4013459b107af22d0b0cc32127e434e"


def _validate_installation(repository, plugin):
    try:
        revision = subprocess.run(
            ["git", "-C", str(repository), "rev-parse", "HEAD"], capture_output=True,
            timeout=10, check=True, text=True,
        ).stdout.strip()
        digest = hashlib.sha256()
        for path in sorted([*plugin.glob("*.py"), plugin / "plugin.yaml"]):
            digest.update(path.name.encode() + b"\0" + path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError("Hermes installation unavailable") from exc
    if revision != HERMES_REVISION or digest.hexdigest() != PLUGIN_SHA256:
        raise ValueError("Hermes or Camofox plugin version mismatch")


def usage_summary(calls: list[dict], rates: tuple[float, float] | None = None) -> dict:
    data = {"requests": len(calls)}
    for name in ("prompt_tokens", "completion_tokens", "latency_ms"):
        values = [call.get(name) for call in calls]
        data[name] = sum(values) if all(type(v) is int and v >= 0 for v in values) else None
    cost = None
    if rates and data["prompt_tokens"] is not None and data["completion_tokens"] is not None:
        cost = (data["prompt_tokens"] * rates[0] + data["completion_tokens"] * rates[1]) / 1e6
    return {**data, "estimated_usd": cost}


@dataclass
class HermesRuntime:
    python: Path
    repository: Path
    plugin: Path
    model: str
    allowed_hosts: frozenset[str]
    recovery_dir: Path | None = None
    rates: tuple[float, float] | None = None
    failure_limit: int = 3
    workers: int = 1
    _failures: int = field(default=0, init=False)
    _pending: set[str] = field(default_factory=set, init=False, repr=False)
    _slots: asyncio.BoundedSemaphore = field(init=False, repr=False)

    def __post_init__(self) -> None:
        for path in (self.python, self.repository / "run_agent.py", self.plugin / "plugin.yaml"):
            if not path.is_file():
                raise ValueError("Missing Hermes runtime file")
        if (not self.allowed_hosts or not self.model.strip() or ";" in self.model
                or any(not re.fullmatch(r"[a-z0-9._-]+", host) for host in self.allowed_hosts)
                or type(self.workers) is not int or not 1 <= self.workers <= 4
                or self.failure_limit <= 0):
            raise ValueError("Invalid Hermes configuration")
        if self.rates is not None and (len(self.rates) != 2 or any(
                not math.isfinite(rate) or rate < 0 for rate in self.rates)):
            raise ValueError("Invalid token prices")
        self._slots = asyncio.BoundedSemaphore(self.workers)
        _validate_installation(self.repository, self.plugin)

    @property
    def circuit_open(self) -> bool:
        return self._failures >= self.failure_limit

    async def run(self, job: dict[str, Any]) -> dict[str, Any]:
        retrieval = job.get("node") == "retrieval"
        if retrieval:
            job = dict(job)
            handler = job.pop("_handler")
            if not task_events.current() or "url" in job:
                raise ValueError("Retrieval requires a task journal and no preselected URL")
        elif not _allowed(job["url"], self.allowed_hosts):
            raise ValueError("入口超出授权范围")
        node = job.get("node", "aggregator")
        seconds = float(job.get("seconds", 90))
        if (node not in ("player", "aggregator", "retrieval") or job.get("probe")
                or not math.isfinite(seconds) or seconds <= 0):
            raise ValueError("Invalid Hermes job")
        wait_s = float(job.get("wait_s", 180))
        if not math.isfinite(wait_s) or wait_s < 0:
            raise ValueError("Invalid Hermes wait budget")
        async with self._slots:
            if self.circuit_open:
                raise RuntimeError("Hermes circuit open")
            with TemporaryDirectory(prefix="tp-progress-") as tmp:
                folder = self.recovery_dir or Path(tmp)
                if folder.is_symlink():
                    raise ValueError("Invalid Hermes recovery directory")
                uid = uuid4().hex
                path = folder.resolve() / (uid + ".json")
                request = dict(job, node=node, trajectory_id=uid, checkpoint=str(path))
                if not retrieval:
                    request["env_block"] = render_env_block(collect_runtime_env())
                if events := task_events.current():
                    with events.worker(request, path) as result:
                        request["event_path"] = str(path.with_suffix(".events.jsonl"))
                        if retrieval:
                            async def respond(call, name, payload):
                                pending, = result["flush"]()
                                if (pending["name"] != name or pending.get("original_call_id") != call
                                        or pending["actor"] != "hermes"):
                                    raise ValueError("Unbound controller request")
                                return await handler(uid, pending, payload)

                            request["_handler"] = respond
                        result["trace"] = await self._run_node(request, path, seconds)
                        return result["trace"]
                return await self._run_node(request, path, seconds)

    async def _run_node(self, job, path, seconds):
        started = time.monotonic()
        uid = job["trajectory_id"]
        trace = {
            "trajectory_id": uid, "task_id": job["task_id"], "title": job["title"],
            "tool_surface": "hermes-player-1" if job["node"] == "player" else "hermes-aggregator-1",
            "meta": {"model": self.model, "status": "interrupted", "last_event": "starting"},
            "messages": [], "tools": [], "llm_calls": [],
        }
        if job["node"] == "retrieval":
            trace["tool_surface"] = RETRIEVAL
        trace["meta"]["entry_url"] = job.get("url")
        write_snapshot(path, trace)
        try:
            # Leave time for the parent to archive the partial trace before the site deadline.
            async with asyncio.timeout(seconds - min(1.0, seconds * 0.05)):
                # Worker startup consumes part of the same site deadline.
                result = await self._execute(dict(job, deadline=started + seconds))
            if (not isinstance(result, dict) or result.get("trajectory_id") != uid
                    or result.get("task_id") != job["task_id"] or result.get("title") != job["title"]
                    or result.get("tool_surface") != trace["tool_surface"]
                    or not isinstance(result.get("meta"), dict)
                    or not isinstance(result.get("llm_calls"), list)):
                raise ValueError("Invalid Hermes result")
        except (OSError, RuntimeError, ValueError) as exc:
            self._failures += 1
            if path.is_file():
                trace = json.loads(path.read_text(encoding="utf-8"))
            status = "timeout" if isinstance(exc, TimeoutError) else "worker_failed"
            trace["meta"].update(status=status, error_type=type(exc).__name__)
        else:
            trace = result
            trace["meta"]["status"] = "completed"
            # A late success from another slot must not reopen a tripped batch.
            if not self.circuit_open:
                self._failures = 0
        trace["meta"].update(
            entry_url=job.get("url", trace["meta"].get("entry_url")),
            elapsed_ms=round((time.monotonic() - started) * 1000),
            usage=usage_summary(trace["llm_calls"], self.rates),
            hermes_revision=HERMES_REVISION, plugin_version=PLUGIN_VERSION,
        )
        write_snapshot(path, trace)
        if self.recovery_dir:
            self._pending.add(uid)
        return trace

    def committed(self, record: Any) -> None:
        if self.recovery_dir is None or self.recovery_dir.is_symlink():
            return
        manifest = getattr(record, "event_manifest", None) or {}
        ids = set(manifest.get("workers", []))
        for node in (*record.intermediates, *record.visits):
            trace = getattr(node, "hermes_trace", None) or {}
            ids.add(trace.get("trajectory_id", ""))
        for uid in ids:
            if uid in self._pending:
                (self.recovery_dir / (uid + ".json")).unlink(missing_ok=True)
                (self.recovery_dir / (uid + ".events.jsonl")).unlink(missing_ok=True)
                self._pending.remove(uid)

    async def preflight(self, *, aggregator: bool) -> None:
        for node in (("player", "aggregator") if aggregator else ("player",)):
            result = await asyncio.wait_for(self._execute({"node": node, "probe": True}), 60)
            if result != {"ready": node}:
                raise RuntimeError("Hermes 工具预检失败")

    async def _execute(self, job):
        job = dict(job)
        handler = job.pop("_handler", None)
        with TemporaryDirectory(prefix="tp-hermes-") as tmp:
            home = Path(tmp)
            (home / "SOUL.md").write_text(
                "你是智能助手。回答直接，详略随任务调整。省去客套、复述和重复的过程说明。"
                "依据证据给出结论，明确说明不确定之处。完成任务后简述结果、验证情况及待办项。",
                encoding="utf-8",
            )
            reader = home / "plugins" / "p1reader"
            reader.mkdir(parents=True)
            shutil.copytree(self.plugin, reader.parent / "camofox")
            tool = "player_step" if job.get("node") == "player" else "read_aggregator"
            if job.get("node") == "retrieval":
                from trajectory_pipeline.executor.retrieval_worker import TOOLS
                tool = ", ".join(TOOLS)
            (reader / "__init__.py").write_text("from _hermes_worker import _register as register\n")
            (reader / "plugin.yaml").write_text(
                "name: p1reader\nkind: standalone\nversion: 1.0.0\n"
                f"provides_tools: [{tool}]\n"
                "provides_hooks: [pre_api_request, post_api_request, pre_tool_call, post_tool_call]\n"
            )
            (home / "config.yaml").write_text(
                "plugins:\n  enabled: [camofox, p1reader]\nbrowser:\n  provider: camofox\n"
                "tools:\n  tool_search:\n    enabled: 'off'\n"
            )
            env = {k: v for k, v in os.environ.items() if not k.startswith(
                ("HERMES_", "CAMOFOX_", "TRAJECTORY_")
            )}
            for key in ("TRAJECTORY_LLM_BASE_URL", "TRAJECTORY_LLM_API_KEY", "CAMOFOX_API_KEY"):
                if key in os.environ:
                    env[key] = os.environ[key]
            env.update(
                HERMES_HOME=tmp, PYTHONUTF8="1",
                PYTHONPATH=os.pathsep.join((
                    str(self.repository.resolve()), str(Path(__file__).parents[2]),
                    str(Path(__file__).parent),
                )),
                CAMOFOX_URL=os.getenv("CAMOFOX_BASE_URL") or "http://127.0.0.1:9377",
            )
            for attempt in range(2):
                try:
                    proc = await asyncio.create_subprocess_exec(
                        str(self.python.absolute()), "-B", "-c",
                        "from _hermes_worker import _serve; _serve()",
                        cwd=tmp, env=env, stdin=asyncio.subprocess.PIPE,
                        stdout=asyncio.subprocess.PIPE if handler else asyncio.subprocess.DEVNULL,
                        stderr=asyncio.subprocess.DEVNULL, limit=4194304,
                    )
                    break
                except (BlockingIOError, InterruptedError):
                    if attempt:
                        raise
                    await asyncio.sleep(0.1)
            try:
                payload = dict(job, model=self.model, hosts=sorted(self.allowed_hosts))
                if handler:
                    await serve_worker(proc, payload, handler)
                else:
                    await proc.communicate(json.dumps(payload).encode())
            finally:
                if proc.returncode is None:
                    try:
                        proc.kill()
                    except ProcessLookupError:
                        # The process can exit between the returncode check and kill.
                        pass
                    await proc.wait()
            if proc.returncode:
                failure = home / "failure.txt"
                cause = failure.read_text() if failure.exists() else str(proc.returncode)
                raise RuntimeError(f"Hermes Worker 失败 ({cause})")
            return json.loads((home / "result.json").read_text(encoding="utf8"))
