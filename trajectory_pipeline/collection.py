"""Batch-scoped client assembly and resumable collection, independent of the CLI."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import uuid
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Callable

from .assembler.contracts import output_contract
from .collection_clients import make_rationale_writer
from .common.atomic import write_json_atomic
from .common.task_events import RETRIEVAL, VERSION as EVENT_VERSION, read_events
from .executor.archive import P1Archive, scan_credentials
from .executor.batch import execute_batch, planned_task
from .executor.browser.camofox_session import CamofoxSession
from .executor.browser.driver_factory import make_driver
from .executor.browser.mcp_client import McpClient
from .executor.hermes_runtime import HERMES_REVISION, PLUGIN_SHA256, HermesRuntime
from .executor.orchestrator import Orchestrator, RunConfig
from .executor.plan import LoadedPlan
from .executor.review_queue import auto_queue_path, dispatch_l6
from .executor.steps.search import DEFAULT_ENGINE
from .llm.client import CircuitBreaker, LLMClient, LLMConfig, probe
from .perception.factory import build_perceptor
from .storage.manifest import ArtifactManifest, TaskCheckpoint, TaskState


class CapabilityError(RuntimeError):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


def _models(params):
    if params["llm_profile"] not in ("agent", "default"):
        raise ValueError("Unknown collection profile")
    return (LLMConfig.from_env(),)


def _hosts(params):
    hosts = params.get("hermes_target_hosts")
    if hosts is None:
        hosts = os.getenv("TRAJECTORY_HERMES_TARGET_HOSTS", "").split(",")
    normalized = frozenset(host.strip().lower() for host in hosts)
    if not normalized or "" in normalized:
        raise CapabilityError("hermes_hosts_required")
    return normalized


def _runtime_identity(params):
    engine = {"engine": params["engine"]} if params.get("engine") else {}
    if params["executor_mode"] == "scripted":
        return {"runtime": "scripted", **engine}
    return {"runtime": "hermes", "event_schema": EVENT_VERSION, "hosts": sorted(_hosts(params)),
            "direct_flow": RETRIEVAL, **engine,
            **({"workers": params["workers"]} if params.get("workers", 1) != 1 else {}),
            "revision": HERMES_REVISION, "plugin_sha256": PLUGIN_SHA256,
            "usd_per_million": params.get("hermes_usd_per_million"),
            "discovery_path": params.get("discovery_path", "direct")}


def _target_runtime(params, main):
    if params["executor_mode"] == "scripted" and params.get("hermes_target_hosts") is None:
        return None
    if params["executor_mode"] != "agent" or params["driver"] != "camofox":
        raise CapabilityError("hermes_requires_camofox_agent")
    hosts = _hosts(params)
    try:
        prices = params.get("hermes_usd_per_million")
        return HermesRuntime(
            rates=(prices["input"], prices["output"]) if prices else None,
            python=Path(os.environ["TRAJECTORY_HERMES_PYTHON"]),
            repository=Path(os.environ["TRAJECTORY_HERMES_REPO"]),
            plugin=Path(os.environ["TRAJECTORY_HERMES_CAMOFOX_PLUGIN"]),
            model=main.model, allowed_hosts=hosts, workers=params.get("workers", 1),
        )
    except (KeyError, ValueError) as exc:
        raise CapabilityError("hermes_unavailable") from exc


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _model_identity(models):
    return _digest([{k: v for k, v in asdict(m).items() if k != "api_key"}
                    for m in models if m is not None])


@asynccontextmanager
async def _driver(kind, shared=None):
    if shared is not None:
        yield shared
    elif kind == "camofox":
        async with await CamofoxSession.launch() as session:
            yield make_driver(kind=kind, camofox_session=session)
    elif kind == "obscura":
        async with McpClient.from_env() as client:
            yield make_driver(client, kind=kind)
    else:
        raise ValueError("Unknown driver")


async def preflight(root, params):
    try:
        models = _models(params)
        for model in models:
            if model is None:
                continue
            response = await asyncio.to_thread(probe, model)
            if not any(item.get("id") == model.model for item in response["data"]):
                raise ValueError("Requested model unavailable")
    except Exception as exc:
        raise CapabilityError("model_unavailable") from exc
    target = _target_runtime(params, models[0])
    if target:
        try:
            await target.preflight(aggregator=params.get("discovery_path") == "aggregator")
        except (OSError, RuntimeError, ValueError, TimeoutError) as exc:
            raise CapabilityError("hermes_unavailable") from exc
    try:
        async with _driver(params["driver"]):
            pass
    except Exception as exc:
        raise CapabilityError("driver_unavailable") from exc
    state = root / "orchestration" / "collection.json"
    if state.is_symlink():
        raise ValueError("Invalid journal path")
    if state.exists():
        identity = json.loads(state.read_text("utf-8"))["identity"]
        if identity["models"] != _model_identity(models):
            raise CapabilityError("model_changed")
        if identity.get("execution") != _runtime_identity(params):
            raise CapabilityError("runtime_changed")


@asynccontextmanager
async def _runtime(params, main, *, target=None):
    target = target or _target_runtime(params, main)
    breaker = CircuitBreaker(main.circuit_breaker_threshold)
    cfg = RunConfig(**params["budget"], executor_mode=params["executor_mode"],
                    engine=params.get("engine") or DEFAULT_ENGINE,
                    hermes_retrieval=target is not None,
                    discovery_path=params.get("discovery_path", "direct"),
                    max_per_host=1, stop_after_success=1)
    async with AsyncExitStack() as stack:
        writer, _ = make_rationale_writer(breaker, config=main)
        if writer is None:
            raise CapabilityError("model_unavailable")
        stack.callback(writer.close)
        kind = params["driver"]
        shared = await stack.enter_async_context(_driver(kind)) if kind == "obscura" else None
        observer = LLMClient(main, breaker=breaker)
        stack.callback(observer.close)

        def orchestrator(driver, title):
            perceptor = build_perceptor(mode=params["perceptor"], target_title=title,
                                        client=observer, breaker=breaker)
            return Orchestrator(driver, perceptor, cfg, rationale_writer=writer,
                                hermes_target=target,
                                hermes_pilot=target if cfg.discovery_path == "aggregator" else None)

        yield dict(open_driver=lambda: _driver(kind, shared), make_orchestrator=orchestrator,
                   breaker=breaker)


@dataclass
class CollectionReport:
    total: int
    skipped: int
    worksheet: Path
    paths: list[Path] = field(default_factory=list)
    failed: int = 0
    untrusted: bool = False
    uncertain: bool = False
    quota_exhausted: bool = False
    circuit_open: bool = False
    attempted: int = 0
    reused: int = 0
    peak_active: int = 0


def _save(path, payload):
    if path.is_symlink() or scan_credentials(json.dumps(payload, ensure_ascii=False)):
        raise ValueError("Unsafe collection state")
    write_json_atomic(path, payload)


def _manifest(root, path, batch_id):
    return ArtifactManifest.capture(root, [path.absolute()], batch_id=batch_id,
                                    kind="p1_set", schema_version="1")


def _pool_fingerprint(archive, batch_id):
    path = archive.negative_pool_path
    if path.is_symlink():
        raise ValueError("Invalid pool path")
    if not path.exists():
        return None
    return ArtifactManifest.capture(archive.root, [path.absolute()], batch_id=batch_id,
                                    kind="negative_pool", schema_version="1").fingerprint


def _verify_events(root, path, row):
    run = json.loads(path.read_text("utf-8"))
    read_events(root, run)
    if row["trajectory_id"] != run["event_manifest"]["trajectory_id"]:
        raise ValueError("Event journal identity mismatch")


def pool_matches_commit(root, batch_id, files):
    """Compare the actual write snapshot without recomputing historical membership."""
    journal = json.loads((root / "orchestration/collection.json").read_text("utf-8"))
    tasks = list(journal["tasks"].values())
    if (journal["identity"]["batch_id"] != batch_id
            or journal["pool"] != _pool_fingerprint(P1Archive(root), batch_id)
            or len(tasks) != len(files) or {t["path"] for t in tasks} != set(files)):
        return False
    for task in tasks:
        if task.get("trajectory_id"):
            try:
                _verify_events(root, root / task["path"], task)
            except (OSError, KeyError, TypeError, ValueError):
                return False
        receipt = re.fullmatch(r"eligible=(\d+),added=(\d+)", task.get("receipt") or "")
        if (task["state"] != TaskState.COMPLETE.value or not receipt
                or int(receipt[2]) > int(receipt[1])
                or not task["path"].endswith(f"__{task['run_id']}.json")
                or _manifest(root, root / task["path"], batch_id).fingerprint != task.get("fingerprint")):
            return False
    return True


async def collect(root: Path, plan: LoadedPlan, fingerprint: str, params: dict,
                  checkpoint: Callable, *, recovering: bool, previous: dict | None = None) -> CollectionReport:
    """Persist intent before launch and commit only after the archive writer returns."""
    workers = params.get("workers", 1)
    if (type(workers) is not int or not 1 <= workers <= 4
            or (workers != 1 and params["executor_mode"] != "agent")):
        raise ValueError("Invalid collection concurrency")
    archive = P1Archive(root)
    folder = root / "orchestration"
    journal = folder / "collection.json"
    report = CollectionReport(plan.total_in_file, len(plan.skips), folder / "evidence_todo.json")
    models = _models(params)
    identity = dict(batch_id=plan.batch_id, plan=fingerprint, models=_model_identity(models),
                    execution=_runtime_identity(params))
    if journal.is_symlink() or report.worksheet.is_symlink():
        raise ValueError("Invalid collection state path")
    if journal.exists():
        data = json.loads(journal.read_text("utf-8"))
        if not recovering or data["identity"] != identity:
            raise ValueError("Collection identity mismatch")
    else:
        if recovering or archive.select_archives() or archive.negative_pool_path.exists():
            raise ValueError("Missing collection journal or occupied batch")
        data = dict(identity=identity, tasks={}, pool=None, planned=len(plan.tasks), peak_active=0)
        _save(journal, data)
    tasks = data["tasks"]
    if data.get("planned", len(plan.tasks)) != len(plan.tasks):
        raise ValueError("Collection size mismatch")
    # A stale journal must not turn a recorded launch back into an unstarted task.
    if len(tasks) < (previous or {}).get("attempt", 0):
        raise ValueError("Collection journal behind durable launch marker")
    if set(tasks) != {str(task.index) for task in plan.tasks[:len(tasks)]}:
        raise ValueError("Invalid checkpoint sequence")
    if not {p.name for p, _ in archive.select_archives()} <= {r["path"] for r in tasks.values()}:
        raise ValueError("Untracked archive")
    if (not any(t["state"] == TaskState.STARTED.value for t in tasks.values())
            and data["pool"] != _pool_fingerprint(archive, plan.batch_id)):
        raise ValueError("Pool changed after commit")

    def write_worksheet():
        _save(report.worksheet, {
            "batch_id": plan.batch_id,
            "items": [dict(index=int(i), run_id=row["run_id"], path=row["path"],
                           state=row["state"], fingerprint=row.get("fingerprint"))
                      for i, row in tasks.items() if row["state"] != "failed" or row.get("fingerprint")],
        })

    def persist():
        _save(journal, data)
        write_worksheet()

    for task in plan.tasks:
        index = str(task.index)
        task_key = _digest(task.to_json())
        if not re.fullmatch(r"[A-Za-z0-9_-]+", task.task_id):
            raise ValueError("Invalid task identity")
        if index in tasks:
            row = tasks[index]
            if row["task"] != task_key or not re.fullmatch("[a-f0-9]{8}", row["run_id"]):
                raise ValueError("Task identity mismatch")
            path = archive.path_for(task.task_id, row["run_id"])
            if path.name != row["path"]:
                raise ValueError("Archive identity mismatch")
            state = TaskState(row["state"])
            if state in (TaskState.STARTED, TaskState.ARCHIVED):
                report.uncertain = True
                continue
            if row.get("fingerprint"):
                if (not row.get("receipt") or path.is_symlink() or
                        _manifest(root, path, plan.batch_id).fingerprint != row["fingerprint"]):
                    raise ValueError("Unverified prior commit")
                if params["executor_mode"] == "agent":
                    _verify_events(root, path, row)
                report.paths.append(path)
            elif state != TaskState.FAILED or path.exists():
                raise ValueError("Incomplete task state")
            report.failed += state != TaskState.COMPLETE
            report.untrusted |= state == TaskState.UNTRUSTED
            report.reused += 1
    if report.uncertain or report.reused == len(plan.tasks):
        write_worksheet()
        return report

    target = _target_runtime(params, models[0])
    if target:
        target.recovery_dir = folder / "hermes"
    pending = iter(plan.tasks[report.reused:])
    active = set()
    slots = min(workers, len(plan.tasks) - report.reused)

    def mark_progress():
        next_index = min(active) if active else plan.tasks[len(tasks) - 1].index + 1
        checkpoint({"next_index": next_index, "attempt": len(tasks)})

    async def consume(runtime):
        # Each slot owns its receipt. Archive writes and journal commits are synchronous
        # on this loop, so no other task can append to the pool midway through a write.
        writer = P1Archive(root)
        while True:
            report.circuit_open |= bool(target and target.circuit_open)
            report.quota_exhausted |= any(r["breaker"].quota_exhausted for r in clients)
            if report.uncertain or report.circuit_open or report.quota_exhausted:
                return
            task = next(pending, None)
            if task is None:
                return
            index = str(task.index)
            task_key = _digest(task.to_json())
            run_id = uuid.uuid4().hex[:8]
            path = archive.path_for(task.task_id, run_id)
            if (path.exists() or path.is_symlink() or path.with_suffix(".json.tmp").is_symlink()
                    or archive.negative_pool_path.is_symlink()):
                raise ValueError("Occupied archive path")
            intent = TaskCheckpoint(plan.batch_id, fingerprint, task.index, task_key,
                                    run_id, TaskState.STARTED)
            row = tasks[index] = dict(task=task_key, run_id=run_id, path=path.name,
                                      trajectory_id=uuid.uuid4().hex if params["executor_mode"] == "agent" else None,
                                      state=intent.state.value)
            active.add(task.index)
            report.attempted += 1
            report.peak_active = max(report.peak_active, len(active))
            data["planned"] = len(plan.tasks)
            data["peak_active"] = max(data.get("peak_active", 0), report.peak_active)
            persist()
            mark_progress()
            job = replace(planned_task(task, output_contract(task.task_id) or {}), run_id=run_id,
                          trajectory_id=row["trajectory_id"])
            result = await execute_batch([job], archive=writer, batch_id=plan.batch_id,
                                         emit=lambda _: None, **runtime)
            state = TaskState.COMPLETE if result.ok else TaskState.FAILED
            if not result.archives and path.exists():
                # The archive may have committed before a pool write was rejected.
                report.uncertain = True
                persist()
                return
            if result.archives:
                rec = result.records[0]
                if not rec.judgement_trustworthy:
                    state = TaskState.UNTRUSTED
                    report.untrusted = True
                manifest = _manifest(root, path, plan.batch_id)
                data["pool"] = _pool_fingerprint(archive, plan.batch_id)
                row.update(fingerprint=manifest.fingerprint, receipt=writer.last_pool_receipt)
                report.paths.append(path)
                try:
                    dispatch_l6(rec, task_id=task.task_id, queue_path=auto_queue_path(root))
                except Exception:
                    row["dispatch_failed"] = True
            if state == TaskState.FAILED:
                row["failure_code"] = ("cleanup_failed" if result.archives else
                                       "archive_rejected" if result.records else "execution_failed")
            row["state"] = state.value
            report.failed += state != TaskState.COMPLETE
            persist()
            if target and result.archives:
                target.committed(result.records[0])
            active.remove(task.index)
            mark_progress()

    async def supervise(runtime):
        try:
            await consume(runtime)
        except (Exception, asyncio.CancelledError):
            # TaskGroup treats a cancelled child as normal completion.
            report.uncertain = True
            raise

    async with AsyncExitStack() as stack:
        clients = [await stack.enter_async_context(_runtime(params, models[0], target=target))
                   for _ in range(slots)]
        if slots == 1:
            await consume(clients[0])
        else:
            async with asyncio.TaskGroup() as group:
                for runtime in clients:
                    group.create_task(supervise(runtime))
    order = {tasks[str(task.index)]["path"]: task.index for task in plan.tasks[:len(tasks)]}
    report.paths.sort(key=lambda path: order[path.name])
    return report
