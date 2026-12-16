"""Batch-scoped client assembly and resumable collection, independent of the CLI."""
from __future__ import annotations

import asyncio
import hashlib
import json
import re
import uuid
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Callable

from .assembler.contracts import output_contract
from .collection_clients import make_agent_backend, make_rationale_writer
from .common.atomic import write_json_atomic
from .executor.archive import P1Archive, scan_credentials
from .executor.batch import agent_budget, execute_batch, planned_task
from .executor.browser.camofox_session import CamofoxSession
from .executor.browser.driver_factory import make_driver
from .executor.browser.mcp_client import McpClient
from .executor.orchestrator import Orchestrator, RunConfig
from .executor.plan import LoadedPlan
from .executor.review_queue import auto_queue_path, dispatch_l6
from .llm.client import CircuitBreaker, LLMClient, LLMConfig, probe
from .perception.factory import build_perceptor
from .storage.manifest import ArtifactManifest, TaskCheckpoint, TaskState


class CapabilityError(RuntimeError):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


def _models(params):
    # Both collection profiles use the existing primary gateway and optional escalation.
    if params["llm_profile"] not in ("agent", "default"):
        raise ValueError("Unknown collection profile")
    main = LLMConfig.from_env()
    extra = LLMConfig.escalate_from_env(base=main) if params["executor_mode"] == "agent" else None
    return main, extra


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
    try:
        async with _driver(params["driver"]):
            pass
    except Exception as exc:
        raise CapabilityError("driver_unavailable") from exc
    state = root / "orchestration" / "collection.json"
    if state.is_symlink():
        raise ValueError("Invalid journal path")
    if state.exists() and json.loads(state.read_text("utf-8"))["identity"]["models"] != _model_identity(models):
        raise CapabilityError("model_changed")


@asynccontextmanager
async def _runtime(params, main):
    breaker = CircuitBreaker(main.circuit_breaker_threshold)
    cfg = RunConfig(**params["budget"], executor_mode=params["executor_mode"],
                    max_per_host=1, stop_after_success=1)
    async with AsyncExitStack() as stack:
        writer, _ = make_rationale_writer(breaker, config=main)
        if writer is None:
            raise CapabilityError("model_unavailable")
        stack.callback(writer.close)
        backend = None
        if cfg.executor_mode == "agent":
            backend, _ = make_agent_backend(breaker, agent_budget(cfg.agent_max_steps), config=main)
            if backend is None:
                raise CapabilityError("model_unavailable")
            stack.callback(backend.client.close)
            if backend.escalate is not None:
                stack.callback(backend.escalate.close)
        kind = params["driver"]
        shared = await stack.enter_async_context(_driver(kind)) if kind == "obscura" else None
        observer = LLMClient(main, breaker=breaker)
        stack.callback(observer.close)

        def orchestrator(driver, title):
            perceptor = build_perceptor(mode=params["perceptor"], target_title=title,
                                        client=observer, breaker=breaker)
            return Orchestrator(driver, perceptor, cfg, rationale_writer=writer,
                                agent_backend=backend)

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


def _save(path, payload):
    if path.is_symlink() or scan_credentials(json.dumps(payload, ensure_ascii=False)):
        raise ValueError("Unsafe collection state")
    write_json_atomic(path, payload)


def _manifest(root, path, batch_id):
    return ArtifactManifest.capture(root, [path], batch_id=batch_id,
                                    kind="p1_set", schema_version="1")


def _pool_fingerprint(archive, batch_id):
    path = archive.negative_pool_path
    if path.is_symlink():
        raise ValueError("Invalid pool path")
    if not path.exists():
        return None
    return ArtifactManifest.capture(archive.root, [path], batch_id=batch_id,
                                    kind="negative_pool", schema_version="1").fingerprint


def pool_matches_commit(root, batch_id, files):
    """Compare the actual write snapshot without recomputing historical membership."""
    journal = json.loads((root / "orchestration/collection.json").read_text("utf-8"))
    tasks = list(journal["tasks"].values())
    if (journal["identity"]["batch_id"] != batch_id
            or journal["pool"] != _pool_fingerprint(P1Archive(root), batch_id)
            or len(tasks) != len(files) or {t["path"] for t in tasks} != set(files)):
        return False
    for task in tasks:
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
    archive = P1Archive(root)
    folder = root / "orchestration"
    journal = folder / "collection.json"
    report = CollectionReport(plan.total_in_file, len(plan.skips), folder / "evidence_todo.json")
    models = _models(params)
    identity = dict(batch_id=plan.batch_id, plan=fingerprint, models=_model_identity(models))
    if journal.is_symlink() or report.worksheet.is_symlink():
        raise ValueError("Invalid collection state path")
    if journal.exists():
        data = json.loads(journal.read_text("utf-8"))
        if not recovering or data["identity"] != identity:
            raise ValueError("Collection identity mismatch")
    else:
        if recovering or archive.select_archives() or archive.negative_pool_path.exists():
            raise ValueError("Missing collection journal or occupied batch")
        data = dict(identity=identity, tasks={}, pool=None)
        _save(journal, data)
    tasks = data["tasks"]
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

    already_recorded = len(tasks)

    async with _runtime(params, models[0]) as runtime:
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
                    write_worksheet()
                    return report
                if row.get("fingerprint"):
                    if (not row.get("receipt") or path.is_symlink() or
                            _manifest(root, path, plan.batch_id).fingerprint != row["fingerprint"]):
                        raise ValueError("Unverified prior commit")
                    report.paths.append(path)
                elif state != TaskState.FAILED or path.exists():
                    raise ValueError("Incomplete task state")
                report.failed += state != TaskState.COMPLETE
                report.untrusted |= state == TaskState.UNTRUSTED
                continue

            run_id = uuid.uuid4().hex[:8]
            path = archive.path_for(task.task_id, run_id)
            if (path.exists() or path.is_symlink() or path.with_suffix(".json.tmp").is_symlink()
                    or archive.negative_pool_path.is_symlink()):
                raise ValueError("Occupied archive path")
            intent = TaskCheckpoint(plan.batch_id, fingerprint, task.index, task_key,
                                    run_id, TaskState.STARTED)
            row = tasks[index] = dict(task=task_key, run_id=run_id, path=path.name,
                                      state=intent.state.value)
            persist()
            checkpoint({"next_index": task.index, "attempt": len(tasks)})
            job = replace(planned_task(task, output_contract(task.task_id) or {}), run_id=run_id)
            result = await execute_batch([job], archive=archive, batch_id=plan.batch_id,
                                         emit=lambda _: None, **runtime)
            state = TaskState.COMPLETE if result.ok else TaskState.FAILED
            if not result.archives and path.exists():
                # The archive may have committed before a pool write was rejected.
                report.uncertain = True
                persist()
                return report
            if result.archives:
                rec = result.records[0]
                if not rec.judgement_trustworthy:
                    state = TaskState.UNTRUSTED
                    report.untrusted = True
                manifest = _manifest(root, path, plan.batch_id)
                data["pool"] = _pool_fingerprint(archive, plan.batch_id)
                row.update(fingerprint=manifest.fingerprint, receipt=archive.last_pool_receipt)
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
            checkpoint({"next_index": task.index + 1, "attempt": len(tasks)})
            if runtime["breaker"].quota_exhausted:
                report.quota_exhausted = True
                break
    # A final journal commit can survive a crash before the derived todo was updated.
    if recovering and already_recorded == len(plan.tasks):
        write_worksheet()
    return report
