"""Adapt the shared refine and build services to the registered file contracts."""
import json
from contextlib import ExitStack, closing
from threading import Lock
from pathlib import Path

from trajectory_pipeline import storage
from trajectory_pipeline.assembler.native_views import render_native_views
from trajectory_pipeline.common import refine_sidecar
from trajectory_pipeline.common.atomic import write_json_atomic
from trajectory_pipeline.llm.client import CircuitBreaker, LLMClient, LLMConfig
from trajectory_pipeline.refine.batch import execute_refine, plan_refine, reusable_entries
from trajectory_pipeline.refine.checkpoints import RefinementJournal
from trajectory_pipeline.refine.prompt import REFINE_PROMPT_VERSION
from trajectory_pipeline.synthesis import Synthesis, selected_paths

from ..contracts import Finding, StageContext, StageResult
from ..layout import RunLayout, confined
from ..registry import DEFAULT_DEGRADED_RATE, DEFAULT_FAILURE_RATE, DEFAULT_REFINE_WORKERS


def _sources(ctx):
    files = [ctx.root / name for name in ctx.inputs["p1_root"].files]
    if set(files) != set(selected_paths(ctx.root)):
        raise ValueError("P1 selection changed")
    return files


def _validate_sidecar(path, name, semantic):
    payload = refine_sidecar.read_sidecar(path)
    protocol = refine_sidecar.ENTRY_PROTOCOL if semantic else refine_sidecar.ENTRY_PROTOCOL_LEGACY
    if (not payload or payload.get("archive") != name
            or payload.get("prompt_version") != REFINE_PROMPT_VERSION
            or any(entry.get("protocol") != protocol for entry in payload["entries"].values())):
        raise ValueError("Refinement contract mismatch")


class _BatchBreaker(CircuitBreaker):
    """A late success from an already running request must not reopen a tripped batch."""

    def __init__(self, threshold):
        super().__init__(threshold)
        self._lock = Lock()

    def trip_quota(self, status):
        with self._lock:
            super().trip_quota(status)

    def record_4xx(self, status):
        with self._lock:
            super().record_4xx(status)

    def record_ok(self):
        with self._lock:
            if not self.open:
                super().record_ok()


def quality(entries, params):
    # Count the union once. A completely failed multi-chunk group is also a fallback.
    groups = [e for e in entries if e["source"] != "not_needed"]
    n = len(groups)
    failed = sum(e["source"] == "failed" for e in groups)
    degraded = sum(e["source"] == "failed" or bool(e["chunks_failed"]) for e in groups)
    blocked = bool(n and (
        failed == n or failed / n > params.get("max_failure_rate", DEFAULT_FAILURE_RATE)
        or degraded / n > params.get("max_degraded_rate", DEFAULT_DEGRADED_RATE)
    ))
    return n, failed, degraded, blocked


def refine(ctx: StageContext, *, cache=None) -> StageResult:
    files = _sources(ctx)
    if not files:
        return StageResult("not_run")
    semantic = ctx.params["observation_mode"] == "semantic"
    out = RunLayout(ctx.root).members("refined_dir")
    paths = [confined(ctx.root, refine_sidecar.sidecar_path(out, p.name)) for p in files]
    limit = ctx.params["max_calls"]
    if set(out.glob("*.json")) - set(paths):
        raise ValueError("Unexpected sidecar")
    journal = RefinementJournal(ctx.root, ctx.inputs["p1_root"].fingerprint, semantic, limit)
    if (len(journal.files) + bool(journal.pending) < ctx.previous.get("attempt", 0)
            or set(journal.files) != {p.name for p in paths[:len(journal.files)]}
            or journal.metrics["written"] != len(journal.files)
            or not 0 <= journal.metrics["calls"] <= limit):
        raise ValueError("Refinement journal conflicts with checkpoint")
    if journal.pending:
        return StageResult("paused", pending=journal.path)
    cfg = LLMConfig.from_env()
    breaker = _BatchBreaker(cfg.circuit_breaker_threshold)
    reused = 0
    with ExitStack() as stack:
        clients = [stack.enter_context(closing(LLMClient(cfg, breaker=breaker)))
                   for _ in range(ctx.params.get("workers", DEFAULT_REFINE_WORKERS))]
        for source, path in zip(files, paths):
            if journal.committed(path):
                _validate_sidecar(path, source.name, semantic)
                continue
            if path.exists():
                raise ValueError("Unregistered sidecar")
            plan = plan_refine([source], semantic=semantic, emit=lambda _: None)
            if len(plan.archives) != 1:
                return StageResult("error")
            cached = {}
            if cache is not None:
                cached, plan.estimated_calls = reusable_entries(plan, cache[source.name])
                reused += len(cached)
            remaining = limit - journal.metrics["calls"]
            if plan.estimated_calls > remaining:
                return StageResult("failed", findings=(Finding("budget_exhausted", "FATAL"),),
                                   metrics=journal.metrics)
            journal.begin(path, plan.estimated_calls, len(clients))
            ctx.checkpoint({"attempt": len(journal.files) + 1, "completed": len(journal.files)})
            report = execute_refine(plan, client=clients[0], out_dir=out, max_calls=max(1, remaining),
                                    cached_entries=cached, extra_clients=tuple(clients[1:]), on_complete=journal.advance,
                                    emit=lambda _: None)
            if report.budget_hit or report.written != 1:
                return StageResult("failed", findings=(Finding("budget_exhausted", "FATAL"),))
            _validate_sidecar(path, source.name, semantic)
            if breaker.open:
                journal.metrics["quota_exhausted" if breaker.quota_exhausted else "circuit_open"] = 1
            journal.commit(path, report)
            ctx.checkpoint({"attempt": len(journal.files), "completed": len(journal.files)})
    entries = (entry for path in paths
               for entry in refine_sidecar.read_sidecar(path)["entries"].values())
    total, failed, degraded, fatal = quality(entries, ctx.params)
    counts = dict(journal.metrics, total=total, failed=failed, degraded=degraded, reused=reused)
    cause = next((key for key in ("quota_exhausted", "circuit_open") if counts.get(key)), None)
    fatal = fatal or bool(cause)
    findings = ()
    if fatal:
        findings = (Finding(cause or "refine_quality", "FATAL"),)
    elif degraded:
        findings = (Finding("refine_failed", "DEGRADED"),)
    return StageResult("failed" if fatal else "passed", {"refined_dir": tuple(paths)},
                       findings=findings, metrics=counts)


def _build(ctx):
    files = _sources(ctx)
    mode = ctx.params["observation_mode"]
    sidecars = ctx.inputs["refined_dir"]
    expected = set()
    for source in files:
        path = confined(ctx.root, refine_sidecar.sidecar_path(sidecars.path, source.name))
        expected.add(path.relative_to(ctx.root).as_posix())
        _validate_sidecar(path, source.name, mode == "semantic")
    if expected != set(sidecars.files):
        raise ValueError("Incomplete sidecars")
    return Synthesis(ctx.root, mode, sidecars.path)


def _empty(ctx, kind):
    folder = RunLayout(ctx.root).members(kind)
    if folder.exists() and any(folder.iterdir()):
        raise ValueError("Refusing to reuse an untracked delivery directory")
    return folder


def _output(key: str, folder: Path, expected: set[str], report, **extra):
    files = tuple(sorted(folder.glob("*.json")))
    metrics = dict(written=report.total_written, skipped=report.total_skipped, **extra)
    if {p.name for p in files} != expected or len(files) != report.total_written:
        return StageResult("failed", findings=(Finding("invalid_output", "FATAL"),),
                           metrics=metrics)
    if not files:
        return StageResult("not_run", metrics=metrics)
    findings = (Finding("semantic_fallback", "DEGRADED"),) if extra.get("fallbacks") else ()
    return StageResult("passed", {key: files}, findings=findings, metrics=metrics)


def build_native(ctx: StageContext) -> StageResult:
    _sources(ctx)
    _empty(ctx, "native_set")
    paths, metrics = Synthesis(ctx.root, "full").build_native()
    if not paths:
        return StageResult("not_run", metrics=metrics)
    return StageResult("passed", {"native_root": paths}, metrics=metrics)


def build_native_views(ctx: StageContext) -> StageResult:
    layout = RunLayout(ctx.root)
    source = layout.members("native_set")
    if set(source.iterdir()) != {ctx.root / name for name in ctx.inputs["native_root"].files}:
        raise ValueError("Native selection changed")

    views = {confined(ctx.root, Path(name)): payload
             for name, payload in render_native_views(source).items()}
    folders = {"p3_root": layout.members("p3_set"), "task_views_root": layout.members("t_set")}
    existing = {path for folder in folders.values() if folder.exists() for path in folder.iterdir()}
    if existing and (not ctx.recovering or not ctx.previous.get("attempt")
                     or existing - views.keys()
                     or any(json.loads(path.read_text("utf-8")) != views[path] for path in existing)):
        raise ValueError("Unexpected native view output")
    if not views:
        return StageResult("not_run")

    ctx.checkpoint({"attempt": 1})
    for path, payload in views.items():
        if path not in existing:
            write_json_atomic(path, payload)
    outputs = {key: tuple(p for p in views if p.parent == folder)
               for key, folder in folders.items()}
    return StageResult("passed", outputs, metrics={"runs": len(outputs["task_views_root"])})


def build_samples(ctx: StageContext) -> StageResult:
    folder = _empty(ctx, "p2_set")
    report = _build(ctx).build_samples()
    if any(reason.startswith("<bad-archive>") for arc in report.archives for reason in arc.skipped):
        return StageResult("failed", findings=(Finding("invalid_output", "FATAL"),))
    expected = {f"{sid}.json" for arc in report.archives for sid in arc.produced_ids}
    return _output("p2_root", folder, expected, report, total=report.total_samples,
                   excluded=report.total_excluded_units, fallbacks=report.total_semantic_fallbacks)


def build_views(ctx: StageContext) -> StageResult:
    folder = _empty(ctx, "p3_set")
    sources = {ctx.root / name for name in ctx.inputs["p2_root"].files}
    if set(RunLayout(ctx.root).members("p2_set").glob("*.json")) != sources:
        raise ValueError("P2 selection changed")
    report = Synthesis(ctx.root, ctx.params["observation_mode"]).build_views()
    expected = {f"{p.stem}_{view}.json" for p in sources for view in storage.VIEW_NAMES}
    return _output("p3_root", folder, expected, report, total=len(expected))


def task_view(ctx: StageContext) -> StageResult:
    folder = _empty(ctx, "t_set")
    report = _build(ctx).build_task_views()
    expected = {f"{r.trajectory_id}.json" for r in report.results if not r.not_produced}
    return _output("task_views_root", folder, expected, report, total=len(report.results))
