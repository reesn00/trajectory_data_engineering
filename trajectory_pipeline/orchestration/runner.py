"""Sequential execution with a durable boundary before each side effect."""
from __future__ import annotations

import inspect
import json
import time
from copy import deepcopy
from dataclasses import asdict
from importlib import import_module
from pathlib import Path
from typing import Mapping

from trajectory_pipeline.common.task_events import read_events
from trajectory_pipeline.storage.manifest import ArtifactManifest

from .contracts import ArtifactRef, EXIT, Handler, StageContext
from .layout import RunLayout, confined
from .ledger import digest, exclusive, save
from .planner import Plan, Step


def describe(plan: Plan) -> dict:
    return dict(batch_id=plan.batch_id, root=str(plan.layout.root), scope=plan.scope,
                stages=[dict(id=s.id, plugin=s.spec.plugin, stage=s.spec.stage,
                             version=s.spec.version, needs=s.needs, inputs=s.inputs,
                             gates=s.spec.required_gates,
                             params=(s.params if plan.scope not in ("maintenance", "golden") else
                                     {"source": s.params["source"], "digest": digest(s.params)}),
                             enabled=s.enabled,
                             on_fail=s.on_fail, effect=s.spec.effect, policy=s.spec.resume_policy,
                             outputs=s.spec.outputs) for s in plan.steps])


def decision(plan: Plan, rows: dict) -> tuple[str, int]:
    states = {k: row["status"] for k, row in rows.items()}
    if "error" in states.values():
        return "error", 2
    if "failed" in states.values() or any(
        row.get("metrics", {}).get("quality_vetoes") for row in rows.values()
    ):
        return "blocked", 1
    if len(rows) != len(plan.steps) or "paused" in states.values() or any(
        s.spec.required and states.get(s.id) != "passed" for s in plan.steps
    ) or "passed" not in states.values():
        return "insufficient", 2
    for step in plan.steps:
        if step.spec.stage == "native_audit":
            metrics = rows[step.id]["metrics"]
            if not metrics.get("training") or metrics.get("undetermined"):
                return "insufficient", 2
    return "go", 0


def capture(plan, step, name, files):
    kind = step.spec.outputs[name]
    root = plan.layout.root
    files = tuple(confined(root, Path(p)) for p in files)
    manifest = ArtifactManifest.capture(root, files, batch_id=plan.batch_id,
                                        kind=kind, schema_version=step.spec.version)
    members = tuple(path for path, _ in manifest.files)
    expected = plan.layout.members(kind)
    if not members:
        raise ValueError("empty manifest")
    for member in members:
        path = root / member
        if kind == "p1_set" and path.parent == root and step.params.get("executor_mode") == "agent":
            read_events(root, json.loads(path.read_text("utf-8")))
        if kind in {"plan", "review_record", "candidates", "p1_report", "scores", "scout_stats",
                    "native_report", "event_audit", "trajectory_audit"}:
            if path != expected:
                raise ValueError("unexpected file")
        elif path.parent != expected or (kind == "p1_set" and
                                         ("__" not in path.stem or path.suffix != ".json")):
            raise ValueError("unexpected directory")
    return ArtifactRef(name, plan.layout.location(kind), kind, step.id, plan.batch_id,
                       step.spec.version, manifest.fingerprint, members)


def native_gold_ref(layout: RunLayout, batch_id: str) -> ArtifactRef | None:
    """Bind the submitted calibration file to the audit before any judge request."""
    from .transaction import fingerprint

    path = layout.members("native_gold")
    identity = fingerprint(path)
    if identity is None:
        return None
    return ArtifactRef("gold", path, "native_gold", "", batch_id, "1", identity,
                       (path.relative_to(layout.root).as_posix(),))


def restore(plan, step, row):
    if set(row["artifacts"]) != set(step.spec.outputs):
        raise ValueError("missing artifact")
    refs = {}
    for name, saved in row["artifacts"].items():
        ref = capture(plan, step, name, map(Path, saved["files"]))
        if ref.fingerprint != saved["fingerprint"]:
            raise ValueError("artifact changed")
        if ref.kind in {"p2_set", "p3_set", "t_set", "refined_dir", "native_set"}:
            actual = {p.relative_to(plan.layout.root).as_posix()
                      for p in plan.layout.members(ref.kind).glob(
                          "*" if ref.kind == "native_set" else "*.json")}
            if actual != set(ref.files):
                raise ValueError("Unexpected artifact membership")
        if ref.kind == "scout_dir":
            folder = plan.layout.members(ref.kind)
            derived = {plan.layout.members(k) for k in ("candidates", "scout_stats")}
            if set(folder.iterdir()) - derived != {plan.layout.root / f for f in ref.files}:
                raise ValueError("Unexpected Scout files")
        refs[name] = ref
    return refs


def _handler(step, handlers):
    if step.spec.stage in handlers:
        return handlers[step.spec.stage]
    module, name = step.spec.handler.split(":")
    return getattr(import_module(module), name)


def _finish(plan, step, result, row):
    if result.status not in EXIT or result.status == "skipped":
        raise ValueError("invalid handler status")
    if (result.status == "paused") != (result.pending is not None):
        raise ValueError("invalid pending")
    if result.pending is not None:
        path = confined(plan.layout.root, result.pending)
        if not path.is_file() or path == plan.layout.ledger:
            raise ValueError("missing worksheet")
        row["pending"] = {"file": str(path.relative_to(plan.layout.root)),
                          "action": {"run": "reconcile_archive_and_pool",
                                     "refine": "reconcile_refinement",
                                     "scorers": "reconcile_scores",
                                     "scout_run": "reconcile_scout"}.get(
                                         step.spec.stage, "review_then_resume")}
    status = result.status
    row["findings"] = []
    for finding in result.findings:
        if finding.severity not in {"INFO", "DEGRADED", "FATAL"}:
            raise ValueError("unknown severity")
        # Free text and exception payloads must never reach the ledger.
        code = finding.code if finding.code in {
            "negative_not_pooled", "missing_input", "untrusted", "invalid_output",
            "evidence_rejected", "review_stale", "circuit_open", "incomplete",
            "quality_veto_for_review",
            "refine_failed", "quota_exhausted", "refine_quality", "budget_exhausted", "semantic_fallback",
            "hermes_hosts_required", "hermes_unavailable", "hermes_requires_camofox_agent",
            "runtime_changed", "driver_unavailable", "model_unavailable", "model_changed", "pool_changed",
            "missing_task_id", "steps_missing", "run_config_missing", "user_prompt_missing",
            "evidence_empty", "success_without_media", "negative_contradicted_by_success",
            "bad_json", "not_utf8", "mojibake", "evidence_mojibake", "outcome_missing",
            "success_branch_mismatch", "body_preview_only", "no_body",
        } else "stage_finding"
        row["findings"].append({"code": code, "severity": finding.severity})
        if finding.severity == "FATAL" or (
            finding.severity == "DEGRADED" and step.params.get("fail_on_degraded")
        ):
            if status != "error":
                status = "failed"
    row["metrics"] = {k: v for k, v in result.metrics.items()
                      if k in {"total", "written", "failed", "checked", "skipped", "invalid",
                               "runs", "nodes", "training", "preview", "rejected",
                               "calls", "attempted", "reused", "peak_active", "degraded", "fallbacks", "excluded", "blocked", "sites",
                               "positive", "negative", "quarantine", "quarantine_data",
                               "quarantine_llm", "quarantine_branch", "llm_failure_total", "llm_circuit_open",
                               "scored", "undetermined", "not_run", "units", "missing_source", "skip",
                               "quality_vetoes"}
                      and type(v) is int}
    if status == "passed" and step.spec.validate_result and not step.spec.validate_result(result):
        status = "failed"
    if status == "passed" and set(result.outputs) != set(step.spec.outputs):
        raise ValueError("missing outputs")
    for name, files in result.outputs.items():
        ref = capture(plan, step, name, files)
        row["artifacts"][name] = dict(asdict(ref), path=str(ref.path))
    row.update(status=status, exit_code=EXIT[status])


def _receipt(plan, step):
    return confined(plan.layout.root, Path("orchestration") / f"{step.spec.stage}_receipt.json")


def _reconcile(plan, step, previous, identity):
    """Recover a confirmed output if the subsequent ledger replacement failed."""
    path = _receipt(plan, step)
    if not path.exists():
        return previous
    if not previous.get("started"):
        raise ValueError("Unregistered receipt")
    record = json.loads(path.read_text("utf-8"))
    row = record["row"]
    if (record["identity"] != identity or record["digest"] != digest(row)
            or row["status"] not in {"passed", "failed"} or not row["artifacts"]
            or row["inputs"] != previous["inputs"]):
        raise ValueError("Unconfirmed receipt")
    if previous.get("status") in {"passed", "failed"}:
        if previous["artifacts"] != row["artifacts"] or previous["status"] != row["status"]:
            raise ValueError("Conflicting receipt")
        return previous
    return row


def _extend_collection(data, config):
    """Extend successful canonical prefixes only. Compare every original setting."""
    old = data["plan"]
    stages = old["stages"]
    n = len(stages)
    target = config["stages"]
    order = ["sample", "preflight", "run", "archives_gate", "evidence_review", "refine",
             "build_samples", "build_views", "task_view", "p1_report", "delivery_consistency",
             "p3_views", "scorers", "scout_run", "scout_aggregate", "scout_verify"]
    sizes = (4, 10, 16)
    if any(stage["stage"] == "build_native" for stage in target):
        order = order[:5] + ["build_native", "p1_report", "native_audit"]
        sizes = (4, 6, 7, 8)
    if (n not in sizes or len(target) not in sizes or n >= len(target)
            or [s["stage"] for s in target] != order[:len(target)]
            or data.get("decision") != "go"
            or any(data["stages"][s["id"]]["status"] != "passed" for s in stages)):
        return False
    return digest(dict(config, stages=target[:n], scope="partial")) == digest(old)


async def execute(plan: Plan, *, resume: bool = False,
                  handlers: Mapping[str, Handler] | None = None) -> dict:
    """Only code can provide handlers for snapshot retries and offline tests."""
    if plan.scope == "golden":
        from .golden import execute as gold
        return await gold(plan, resume=resume)
    if plan.scope == "maintenance":
        from .maintenance import execute as maintain
        return await maintain(plan, resume=resume)
    handlers = handlers or {}
    if not handlers and any(s.spec.stage == "run" for s in plan.steps):
        if not any(s.spec.stage == "archives_gate" for s in plan.steps):
            raise ValueError("真实采集链必须包含 archives_gate")
    if any(s.enabled and not s.spec.handler and s.spec.stage not in handlers for s in plan.steps):
        raise ValueError("阶段处理器尚未接入，请使用 validate 或 run --dry-run")
    if any(s.spec.effect not in {"READ_ONLY", "CREATE"} for s in plan.steps):
        raise ValueError("尚未接入治理与外部写入授权")
    path = plan.layout.ledger
    config = describe(plan)
    identity = digest(config)
    with exclusive(path, resume):
        if resume:
            data = json.loads(path.read_text("utf-8"))
            if (data["schema"] != 1 or digest(data["plan"]) != data["identity"]
                    or (data["identity"] != identity and not _extend_collection(data, config))):
                raise ValueError("批次或执行计划不匹配")
            data.update(plan=config, identity=identity)
        else:
            data = dict(schema=1, identity=identity, plan=config, stages={})
        data.update(decision="insufficient", exit_code=2)
        data.pop("evidence_review", None)
        rows = data["stages"]
        save(path, data)
        stopped = diagnostics = False
        by_id = {s.id: s for s in plan.steps}
        for step in plan.steps:
            spec = step.spec
            previous = rows.get(step.id, {})
            if stopped or (diagnostics and spec.effect != "READ_ONLY") or any(
                rows[n]["status"] != "passed" for n in step.needs
            ):
                # Keep previously committed output identity for recovery after a failed preflight.
                if previous.get("started"):
                    data.setdefault("deferred", {}).setdefault(step.id, previous)
                rows[step.id] = dict(status="not_run", exit_code=2, reason="upstream")
                continue
            if not step.enabled:
                rows[step.id] = dict(status="skipped", exit_code=0)
                continue
            previous = data.get("deferred", {}).pop(step.id, previous)
            row = dict(status="not_run", exit_code=2, artifacts={},
                       checkpoint=previous.get("checkpoint", {}))
            started = time.monotonic()
            try:
                inputs = {}
                for key, (owner, name) in step.inputs.items():
                    inputs[key] = restore(plan, by_id[owner], rows[owner])[name]
                for dependency in step.needs:
                    owner = by_id[dependency]
                    if owner.spec.stage in {"evidence_review", "scout_aggregate", "scorers"}:
                        restore(plan, owner, rows[dependency])
                calibrated_audit = spec.stage == "native_audit" and step.params.get("use_judge")
                if calibrated_audit:
                    gold = native_gold_ref(plan.layout, plan.batch_id)
                    if gold is not None:
                        inputs["gold"] = gold
                row["inputs"] = {k: ref.fingerprint for k, ref in inputs.items()}
                # A successful prefix can belong to the previous shorter plan.
                # Its ledger already has the full manifests, so only consult the
                # REUSE receipt when the main commit is missing.
                if (spec.resume_policy == "RECONCILE" or
                        spec.resume_policy == "REUSE" and previous.get("status") != "passed"):
                    previous = _reconcile(plan, step, previous, identity)
                recovering = previous.get("started", False)
                if recovering and previous["inputs"] != row["inputs"] and spec.effect != "READ_ONLY":
                    editable_gold = (
                        calibrated_audit and previous.get("status") in {"paused", "error"}
                        and not previous.get("checkpoint", {}).get("attempt")
                        and not previous.get("artifacts")
                        and {k: v for k, v in previous["inputs"].items() if k != "gold"} ==
                        {k: v for k, v in row["inputs"].items() if k != "gold"}
                    )
                    if not editable_gold:
                        raise ValueError("input changed")
                if (previous.get("status") == "passed" and spec.resume_policy in {"REUSE", "CHECKPOINT"}
                        or spec.resume_policy == "RECONCILE" and previous.get("status") in {"passed", "failed"}
                        and previous.get("artifacts")):
                    restore(plan, step, previous)
                    rows[step.id] = dict(previous, reused=True)
                    if previous["status"] != "passed":
                        stopped = True
                    continue
                if recovering and spec.resume_policy == "REUSE":
                    raise ValueError("unconfirmed write")
                row["started"] = True
                rows[step.id] = row
                save(path, data)

                def checkpoint(values, *, current=row):
                    if not all(k in {"completed", "next_index", "attempt"} and type(v) is int
                               and v >= 0 for k, v in values.items()):
                        raise ValueError("invalid checkpoint")
                    current["checkpoint"] = dict(values)
                    save(path, data)

                params = deepcopy(step.params)
                if spec.stage == "preflight" and any(
                    s.spec.stage in {"scorers", "native_scout"}
                    or (s.spec.stage == "native_audit" and s.params.get("use_judge"))
                    for s in plan.steps
                ):
                    params["require_judge"] = True
                if spec.stage == "native_audit" and plan.scope == "native_scout_delivery":
                    params["allow_quality_veto_for_review"] = True
                ctx = StageContext(plan.layout.root, plan.batch_id, step.id, params,
                                   inputs, recovering, checkpoint, row["checkpoint"].copy())
                result = _handler(step, handlers)(ctx)
                if inspect.isawaitable(result):
                    result = await result
                _finish(plan, step, result, row)
            except Exception:
                row.update(status="error", exit_code=2, reason="stage_or_artifact_error")
                if previous.get("started") and not row.get("started"):
                    data.setdefault("deferred", {})[step.id] = previous
            row["elapsed_ms"] = int((time.monotonic() - started) * 1000)
            if (row["artifacts"] and (
                    spec.resume_policy == "RECONCILE" and row["status"] in {"passed", "failed"}
                    or spec.resume_policy == "REUSE" and row["status"] == "passed")):
                save(_receipt(plan, step), {"identity": identity, "row": row, "digest": digest(row)})
            rows[step.id] = row
            save(path, data)
            if row["status"] != "passed":
                if row["status"] in {"error", "failed"} and step.on_fail == "continue":
                    diagnostics = True
                else:
                    stopped = True
        data["decision"], data["exit_code"] = decision(plan, rows)
        todo = path.parent / "evidence_todo.json"
        review = next((rows[s.id] for s in plan.steps if s.spec.stage == "evidence_review"), None)
        if review and review["status"] in {"paused", "passed", "failed"}:
            data["evidence_review"] = {"file": "orchestration/review.json",
                                       "status": review["status"],
                                       "required": review["status"] != "passed"}
        elif todo.is_file():
            data["evidence_review"] = {"file": str(todo.relative_to(plan.layout.root)),
                                       "action": "open_each_archive", "required": True}
        save(path, data)
        return data
