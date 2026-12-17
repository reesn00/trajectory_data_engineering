"""Collection adapters. Resource ownership and per-task recovery stay in services."""
from trajectory_pipeline import collection
from trajectory_pipeline.executor.batch import validate_tasks
from trajectory_pipeline.executor.plan import load_plan

from ..contracts import Finding, StageContext, StageResult


def _tasks(ctx):
    plan = load_plan(ctx.inputs["plan"].path)
    plan.require_batch(ctx.batch_id)
    if validate_tasks(plan.tasks, ctx.params.get("discovery_path", "direct")) and ctx.params["executor_mode"] != "agent":
        raise ValueError("Agent mode required")
    return plan


async def preflight(ctx: StageContext) -> StageResult:
    plan = _tasks(ctx)
    metrics = {"total": plan.total_in_file, "skipped": len(plan.skips)}
    if not plan.tasks:
        return StageResult("not_run", metrics=metrics)
    if ctx.params.get("require_judge"):
        from trajectory_pipeline.evaluation.judge_backend import judge_client_from_env
        from trajectory_pipeline.llm.client import LLMUnavailable

        try:
            judge = judge_client_from_env()
        except LLMUnavailable:
            judge = None
        if judge is None:
            return StageResult("error", findings=(Finding("model_unavailable", "FATAL"),))
        judge.close()
    try:
        await collection.preflight(ctx.root, ctx.params)
    except collection.CapabilityError as exc:
        return StageResult("error", findings=(Finding(exc.code, "FATAL"),), metrics=metrics)
    return StageResult("passed", metrics=metrics)


async def run(ctx: StageContext) -> StageResult:
    outcome = await collection.collect(
        ctx.root, _tasks(ctx), ctx.inputs["plan"].fingerprint, ctx.params,
        ctx.checkpoint, recovering=ctx.recovering, previous=ctx.previous,
    )
    outputs = {"p1_root": tuple(outcome.paths)} if outcome.paths else {}
    counts = {"written": len(outcome.paths), "failed": outcome.failed,
              "total": outcome.total, "skipped": outcome.skipped,
              "attempted": outcome.attempted, "reused": outcome.reused,
              "peak_active": outcome.peak_active}
    if outcome.uncertain:
        return StageResult("paused", outputs, pending=outcome.worksheet, metrics=counts)
    if outcome.circuit_open:
        return StageResult("failed", outputs, metrics=counts,
                           findings=(Finding("circuit_open", "FATAL"),))
    if outcome.quota_exhausted:
        return StageResult("failed", outputs, metrics=counts,
                           findings=(Finding("quota_exhausted", "FATAL"),))
    if outcome.failed or not outcome.paths:
        return StageResult("failed", outputs, metrics=counts,
                           findings=(Finding("untrusted" if outcome.untrusted else "incomplete",
                                             "FATAL"),))
    return StageResult("passed", outputs, metrics=counts)
