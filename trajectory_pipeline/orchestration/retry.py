"""Explicit, isolated retries for committed downstream failures. Never edit a source ledger."""
import json
from contextlib import nullcontext
from dataclasses import replace
from functools import partial
from pathlib import Path
from shutil import copyfile

from trajectory_pipeline import collection
from trajectory_pipeline.assembler.schema import split_archive
from trajectory_pipeline.common.refine_sidecar import sidecar_path
from trajectory_pipeline.evaluation import service
from trajectory_pipeline.evaluation.scorers.code_scorer import D2Verdict
from trajectory_pipeline.judgement_causes import CAUSE_LLM, CAUSE_NO_CLIENT
from trajectory_pipeline.refine.batch import plan_refine, reusable_entries

from . import runner
from .contracts import StageResult
from .layout import RunLayout, confined
from .ledger import digest, exclusive, save
from .plugins import evaluation, guardrail_flow, trajectory_synthesis as synthesis


def _read(path):
    return json.loads(path.read_text("utf-8"))


def _attempt(plan, number):
    if not number:
        return plan
    root = plan.layout.root
    target = confined(root.parent, Path(f"{root.name}_retry_{number}"))
    return replace(plan, layout=RunLayout(target))


def _d2_cache(root, files, scores):
    expected = {(name, uid) for name in files for sample in split_archive(root / name)
                for uid, *_ in service._units_of(sample)}
    rows = scores["rows"]
    if (not expected or len(rows) != len(expected)
            or {(row["archive"], row["sample_id"]) for row in rows} != expected):
        raise ValueError("评分单元不匹配")
    cache = {}
    for row in rows:
        d2 = row["d2"]
        score, cause = d2["score"], d2["cause"] or ""
        if score is None and cause in {CAUSE_LLM, CAUSE_NO_CLIENT}:
            continue
        if score is not None and (type(score) is not int or not 0 <= score <= 5):
            raise ValueError("非法评分")
        cache[row["sample_id"]] = D2Verdict(
            score, "scored" if score is not None else "undetermined", cause=cause)
    return cache


def _inspect(plan):
    root = plan.layout.root
    data = _read(plan.layout.ledger)
    identity = digest(runner.describe(plan))
    if (data["schema"] != 1 or data["identity"] != identity or digest(data["plan"]) != identity
            or data.get("deferred") or data.get("decision") not in ("blocked", "go")):
        raise ValueError("来源计划不符或有未确认操作")
    steps = {s.spec.stage: s for s in plan.steps}
    rows = {k: data["stages"][s.id] for k, s in steps.items()}
    for k in ("sample", "preflight", "run", "archives_gate", "evidence_review"):
        if rows[k]["status"] != "passed":
            raise ValueError("必须先完成原档和人工核验")
    failed = {k for k, row in rows.items() if row["status"] == "failed"}
    if failed - {"refine", "scorers", "scout_run"}:
        raise ValueError("不支持重试该失败阶段")
    refs = {}
    for k, step in steps.items():
        row = rows[k]
        if row["status"] in {"error", "paused"} or (row.get("started") and row["status"] == "not_run"):
            raise ValueError("未确认的操作需要先对账")
        if row["status"] not in ("passed", "failed"):
            continue
        if step.spec.resume_policy == "RECONCILE":
            if not runner._receipt(plan, step).is_file():
                raise ValueError("缺少提交回执")
            runner._reconcile(plan, step, row, identity)
        refs[k] = runner.restore(plan, step, row)
    src = refs["run"]["p1_root"]
    if not collection.pool_matches_commit(root, plan.batch_id, src.files):
        raise ValueError("来源负池回执不匹配")
    for key in ("evidence_review", "refine", "scorers"):
        if key in refs and rows[key]["inputs"]["p1_root"] != src.fingerprint:
            raise ValueError("原档指纹不匹配")
    cfg = steps["refine"].params
    semantic = cfg["observation_mode"] == "semantic"
    entries = {}
    groups = chunks = reused = 0
    folder = refs["refine"]["refined_dir"].path
    expected = {sidecar_path(folder, name) for name in src.files}
    if set(folder.glob("*.json")) != expected:
        raise ValueError("精炼文件集合不匹配")
    for name in src.files:
        path = sidecar_path(folder, name)
        synthesis._validate_sidecar(path, name, semantic)
        archive = plan_refine([root / name], semantic=semantic)
        entries[name] = _read(path)["entries"]
        cached, cost = reusable_entries(archive, entries[name])
        groups += len(entries[name]) - len(cached)
        reused += len(cached)
        chunks += cost
    if chunks > cfg["max_calls"]:
        raise ValueError("增量补算超过本轮预算")
    scores = None
    missing = None
    if "scorers" in refs:
        report = _read(refs["scorers"]["report"].path)
        if report["batch_id"] != plan.batch_id or report["p1_fingerprint"] != src.fingerprint:
            raise ValueError("评分来源不匹配")
        scores = _d2_cache(root, src.files, report)
        missing = len(report["rows"]) - len(scores)
    if not (groups or missing or "scout_run" in failed):
        raise ValueError("没有可重试的失败项")
    info = dict(source=root.name, source_digest=digest(data), refine_groups=groups,
                refine_chunks=chunks, reused_groups=reused, missing_d2=missing,
                reused_d2=len(scores or {}))
    return info, src, entries, scores


async def retry(plan, attempt, *, dry_run=False, resume=False):
    if type(attempt) is not int or attempt < 1:
        raise ValueError("重试序号从 1 开始")
    source = _attempt(plan, attempt - 1)
    target = _attempt(plan, attempt)
    root = source.layout.root
    with nullcontext() if dry_run else exclusive(source.layout.ledger, True):
        info, src, entries, scores = _inspect(source)
        info.update(attempt=attempt, destination=target.layout.root.name)
        if dry_run:
            return dict(info, exit_code=0)
        marker = target.layout.ledger.parent / "retry.json"
        if resume and _read(marker) != info:
            raise ValueError("重试来源已变化")

        def copy(ctx, name):
            origin = confined(root, Path(name))
            dest = confined(ctx.root, Path(name))
            if dest.exists():
                raise ValueError("拒绝覆盖已有文件")
            copyfile(origin, dest)
            return dest

        def sample(ctx):
            save(marker, info)
            path = copy(ctx, "plan.json")
            return StageResult("passed", {"plan": (path,)}, metrics={"reused": 1})

        def preflight(ctx):
            # The browser is not used. Validate the same model profile before paid calls.
            state = _read(confined(root, Path("orchestration/collection.json")))
            if state["identity"]["models"] != collection._model_identity(collection._models(ctx.params)):
                raise ValueError("模型配置发生变化")
            return StageResult("passed")

        def reuse(ctx):
            paths = tuple(copy(ctx, name) for name in src.files)
            for name in ("orchestration/collection.json", "negative.jsonl", "orchestration/review.json"):
                if (root / name).exists():
                    copy(ctx, name)
            return StageResult("passed", {"p1_root": paths}, metrics={"reused": len(paths)})

        def review(ctx):
            if (ctx.inputs["p1_root"].fingerprint != src.fingerprint
                    or ctx.root.joinpath("orchestration/review.json").read_bytes()
                    != root.joinpath("orchestration/review.json").read_bytes()):
                raise ValueError("来源核验不一致")
            return guardrail_flow.evidence_review(ctx)

        handlers = dict(sample=sample, preflight=preflight, run=reuse, evidence_review=review,
                        refine=partial(synthesis.refine, cache=entries),
                        scorers=partial(evaluation.scorers, cache=scores))
        return await runner.execute(target, handlers=handlers, resume=resume)
