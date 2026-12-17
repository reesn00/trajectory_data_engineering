"""Independent operations with source-bound authorization and durable publication."""
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path

from trajectory_pipeline import storage
from trajectory_pipeline.executor.archive import P1Archive, select_archives
from trajectory_pipeline.executor.negative_rules import pool_member_keys

from . import runner, transaction as tx
from .layout import confined, source_folder
from . import review
from .ledger import batch_lock, digest, exclusive, save
from .plugins import governance as gov


def _members(source, steps):
    names = {p.name for p in source.glob("*__*.json")}
    names.update(n for n in ("negative.jsonl", "quarantine.jsonl", "pool_dropped.jsonl")
                 if (source / n).exists())
    for step in steps:
        name = step.spec.stage
        if name == "purge_run":
            rid = step.params["run_id"]
            stems = [a.stem for a in source.glob(f"*__{rid}.json")]
            for folder in ("samples", "views", "task_views", "failclosed_samples", "refined", "legacy"):
                directory = confined(source, Path(folder))
                for p in directory.rglob("*.json"):
                    if any(p.name in (stem + ".json", stem + ".refined.json")
                           or p.name.startswith(stem + "__")
                           or p.name in {stem + "_" + suffix + ".json"
                                         for suffix in ("openai", "meta", "messages")}
                           for stem in stems):
                        names.add(p.relative_to(source).as_posix())
        if name == "trajectory_contract":
            if step.params["format"] == "records":
                names.add("records.jsonl")
            elif step.params["format"] == "native":
                names.add("native/records.jsonl")
            else:
                names.update(p.relative_to(source).as_posix() for p in storage.views_dir(source).glob("*.json"))
        if step.spec.plugin == "task_execution":
            names.add("urls.txt")
    return names


def _inputs(plan, source):
    before = tx.snapshot(source, _members(source, plan.steps))
    if not before or None in before.values():
        raise ValueError("缺少来源文件")
    for member in before:
        if "/" in member or "__" not in member or not member.endswith(".json"):
            continue
        doc = review.read(tx.safe_path(source, member))
        if not isinstance(doc, dict) or not doc.get("task_id"):
            raise ValueError("无效来源档")
        if (doc.get("judgement_trustworthy") is False
                and any(s.spec.stage in ("pool_add", "relabel") for s in plan.steps)):
            raise ValueError("禁止从不可信判定中增补负样本")
        if doc.get("run_id") and member not in (
                f"{doc['task_id']}__{doc['run_id']}.json",
                f"{doc['task_id']}__{doc['run_id']}.reviewed.json"):
            raise ValueError("存档名与运行身份不符")
    sheets, external = {}, {}
    for step in plan.steps:
        if other := step.params.get("other"):
            root = source_folder(plan, other)
            external[other] = tx.snapshot(root, _members(root, ()))
        if sheet := step.params.get("worksheet"):
            root = source_folder(plan, sheet)
            binding = review.read(tx.safe_path(root, "source.json"))
            if binding != dict(source=source.name, fingerprint=digest(before)):
                raise ValueError("复核工作稿与来源不匹配")
            path = tx.safe_path(root, "review.jsonl")
            external[sheet] = tx.fingerprint(path)
            sheets[sheet] = review.worksheet(source, tx.checked(path))
    return before, external, sheets


def _preview(plan, source):
    before, external, sheets = _inputs(plan, source)
    desc = runner.describe(plan)
    token = digest([desc, before, external])
    counts = {"files": len(before)}
    for step in plan.steps:
        p = step.params
        if step.spec.effect == "MUTATE":
            values = gov.mutate(step.spec.stage, source, p, sheets.get(p.get("worksheet")), preview=True)
            counts[step.id] = values
            if step.spec.stage == "purge_run":
                values["derived"] = sum("/" in n for n in before)
    return dict(plan=desc, approval=token, counts=counts, decision="preview", exit_code=0), before, sheets


def _pool_guard(before, after):
    def allowed(root):
        return {(doc["task_id"], url, branch) for path, _ in select_archives(root)
                for doc in [review.read(path)] for url, branch in pool_member_keys(doc)}

    def keys(root):
        return {(r["task_id"], r["url"], r["branch"])
                for r in P1Archive(root)._load_pool_rows()}

    # Do not infer historical membership. Reject newly orphaned rows.
    if (keys(after) - allowed(after)) - (keys(before) - allowed(before)):
        raise ValueError("负池冲突，请在同一治理计划中明确撤除失效行")


def _prepare(plan, source, before, sheets, state):
    job = plan.layout.root
    backup, work = job / "before", job / "after"
    for folder in (backup, work):
        folder.mkdir()
    for name, expected in before.items():
        data = tx.checked(tx.safe_path(source, name))
        for folder in (backup, work):
            path = tx.safe_path(folder, name)
            path.parent.mkdir(parents=True, exist_ok=True)
            tx.publish(path, data)
            if tx.fingerprint(path) != expected:
                raise tx.Conflict("Snapshot changed")
    for step in plan.steps:
        params = step.params
        counts = gov.mutate(step.spec.stage, work, params, sheets.get(params.get("worksheet")))
        state["stages"][step.id] = dict(status="prepared", metrics=counts)
    _pool_guard(backup, work)
    after = tx.snapshot(work, _members(work, plan.steps))
    # A purge also retires only the derived members of the exact archived run.
    for name in before.keys() - after.keys():
        if "/" in name:
            tx.safe_path(work, name).unlink()
    for name in after:
        tx.checked(tx.safe_path(work, name))
    if _preview(plan, source)[0]["approval"] != state["approval"]:
        raise tx.Conflict("Inputs changed before commit")
    state.update(before=before, after=after,
                 worksheets={p.params["worksheet"]: tx.fingerprint(
                     tx.safe_path(source_folder(plan, p.params["worksheet"]), "review.jsonl"))
                     for p in plan.steps if p.params.get("worksheet")})
    return tx.journal(job / "orchestration/transaction.json", state, "prepared")


def _report(plan, state, *, rollback=False):
    phase = state["phase"]
    success = phase == ("rolled_back" if rollback else "committed")
    rows = {key: dict(row, status="passed" if phase == "committed" else "failed")
            for key, row in state["stages"].items()}
    result = dict(schema=1, plan=runner.describe(plan), identity=state["identity"],
                  decision="go" if success else "blocked", exit_code=0 if success else 1,
                  phase=phase, stages=rows, approval=state["approval"],
                  revalidation_required=phase == "committed" and state["before"] != state["after"],
                  changed=sum(state["before"].get(k) != state["after"].get(k)
                              for k in state["before"].keys() | state["after"].keys()))
    save(plan.layout.ledger, result)
    return result


def _identity(plan):
    return digest(runner.describe(plan))


def _pending(plan, reason):
    data = dict(schema=1, decision="insufficient", exit_code=2, identity=_identity(plan),
                pending=reason, plan=runner.describe(plan))
    save(plan.layout.ledger, data)
    return data


async def execute(plan, *, dry_run=False, resume=False, rollback=False, approval=None):
    source = source_folder(plan, plan.steps[0].params["source"])
    job = plan.layout.root
    mutating = any(s.spec.effect == "MUTATE" for s in plan.steps)
    external = any(s.spec.plugin == "task_execution" or s.params.get("onsite")
                   or s.params.get("perceptor", "rule") != "rule" for s in plan.steps)
    if plan.scope != "maintenance" or (dry_run and resume):
        raise ValueError("无效的操作模式")
    if rollback and not mutating:
        raise ValueError("只有治理事务支持回滚")
    if not resume and not rollback:
        preview, before, sheets = _preview(plan, source)
        if dry_run:
            return preview
        if mutating and not all(s.params["apply"] for s in plan.steps):
            return dict(preview, decision="preview", exit_code=2)
        if (mutating or external) and approval != preview["approval"]:
            return dict(preview, decision="unauthorized", exit_code=2)
    if mutating:
        lock = confined(source, Path("orchestration/run.lock"))
        if not dry_run:
            lock.parent.mkdir(exist_ok=True)
    guard = batch_lock(lock) if mutating and not dry_run else nullcontext()
    with guard, (exclusive(plan.layout.ledger, resume or rollback) if not dry_run else nullcontext()):
        path = confined(job, Path("orchestration/transaction.json"))
        if rollback or resume:
            if not path.is_file():
                if rollback:
                    raise ValueError("缺少事务")
                prior = review.read(plan.layout.ledger)
                if prior["identity"] != _identity(plan):
                    raise ValueError("计划发生变化")
                if not mutating and "outputs" in prior and "approval" in prior:
                    current = _preview(plan, source)[0]["approval"]
                    if (prior["approval"] != current or
                            prior["outputs"] != tx.snapshot(job, prior["outputs"])):
                        raise tx.Conflict("Committed diagnostics changed")
                    return prior
                return _pending(plan, "reconcile_unconfirmed_operation")
            if not mutating:
                raise tx.Conflict("Unexpected transaction")
            state = tx.load(path)
            if state["identity"] != _identity(plan) or not all(s.params["apply"] for s in plan.steps):
                raise ValueError("事务与配置不匹配")
            if not rollback and state["phase"] == "prepared":
                for name, expected in state["worksheets"].items():
                    if tx.fingerprint(tx.safe_path(source_folder(plan, name), "review.jsonl")) != expected:
                        return _pending(plan, "review_changed")
            if rollback:
                token = digest(["rollback", state["approval"], state["after"]])
                if dry_run or approval != token:
                    return dict(decision="preview" if dry_run else "unauthorized",
                                approval=token, exit_code=0 if dry_run else 2)
        else:
            if approval and _preview(plan, source)[0]["approval"] != approval:
                return _pending(plan, "source_changed")
            state = dict(identity=_identity(plan), approval=preview["approval"], stages={},
                         created_at=datetime.now(timezone.utc).isoformat())
            _pending(plan, "preparing")
            try:
                if mutating:
                    state = _prepare(plan, source, before, sheets, state)
                else:
                    from .plugins import diagnostics
                    rows = await diagnostics.run(plan, source, sheets, digest(before))
                    if _preview(plan, source)[0]["approval"] != state["approval"]:
                        raise tx.Conflict("Changed source")
                    outputs = tx.snapshot(job, [p.relative_to(job).as_posix() for p in job.rglob("*")
                                                if p.is_file() and p not in (plan.layout.ledger,
                                                                            plan.layout.ledger.with_suffix(".lock"))])
                    code = max(row["exit_code"] for row in rows.values())
                    result = dict(schema=1, plan=preview["plan"], identity=state["identity"],
                                  decision=("go", "blocked", "insufficient")[code], exit_code=code,
                                  stages=rows, outputs=outputs, approval=state["approval"])
                    if (job / "orchestration/evidence_todo.json").exists():
                        result["evidence_review"] = {"required": True,
                                                     "file": "orchestration/evidence_todo.json"}
                    save(plan.layout.ledger, result)
                    return result
            except Exception:
                return _pending(plan, "reconcile_preparation")
        try:
            members = _members(source, plan.steps)
            if members - (state["before"].keys() | state["after"].keys()):
                raise tx.Conflict("Unexpected source inputs")
            state = tx.settle(source, job, state, rollback=rollback)
        except (tx.Conflict, OSError):
            return _pending(plan, "reconcile_files")
        return _report(plan, state, rollback=rollback)
