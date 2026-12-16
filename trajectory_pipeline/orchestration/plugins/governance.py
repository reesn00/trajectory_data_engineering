"""Operate on a private batch snapshot. Publication is handled by the transaction coordinator."""
from contextlib import closing

from trajectory_pipeline.collection_clients import make_rationale_writer
from trajectory_pipeline.executor import downgrade, label_sync, pool_add, pool_drop, relabel
from trajectory_pipeline.executor import review_queue as queue
from trajectory_pipeline.executor.archive import P1Archive, REVIEWED_SUFFIX, select_archives
from trajectory_pipeline.executor.branches import BRANCH_PRECONDITION, precondition_failed
from trajectory_pipeline.executor.regeneration import _needs_reflection, _pending_steps, _regenerate_units
from trajectory_pipeline.llm.client import CircuitBreaker
from trajectory_pipeline.perception.replay import observation_of

from ..ledger import save
from ..review import read, verdicts


def _guard(doc, old):
    changes = []
    for before, row in zip(old["outcomes"], doc["outcomes"], strict=True):
        branch = row.get("branch")
        if branch == before.get("branch") or branch not in BRANCH_PRECONDITION:
            continue
        url = row.get("url")
        observations = [obs for v in doc.get("visits", ())
                        for obs in (v.get("site_obs"), v.get("player_obs"),
                                    *((s.get("observation")) for s in v.get("steps", ())))
                        if obs and obs.get("url") == url and obs.get("body_text")]
        if (not observations or precondition_failed(
                branch, observation_of(observations[-1]),
                observation_of(observations[-2]) if len(observations) > 1 else None)):
            changes.append(row)
    if changes:
        downgrade.apply_downgrades(doc, hits=changes, reason="治理时分支前置证据不足", dry_run=False)
    return len(changes)


def apply_review(root, rows):
    decisions = verdicts(rows)
    changed = downgraded = 0
    for path, reviewed in select_archives(root):
        doc = read(path)
        if not any(o.get("url") in decisions for o in doc["outcomes"]):
            continue
        result, stats = queue.apply_verdicts(doc, decisions)
        if result["outcomes"] == doc["outcomes"]:
            continue
        downgraded += _guard(result, doc)
        save(path if reviewed else path.with_suffix(REVIEWED_SUFFIX), result)
        changed += 1
    return dict(written=changed, downgraded=downgraded)


def regenerate(root, params, *, preview=False):
    todo = []
    for path, _ in select_archives(root):
        doc = read(path)
        for unit in _regenerate_units(doc):
            pending = _pending_steps(unit, params["only_old"])
            reflect = _needs_reflection(unit, params["only_old"])
            if pending or reflect:
                todo.append((path, doc, unit, pending, reflect))
    count = sum(len(steps) + reflect for _, _, _, steps, reflect in todo)
    if preview or not count:
        return dict(calls=count, written=0)
    if count > params["max_calls"]:
        raise ValueError("超出重生成预算")
    breaker = CircuitBreaker()
    writer, _ = make_rationale_writer(breaker)
    if writer is None:
        raise ValueError("模型不可用")
    docs = {}
    with closing(writer):
        for path, doc, unit, pending, reflect in todo:
            common = dict(user_prompt=doc.get("user_prompt", ""), target_title=doc.get("title", ""))
            history = []
            ids = {id(step) for step in pending}
            for step in unit["steps"]:
                action = step.get("action") or {}
                if id(step) in ids:
                    result = writer(action=action, history=list(history), **common)
                    if breaker.open or result.get("status") != "written":
                        raise ValueError("理由不可用")
                    step["rationale"] = result
                history.append((action, step.get("observation")))
            if reflect:
                result = writer.reflect(history=history, outcome=unit["outcome"], **common)
                if breaker.open or result.get("status") != "written":
                    raise ValueError("反思不可用")
                unit["write_reflection"](result)
            docs[path] = doc
    for path, doc in docs.items():
        save(path, doc)
    return dict(calls=count, written=len(docs))


def mutate(name, root, params, rows=None, *, preview=False):
    reason = params["reason"]
    if name == "review_apply":
        return dict(verdicts=len(verdicts(rows))) if preview else apply_review(root, rows)
    if name == "rationale_regen":
        return regenerate(root, params, preview=preview)
    if name == "sync_labels":
        results = label_sync.sync_to_root(root, dry_run=preview)
        return dict(fixed=sum(row["fixed"] for row in results))
    if name == "downgrade":
        select = downgrade.select_by_url(*params["urls"], branches=params["branches"])
        changes = downgrade.apply_to_root(root, select=select, reason=reason, dry_run=preview)
        return dict(downgraded=sum(row["downgraded"] for row in changes))
    if name == "relabel":
        originals = {} if preview else {p: read(p) for p in root.glob("*__*.json")}
        result = relabel.relabel_to_root(root, select=relabel.select_by_url(*params["urls"]),
                                         to_branch=params["to_branch"], reason=reason, dry_run=preview)
        if result["rejected"]:
            raise ValueError("不能跨判断点改判")
        for path, old in originals.items():
            doc = read(path)
            if _guard(doc, old):
                save(path, doc)
        return dict(relabelled=result["relabelled"], merged=result["merged"])
    if name == "pool_drop":
        result = pool_drop.drop_from_root(root, url_fragments=tuple(params["urls"]),
                                          task_id=params["task_id"], branch=params["branch"],
                                          reason=reason, dry_run=preview)
        return dict(selected=len(result["selected"]), dropped=result["dropped"])
    if name == "pool_add":
        result = pool_add.add_from_root(root, dry_run=preview)
        return dict(eligible=len(result["candidates"]) - len(result["skipped"]),
                    added=result["added"], rejected=len(result["skipped"]))
    if name == "purge_run":
        store = P1Archive(root)
        paths, rows = store.purge_run(params["run_id"])
        suffix = "__" + params["run_id"]
        paths = tuple(p for p in paths if p.name.endswith((suffix + ".json", suffix + REVIEWED_SUFFIX)))
        if any(read(p).get("run_id") != params["run_id"] for p in paths):
            raise ValueError("清理范围不匹配")
        if preview:
            return dict(archives=len(paths), pool_rows=len(rows))
        if not paths and not rows:
            return dict(removed=0, dropped=0)
        existed = store.negative_pool_path.exists()
        removed, dropped = store.apply_purge(paths, rows)
        if not existed and not rows:
            store.negative_pool_path.unlink(missing_ok=True)
        return dict(removed=removed, dropped=dropped)
    raise ValueError("未知治理操作")
