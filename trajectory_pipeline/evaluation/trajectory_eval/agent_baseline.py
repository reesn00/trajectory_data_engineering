"""Read-only historical Hermes run baseline and quality indexes."""

import hashlib
import json
from collections import Counter
from pathlib import Path

from trajectory_pipeline.common.atomic import write_json_atomic, write_text_atomic
from trajectory_pipeline.evaluation.trajectory_eval.acceptance import inspect_batch
from trajectory_pipeline.evaluation.trajectory_eval.agent_quality import grade_target
from trajectory_pipeline.evaluation.trajectory_eval.native import evaluate_runs
from trajectory_pipeline.executor.negative_rules import pool_member_keys
from trajectory_pipeline.native_traces import project_run
from trajectory_pipeline.sample_gate import has_native


def _rate(n, d):
    return dict(n=n, total=d, rate=round(n / d, 4) if d else None)


def _measure(items, key):
    values = [item[key] for item in items if type(item.get(key)) is int and item[key] >= 0]
    return dict(observed=len(values), total=sum(values) if values else None,
                mean=round(sum(values) / len(values), 2) if values else None)


def _summarize(runs):
    nodes = [n for r in runs for n in r["targets"]]
    steps = [s for n in nodes for s in n["steps"]]
    guided = [s for s in steps if s["suggested"] is not None]
    routes = [n["route"] for n in nodes if n["route"].get("offered")]
    switches = [r for r in routes if r["switched"]]
    nonfirst = [r for r in switches if r["nonfirst"]]
    controlled = [n["route"] for n in nodes if n["route"].get("controller_switched")]
    first = [r["targets"][0] for r in runs if r["targets"]]
    return dict(
        batches=len({str(Path(r["source"]).parent) for r in runs}),
        runs=len(runs), tasks=len({r["task_id"] for r in runs}), targets=len(nodes),
        success=_rate(sum(r["success"] for r in runs), len(runs)),
        first_verified=_rate(sum(n["assessment"] is not None for n in first), len(first)),
        verified=_rate(sum(n["assessment"] is not None for n in nodes), len(nodes)),
        complete=_rate(sum(n["complete"] for n in nodes), len(nodes)),
        paired=_rate(sum(n["paired"] for n in nodes), len(nodes)),
        ineffective=_rate(sum(s["ineffective"] for s in steps), len(steps)),
        followed=_rate(sum(s["suggested"] for s in guided), len(guided)),
        nominated=_rate(sum(r["nominated"] for r in routes), len(routes)),
        switched=_rate(len(switches), len(routes)),
        recovered=_rate(sum(r["recovered"] for r in switches), len(switches)),
        menu_changed=_rate(sum(r["menu_changed"] for r in routes), len(routes)),
        nonfirst=_rate(len(nonfirst), len(switches)),
        nonfirst_recovered=_rate(sum(r["recovered"] for r in nonfirst), len(nonfirst)),
        controller_recovered=_rate(sum(r["controller_recovered"] for r in controlled), len(controlled)),
        quality_yield=_rate(sum(n["grade"] in ("A", "B") for n in nodes), len(nodes)),
        training_yield=_rate(sum(n["selected"] for n in nodes), len(nodes)),
        grades=dict(Counter(n["grade"] for n in nodes)),
        causes=dict(Counter(n["cause"] for n in nodes)),
        flags=dict(Counter(f for s in steps for f in s["flags"])),
        issues=dict(Counter(f for n in nodes for f in n["issues"])),
        after_stop_by_control={
            label: _rate(sum("after_stop" in s["flags"] for s in group), len(group))
            for label, group in (
                ("recorded", [s for n in nodes if n["stop_control"] for s in n["steps"]]),
                ("unknown", [s for n in nodes if not n["stop_control"] for s in n["steps"]]),
            )
        },
        wait_ms=_measure(nodes, "wait_ms"),
        cost={k: _measure(runs, k) for k in ("elapsed_ms", "requests", "prompt_tokens", "completion_tokens")},
    )


def _batch(folder):
    if not (folder / "orchestration/collection.json").is_file():
        return {}, ["missing_journal"]
    try:
        report = inspect_batch(folder)
        if "runs" in report and not report["collection"]["problems"]:
            return {r["source"]: r for r in report["runs"]}, []
        return {}, report["problems"]
    except (ValueError, TypeError, OSError, KeyError, IndexError, AttributeError):
        return {}, ["invalid_batch"]


def _run(source, archive, nodes, checked, problems, digest):
    summary = evaluate_runs({source: archive}).model_metrics["native"]
    metrics, = summary["runs"]
    if not checked and not problems:
        problems = ["not_committed"]
    pool = pool_member_keys(archive)
    targets = []
    for i, node in enumerate(nodes):
        target = grade_target(node, following=nodes[i + 1] if i + 1 < len(nodes) else None,
                              pool=pool, business_success=metrics["business_success"])
        target["selected"] = not problems and target["grade"] in ("A", "B") and target["rejection"] is None
        targets.append(target)
    info = archive.get("provenance") or {}
    return dict(source=source, sha256=digest, batch_id=archive.get("batch_id"),
                task_id=archive["task_id"], run_id=archive["run_id"], problems=problems,
                task_type=info.get("task_type") or info.get("task_scope") or "unknown",
                scope=info.get("scope") or archive.get("discovery_path") or "unknown",
                success=metrics["business_success"], targets=targets, elapsed_ms=archive.get("elapsed_ms"),
                **{k: metrics["execution"][k] for k in ("requests", "prompt_tokens", "completion_tokens")})


def baseline(root: Path) -> dict:
    """Aggregate historical runs, separating diagnostic archives from audited collections."""
    root = root.resolve(strict=True)
    runs, excluded, batches = [], [], {}
    ids, trajectories = set(), set()
    paths = sorted(root.rglob("*__*.json"),
                   key=lambda p: (not (p.parent / "orchestration/collection.json").is_file(), p))
    for path in paths:
        source = path.relative_to(root).as_posix()
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            excluded.append(dict(source=source, reason="unsafe_path"))
            continue
        try:
            data = path.read_bytes()
            archive = json.loads(data)
            if not isinstance(archive, dict) or not has_native(archive):
                continue
            nodes = [n for n in project_run(archive, source) if n["meta"]["execution"]["role"] == "target"]
            if not nodes or any(n["meta"]["execution"]["fixture"] for n in nodes):
                excluded.append(dict(source=source, reason="fixture_or_no_target"))
                continue
            identity = (archive["task_id"], archive["run_id"])
            node_ids = [n["trajectory_id"] for n in nodes if n.get("trajectory_id")]
            if identity in ids or trajectories.intersection(node_ids) or len(node_ids) != len(set(node_ids)):
                excluded.append(dict(source=source, reason="duplicate_identity"))
                continue
            if path.parent not in batches:
                batches[path.parent] = _batch(path.parent)
            checked, problems = batches[path.parent]
            row = _run(source, archive, nodes, checked.get(path.name), problems,
                       hashlib.sha256(data).hexdigest())
        except (ValueError, KeyError, IndexError, TypeError, AttributeError, OSError) as exc:
            excluded.append(dict(source=source, reason="invalid_archive", error=type(exc).__name__))
            continue
        ids.add(identity)
        trajectories.update(node_ids)
        runs.append(row)
    audited = [r for r in runs if not r["problems"]]
    nodes = [n for r in runs for n in r["targets"]]
    by_host = {}
    for host in sorted({n["host"] or "unknown" for n in nodes}):
        group = [n for n in nodes if (n["host"] or "unknown") == host]
        by_host[host] = dict(verified=_rate(sum(n["assessment"] is not None for n in group), len(group)),
                             wait_ms=_measure(group, "wait_ms"), causes=dict(Counter(n["cause"] for n in group)))
    groups = {key: {v: _summarize([r for r in runs if r[key] == v]) for v in sorted({r[key] for r in runs})}
              for key in ("task_id", "task_type", "scope")}
    return dict(history=_summarize(runs), audited=_summarize(audited), by_host=by_host,
                groups=groups, excluded=excluded, runs=runs)


def _fraction(metric):
    if not metric["total"]:
        return "无样本"
    return f'{metric["n"]}/{metric["total"]}（{metric["rate"]:.1%}）'


def _markdown(report, indexes):
    all_runs, checked = report["history"], report["audited"]
    lines = [
        "# Hermes 执行与轨迹质量基线", "",
        f"共 {all_runs['batches']} 个历史批次，{all_runs['tasks']} 个任务编号。重复运行按独立运行计数。",
        "归档核验列仅统计可核对批次提交、完整性及负例池的运行。业务失败仍保留在分母中。",
        "", "| 指标 | 历史 | 归档核验 |", "|---|---:|---:|",
        f"| 运行 / 目标站轨迹 | {all_runs['runs']} / {all_runs['targets']} "
        f"| {checked['runs']} / {checked['targets']} |",
    ]
    for key, label in [
        ("success", "任务成功"), ("first_verified", "首站验证"), ("verified", "目标站验证"),
        ("complete", "消息完整"), ("paired", "工具调用配对"), ("ineffective", "无效请求"),
        ("followed", "有建议时采纳建议"), ("nominated", "有候选时主动提名"),
        ("switched", "有候选时实际切换"), ("recovered", "切换后下一站验证通过"),
        ("menu_changed", "候选菜单顺序变化"), ("nonfirst", "模型切换到非原首选项"),
        ("nonfirst_recovered", "跨序切换后验证通过"), ("controller_recovered", "控制器重排切换后验证通过"),
        ("quality_yield", "A/B 级占比"), ("training_yield", "训练候选产出率"),
    ]:
        lines.append(f"| {label} | {_fraction(all_runs[key])} | {_fraction(checked[key])} |")
    lines.extend(["", "## 站点表现", "", "| 站点 | 正片验证 | 等待时间合计（秒） | 有等待记录的节点 |",
                  "|---|---:|---:|---:|"])
    for host, group in report["by_host"].items():
        wait = group["wait_ms"]
        seconds = "未知" if wait["total"] is None else f'{wait["total"] / 1000:.1f}'
        lines.append(f"| {host} | {_fraction(group['verified'])} | {seconds} | {wait['observed']} |")
    lines.extend(["", "## 轨迹筛选", "", "| 等级 | 历史 | 归档核验 |", "|---|---:|---:|"])
    for grade in "ABCDF":
        lines.append(f"| {grade} | {all_runs['grades'].get(grade, 0)} | {checked['grades'].get(grade, 0)} |")
    lines.extend(["", "清单仅引用归档与轨迹编号，未写入训练集或负例池。", ""])
    for name, rows in indexes.items():
        lines.append(f"- [{name}]({name}.jsonl) 共 {len(rows)} 条")
    lines.extend(["", "## 历史执行开销", "", "| 指标 | 合计 | 每次运行均值 | 已记录运行数 |",
                  "|---|---:|---:|---:|"])
    for name, stat in all_runs["cost"].items():
        if stat["observed"]:
            lines.append(f"| {name} | {stat['total']} | {stat['mean']} | {stat['observed']} |")
    lines.extend(["", "## 历史结果与归因", ""])
    for cause, count in sorted(all_runs["causes"].items()):
        lines.append(f"- {cause} 共 {count} 条")
    lines.extend(["", "缺失指标不按零计算。被拦截的请求计入无效请求，同一请求的多个问题只计一次。",
                  "建议采纳仅检查动作与参数，无法单凭采纳判断决策是否最优。",
                  "详见 [逐步检查及排除记录](baseline.json)。", ""])
    return "\n".join(lines)


def write_baseline(report: dict, output: Path) -> None:
    """Write only derived metrics and references. No training or pool files are modified."""
    output.mkdir(parents=True, exist_ok=True)
    names = ("training_candidates", "business_negatives", "recovery_candidates", "review", "quarantine")
    indexes = {name: [] for name in names}
    for run in report["runs"]:
        for node in run["targets"]:
            index = ("training_candidates" if node["selected"] else
                     "quarantine" if node["grade"] == "F" else
                     "business_negatives" if node["negative"] and not run["problems"] else
                     "recovery_candidates" if node["grade"] == "C" and not run["problems"] else "review")
            ref = {k: run[k] for k in ("source", "sha256", "task_id", "run_id")}
            ref.update({k: node[k] for k in ("trajectory_id", "index", "grade", "cause", "negative")})
            ref["batch_problems"] = run["problems"]
            indexes[index].append(ref)
    write_json_atomic(output / "baseline.json", report)
    write_text_atomic(output / "baseline.md", _markdown(report, indexes))
    for name, rows in indexes.items():
        write_text_atomic(output / (name + ".jsonl"), "".join(
            json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
