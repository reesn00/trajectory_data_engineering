"""Offline regression cases from pinned local captures and verified E2E batches."""

import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from trajectory_pipeline.assembler.native import export_native
from trajectory_pipeline.assembler.native_views import task_views
from trajectory_pipeline.common.atomic import write_json_atomic, write_text_atomic
from trajectory_pipeline.evaluation.acceptance.scenarios import SCENARIOS, assess
from trajectory_pipeline.evaluation.trajectory_eval.native import evaluate_runs
from trajectory_pipeline.native_traces import project_run

from .e2e import evaluate, scenario_plan

_CAPTURES = (
    ("outputs/hermes_p16_live/real14/T012__2624ea75.json",
     "1b3b0634cdcade758a97920669f2069dcc4fc3710a5f6345beda5fe523f69595", ("paywall",)),
    ("outputs/hermes_p16_3/real16/T012__0cb50e7e.json",
     "2ca13a53647d5b7ec49152d144e971c64385eeaf3c6443addb21352dcbc3c825", ("wrong-video",)),
    ("outputs/hermes_p16_4_live/real17/T012__143248bd.json",
     "7c5707f1f9586259e3f0af9b503574fe0fd395869e0604c38e81961175c2b87c", ("preview", "ad-preview")),
    ("trajectory_pipeline/output/pipeline/task_20261222_12/T001__9d5075fc.json",
     "bf6db900d652e84b1fee091cd1e8feccdf7f23f1395cafa53ec47f01b1ecd0d3", ("rejected",)),
    ("trajectory_pipeline/output/pipeline/task_20261222_13/T001__92375793.json",
     "46afc0078e93a31326d1fe7f3675f2b2eb0f591a62a9c1516cb470f2327b207b", ("click",)),
)


def _historical(path, digest, cases):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("原始归档 SHA-256 不符")
    archive = json.loads(raw)
    if archive["executor_mode"] != "agent" or archive["driver"] != "camofox":
        raise ValueError("非真实 Agent/Camofox 归档")
    nodes = project_run(archive, path.name)
    events = []
    if "click" in cases or "rejected" in cases:
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "native"
            export_native([path], folder)
            # Browser sub-actions are reconciled by the view builder before counting controls.
            _, = task_views(folder)
            events = json.loads((folder / "records.jsonl").read_text("utf8"))["events"]
    task, = evaluate_runs({path.name: archive}).model_metrics["native"]["rubric_v2"]["runs"]
    rows = []
    for key in cases:
        result = assess(key, nodes, task, events)
        if result["status"] == "REVIEW":
            result.update(status="FAIL", detail="固定回归样本未检出预期证据，请检查场景识别逻辑。")
        rows.append(dict(scenario=key, source=str(path), scope="历史证据", **result))
    return rows


def run_suite(extra: list[str] | None = None) -> tuple[dict, int]:
    """Replay pinned regressions and optional scenario=batch pairs without invoking a judge."""
    batches = {}
    for arg in extra or []:
        key, _, batch = arg.partition("=")
        if key not in SCENARIOS or not batch or key in batches:
            raise ValueError("需要唯一的 场景=批次ID")
        batches[key] = batch
    defaults = {"directory": "e2e_001", "login": "e2e_login_03", "ad-main": "e2e_login_01",
                "search": "e2e_search_08"}
    plans = {k: scenario_plan(None if k == "directory" and v == "e2e_001" else k, v)
             for k, v in (defaults | batches).items()}
    out = Path("outputs/acceptance/suite") / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    rows = []
    for source, digest, cases in _CAPTURES:
        try:
            rows.extend(_historical(Path(source), digest, cases))
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            status = "REVIEW" if isinstance(exc, FileNotFoundError) else "FAIL"
            rows.extend(dict(scenario=k, source=source, scope="历史证据", status=status,
                             detail=f"无法回放，{exc}") for k in cases)
    for key, plan in plans.items():
        if not plan.layout.ledger.is_file():
            rows.append(dict(scenario=key, source=plan.batch_id, scope="E2E", status="REVIEW",
                             detail="本机缺少该批次的编排记录"))
            continue
        report = evaluate(plan, out / key, scenario=key)
        result = report.get("observation", dict(status="REVIEW", detail="未获得可核对的真实节点"))
        rows.append(dict(scenario=key, source=plan.batch_id, scope="E2E", e2e=report["status"], **result))
    def worst(states):
        return next((s for s in ("FAIL", "BLOCKED", "REVIEW") if s in states), "PASS")

    results = {}
    for key in SCENARIOS:
        states = {row["status"] for row in rows if row["scenario"] == key}
        results[key] = worst(states) if states else "REVIEW"
    status = worst(set(results.values()) | {r.get("e2e") for r in rows})
    summary = dict(status=status, counts=dict(Counter(results.values())), report=str(out / "report.md"))
    gaps = [key for key, state in results.items() if state != "PASS"]
    lines = [f"# Hermes 场景回归 · {status}", "",
             f'共 {len(results)} 个场景，{summary["counts"].get("PASS", 0)} 个断言通过。'
             "同场景多条记录取最差结果。历史归档只复核指定证据，完整验收结果单列。", "",
             "待核查或补采 " + ("、".join(gaps) if gaps else "无"), "",
             "| 场景 | 来源 | 断言 | 完整验收 | 证据与后续操作 |", "|---|---|---|---|---|"]
    for row in rows:
        key = row["scenario"]
        detail = row["detail"].replace("|", "｜").replace("\n", " ")
        verdict = f'[{row["e2e"]}]({key}/report.md)' if "e2e" in row else "—"
        lines.append(f'| {SCENARIOS[key].name} ({key}) | {row["scope"]} {row["source"]} | '
                     f'{row["status"]} | {verdict} | {detail} |')
    write_json_atomic(out / "report.json", dict(summary, scenarios=results, cases=rows))
    write_text_atomic(out / "report.md", "\n".join(lines) + "\n")
    return summary, {"PASS": 0, "FAIL": 1, "REVIEW": 2, "BLOCKED": 3}[status]
