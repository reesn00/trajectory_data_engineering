"""Execute the single-case acceptance policy without approving a production review."""

import asyncio
import json
from contextlib import closing, nullcontext
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from trajectory_pipeline.assembler.native import export_native
from trajectory_pipeline.assembler.retrieval_view import ControlMismatch
from trajectory_pipeline.common.atomic import write_text_atomic
from trajectory_pipeline.evaluation.acceptance.checks import check_controls, check_training, ls_preview
from trajectory_pipeline.evaluation.acceptance.scenarios import SCENARIOS, assess
from trajectory_pipeline.evaluation.acceptance.report import finding, publish
from trajectory_pipeline.evaluation.acceptance.semantic import judge
from trajectory_pipeline.evaluation.judge_backend import judge_client_from_env
from trajectory_pipeline.evaluation.ls_bridge.exporter import ProjectionMismatch
from trajectory_pipeline.evaluation.trajectory_eval.acceptance import collection_summary
from trajectory_pipeline.evaluation.trajectory_eval.native import evaluate_paths
from trajectory_pipeline.evaluation.trajectory_eval.report import fingerprint
from trajectory_pipeline.executor.hermes_runtime import HERMES_REVISION, PLUGIN_VERSION
from trajectory_pipeline.executor.plan import load_plan
from trajectory_pipeline.llm.client import LLMUnavailable
from trajectory_pipeline.orchestration import config, planner, runner
from trajectory_pipeline.orchestration.ledger import digest
from trajectory_pipeline.orchestration.planner import Plan
from trajectory_pipeline.storage.read_training import training_rows

_INVALID = (ValueError, TypeError, KeyError, IndexError, AttributeError, OSError, ProjectionMismatch)
_EXTERNAL = {"model_unavailable", "hermes_unavailable", "driver_unavailable", "quota_exhausted",
             "circuit_open", "hermes_not_configured"}


def _read(path):
    return json.loads(path.read_text("utf-8"))


def _rows(path):
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def _sources(plan, ledger, rows):
    if digest(ledger["plan"]) != ledger["identity"] or digest(runner.describe(plan)) != ledger["identity"]:
        raise ValueError("批次执行配置与用例不符")
    refs = {}
    for step in plan.steps:
        stage = ledger["stages"].get(step.id, {})
        status = stage.get("status")
        if step.spec.stage == "evidence_review" and status == "paused":
            break
        if status != "passed":
            reasons = [f["code"] for f in stage.get("findings", [])]
            blocked = bool(set(reasons) & _EXTERNAL)
            code = {"plan": "ENG01", "check_archives": "ENG04", "native": "ENG05"}.get(step.id, "ENG02")
            rows.append(finding(code, "BLOCKED" if blocked else "REVIEW" if status == "paused" else "FAIL",
                                f"{status} {', '.join(reasons)}", f"run.json stages.{step.id}"))
            return None
        try:
            refs.update(runner.restore(plan, step, stage))
        except _INVALID as exc:
            code = {"plan": "ENG01", "native": "ENG05"}.get(step.id, "ENG04")
            rows.append(finding(code, "FAIL", f"已登记文件或指纹不匹配（{type(exc).__name__}）",
                                f"run.json stages.{step.id}"))
            return None
        if step.spec.stage == "sample":
            generated = load_plan(refs["plan"].path)
            generated.require_batch(plan.batch_id)
            if len(generated.tasks) != 1 or generated.skips:
                rows.append(finding("ENG01", "FAIL", "预期恰好一个可执行任务", "plan.json"))
                return None
            rows.append(finding("ENG01", "PASS", generated.tasks[0].prompt_text, "plan.json"))
    paths = [plan.layout.root / f for f in refs["p1_root"].files]
    if len(paths) != 1 or collection_summary(plan.layout.root)["problems"]:
        raise ValueError("采集任务数量或提交记录不一致")
    archive = _read(paths[0])
    task = generated.tasks[0]
    if (archive["task_id"], archive["user_prompt"], archive["title"], archive["query"]) != (
            task.task_id, task.prompt_text, task.title, task.search_query):
        rows.append(finding("ENG01", "FAIL", "执行与计划的任务、提示词、作品或检索词不一致", paths[0].name))
        return None
    rows.append(finding("ENG02", "PASS", "生成、预检、执行和存档检查通过", "run.json"))
    rows.append(finding("ENG04", "PASS", "单任务提交记录、事件及归档指纹一致", paths[0].name))
    return paths, archive


def _outcome(run, task, rows):
    levels = [n["playback_level"] for n in task["nodes"] if n["role"] == "target"]
    quality = run["answer_quality"] or {}
    issues = quality.get("issues", [])
    claims = "、".join(
        f'{c.get("trajectory_id", "")} {c["code"]}「{c["quote"]}」({c["evidence"]})'.strip()
        for c in quality.get("claims", [])
    )
    if set(task["flags"]) & {"F4", "F5", "F6"} or issues:
        rows.append(finding("H10", "FAIL", f'{issues} {task["flags"]} {claims}', "retrieval.answer"))
    elif claims:
        rows.append(finding("H10", "REVIEW", f"缺少独立证据，{claims}", "retrieval.answer"))
    elif not quality.get("complete"):
        rows.append(finding("H10", "REVIEW", "缺少可核实的最终答复", "retrieval.answer"))
    else:
        rows.append(finding("H10", "PASS", "答复已与验证网址和剧集范围核对", "retrieval.answer"))
    if set(task["flags"]) & {"F4", "F5"}:
        state = "FAIL"
    elif "E4" in levels and run["business_success"]:
        state = "PASS"
    elif quality.get("urls"):
        state = "FAIL"
    elif run["task_branch"] in {"blocked", "subscription_wall", "login_required", "partial_free",
                                 "captcha", "geo_blocked"}:
        state = "BLOCKED"
    else:
        state = "REVIEW"
    branch = run["task_branch"] or ("成功" if run["business_success"] else "未确认")
    reasons = [n["items"]["D3"]["reason"] for n in task["nodes"] if n.get("items") and n["role"] == "target"]
    rows.append(finding("H09", state, f"播放等级 {levels}，任务分支 {branch}，依据 {reasons}", "visits"))
    return state


def _verify_export(paths, folder, files):
    with TemporaryDirectory() as tmp:
        rebuilt = Path(tmp) / "native"
        expected, _ = export_native(paths, rebuilt, audit_reference=folder)
        if ({p.name for p in files} != {p.name for p in expected}
                or set(folder.iterdir()) != set(files)
                or any(p.read_bytes() != (folder / p.name).read_bytes() for p in expected)):
            raise ValueError("重新组装与交付文件不同")


def _evaluate(plan, out, rows, meta, client):
    root = plan.layout.root
    ledger = _read(plan.layout.ledger)
    meta["production_review"] = ledger["stages"].get("evidence_review", {}).get("status", "not_run")
    source = _sources(plan, ledger, rows)
    if source is None:
        return
    paths, archive = source
    meta["archive_hash"] = fingerprint(archive)
    folder = out / "native"
    original = root / "native"
    reference = original if original.exists() else None
    files, metrics = export_native(paths, folder, audit_reference=reference)
    _verify_export(paths, folder, files)
    if reference and (set(reference.iterdir()) != {reference / p.name for p in files}
                      or any(p.read_bytes() != (reference / p.name).read_bytes() for p in files)):
        raise ValueError("与正式 native 产物不一致")
    records = _rows(folder / "nodes.jsonl")
    actual = (archive["executor_mode"] == "agent" and archive["driver"] == "camofox"
              and not archive.get("provenance", {}).get("fixture") and records
              and all(not n["meta"]["execution"]["fixture"]
                      and n["meta"].get("hermes_revision") == HERMES_REVISION
                      and n["meta"].get("plugin_version") == PLUGIN_VERSION
                      and (n["meta"].get("usage") or {}).get("requests", 0) > 0 for n in records))
    if not actual:
        rows.append(finding("ENG03", "FAIL" if records else "REVIEW",
                            "无法确认真实 Hermes 调用、插件版本或运行来源", "nodes.jsonl"))
    else:
        rows.append(finding("ENG03", "PASS", f"Hermes {HERMES_REVISION[:12]} / Camofox {PLUGIN_VERSION}"))
    summary = evaluate_paths(paths, records=records, training_root=folder).model_metrics["native"]
    run, = summary["runs"]
    task, = summary["rubric_v2"]["runs"]
    if actual and "scenario" in meta:
        record, = _rows(folder / "records.jsonl")
        scenario = meta["scenario"]
        observation = assess(scenario, records, task, record["events"])
        meta["observation"] = observation
        rows.append(finding("SC01", observation["status"], observation["detail"], observation["node"]))
    meta.update(metrics=metrics, rubric=summary["rubric_v2"]["version"],
                business_success=run["business_success"], legacy_decision=ledger["decision"])
    playback = _outcome(run, task, rows)
    for node in task["nodes"]:
        for code, dim in (("H02", "A1"), ("H03", "A2"), ("H04", "A4"), ("H05", "A5")):
            errors = node["items"][dim]["reasons"]
            if errors:
                rows.append(finding(code, "FAIL", "、".join(errors), node["trajectory_id"]))
    pairs = list(training_rows(folder))
    admitted = {node["trajectory_id"] for node, _ in pairs}
    for node in task["nodes"]:
        if node["trajectory_id"] not in admitted and node["items"]["B3"]["controls"]:
            rows.append(check_controls(node))
    if not pairs:
        status = "BLOCKED" if playback == "BLOCKED" else "FAIL"
        reasons = [r.get("rejection") for r in _read(folder / "quality.json")["nodes"]]
        rows.append(finding("ENG05", status, f"没有生成训练样本，拒收原因 {reasons}", "quality.json"))
        return
    if len(pairs) != metrics["training"] or metrics["runs"] != 1:
        raise ValueError("训练行数与任务数量不符")
    rows.append(finding("ENG05", "PASS", f"两次组装字节一致，共 {len(pairs)} 条训练样本。"))
    verdicts = {v["trajectory_id"]: v for v in task["nodes"]}
    samples = []
    notes = []
    supervision = _rows(folder / "supervision.jsonl")
    for line, (node, sample) in enumerate(pairs, 1):
        uid = node["trajectory_id"]
        samples.append(sample)
        rows.extend(check_training(sample, node, verdicts[uid], line))
        note = supervision[line - 1].get("action_summaries")
        if note is not None:
            notes.append(note)
    if notes and len(notes) != len(samples):
        rows.append(finding("ENG06", "FAIL", "动作说明覆盖不完整", "supervision.jsonl"))
        return
    sidecar = out / "action_summaries.jsonl"
    write_text_atomic(sidecar, "".join(json.dumps(n, ensure_ascii=False) + "\n" for n in notes))
    covered = not notes or all(
        [i for i, m in enumerate(s["messages"]) if m.get("tool_calls")]
        == [v["message"] for v in n["items"]]
        for s, n in zip(samples, notes, strict=True))
    if _rows(sidecar) != notes or _rows(folder / "training.jsonl") != samples or not covered:
        rows.append(finding("ENG06", "FAIL", "动作覆盖或原始内容发生变化", sidecar.name))
        return
    if not notes:
        rows.append(finding("ENG06", "PASS", "训练行不含合成动作说明。", sidecar.name))
    else:
        count = sum(item["text"] is not None for n in notes for item in n["items"])
        repeats = [(n["trajectory_id"], right["message"]) for n in notes
                   for left, right in zip(n["items"], n["items"][1:])
                   if left["text"] and left["text"] == right["text"]]
        if repeats:
            rows.append(finding("ENG06", "REVIEW", f"连续动作说明重复，请核对重试依据 {repeats}", sidecar.name))
        else:
            rows.append(finding("ENG06", "PASS", f"训练行补充 {count} 条说明，原始执行记录未改动。", sidecar.name))
    meta.update(training_hash=fingerprint(samples), annotations_hash=fingerprint(notes))
    if meta["training_hash"] != summary["training_hash"]:
        raise ValueError("评分输入与训练样本指纹不同")
    try:
        if ls_preview(out, samples) != summary["target_hashes"]:
            raise ValueError("Scout and audit input mismatch")
    except _INVALID as exc:
        rows.append(finding("ENG07", "FAIL", f"本地导出或内容比对失败 {type(exc).__name__}"))
    else:
        meta["target_hashes"] = summary["target_hashes"]
        rows.append(finding("ENG07", "PASS", "审计与 Scout 样本指纹一致，LS 本地导出与训练行逐字一致。"))
    if actual and not any(r["status"] == "FAIL" for r in rows):
        meta["judge_model"] = getattr(getattr(client, "cfg", None), "model", None)
        rows.extend(judge(samples, notes, client))
    if (_rows(sidecar) != notes or _rows(folder / "training.jsonl") != samples
            or fingerprint(_read(paths[0])) != meta["archive_hash"]):
        rows.append(finding("ENG05", "FAIL", "评估期间原件或验收输入发生变化"))


def evaluate(plan: Plan, out: Path, *, client: object | None = None, live: bool = False,
             scenario: str | None = None) -> dict:
    """Create an isolated report and training preview without modifying the source batch."""
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    meta = dict(batch=plan.batch_id, mode="live" if live else "replay")
    if scenario:
        meta["scenario"] = scenario
    try:
        _evaluate(plan, out, rows, meta, client)
    except ControlMismatch as exc:
        rows.append(finding("H08", "FAIL", str(exc), "events"))
    except _INVALID as exc:
        code = "ENG05" if any(r["code"] == "ENG04" for r in rows) else "ENG04"
        reason = str(exc)[:240] if isinstance(exc, ValueError) else type(exc).__name__
        rows.append(finding(code, "FAIL", f"归档或投影校验异常 {reason}", plan.batch_id))
    return publish(out, rows, meta)


def scenario_plan(scenario: str | None, batch_id: str) -> Plan:
    cfg = config.load("collect_delivery" if scenario else "e2e_acceptance")
    cfg.run = config.Run(batch_id=batch_id)
    if scenario:
        spec = SCENARIOS[scenario]
        stages = {s.id: s for s in cfg.stages}
        stages["plan"].params.update(n=1, seed=spec.seed)
        stages["run"].params.update(hermes_target_hosts=list(spec.hosts))
        if scenario == "login":
            stages["plan"].params.update(login_check=True)
        if spec.entry_query:
            stages["plan"].params.update(entry_query=spec.entry_query)
            stages["run"].params.update(engine="bing")
    plan = planner.plan(cfg)
    if scenario not in ("login", "search") or not plan.layout.ledger.is_file():
        return plan
    # Old batches used the same generation and host settings as these unmodified cases.
    legacy = SCENARIOS["ad-main" if scenario == "login" else "click"]
    stages["plan"].params.pop("entry_query", None)
    stages["plan"].params.pop("login_check", None)
    stages["plan"].params.update(seed=legacy.seed)
    stages["run"].params.pop("engine", None)
    stages["run"].params.update(hermes_target_hosts=list(legacy.hosts))
    previous = planner.plan(cfg)
    if digest(runner.describe(previous)) == _read(plan.layout.ledger).get("identity"):
        return previous
    return plan


def run_case(mode: str, batch_id: str | None, online: bool, scenario: str | None = None) -> tuple[dict, int]:
    """Run one real task or re-evaluate an immutable E2E batch."""
    if mode not in ("run", "replay"):
        raise ValueError("未知验收模式")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    prefix = f"e2e_{scenario}_" if scenario else "e2e_"
    plan = scenario_plan(scenario, batch_id or prefix + stamp)
    live = mode == "run"
    if live:
        if plan.layout.root.exists():
            raise ValueError("批次已存在，请使用 replay 或更换批次 ID")
        asyncio.run(runner.execute(plan))
    elif not batch_id or not plan.layout.ledger.is_file():
        raise ValueError("回放需要已存在的 E2E 批次 ID")
    try:
        client = judge_client_from_env() if online else None
    except LLMUnavailable:
        client = None
    out = Path("outputs") / "acceptance" / plan.batch_id / stamp
    with closing(client) if client else nullcontext():
        result = evaluate(plan, out, live=live, client=client, scenario=scenario)
    summary = dict(status=result["status"], counts=result["counts"], report=str(out / "report.md"))
    return summary, {"PASS": 0, "FAIL": 1, "REVIEW": 2, "BLOCKED": 3}[result["status"]]
