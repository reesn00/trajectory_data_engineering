"""Independent review drafts, isolated derivations and diagnostics."""
import asyncio
import json
import uuid
from collections import Counter
from contextlib import ExitStack, closing
from urllib.parse import urlsplit

from trajectory_pipeline import storage
from trajectory_pipeline.assembler import builder
from trajectory_pipeline.evaluation.trajectory_eval import inputs, parse, record, verify
from trajectory_pipeline.executor import dual_run, probe, review_queue as queue
from trajectory_pipeline.executor.archive import P1Archive, scan_credentials, select_archives
from trajectory_pipeline.executor.branches import RunLedger
from trajectory_pipeline.executor.orchestrator import RunRecord
from trajectory_pipeline.executor.steps.search import Candidate
from trajectory_pipeline.executor.steps.visit import visit_site
from trajectory_pipeline.llm.client import LLMClient, LLMConfig
from trajectory_pipeline.perception import replay
from trajectory_pipeline.perception.factory import build_perceptor

from ..ledger import save
from ..transaction import checked, publish, safe_path
from .. import review
from ..layout import source_folder


def _replay(source, mode):
    names = ("rule", "llm") if mode == "both" else (mode,)
    decisions = []
    with ExitStack() as stack:
        client = stack.enter_context(closing(LLMClient(LLMConfig.from_env()))) if "llm" in names else None
        for path, _ in select_archives(source):
            title = review.read(path)["title"]
            engines = {k: build_perceptor(mode=k, target_title=title,
                                          client=client if k == "llm" else None) for k in names}
            decisions.extend(replay.replay_archive(path, engines))
        if client and client.breaker.open:
            return 1, {"checked": len(decisions), "circuit_open": 1}
    summary = replay.summarize(decisions)
    return (0 if summary.total else 2), dict(checked=summary.total, degraded=summary.degraded,
                                             verdicts=dict(summary.by_verdict),
                                             answered=dict(summary.answered),
                                             by_question=dict(summary.by_question))


async def _contract(source, params):
    if params["format"] == "views":
        for path in storage.views_dir(source).glob("*_meta.json"):
            archive = review.read(path).get("source_archive")
            if archive and safe_path(source, archive).parent != source:
                raise ValueError("轨迹来源必须位于本批目录")
        bundle = inputs.load_views(storage.views_dir(source), source, verify=True)
    elif params["format"] == "native":
        bundle = inputs.load_records(safe_path(source, "native/records.jsonl"))
    else:
        bundle = inputs.load_records(source / "records.jsonl")
    invalid = 0
    statuses = Counter()
    for raw in bundle.records:
        obj = record.parse_record(raw)
        if record.validate_record(obj).fatal:
            invalid += 1
            continue
        if obj.tool_surface.startswith("hermes-") or params["format"] == "native":
            from trajectory_pipeline.native_traces import rejection

            if params["onsite"]:
                raise ValueError("Hermes 节点仅支持离线证据核验")
            invalid += int(rejection(raw) is not None)
            continue
        if params["onsite"]:
            engine = build_perceptor(mode="rule", target_title=obj.title)
            sites = parse.sites_of(obj.messages, trajectory_id=obj.trajectory_id, perceptor=engine)
            async with verify.default_driver(obj.driver) as driver:
                results = await verify.verify_units(sites, record=obj, driver=driver, perceptor=engine)
            statuses.update(v.status for v in results.values())
            if not results or any(v.outcome is None for v in results.values()):
                invalid += 1
    return (1 if invalid else 0 if bundle.records else 2), dict(
        checked=len(bundle.records), invalid=invalid, onsite=dict(statuses))


async def _visit(driver, url, params, job, batch, run_id):
    task = params["task_id"]
    ledger = RunLedger(task_id=task)
    engine = build_perceptor(mode="rule", target_title=params["title"])
    run = RunRecord(task_id=task, title=params["title"], query="<proberun>",
                    search_url="<proberun>", user_prompt="", ledger=ledger,
                    perceptor=engine.name, driver=driver.name, provenance={"source": "proberun"})
    candidate = Candidate(url=url, text=url, rank=0, source_href=url)
    run.candidates = [candidate]
    run.candidate_source = "direct"
    run.visits.append(await visit_site(driver, engine, ledger, candidate, max_chars=20000))
    run.fingerprint = dict(getattr(driver, "fingerprint", {}) or {})
    path = P1Archive(job, subdir="proberun").write(run, task_id=task, run_id=run_id, batch_id=batch)
    return dict(run_id=run_id, path=path.relative_to(job).as_posix(), state="review_required")


async def _probes(name, params, source, job, batch):
    urls = list(dict.fromkeys(u.strip() for u in checked(source / "urls.txt").decode("utf-8-sig").splitlines()
                              if u.strip() and not u.strip().startswith("#")))[:params["limit"]]
    for url in urls:
        parts = urlsplit(url)
        if (parts.scheme not in ("http", "https") or not parts.hostname or parts.username is not None
                or verify.credential_reason(url) or scan_credentials(url)):
            raise ValueError("非法探针网址")
    counts = Counter()
    details = []
    todo = []
    for url in urls:
        timeout = params["timeout_s"]
        async with asyncio.timeout(timeout):
            if name == "staticprobe":
                result = await probe.probe(url, timeout_s=timeout)
                branch = probe.to_branch(result)
                details.append(dict(branch=branch, status=getattr(result, "status_code", None)))
                counts[branch or "no_branch"] += 1
            elif name == "mediaprobe":
                if not probe.ffprobe_available():
                    raise ValueError("缺少 ffprobe")
                result = await probe.probe_media(url, timeout_s=timeout, runner=probe.run_ffprobe_subprocess)
                branch = probe.to_media_branch(result)
                details.append(dict(branch=branch, media_count=len(getattr(result, "media_urls", ()))))
                counts[branch or "no_branch"] += 1
            else:
                async with verify.default_driver(params["driver"]) as driver:
                    if name == "mediabrowse":
                        result = await probe.probe_browser_media(driver, url, timeout_s=timeout)
                        branch = probe.to_browser_branch(result)
                        details.append(dict(branch=branch, media_count=getattr(result, "media_count", None),
                                            ok=getattr(result, "ok", None)))
                        counts[(branch or "no_branch") if result.ok else "unavailable"] += 1
                    elif name == "proberun":
                        run_id = uuid.uuid4().hex[:8]
                        pending = job / "orchestration/evidence_todo.json"
                        todo.append(dict(run_id=run_id, state="started",
                                         path=f"proberun/{params['task_id']}__{run_id}.json"))
                        save(pending, dict(batch_id=batch, items=todo))
                        todo[-1] = await _visit(driver, url, params, job, batch, run_id)
                        save(pending, dict(batch_id=batch, items=todo))
                    else:
                        try:
                            await driver.goto(url)
                            obs = await driver.observe(max_chars=20000)
                            facts = dict(video=obs.video_tag_count, iframe=obs.iframe_count,
                                         elements=len(obs.interactive_elements))
                            counts.update(facts)
                            details.append(facts)
                        finally:
                            await driver.close_tab()
    if details:
        save(job / "probe_results.json", dict(items=details))
    return (0 if urls and not counts["unavailable"] else 2), dict(checked=len(urls), counts=dict(counts), review_required=len(todo))


async def run(plan, source, sheets, fingerprint):
    job = plan.layout.root
    rows = None
    stages = {}
    for step in plan.steps:
        name, params = step.spec.stage, step.params
        code = 0
        if name.startswith("review_"):
            if name == "review_export":
                rows = review.review_rows(source)
            elif params["worksheet"]:
                rows = sheets[params["worksheet"]]
            if name == "review_prefill":
                queue.prefill(rows)
            elif name == "review_settle":
                originals = [r.get("verdict") for r in rows]
                queue.settle_same_site(rows)
                for choice, row in zip(originals, rows):
                    if row.get("verdict") != choice:
                        row["reviewed_by"] = "auto:settled"
                human = [r for r in rows if r.get("verdict") and r.get("reviewed_by")
                         and not r["reviewed_by"].lower().startswith("auto:")]
                if human:
                    review.verdicts(human)
                    if scan_credentials(json.dumps(human, ensure_ascii=False)):
                        raise ValueError("人工裁定含敏感字段")
                    queue.write_verdicts(job / "review.verdicts.jsonl", human)
            metrics = dict(total=len(rows), filled=sum(bool(r.get("verdict")) for r in rows))
        elif name == "failclosed":
            reports = builder.build_failclosed_all(source, target_root=job,
                archive_filter=[p.name for p, _ in select_archives(source)])
            metrics = dict(total=len(reports), written=sum(r.written for r in reports),
                           skipped=sum(len(r.skipped) for r in reports))
            code = 1 if any(s.startswith("<bad-archive>") for r in reports for s in r.skipped) else (
                0 if metrics["written"] else 2)
        elif name == "perception_replay":
            code, metrics = _replay(source, params["perceptor"])
        elif name == "compare_drivers":
            a = dual_run.summarize("source", source)
            b = dual_run.summarize("other", source_folder(plan, params["other"]))
            report = dual_run.compare(a, b)
            code = {"pass": 0, "fail": 1}.get(report["verdict"], 2)
            metrics = dict(paired=len(report["paired_task_ids"]), verdict=report["verdict"],
                           criteria=[item["result"] for item in report["criteria"]],
                           source_shares=a.branch_shares, other_shares=b.branch_shares)
        elif name == "trajectory_contract":
            code, metrics = await _contract(source, params)
        elif step.spec.plugin == "task_execution":
            code, metrics = await _probes(name, params, source, job, plan.batch_id)
        else:
            raise ValueError("未登记的独立操作")
        stages[step.id] = dict(status=("passed", "failed", "not_run")[code],
                               exit_code=code, metrics=metrics)
        if code:
            break
    if rows is not None:
        payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        if scan_credentials(payload):
            raise ValueError("复核工作稿包含敏感字段")
        publish(job / "review.jsonl", payload.encode())
        save(job / "source.json", dict(source=source.name, fingerprint=fingerprint))
    save(job / "report.json", stages)
    return stages
