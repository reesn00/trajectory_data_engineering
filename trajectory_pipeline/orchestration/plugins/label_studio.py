"""Label Studio writes are journaled before sending. Resume only reads remote state."""
from pathlib import Path
from urllib.parse import urlsplit

from trajectory_pipeline.evaluation.calibration import evidence
from trajectory_pipeline.evaluation.golden_ls import dataset, exporter, label_config, projects, verdicts
from trajectory_pipeline.evaluation.ls_bridge import client, refresh, settings
from trajectory_pipeline.evaluation.ls_bridge import exporter as scout
from trajectory_pipeline.executor.archive import scan_credentials

from ..ledger import digest, save
from ..golden_io import frozen, lines
from ..planner import Step


def destination():
    cfg = settings.load_settings()
    url = urlsplit(cfg.base_url)
    if url.scheme not in ("http", "https") or not url.hostname or url.username is not None or url.query or url.fragment:
        raise ValueError("Invalid LS destination")
    return dict(endpoint=digest(cfg.base_url), enabled=cfg.is_push_enabled())


def require(value):
    if not value:
        raise ValueError("Unconfirmed remote operation")


def scout_upload_plan(step: Step, data: Path, *, cfg: settings.LSSettings | None = None) -> scout.ExportPlan:
    """Construct the candidate payload used by preview and upload."""
    cfg = cfg or settings.load_settings()
    purpose = step.params.get("purpose")
    buckets = {
        "manual_review": ("positive", "negative", "quarantine"),
        "release_delivery": ("positive", "negative"),
    }.get(purpose)
    plan = scout.export_batch(data / "scout", settings=cfg, views_root=data,
                              task_views_root=data, limit=step.params["limit"], buckets=buckets)
    if not plan.tasks or plan.rejected or plan.skipped:
        raise ValueError("Scout payload is empty or failed export validation")
    require(len(plan.tasks) <= cfg.upload.dry_run_skip_threshold)
    return plan


def checkpoint(state, ledger, request):
    state.update(phase="request", request=request, request_digest=digest([state["approval"], request]))
    save(ledger, state)


def project(api, title, xml, *, create=False):
    listing = api.list_projects()
    require(len(listing) < 100)
    matches = [r for r in listing if r["title"] == title]
    if not matches and create:
        api.create_project(title=title, label_config=xml)
        return project(api, title, xml)
    require(len(matches) == 1)
    pid = int(matches[0]["id"])
    saved = api.get_project(pid)
    require(saved["title"] == title and label_config.label_config_matches(saved["label_config"], xml))
    return pid


def task_hash(data):
    return digest({k: v for k, v in data.items() if k != "uploaded_at"})


def prediction_hash(pred):
    return digest({k: pred.get(k) for k in ("result", "score", "model_version")})


def index(api, pid):
    rows = {}
    for task in api.list_project_tasks(pid):
        data = task.get("data") or {}
        key = data.get("sample_id")
        if key:
            require(key not in rows)
            rows[key] = task
    return rows


def confirm(api, pid, expected, *, send_predictions=None):
    current = index(api, pid)
    ids = []
    for key, row in expected.items():
        task = current[key]
        tid = int(task["id"])
        require(task_hash(task["data"]) == row["data"] and row.get("id", tid) == tid)
        ids.append(tid)
        if row.get("prediction"):
            existing = api.list_task_predictions(tid)
            if not existing and send_predictions and key in send_predictions:
                api.import_predictions(pid, [dict(send_predictions[key], task=tid)])
                existing = api.list_task_predictions(tid)
            require(len(existing) == 1 and prediction_hash(existing[0]) == row["prediction"])
    require(len(ids) == len(set(ids)))
    return ids


def run(step, root, data, ledger, state, resume):
    p, name = step.params, step.spec.stage
    if resume:
        require(state.get("request_digest") == digest([state["approval"], state["request"]]))
    cfg = settings.load_settings()
    if step.spec.effect == "EXTERNAL_WRITE":
        require(cfg.is_push_enabled() and p["apply"] and p["owner"])
    api = client.build_client(cfg)
    pid = p.get("project_id")
    gold, feedback = root / "golden", root / "feedback"
    if step.spec.plugin != "evaluation":
        version, scope = p["version"], p["scope"]
        title = projects.project_title(version, scope)
        xml = label_config.render_label_config(scope=scope)
        records = frozen(gold, version, scope)
        if name == "ls_init_project":
            request = dict(title=title, xml=digest(xml))
            if resume:
                require(state["request"] == request)
            else:
                checkpoint(state, ledger, request)
            pid = project(api, title, xml, create=not resume)
            state["receipt"] = dict(project_id=pid, version=version, scope=scope)
            return 0
        require(project(api, title, xml) == pid)
        if name == "ls_export_annotations":
            records = verdicts.parse_export(api.export_project_json(pid),
                                            gold_rows={r["golden_id"]: r for r in records})
            ids = [r["golden_id"] for r in records]
            require(ids and len(set(ids)) == len(ids) and set(ids).issubset(
                {r["golden_id"] for r in frozen(gold, version, scope)}))
            require(not scan_credentials(verdicts.dump_jsonl(records)))
            lines(feedback / f"v{version}_{scope}_export.jsonl", records)
            return 0
    else:
        require(api.get_project(pid)["title"] == cfg.project_title)
    if resume:
        require(state["request"]["project_id"] == pid)
        expected = state["request"]["expected"]
        ids = confirm(api, pid, expected)
    elif name == "ls_refresh":
        plan = refresh.plan_refresh(data / "scout", client=api, project_id=pid,
                                    task_views_root=data, limit=p["limit"])
        require(plan.items and not plan.failed)
        expected = {item.sample_id: dict(data=task_hash(item.new_data), id=item.ls_task_id,
                    prediction=prediction_hash(item.new_prediction) if item.prediction_id and
                    item.new_prediction else None) for item in plan.items}
        require(len(expected) == len(plan.items))
        current = index(api, pid)
        for key, item in expected.items():
            require(current[key]["id"] == item["id"] and not api.list_task_annotations(item["id"]))
        checkpoint(state, ledger, dict(project_id=pid, expected=expected))
        require(not refresh.apply_refresh(plan, client=api)["failed"])
        ids = confirm(api, pid, expected)
    else:
        if step.spec.plugin == "evaluation":
            plan = scout_upload_plan(step, data, cfg=cfg)
        else:
            build = exporter.export_trajectory_rows if scope == "trajectory" else exporter.export_golden_rows
            plan = build(records, version_meta=dataset.version_meta(version, root=gold),
                         clauses=evidence.load_clauses(), p2_root=data, task_views_root=data,
                         scan_settings=cfg.credential_scan).plan
        require(plan.tasks and not plan.rejected and not plan.skipped)
        require(len(plan.tasks) <= cfg.upload.dry_run_skip_threshold)
        preds = {pred["task"]: pred for pred in plan.predictions}
        expected = {}
        existing = index(api, pid)
        fresh = []
        for task in plan.tasks:
            content = task["data"]
            key = content["sample_id"]
            require(key and key not in expected)
            expected[key] = dict(data=task_hash(content),
                                 prediction=prediction_hash(preds[key]) if key in preds else None)
            if key not in existing:
                fresh.append(task)
            else:
                require(task_hash(existing[key]["data"]) == expected[key]["data"])
        checkpoint(state, ledger, dict(project_id=pid, expected=expected))
        size = cfg.upload.batch_size
        for i in range(0, len(fresh), size):
            api.import_tasks(pid, fresh[i:i + size])
        ids = confirm(api, pid, expected, send_predictions={
            key: pred for key, pred in preds.items() if key not in existing})
    state["receipt"] = dict(project_id=pid, task_ids=ids)
    return 0
