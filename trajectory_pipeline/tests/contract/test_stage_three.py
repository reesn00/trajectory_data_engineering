"""Offline golden and LS failure injection. Never contact a live endpoint."""
import json
import shutil
from pathlib import Path

import pytest

from trajectory_pipeline.evaluation.access_surface import SURFACE_HUMAN
from trajectory_pipeline.orchestration import config, golden, golden_io, golden_specs, layout, planner, runner
from trajectory_pipeline.orchestration.plugins import golden_loop as loop, label_studio as ls
from trajectory_pipeline.tests.contract.flow_fixtures import flow, build, delivery, deliver


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(layout, "OUTPUT", tmp_path)
    source = tmp_path / "source"
    source.mkdir()
    shutil.copytree(Path(loop.builder.__file__).parent / "data", source / "golden")
    (source / "inbox").mkdir()
    return source


def make(*names, source="source", job="result", plugin=None, **params):
    stages = []
    for name in names:
        spec = next(s for s in golden_specs.SPECS if s.stage == name and
                    (not plugin or plugin == s.plugin))
        values = dict(source=source, **params)
        if "version" in spec.params_schema.model_fields:
            values.setdefault("version", 1)
        stages.append(dict(plugin=spec.plugin, stage=name, id=name, params=values))
    return planner.plan(config.parse(json.dumps(dict(schema=1, name=job,
                        run=dict(batch_id=job), stages=stages))))


async def commit(plan):
    preview = await golden.execute(plan, dry_run=True)
    assert not plan.layout.root.exists()
    return await golden.execute(plan, approval=preview["approval"])


def test_stage_config_coverage():
    configs = Path(golden.__file__).parent / "configs"
    keys = set()
    for path in configs.glob("*.yaml"):
        pipe = planner.plan(config.load(path.stem))
        if pipe.scope == "golden":
            keys.update((s.spec.plugin, s.spec.stage) for s in pipe.steps)
    assert keys == golden_specs.KEYS and len(keys) == 34
    with pytest.raises(ValueError):
        make("ls_upload", "freeze")
    with pytest.raises(ValueError):
        make("freeze", refresh_gold=True)
    with pytest.raises(ValueError):
        make("golden_diff", baseline=1)
    with pytest.raises(ValueError):
        make("ls_upload", project_id=1, owner="owner", api_key="invalid")


@pytest.mark.asyncio
async def test_scout_annotate(delivery):
    origin, _ = delivery
    assert (await deliver(origin))["decision"] == "go"
    plan = make("from_scout", source=origin.batch_id)
    assert (await commit(plan))["decision"] == "go"
    candidate = golden_io.rows(plan.layout.root / "workspace/golden/candidates.jsonl")[0]
    inbox = plan.layout.root / "inbox/annotations.jsonl"
    golden_io.lines(inbox, [dict(golden_id=candidate["golden_id"], label="success", reviewed_by="manual-review",
                            access_surface=SURFACE_HUMAN, observed_at="2026-10-26T09:58:00+08:00")])
    op = make("annotate", job="annotated", source="result", apply=True)
    assert (await commit(op))["decision"] == "go"
    assert (op.layout.root / "workspace/golden/annotations.jsonl").exists()
    assert not (plan.layout.root / "workspace/golden/annotations.jsonl").exists()


@pytest.mark.asyncio
async def test_freeze_approval_and_source_immutability(root):
    before = golden.workspace_files(root)
    plan = make("freeze", version=2, from_version=1, apply=True)
    assert (await runner.execute(plan))["decision"] == "unauthorized"
    token = (await golden.execute(plan, dry_run=True))["approval"]
    (root / "inbox/note.txt").write_text("changed")
    assert (await golden.execute(plan, approval=token))["decision"] == "unauthorized"
    assert (await commit(plan))["decision"] == "go"
    assert golden.workspace_files(root) == before
    assert (await golden.execute(plan, resume=True))["decision"] == "go"
    path = plan.layout.root / "workspace/golden/v2/manifest.json"
    assert json.loads(path.read_text("utf8"))["version"] == 2
    path.write_text("{}")
    with pytest.raises(ValueError):
        await golden.execute(plan, resume=True)


@pytest.mark.asyncio
async def test_snapshot_and_feedback(root):
    plan = make("snapshot", "disagreement", "d10_readout", "triggers", "sampling",
                "worklist_build", "goldwork_worksheet", "goldwork_status")
    result = await commit(plan)
    assert result["decision"] == "go", result
    assert len(result["stages"]) == len(plan.steps)
    assert (plan.layout.root / "workspace/calibration/v1/snapshot.json").exists()


@pytest.mark.asyncio
async def test_version_gate(root):
    plan = make("snapshot")
    assert (await commit(plan))["decision"] == "go"
    plan = make("freeze", source="result", job="second", apply=True, version=2, from_version=1)
    assert (await commit(plan))["decision"] == "go"
    plan = make("snapshot", source="second", job="snap", version=2)
    assert (await commit(plan))["decision"] == "go"
    for name in ("golden_diff", "calibration_verify", "calibration_gate"):
        result = await commit(make(name, source="snap", job=name, baseline=1, version=2))
        assert result.get("phase") == "published" and result["exit_code"] in (0, 1), result


@pytest.mark.asyncio
async def test_publication_crash(root, monkeypatch):
    plan = make("rubric_changelog_check")
    actual = golden.finish
    monkeypatch.setattr(golden, "finish", lambda *a: (_ for _ in ()).throw(OSError()))
    assert (await commit(plan))["exit_code"] == 2
    monkeypatch.setattr(golden, "finish", actual)
    assert (await golden.execute(plan, resume=True))["decision"] == "go"


class FakeLS:
    def __init__(self):
        self.projects = []
        self.tasks = []
        self.writes = 0

    def list_projects(self):
        return self.projects

    def get_project(self, pid):
        return self.projects[0]

    def create_project(self, **kwargs):
        self.writes += 1
        self.projects.append(dict(id=7, **kwargs))
        raise OSError("lost response")

    def list_task_annotations(self, tid):
        return []

    def list_project_tasks(self, pid):
        return self.tasks

    def import_tasks(self, pid, tasks):
        self.writes += 1
        self.tasks.extend(dict(t, id=i) for i, t in enumerate(tasks, 1))
        raise OSError("lost response")


@pytest.fixture
def api(monkeypatch):
    fake = FakeLS()
    monkeypatch.setattr(ls.settings, "load_settings", lambda: ls.settings.LSSettings(
        upload=ls.settings.UploadSettings(enabled=True)))
    monkeypatch.setattr(ls.client, "build_client", lambda cfg: fake)
    return fake


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["ls_init_project", "ls_upload"])
async def test_lost_receipt_read_only_recovery(root, api, name):
    opts = dict(owner="review_owner", apply=True)
    if name == "ls_upload":
        api.projects.append(dict(id=7, title=ls.projects.project_title(1, "trajectory"),
                                 label_config=ls.label_config.render_label_config(scope="trajectory")))
        opts.update(project_id=7)
    plan = make(name, **opts)
    assert (await golden.execute(plan))["decision"] == "unauthorized"
    assert api.writes == 0
    assert (await commit(plan))["exit_code"] == 2
    assert api.writes == 1
    for _ in range(2):
        result = await golden.execute(plan, resume=True)
        assert result["receipt"]["project_id"] == 7
        assert result["decision"] == "go"
    assert api.writes == 1


@pytest.mark.asyncio
async def test_ambiguous_remote_never_repeats(root, api):
    plan = make("ls_init_project", owner="review_owner", apply=True)
    assert (await commit(plan))["exit_code"] == 2
    api.projects.append(dict(api.projects[0], id=8))
    assert (await golden.execute(plan, resume=True))["exit_code"] == 2
    assert api.writes == 1


@pytest.mark.asyncio
async def test_reflow_preserves_evidence_and_requires_manual_fields(root):
    from trajectory_pipeline.tests.unit.test_golden_ls_reflow import _record
    record = golden_io.frozen(root / "golden", 1)[0]
    gid = record["golden_id"]
    golden_io.lines(root / "feedback/v1_site_export.jsonl", [_record(gid, annotator="reviewer")])
    plan = make("reflow_worksheet", scope="site")
    assert (await commit(plan))["decision"] == "go"
    sheet = golden_io.rows(plan.layout.root / "workspace/feedback/v1_site_worksheet.jsonl")
    inbox = plan.layout.root / "inbox/reflow.jsonl"
    golden_io.lines(inbox, sheet)
    bad = make("reflow_apply", scope="site", source="result", job="missing", apply=True)
    assert (await commit(bad))["exit_code"] == 2
    sheet[0].update(access_surface=SURFACE_HUMAN, observed_at="2026-10-26T09:58:00+08:00",
                    reviewed_by="manual-review")
    golden_io.lines(inbox, [dict(sheet[0], ls_verdict="invalid")])
    bad = make("reflow_apply", scope="site", source="result", job="tampered", apply=True)
    assert (await commit(bad))["exit_code"] == 2
    golden_io.lines(inbox, sheet)
    good = make("reflow_apply", scope="site", source="result", job="accepted", apply=True)
    assert (await commit(good))["decision"] == "go"


@pytest.mark.asyncio
async def test_triage_and_pairs(root):
    from trajectory_pipeline.tests.unit.test_calibration_triage import _row
    from trajectory_pipeline.tests.unit.test_calibration_judge_pairs import _report_row
    record = golden_io.frozen(root / "golden", 1)[0]
    gid = record["golden_id"]
    golden_io.lines(root / "inbox/triage.jsonl", [_row(golden_id=gid)])
    (root / "inbox/judge.json").write_text(json.dumps([_report_row(golden_id=gid)]), "utf8")
    check = make("triage_check", "judge_pairs")
    assert (await commit(check))["decision"] == "go"
    report = check.layout.root / "workspace/calibration/v1/judge_pairs.report.json"
    assert json.loads(report.read_text("utf8"))["matched_rows"] == 1
    plan = make("triage_import", apply=True, job="imported")
    assert (await commit(plan))["decision"] == "go"
    assert (plan.layout.root / "workspace/calibration/v1/triage.jsonl").exists()


@pytest.mark.asyncio
async def test_scout_upload_and_refresh_never_repeat_after_interruption(delivery, api, monkeypatch):
    origin, _ = delivery
    assert (await deliver(origin))["decision"] == "go"
    from types import SimpleNamespace
    api.projects.append(dict(title="trajectory-review", id=7))
    task = dict(data=dict(sample_id="T1", body="initial"))
    monkeypatch.setattr(ls.scout, "export_batch", lambda *a, **kw: ls.scout.ExportPlan(tasks=[task]))
    opts = dict(plugin="evaluation", source=origin.batch_id, owner="owner", apply=True, project_id=7)
    plan = make("ls_upload", **opts)
    assert (await commit(plan))["exit_code"] == 2
    assert (await golden.execute(plan, resume=True))["decision"] == "go"
    item = ls.refresh.RefreshItem("T1", 1, ("body",), dict(sample_id="T1", body="changed"), "")
    monkeypatch.setattr(ls.refresh, "plan_refresh", lambda *a, **kw: SimpleNamespace(items=[item], failed=[]))

    def patch(tid, content):
        api.tasks[0]["data"] = content
        api.writes += 1
        raise OSError("lost response")

    monkeypatch.setattr(api, "update_task_data", patch, raising=False)
    update = make("ls_refresh", job="update", **opts)
    assert (await commit(update))["exit_code"] == 2
    assert (await golden.execute(update, resume=True))["decision"] == "go"
    assert api.writes == 2


@pytest.mark.asyncio
async def test_owner_gate_and_disabled_service(root, api, monkeypatch):
    op = make("ls_init_project", owner="owner")
    assert (await commit(op))["decision"] == "unauthorized"
    op = make("ls_init_project", owner="owner", apply=True)
    token = (await golden.execute(op, dry_run=True))["approval"]
    monkeypatch.setattr(ls.settings, "load_settings", lambda: ls.settings.LSSettings())
    assert (await golden.execute(op, approval=token))["exit_code"] == 2
    assert (await commit(op))["exit_code"] == 2
    assert api.writes == 0


@pytest.mark.asyncio
async def test_ls_export_bound_to_frozen_ids(root, api, monkeypatch):
    api.projects.append(dict(id=7, title=ls.projects.project_title(1, "trajectory"),
                             label_config=ls.label_config.render_label_config(scope="trajectory")))
    gid = golden_io.frozen(root / "golden", 1, "trajectory")[0]["golden_id"]
    payload = dict(tasks=[dict(id=1, data=dict(golden_id=gid))], annotations=[])
    monkeypatch.setattr(api, "export_project_json", lambda pid: payload, raising=False)
    plan = make("ls_export_annotations", project_id=7)
    assert (await commit(plan))["decision"] == "go"
    assert api.writes == 0
    payload["tasks"][0]["data"]["golden_id"] = "unknown"
    op = make("ls_export_annotations", project_id=7, job="changed")
    assert (await commit(op))["exit_code"] == 2


@pytest.mark.asyncio
async def test_trajectory_reports_and_insufficient_assertions(root):
    from trajectory_pipeline.tests.unit.test_trajectory_eval_inputs_service import _record
    golden_io.lines(root / "records.jsonl", [_record()])
    result = await commit(make("trajectory_eval"))
    assert "feedback/trajectory_eval.json" in result["outputs"]
    result = await commit(make("batch_asserts", job="assertions"))
    assert result["exit_code"] == 2 and "calibration/v1/batch_asserts.json" in result["outputs"]


@pytest.mark.asyncio
async def test_validation_reports_and_offline_judge(root, monkeypatch):
    plan = make("golden_provenance")
    result = await commit(plan)
    assert result.get("phase") == "published", result
    calls = []

    def judge(**kwargs):
        calls.append(kwargs["limit"])
        golden_io.lines(kwargs["out"], [dict(score=None)])
        return 0

    monkeypatch.setattr(loop.d10_judge, "run", judge)
    plan = make("d10_judge", job="judge")
    assert (await golden.execute(plan))["decision"] == "unauthorized"
    assert not calls
    assert (await commit(plan))["decision"] == "insufficient"
    assert (await golden.execute(plan, resume=True))["decision"] == "insufficient"
    assert calls == [1]


@pytest.mark.asyncio
async def test_consistency_needs_pairs(root):
    annotations = root / "golden/annotations.jsonl"
    original = [r for r in golden_io.rows(annotations) if r.get("round") == 1]
    golden_io.lines(annotations, original)
    assert (await commit(make("golden_consistency")))["exit_code"] == 2
    golden_io.lines(annotations, original + [dict(r, round=2, interval_days=14) for r in original[:5]])
    result = await commit(make("golden_consistency", job="paired"))
    assert result["decision"] == "go", result


@pytest.mark.asyncio
async def test_scout_tamper_denied(delivery, api):
    origin, _ = delivery
    await deliver(origin)
    path = origin.layout.members("candidates")
    path.write_text("{}", "utf8")
    for op in (make("from_scout", source=origin.batch_id),
               make("ls_upload", source=origin.batch_id, plugin="evaluation",
                    owner="owner", project_id=7, apply=True)):
        with pytest.raises(ValueError):
            await golden.execute(op, dry_run=True)
    assert api.writes == 0


@pytest.mark.asyncio
async def test_no_silent_pass_for_missing_sources(root):
    result = await commit(make("rubric_changelog_check", verify_cards=True))
    assert result["decision"] == "insufficient"
    report = root.parent / "result/workspace/feedback/rubric_changelog_check.json"
    assert json.loads(report.read_text("utf8"))["unresolved_cards"] > 0
    assert (await commit(make("overlay_scout", job="absent")))["decision"] == "insufficient"


@pytest.mark.asyncio
async def test_inbox_path_escape_and_mutation_rejected(root):
    inbox = root / "inbox/annotations.jsonl"
    golden_io.lines(inbox, [dict(golden_id="../wrong", reviewed_by="manual-review")])
    plan = make("annotate", apply=True)
    with pytest.raises(ValueError, match="file reference"):
        await commit(plan)
    assert not plan.layout.root.exists()
    golden_io.lines(inbox, [dict(golden_id="g1", reviewed_by="agent")])
    assert (await commit(plan))["exit_code"] == 2
    assert not (plan.layout.root / "workspace").exists()


@pytest.mark.parametrize("stage", ["goldwork_worksheet", "worklist_build"])
def test_preserve_edited_worksheets(root, stage):
    folder = root / "calibration/v1"
    folder.mkdir(parents=True)
    step = make(stage).steps[0]
    if stage == "worklist_build":
        assert loop.run(step, root, root / "inbox", root) == 2
        (folder / "disagreements.jsonl").write_text("", encoding="utf-8")
        path = loop.worklist.worksheet_path(folder.parent, 1)
    else:
        path = folder / loop.goldwork.GOLD_WORKSHEET_FILE
    path.write_bytes(b'{"note":"manual"}\n')
    assert loop.run(step, root, root / "inbox", root) == 2
    assert path.read_bytes() == b'{"note":"manual"}\n'


@pytest.mark.parametrize("version,clause,pred,code", [
    ("1.2", "D-2", 5, 0), ("1.2", "D-2", 3, 1), ("1.2", "D-5", 3, 2),
    ("1.1", "D-2", 5, 2), ("", "D-2", 5, 2),
])
def test_rubric_audit(root, version, clause, pred, code):
    from trajectory_pipeline.tests.unit.test_rubric_changelog import _snap

    (root / "feedback").mkdir()
    for v, rubric_version, score in [(7, "1.1", 5), (8, version, pred)]:
        folder = root / f"calibration/v{v}"
        folder.mkdir(parents=True)
        doc = _snap((clause, "A", clause.lower().replace("-", ""), score), rubric_version=rubric_version)
        doc["meta"]["golden_version"] = v
        (folder / "snapshot.json").write_text(json.dumps(doc), encoding="utf-8")
    step = make("rubric_changelog_audit", version=8, baseline=7).steps[0]
    assert loop.run(step, root, root / "inbox", root) == code
