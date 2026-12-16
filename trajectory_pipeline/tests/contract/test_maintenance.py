"""Maintenance contract tests use scratch batches and injected network boundaries."""
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from trajectory_pipeline.orchestration import config, layout, maintenance as ops, planner, runner
from trajectory_pipeline.orchestration import transaction as tx
from trajectory_pipeline.orchestration.maintenance_specs import SPECS
from trajectory_pipeline.orchestration.plugins import diagnostics as diag, governance as gov
from trajectory_pipeline.orchestration import review
from trajectory_pipeline.tests.contract.flow_fixtures import flow, build, delivery, deliver

pytestmark = pytest.mark.asyncio
URL = "https://example.test/movie"


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(layout, "OUTPUT", tmp_path)
    folder = tmp_path / "src"
    folder.mkdir()
    doc = dict(task_id="T001", run_id="r1", batch_id="src", title="影片", driver="camofox",
               ledger={"by_branch": {"unresolved": 1}, "negative_samples": 0},
               outcomes=[dict(url=URL, branch="unresolved", question="player.ok",
                              source="llm", evidence="待核验", is_negative_sample=False)])
    (folder / "T001__r1.json").write_text(json.dumps(doc), "utf-8")
    return folder


def make(*steps, job="ops", apply=True, source="src"):
    stages = []
    for name, values in steps:
        spec = next(s for s in SPECS if s.stage == name)
        p = dict(source=source, **values)
        if spec.effect == "MUTATE":
            p.update(reason="offline review", apply=apply)
        stages.append(dict(id=name, stage=name, params=p, plugin=spec.plugin))
    return planner.plan(config.parse(json.dumps(dict(schema=1, name=job,
        run={"batch_id": job}, stages=stages))))


async def commit(plan):
    preview = await ops.execute(plan, dry_run=True)
    return await ops.execute(plan, approval=preview["approval"])


def files(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*")
            if p.is_file() and p.name != "run.lock"}


async def test_preview_bound_to_target_parameters_and_contents(root):
    step = ("purge_run", {"run_id": "r1"})
    assert (await ops.execute(make(step, apply=False)))["decision"] == "preview"
    plan = make(step)
    token = (await ops.execute(plan, dry_run=True))["approval"]
    assert (await runner.execute(plan))["decision"] == "unauthorized"
    assert (await ops.execute(make(step, job="other"), approval=token))["exit_code"] == 2
    (root / "negative.jsonl").write_text("", "utf-8")
    assert (await ops.execute(plan, approval=token))["decision"] == "unauthorized"
    assert not plan.layout.root.exists() and not (root / "orchestration").exists()


async def test_purge_and_rollback_exact_members(root):
    other = root / "T001__r12.json"
    other.write_text(json.dumps(dict(task_id="T001", run_id="r12", outcomes=[])), "utf-8")
    (root / "samples").mkdir()
    for name in ("T001__r1.json", "T001__r1__site-1.json", "T001__r12.json"):
        (root / "samples" / name).write_text("{}", "utf-8")
    (root / "negative.jsonl").write_text(json.dumps(dict(task_id="T001", run_id="r1",
        url=URL, branch="not_play_site")) + "\n", "utf-8")
    before = files(root)
    plan = make(("purge_run", {"run_id": "r1"}))
    assert (await commit(plan))["decision"] == "go"
    assert not (root / "T001__r1.json").exists() and other.exists()
    assert list((root / "samples").iterdir()) == [root / "samples/T001__r12.json"]
    assert (await ops.execute(plan, resume=True))["phase"] == "committed"
    assert (await ops.execute(plan, rollback=True))["exit_code"] == 2
    token = (await ops.execute(plan, rollback=True, dry_run=True))["approval"]
    for _ in range(2):
        assert (await ops.execute(plan, rollback=True, approval=token))["phase"] == "rolled_back"
        assert files(root) == before


class PowerLoss(BaseException):
    pass


@pytest.mark.parametrize("fault", [OSError, PowerLoss])
async def test_failure_after_first_replace(root, monkeypatch, fault):
    plan = make(("purge_run", {"run_id": "r1"}))
    (root / "negative.jsonl").write_text(json.dumps(dict(run_id="r1", task_id="T001", url=URL, branch="not_play_site")), "utf-8")
    before = files(root)
    original = tx.publish
    written = []

    def interrupt(path, data):
        if path.parent == root:
            written.append(path)
            if len(written) == 2:
                raise fault()
        original(path, data)

    monkeypatch.setattr(tx, "publish", interrupt)
    if fault is OSError:
        assert (await commit(plan))["phase"] == "rolled_back"
        assert files(root) == before
        assert (await ops.execute(plan, resume=True))["decision"] == "blocked"
    else:
        with pytest.raises(PowerLoss):
            await commit(plan)
        assert (await ops.execute(plan, resume=True))["phase"] == "committed"
        assert len(written) == 3
        assert (await ops.execute(plan, resume=True))["phase"] == "committed"
        assert len(written) == 3


async def test_drift_is_not_overwritten(root):
    plan = make(("purge_run", {"run_id": "r1"}))
    await commit(plan)
    p = root / "T001__r1.json"
    p.write_text("external", "utf-8")
    assert (await ops.execute(plan, resume=True))["pending"] == "reconcile_files"
    assert p.read_text() == "external"


async def test_queue_draft_and_manual_apply(root):
    export = make(("review_export", {}), ("review_prefill", {}), job="draft")
    assert (await runner.execute(export))["decision"] == "go"
    path = export.layout.root / "review.jsonl"
    item = json.loads(path.read_text("utf-8"))
    assert item["reviewed_by"].startswith("auto:")
    plan = make(("review_apply", {"worksheet": "draft"}))
    with pytest.raises(ValueError):
        await commit(plan)
    item.update(verdict="skip", reviewed_by="fixture")
    path.write_text(json.dumps(item), "utf-8")
    settle = make(("review_settle", {"worksheet": "draft"}), job="settle")
    assert (await runner.execute(settle))["decision"] == "go"
    verdicts = settle.layout.root / "review.verdicts.jsonl"
    saved = verdicts.read_bytes()
    fresh = make(("review_export", {}), job="reexport")
    assert (await runner.execute(fresh))["decision"] == "go"
    assert verdicts.read_bytes() == saved
    assert "body_preview" not in json.loads(saved)
    original = (root / "T001__r1.json").read_bytes()
    assert (await commit(make(("review_apply", {"worksheet": "settle"}))))["decision"] == "go"
    assert review.read(root / "T001__r1.reviewed.json")["outcomes"][0]["reviewed_by"] == "fixture"
    assert (root / "T001__r1.json").read_bytes() == original
    with pytest.raises(ValueError):
        review.verdicts([item, dict(item, verdict="confirm_success")])


async def test_pool_write_identity_and_remove(root):
    path = root / "T001__r1.json"
    doc = review.read(path)
    doc["outcomes"][0].update(branch="not_play_site", is_negative_sample=True, question="site.kind")
    path.write_text(json.dumps(doc), "utf-8")
    add = make(("pool_add", {}))
    assert (await commit(add))["decision"] == "go"
    assert json.loads((root / "negative.jsonl").read_text("utf-8"))["batch_id"] == "src"
    assert (await ops.execute(add, resume=True))["changed"] == 1
    drop = make(("pool_drop", {"task_id": "T001"}), job="drop")
    assert (await commit(drop))["decision"] == "go"
    assert (root / "pool_dropped.jsonl").is_file()
    assert not (root / "negative.jsonl").read_bytes()


@pytest.mark.parametrize("name", ["probe", "proberun", "staticprobe", "mediaprobe", "mediabrowse"])
async def test_no_implicit_network(root, name, monkeypatch):
    (root / "urls.txt").write_text(URL)
    plan = make((name, {"task_id":"T001", "title":"影片"}))
    assert (await ops.execute(plan))["decision"] == "unauthorized"
    assert URL not in json.dumps(await ops.execute(plan, dry_run=True))
    assert not plan.layout.root.exists()


async def test_isolated_build_and_validation(delivery):
    plan, _ = delivery
    assert (await deliver(plan))["decision"] == "go"
    source = plan.layout.root.name
    before = files(plan.layout.root)
    for name, params in [("failclosed", {}), ("perception_replay", {}),
                         ("compare_drivers", {"other": source}), ("trajectory_contract", {"format": "views"})]:
        result = await runner.execute(make((name, params), job=name, source=source))
        assert "stages" in result, (name, result)
    assert files(plan.layout.root) == before


@pytest.mark.parametrize("stage", ["downgrade", "relabel", "sync_labels"])
async def test_label_governance(root, stage):
    path = root / "T001__r1.json"
    doc = review.read(path)
    doc["outcomes"][0].update(branch="subscription_wall", is_negative_sample=True,
                              branch_label="stale", branch_before_relabel="broken")
    doc["ledger"].update(by_branch={"subscription_wall":1}, negative_samples=1)
    path.write_text(json.dumps(doc), "utf-8")
    params = {} if stage == "sync_labels" else {"urls": [URL]}
    if stage == "relabel":
        params["to_branch"] = "broken"
    result = await commit(make((stage, params)))
    assert result["phase"] == "committed"
    current = review.read(path)["outcomes"][0]
    if stage == "sync_labels":
        assert current["branch_label"] != "stale"
    else:
        assert current["branch"] == "unresolved"  # no page evidence for broken


async def test_multi_stage_transaction_block_stale_pool_and_commit_all(root):
    path = root / "T001__r1.json"
    doc = review.read(path)
    row = doc["outcomes"][0]
    row.update(branch="not_play_site", is_negative_sample=True, question="site.kind")
    path.write_text(json.dumps(doc), "utf-8")
    await commit(make(("pool_add", {}), job="add"))
    before = files(root)
    change = ("downgrade", {"urls": [URL]})
    assert (await commit(make(change)))["exit_code"] != 0
    assert files(root) == before
    plan = make(change, ("pool_drop", {"task_id": "T001"}), job="both")
    assert (await commit(plan))["decision"] == "go"
    assert review.read(path)["outcomes"][0]["branch"] == "unresolved"
    assert (root / "negative.jsonl").read_text() == ""


async def test_regen_budget_and_failure_do_not_touch_source(root, monkeypatch):
    path = root / "T001__r1.json"
    doc = review.read(path)
    doc.update(steps=[{"action": {"tool": "goto"}, "observation": {}}])
    path.write_text(json.dumps(doc), "utf-8")
    before = files(root)
    events = []

    def writer(**kw):
        events.append("write")
        return {"status": "written", "rationale": {"text": "打开页面"}}

    writer.reflect = lambda **kw: {"status": "unavailable"}
    writer.close = lambda: events.append("close")
    monkeypatch.setattr(gov, "make_rationale_writer", lambda breaker: (writer, ""))
    limited = make(("rationale_regen", {"max_calls": 1}), job="limited")
    assert (await ops.execute(limited, dry_run=True))["counts"]["rationale_regen"]["calls"] == 2
    assert (await commit(limited))["exit_code"] == 2 and not events
    plan = make(("rationale_regen", {}))
    assert (await commit(plan))["exit_code"] == 2
    assert files(root) == before and events == ["write", "close"]
    assert (await ops.execute(plan, resume=True))["exit_code"] == 2
    assert events == ["write", "close"]
    writer.reflect = writer
    done = make(("rationale_regen", {}), job="finished")
    assert (await commit(done))["decision"] == "go"
    assert review.read(path)["reflection"]["status"] == "written"
    assert (await ops.execute(done, resume=True))["decision"] == "go"
    assert events.count("write") == 3


@pytest.mark.parametrize("name", ["probe", "proberun", "staticprobe", "mediaprobe", "mediabrowse"])
async def test_authorized_probe_uses_fixture_only(root, monkeypatch, name):
    from trajectory_pipeline.perception.base import Observation
    events = []

    async def answer(*args, **kwargs):
        events.append("call")
        if name == "mediabrowse":
            return SimpleNamespace(ok=True, media_count=0)
        return Observation(URL, "title", "text")

    @asynccontextmanager
    async def driver(kind):
        yield SimpleNamespace(name="camofox", goto=answer, observe=answer, close_tab=answer)

    async def visit(driver, engine, ledger, candidate, **kw):
        events.append("visit")
        return SimpleNamespace(candidate=candidate, landed_url=URL, success=False, notes=[],
                               steps=SimpleNamespace(steps=[]), site_obs=None, player_obs=None,
                               reflection=None, search=None)

    monkeypatch.setattr(diag.verify, "default_driver", driver)
    monkeypatch.setattr(diag, "visit_site", visit)
    monkeypatch.setattr(diag.probe, "ffprobe_available", lambda: True)
    for key in ("probe", "probe_media", "probe_browser_media"):
        monkeypatch.setattr(diag.probe, key, answer)
    for key in ("to_branch", "to_media_branch", "to_browser_branch"):
        monkeypatch.setattr(diag.probe, key, lambda result: None)
    (root / "urls.txt").write_text(URL)
    plan = make((name, {"task_id": "T001", "title":"影片"}))
    result = await commit(plan)
    assert result["decision"] == "go", result
    assert events
    if name == "proberun":
        todo = review.read(plan.layout.root / "orchestration/evidence_todo.json")
        assert len(todo["items"]) == 1 and (plan.layout.root / todo["items"][0]["path"]).exists()
    old = list(events)
    assert (await ops.execute(plan, resume=True))["decision"] == "go"
    assert events == old


async def test_lock_conflict_unknown_commit_and_no_implicit_replay(root):
    from trajectory_pipeline.orchestration.ledger import batch_lock
    plan = make(("purge_run", {"run_id": "r1"}))
    (root / "orchestration").mkdir()
    with batch_lock(root / "orchestration/run.lock"):
        with pytest.raises(OSError):
            await commit(plan)
    assert not plan.layout.root.exists()


async def test_changed_review_evidence_rejected(root):
    draft = make(("review_export", {}), job="draft")
    await runner.execute(draft)
    path = draft.layout.root / "review.jsonl"
    row = json.loads(path.read_text("utf-8"))
    row.update(verdict="confirm_success", reviewed_by="fixture", evidence="篡改")
    path.write_text(json.dumps(row), "utf-8")
    with pytest.raises(ValueError):
        await commit(make(("review_apply", {"worksheet":"draft"})))
    assert not list(root.glob("*.reviewed.json"))


async def test_private_fields_absent_from_preview_and_ledger(root):
    plan = make(("downgrade", {"urls":[URL]}))
    preview = await ops.execute(plan, dry_run=True)
    assert URL not in json.dumps(preview)
    await ops.execute(plan, approval=preview["approval"])
    for p in (plan.layout.root / "orchestration").glob("*.json"):
        assert URL not in p.read_text("utf-8")


async def test_rollback_rejects_conflicting_new_content(root):
    plan = make(("purge_run", {"run_id": "r1"}))
    await commit(plan)
    token = (await ops.execute(plan, rollback=True, dry_run=True))["approval"]
    path = root / "T001__r1.json"
    path.write_text("other author")
    assert (await ops.execute(plan, rollback=True, approval=token))["pending"] == "reconcile_files"
    assert path.read_text() == "other author"


async def test_prepared_work_is_bound_to_review(root, monkeypatch):
    draft = make(("review_export", {}), job="draft")
    await runner.execute(draft)
    path = draft.layout.root / "review.jsonl"
    row = json.loads(path.read_text("utf-8"))
    row.update(verdict="skip", reviewed_by="fixture")
    path.write_text(json.dumps(row), "utf-8")
    plan = make(("review_apply", {"worksheet":"draft"}))

    def interrupt(*args, **kw):
        raise PowerLoss()

    with monkeypatch.context() as patch:
        patch.setattr(tx, "settle", interrupt)
        with pytest.raises(PowerLoss):
            await commit(plan)
    row.update(verdict="confirm_success")
    path.write_text(json.dumps(row), "utf-8")
    assert (await ops.execute(plan, resume=True))["pending"] == "review_changed"
    assert not list(root.glob("*.reviewed.json"))


async def test_refuse_path_escape_and_incomplete_config(root):
    for step in (("pool_drop", {}), ("purge_run", {"run_id": "../r1"}),
                 ("review_apply", {"worksheet":"../outside"}), ("review_prefill", {})):
        with pytest.raises(ValueError):
            make(step)
    with pytest.raises(ValueError):
        make(("review_export", {}), ("sync_labels", {}))
    with pytest.raises(ValueError):
        await ops.execute(make(("review_export", {}), job="src"))


async def test_all_examples_registered():
    from pathlib import Path
    from trajectory_pipeline.orchestration import registry

    examples = Path(registry.__file__).parent / "configs"
    plans = [planner.plan(config.load(path.stem)) for path in examples.glob("*.yaml")]
    stages = {step.spec.stage for p in plans if p.scope == "maintenance" for step in p.steps}
    assert stages == {s.stage for s in SPECS}


async def test_unavailable_browser_is_inconclusive_and_resume_keeps_result(root, monkeypatch):
    @asynccontextmanager
    async def driver(kind):
        yield object()

    async def unavailable(*args, **kwargs):
        return SimpleNamespace(ok=False, media_count=0)

    monkeypatch.setattr(diag.verify, "default_driver", driver)
    monkeypatch.setattr(diag.probe, "probe_browser_media", unavailable)
    (root / "urls.txt").write_text(URL)
    plan = make(("mediabrowse", {"task_id": "T001", "title": "影片"}))
    result = await commit(plan)
    assert result["decision"] == "insufficient" and "outputs" in result
    assert review.read(plan.layout.root / "probe_results.json")["items"][0]["branch"] is None
    assert (await ops.execute(plan, resume=True))["outputs"] == result["outputs"]
