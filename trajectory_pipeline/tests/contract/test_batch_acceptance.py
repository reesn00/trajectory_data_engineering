import asyncio
import json

import pytest
import pytest_asyncio

from trajectory_pipeline.evaluation.trajectory_eval import native
from trajectory_pipeline.evaluation.trajectory_eval.acceptance import inspect_batch, summarize
from trajectory_pipeline.native_traces import project_run
from trajectory_pipeline.executor.hermes_runtime import HermesRuntime
from trajectory_pipeline.orchestration import cli, config, planner, runner
from trajectory_pipeline.tests.contract.flow_fixtures import approve, read
from trajectory_pipeline.tests.contract.test_hermes_cutover import runtime


@pytest_asyncio.fixture
async def collected(runtime, monkeypatch):
    cfg = config.load("collect_delivery")
    # 模拟播放器只能证明当前片源。原种子包含全集请求，单集证据不能作为双路成功样本。
    cfg.stages[0].params.update(n=2, seed=11)
    cfg.stages[2].params["workers"] = 2
    plan = planner.plan(cfg)
    execute = HermesRuntime._execute
    active = asyncio.Event()
    calls = []

    async def wait_for_sibling(self, job):
        if not job.get("probe"):
            calls.append(job["task_id"])
            if len(calls) == 2:
                active.set()
            await asyncio.wait_for(active.wait(), 5)
        return await execute(self, job)

    monkeypatch.setattr(HermesRuntime, "_execute", wait_for_sibling)
    result = await runner.execute(plan)
    assert result["stages"]["evidence_review"]["status"] == "paused", result["stages"]
    assert len(calls) == 2
    return plan


@pytest.mark.asyncio
async def test_check_batch_before_and_after_delivery(collected, runtime, capsys):
    root = collected.layout.root
    calls = runtime.copy()
    report = inspect_batch(root)
    assert runtime == calls
    assert report["export"] == "projected_only"
    assert not (root / "native").exists()
    assert report["collection"]["peak_active"] == report["collection"]["planned"] == 2
    assert report["execution_acceptance"] == "passed", report
    assert report["quality_decision"] == "insufficient"
    approve(collected)
    assert (await runner.execute(collected, resume=True))["decision"] == "insufficient"
    audit = read(collected.layout.members("native_report"))
    assert audit["acceptance"]["training"] == 2
    journals = read(collected.layout.members("event_audit"))["runs"]
    projections = read(collected.layout.members("trajectory_audit"))["runs"]
    assert len(journals) == len(projections) == 2
    for events, view in zip(journals, projections, strict=True):
        assert events["trajectory_id"] == view["trajectory_id"]
        assert events["count"] == view["events"] == view["covered_events"]
        assert view["actors"]["hermes"] == 2
    capsys.readouterr()
    assert cli.main(["check-batch", "--root", str(root)]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output.pop("export") == "verified"
    assert output == audit["acceptance"]
    with (root / "native/training.jsonl").open("a") as f:
        f.write("{}\n")
    assert inspect_batch(root)["problems"] == ["export_mismatch"]


@pytest.mark.asyncio
@pytest.mark.parametrize("case,reason", [
    ("plan", "plan_changed"), ("partial", "incomplete_batch"), ("interrupted", "uncommitted_tasks"),
    ("changed", "commit_mismatch"), ("missing", "commit_mismatch"), ("events", "commit_mismatch"),
])
async def test_partial_and_tampered_batches(collected, case, reason):
    root = collected.layout.root
    path = root / "orchestration/collection.json"
    data = read(path)
    row = data["tasks"]["0"]
    archive = root / row["path"]
    if case == "plan":
        with (root / "plan.json").open("a") as f:
            f.write(" ")
    elif case == "partial":
        data["planned"] += 1
    elif case == "interrupted":
        row["state"] = "started"
    elif case == "events":
        with (root / read(archive)["event_manifest"]["path"]).open("ab") as f:
            f.write(b" ")
    elif case == "changed":
        with archive.open("a") as f:
            f.write(" ")
    else:
        archive.unlink()
    path.write_text(json.dumps(data))
    result = inspect_batch(root)
    assert reason in result["problems"]
    assert result["execution_acceptance"] == "failed"
    assert result["quality_decision"] == "not_run"


@pytest.mark.asyncio
async def test_target_failure_is_counted_separately_from_commits(collected):
    root = collected.layout.root
    archives = {p.name: read(p) for p in sorted(root.glob("*__*.json"))}
    visit = next(iter(archives.values()))["visits"][0]
    visit["success"] = False
    visit["hermes_trace"]["evidence"]["error"] = "wait_exhausted"
    records = [r for name, run in archives.items() for r in project_run(run, name)]
    report = native.evaluate_runs(archives, records=records)
    summary = summarize({"started": 2, "problems": []}, report, records)
    assert summary["execution_acceptance"] == "failed"
    assert summary["training"] == summary["rejected"] == 1
    assert summary["execution"]["failures"] == {"wait_exhausted": 1}
    assert "unverified_playback" in summary["problems"]


def test_invalid_batch_no_writes(tmp_path, capsys):
    assert cli.main(["check-batch", "--root", str(tmp_path)]) == 2
    assert json.loads(capsys.readouterr().out)["problems"] == ["invalid_batch"]
    assert not list(tmp_path.iterdir())
