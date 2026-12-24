import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from trajectory_pipeline.orchestration import (
    Pipeline, cli, config, golden, layout, maintenance, planner, retry, runner,
)
from trajectory_pipeline.tests.contract.flow_fixtures import approve
from trajectory_pipeline.tests.contract.test_hermes_cutover import runtime


def test_all_presets_match_existing_planner():
    for path in Path(config.__file__).with_name("configs").glob("*.yaml"):
        expected = runner.describe(planner.plan(config.load(str(path))))
        assert Pipeline.from_config(path).validate() == expected, path.name


def test_configure_is_atomic_and_isolated():
    source = config.load("collect_delivery")
    pipeline = Pipeline.from_config(source, batch_id="sdk_test")
    pipeline.configure("plan", n=3).configure("run", budget={"agent_max_steps": 30})
    snapshot = pipeline.validate()
    assert snapshot["batch_id"] == "sdk_test"
    assert snapshot["stages"][0]["params"]["n"] == 3
    assert source.stages[0].params["n"] == 1
    budget = snapshot["stages"][2]["params"]["budget"]
    assert budget["max_candidates"] == 20
    assert budget["agent_max_steps"] == 30
    assert snapshot["stages"][1]["params"]["budget"] == budget
    budget.clear()
    assert pipeline.validate()["stages"][2]["params"]["budget"]["agent_max_steps"] == 30
    before = pipeline.validate()
    with pytest.raises(ValueError):
        pipeline.configure("run", budget={"agent_max_steps": 0})
    with pytest.raises(ValueError):
        pipeline.configure("missing", n=1)
    with pytest.raises(ValueError):
        pipeline.configure("native", p1_root="outside")
    assert pipeline.validate() == before


def test_preview_matches_cli(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(layout, "OUTPUT", tmp_path)
    pipeline = Pipeline.from_config("collect_delivery")
    preview = asyncio.run(pipeline.run(dry_run=True))
    assert preview == pipeline.validate()
    for command in (["validate"], ["run", "--dry-run"]):
        assert cli.main([*command, "-c", "collect_delivery"]) == 0
        assert json.loads(capsys.readouterr().out) == json.loads(json.dumps(preview))
    assert not list(tmp_path.iterdir())


def test_cli_resumes_sdk_batch_after_review(runtime, capsys):
    pipeline = Pipeline.from_config("collect_delivery")
    result = asyncio.run(pipeline.run())
    assert result["stages"]["evidence_review"]["status"] == "paused"
    assert result["stages"]["native"]["status"] == "not_run"
    approve(planner.plan(config.load("collect_delivery")))
    capsys.readouterr()
    code = cli.main(["resume", "-c", "collect_delivery"])
    resumed = json.loads(capsys.readouterr().out)
    assert code == resumed["exit_code"]
    assert resumed["stages"]["run"]["reused"]
    assert resumed["stages"]["native"]["metrics"]["training"] == 1
    assert resumed["stages"]["audit"]["status"] == "passed"


@pytest.mark.asyncio
async def test_run_resume_offline(tmp_path, monkeypatch):
    monkeypatch.setattr(layout, "OUTPUT", tmp_path)
    raw = config.load("collect_delivery").model_dump(by_alias=True)
    raw["stages"] = raw["stages"][:1]
    pipeline = Pipeline.from_config(raw, batch_id="offline_sample")
    result = await pipeline.run()
    assert result["exit_code"] == 0
    assert (tmp_path / "offline_sample" / "plan.json").is_file()
    result["plan"]["stages"][0]["params"].clear()
    assert (await pipeline.resume())["exit_code"] == 0
    with pytest.raises(ValueError):
        await pipeline.rollback()


@pytest.mark.parametrize("preset,module", [("golden_freeze", golden), ("govern_labels", maintenance)])
@pytest.mark.asyncio
async def test_transaction_dispatch(preset, module, monkeypatch):
    execute = AsyncMock(return_value={"exit_code": 0})
    monkeypatch.setattr(module, "execute", execute)
    pipeline = Pipeline.from_config(preset)
    await pipeline.rollback(dry_run=True, approval="digest")
    assert execute.await_args.kwargs == dict(rollback=True, resume=False, dry_run=True, approval="digest")
    with pytest.raises(ValueError):
        await pipeline.retry(1)


def test_cli_retry_exit_code(monkeypatch, capsys):
    operation = AsyncMock(return_value={"exit_code": 1})
    monkeypatch.setattr(retry, "retry", operation)
    assert cli.main(["retry", "-c", "collect_delivery", "--attempt", "2", "--resume"]) == 1
    assert operation.await_args.args[1] == 2
    assert operation.await_args.kwargs == dict(dry_run=False, resume=True)
    assert json.loads(capsys.readouterr().out) == {"exit_code": 1}
