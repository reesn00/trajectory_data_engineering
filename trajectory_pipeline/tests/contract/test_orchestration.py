"""Offline stage doubles exercise the runner without using any real services."""
import ast
import json
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from trajectory_pipeline.orchestration import cli, config, layout, planner, runner
from trajectory_pipeline.orchestration.contracts import Finding, StageResult
from trajectory_pipeline.orchestration.ledger import exclusive, save

ROOT = Path(config.__file__).parent
EXAMPLE = (ROOT / "configs/scripted_delivery.yaml").read_text("utf-8").replace(
    "run:\n", "run:\n  root: output/pipeline/${run.batch_id}\n", 1
)


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    monkeypatch.setattr(layout, "OUTPUT", tmp_path)
    cfg = config.parse(EXAMPLE)
    cfg.run.root = None
    return planner.plan(cfg)


def doubles(plan, calls):
    def make(spec):
        async def run(ctx):
            calls.append(spec.stage)
            outputs = {}
            for name, kind in spec.outputs.items():
                target = plan.layout.members(kind)
                if kind not in {"plan", "review_record", "candidates", "p1_report", "scores", "scout_stats"}:
                    target = target / ("T001__a.json" if kind == "p1_set" else kind + ".json")
                target.parent.mkdir(parents=True, exist_ok=True)
                if spec.stage == "evidence_review" and not target.exists():
                    target.write_text("pending", "utf-8")
                    return StageResult("paused", pending=target)
                target.write_text(kind, "utf-8")
                outputs[name] = (target,)
            return StageResult("passed", outputs)
        return run
    return {step.spec.stage: make(step.spec) for step in plan.steps}


def test_example_and_cli(capsys):
    doc = next((ROOT.parent / "docs").glob("02-*")).read_text("utf-8")
    assert config.parse(doc.split("```yaml")[1].split("```")[0]) == config.parse(EXAMPLE)
    for command in (["validate"], ["run", "--dry-run"]):
        assert cli.main([*command, "-c", "scripted_delivery"]) == 0
        assert len(json.loads(capsys.readouterr().out)["stages"]) == 16
    assert cli.main(["list-stages"]) == 0
    assert len(json.loads(capsys.readouterr().out)) == 8
    assert all(step.spec.handler for step in planner.plan(config.parse(EXAMPLE)).steps)


@pytest.mark.parametrize("before,after", [
    ("schema: 1", "schema: 1\nschema: 1"),
    ("schema: 1", "schema: true"),
    ("seed: 7", "seed: 7\n      seed: 8"),
    ("agent_max_steps: 22", "agent_max_step: 22"),
    ("max_candidates: 20", "max_candidates: true"),
    ("agent_max_steps: 22", "agent_max_steps: 0"),
    ("driver: camofox", "driver: unknown"),
    ("id: refine", "id: run"),
    ("needs: [plan]", "needs: [run]"),
    ("stages.plan.artifacts.plan", "stages.plan.artifacts.unknown"),
    ("stages.run.artifacts.p1_root", "stages.plan.artifacts.plan"),
    ("id: check_archives", "id: check_archives\n    when: false"),
    ("id: run", "id: run\n    on_fail: continue"),
    ("output/pipeline/${run.batch_id}", "output/pipeline/../outside"),
    ("out: \"\u0024{run.root}/plan.json\"", "out: ../plan.json"),
])
def test_reject_invalid(before, after):
    assert before in EXAMPLE
    with pytest.raises(ValueError):
        planner.plan(config.parse(EXAMPLE.replace(before, after, 1)))


def test_gates_are_not_stage_ids_or_explicit_needs():
    raw = yaml.safe_load(EXAMPLE)
    for stage in raw["stages"]:
        stage["needs"] = []
    plan = planner.plan(config.Config.model_validate(raw))
    assert {"check_archives", "evidence_review", "run"} <= set(plan.steps[5].needs)
    raw["stages"][3].update(plugin="validation", stage="p1_report")
    with pytest.raises(ValueError, match="archives_gate"):
        planner.plan(config.Config.model_validate(raw))


@pytest.mark.asyncio
async def test_pause_resume_and_reuse(pipeline):
    calls = []
    handlers = doubles(pipeline, calls)
    first = await runner.execute(pipeline, handlers=handlers)
    assert first["decision"] == "insufficient" and first["exit_code"] == 2
    assert first["stages"]["evidence_review"]["status"] == "paused"
    assert "refine" not in calls
    with pytest.raises(FileExistsError):
        await runner.execute(pipeline, handlers=handlers)
    result = await runner.execute(pipeline, resume=True, handlers=handlers)
    assert result["decision"] == "go"
    assert calls.count("run") == 1 and calls.count("preflight") == 2
    assert result["stages"]["run"]["reused"]
    assert json.loads(pipeline.layout.ledger.read_text("utf-8"))["decision"] == "go"
    with pytest.raises(ValueError):
        await runner.execute(replace(pipeline, batch_id="changed"), resume=True, handlers=handlers)
    (pipeline.layout.root / "T001__a.json").write_text("modified", "utf-8")
    result = await runner.execute(pipeline, resume=True, handlers=handlers)
    assert result["decision"] == "error" and calls.count("run") == 1


@pytest.mark.asyncio
async def test_failure_checkpoint_and_redaction(pipeline):
    calls = []
    handlers = doubles(pipeline, calls)
    original = handlers["run"]

    async def interrupt(ctx):
        ctx.checkpoint({"next_index": 3})
        raise RuntimeError("PRIVATE_MESSAGE")

    handlers["run"] = interrupt
    result = await runner.execute(pipeline, handlers=handlers)
    assert result["decision"] == "error"
    assert "PRIVATE_MESSAGE" not in pipeline.layout.ledger.read_text("utf-8")
    assert "refine" not in calls

    async def recover(ctx):
        assert ctx.recovering and ctx.previous == {"next_index": 3}
        return await original(ctx)

    handlers["run"] = recover
    result = await runner.execute(pipeline, resume=True, handlers=handlers)
    assert result["stages"]["run"]["status"] == "passed"


@pytest.mark.asyncio
async def test_failed_gate_allows_only_independent_diagnostics(pipeline):
    calls = []
    handlers = doubles(pipeline, calls)
    handlers["archives_gate"] = lambda ctx: StageResult(
        "passed", findings=(Finding("untrusted", "FATAL", "PRIVATE_MESSAGE"),))
    steps = tuple(replace(s, on_fail="continue") if s.id == "check_archives" else s
                  for s in pipeline.steps)
    result = await runner.execute(replace(pipeline, steps=steps), handlers=handlers)
    assert result["decision"] == "blocked" and result["exit_code"] == 1
    assert calls[-1] == "p1_report" and "refine" not in calls
    assert "PRIVATE_MESSAGE" not in json.dumps(result)


@pytest.mark.asyncio
async def test_missing_output_and_exclusive_lock(pipeline):
    handlers = doubles(pipeline, [])
    handlers["sample"] = lambda ctx: StageResult("passed")
    result = await runner.execute(pipeline, handlers=handlers)
    assert result["decision"] == "error"
    with exclusive(pipeline.layout.ledger, True):
        with pytest.raises(OSError):
            await runner.execute(pipeline, resume=True, handlers=handlers)


def test_static_boundaries():
    for path in ROOT.glob("*.py"):
        imports = [node for node in ast.walk(ast.parse(path.read_text("utf-8")))
                   if isinstance(node, (ast.Import, ast.ImportFrom))]
        for node in imports:
            names = [node.module or ""] if isinstance(node, ast.ImportFrom) else [
                x.name for x in node.names]
            if path.stem == "contracts":
                assert all(n in {"__future__", "typing", "dataclasses", "pathlib"} for n in names)
            assert not any("plugins." in n or n.endswith(".cli") for n in names)


def test_atomic_failure_keeps_previous_snapshot(tmp_path, monkeypatch):
    path = tmp_path / "run.json"
    save(path, {"attempt": 1})

    def fail(*args):
        raise OSError("interrupted")

    monkeypatch.setattr(Path, "replace", fail)
    with pytest.raises(OSError):
        save(path, {"attempt": 2})
    assert json.loads(path.read_text("utf-8")) == {"attempt": 1}
    assert list(tmp_path.iterdir()) == [path]


def test_transient_windows_lock_retries_same_snapshot(tmp_path, monkeypatch):
    path = tmp_path / "run.json"
    save(path, {"attempt": 1})
    original = Path.replace
    attempts = []

    def replace_once(source, target):
        attempts.append(source)
        if len(attempts) == 1:
            error = PermissionError("locked")
            error.winerror = 5
            raise error
        return original(source, target)

    monkeypatch.setattr(Path, "replace", replace_once)
    save(path, {"attempt": 2})
    assert len(attempts) == 2 and attempts[0] == attempts[1]
    assert json.loads(path.read_text("utf-8")) == {"attempt": 2}


@pytest.mark.asyncio
async def test_preflight_failure_does_not_erase_completed_run(pipeline):
    calls = []
    handlers = doubles(pipeline, calls)
    await runner.execute(pipeline, handlers=handlers)
    handlers["preflight"] = lambda ctx: StageResult("error")
    result = await runner.execute(pipeline, handlers=handlers, resume=True)
    assert result["stages"]["run"]["status"] == "not_run"
    result = await runner.execute(pipeline, handlers=doubles(pipeline, calls), resume=True)
    assert result["decision"] == "go"
    assert calls.count("run") == 1


@pytest.mark.asyncio
async def test_optional_skip_and_partial_scope(pipeline):
    raw = yaml.safe_load(EXAMPLE)
    raw["run"].pop("root")
    raw["stages"] = raw["stages"][:3] + [dict(raw["stages"][9], when=False)]
    partial = planner.plan(config.Config.model_validate(raw))
    result = await runner.execute(partial, handlers=doubles(partial, []))
    assert result["plan"]["scope"] == "partial"
    assert result["stages"]["p1_report"]["status"] == "skipped"
    assert result["decision"] == "go"


@pytest.mark.parametrize("missing", ["delivery_consistency", "p3_views", "scorers",
                                    "scout_aggregate", "scout_verify"])
def test_delivery_gates_cannot_be_removed(missing):
    raw = yaml.safe_load(EXAMPLE)
    raw["stages"] = [dict(s, needs=[]) for s in raw["stages"] if s["stage"] != missing]
    with pytest.raises(ValueError):
        planner.plan(config.Config.model_validate(raw))


def test_resume_config_matches_official_stages():
    assert config.load("collect_delivery").stages == config.load("collect_eval_scout").stages
