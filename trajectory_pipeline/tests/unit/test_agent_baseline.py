import json
from copy import deepcopy

import pytest

from trajectory_pipeline.evaluation.trajectory_eval import agent_baseline as history
from trajectory_pipeline.evaluation.trajectory_eval.agent_quality import grade_target
from trajectory_pipeline.executor.hermes_routes import HermesRoutes
from trajectory_pipeline.executor.negative_rules import pool_member_keys
from trajectory_pipeline.executor.steps.search import Candidate
from trajectory_pipeline.native_traces import project_run
from trajectory_pipeline.orchestration import cli
from trajectory_pipeline.tests.unit.test_hermes_access import _terminal
from trajectory_pipeline.tests.unit.test_hermes_player import PAGE, _visit
from trajectory_pipeline.tests.unit.test_native_traces import archive


def _grade(run):
    target = project_run(run)[-1]
    return grade_target(target, following=None, pool=pool_member_keys(run), business_success=True)


def _write(root, run):
    root.mkdir(exist_ok=True)
    path = root / "t__12345678.json"
    path.write_text(json.dumps(dict(run, run_id="12345678")), encoding="utf8")
    return path


def test_grade_success_and_exploration(archive):
    assert _grade(archive)["grade"] == "A"
    archive["visits"][0]["hermes_trace"]["evidence"]["execution"] = {"recoveries": 1}
    assert _grade(archive)["grade"] == "B"


@pytest.mark.parametrize("case", ["call", "meta", "interrupted", "untrusted", "guard"])
def test_quarantine(archive, case):
    trace = archive["visits"][0]["hermes_trace"]
    if case == "call":
        trace["messages"][3]["tool_call_id"] = "bad"
    elif case == "meta":
        trace["meta"]["calls"].pop()
    elif case == "interrupted":
        trace["meta"]["status"] = "timeout"
    elif case == "guard":
        trace["messages"][3]["content"] = json.dumps(
            dict(url=PAGE["url"], verified=False, decision={"stop": True}))
    else:
        archive["judgement_trustworthy"] = False
    assert _grade(archive)["grade"] == "F"


def test_blocked_request_is_not_execution(archive):
    visit = archive["visits"][0]
    visit["success"] = False
    trace = visit["hermes_trace"]
    trace["messages"][3]["content"] = json.dumps({"error": "denied", "decision": {"stop": True}})
    trace["meta"]["calls"][-1][1] = "blocked"
    result = _grade(archive)
    assert result["grade"] == "D"
    assert result["steps"][-1]["flags"] == ["after_stop", "blocked_request"]
    assert "unsupported_success" in result["issues"]
    assert not result["negative"]


@pytest.mark.asyncio
async def test_only_confirmed_barrier_can_be_negative():
    trace = _terminal(dict(PAGE, body_text="请登录后继续观看", video_tag_count=0))
    trace["tools"] = [dict(type="function", function=dict(name="player_step"))]
    trace["messages"][2]["tool_calls"][0]["type"] = "function"
    _, record, _, _ = await _visit(trace)
    run = record.to_json()
    run["run_config"].update(target_runtime="hermes", hermes_target_hosts=["video.test"])
    row = _grade(run)
    assert row["grade"] == "C" and row["negative"] == "login_required"
    run["visits"][0]["hermes_trace"]["messages"][3]["content"] = "{}"
    assert not _grade(run)["negative"]


def test_baseline_dedup_and_no_uncommitted_export(archive, tmp_path):
    p = _write(tmp_path / "a", archive)
    before = p.read_bytes()
    _write(tmp_path / "b", archive)
    report = history.baseline(tmp_path)
    assert p.read_bytes() == before
    assert report["history"]["runs"] == 1
    assert report["history"]["paired"]["rate"] == 1
    assert report["history"]["recovered"]["rate"] is None
    assert report["audited"]["runs"] == 0
    assert report["excluded"][0]["reason"] == "duplicate_identity"
    assert not report["runs"][0]["targets"][0]["selected"]


def test_cli_only_indexes_verified_records(archive, tmp_path, monkeypatch):
    path = _write(tmp_path, archive)
    monkeypatch.setattr(history, "_batch", lambda _: ({path.name: {"verified_targets": 1}}, []))
    before = path.read_bytes()
    output = tmp_path / "derived"
    assert cli.main(["agent-baseline", "--root", str(tmp_path), "--out", str(output)]) == 0
    ref = json.loads((output / "training_candidates.jsonl").read_bytes())
    assert ref["trajectory_id"] == "p2" and "messages" not in ref
    assert (output / "baseline.md").is_file()
    assert path.read_bytes() == before
    assert not (output / "business_negatives.jsonl").read_bytes()


def test_empty_fixtures_and_corrupt_input(archive, tmp_path):
    fixture = deepcopy(archive)
    fixture["provenance"]["fixture"] = True
    _write(tmp_path, fixture)
    (tmp_path / "x__bad.json").write_text("{", encoding="utf8")
    report = history.baseline(tmp_path)
    assert not report["runs"]
    assert {r["reason"] for r in report["excluded"]} == {"invalid_archive", "fixture_or_no_target"}


def test_rank_menu_before_cap_without_changing_queue():
    hosts = [f"{i}.test" for i in range(11)]
    labels = ["功夫", "功夫女足", "功夫讲解"] + ["电影"] * 7 + ["功夫粤语版"]
    candidates = [Candidate(f"https://{host}/movie", labels[i], i + 1) for i, host in enumerate(hosts)]
    routes = HermesRoutes(candidates, set(hosts), 11, 1)
    menu = routes.options(0, {}, "功夫")
    assert len(menu) == 8 and menu[0]["id"] == 10
    assert routes.queue == candidates
