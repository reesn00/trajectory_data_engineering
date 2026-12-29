import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from trajectory_pipeline.common.action_summaries import enrich, restore
from trajectory_pipeline.evaluation.acceptance.checks import check_training, ls_preview
from trajectory_pipeline.evaluation.acceptance.report import CHECKS, decide, finding
from trajectory_pipeline.evaluation.acceptance.semantic import CODES, judge
from trajectory_pipeline.evaluation.trajectory_eval.native import evaluate_runs
from trajectory_pipeline.orchestration import config, layout, planner, runner
from trajectory_pipeline.orchestration.contracts import Finding, StageResult
from trajectory_pipeline.orchestration.e2e import _outcome, evaluate
from trajectory_pipeline.retrieval_traces import valid_system
from trajectory_pipeline.storage.read_training import training_rows
from trajectory_pipeline.tests.contract.test_retrieval_flow import lookup
from trajectory_pipeline.tests.unit.test_hermes_runtime import worker


@pytest.mark.asyncio
async def test_projection_checks_and_mutations(lookup, tmp_path):
    archive = await lookup.run()
    node, sample = next(training_rows(tmp_path / "native"))
    summary = evaluate_runs({"source": archive}).model_metrics["native"]
    verdict = summary["rubric_v2"]["runs"][0]["nodes"][0]
    prompt = node["messages"][0]["content"]
    assert valid_system(prompt.rstrip()) and not valid_system(prompt + "more instructions")
    assert {r["status"] for r in check_training(sample, node, verdict, 1)} <= {"PASS", "N/A"}
    for index in range(2, 6):
        changed = deepcopy(sample)
        changed["messages"][index]["content"] += "!"
        assert any(r["code"] == "H04" and r["status"] == "FAIL"
                   for r in check_training(changed, node, verdict, 1))
    for role in ("user", "assistant"):
        changed = deepcopy(sample)
        changed["messages"].insert(4, {"role": role, "content": "camofox全部工具列出"})
        assert any(r["code"] == "H04" and r["status"] == "FAIL"
                   for r in check_training(changed, node, verdict, 1))
    ls_preview(tmp_path, [sample])
    before = deepcopy(sample)
    assert "合成动作说明" not in json.dumps(sample, ensure_ascii=False)
    assert "action_summaries" not in json.loads(
        (tmp_path / "native/supervision.jsonl").read_text("utf8"))
    final, notes = enrich(sample, node["trajectory_id"])
    raw = restore(final, node["trajectory_id"], notes)
    assert raw == sample == before
    assert notes["items"] and final != sample
    assert all(i["prior"] < i["message"] for i in notes["items"])
    assert final["messages"][2:6] == sample["messages"][2:6]
    sample["messages"][6]["content"] = "已有说明"
    assert enrich(sample, "id")[1]["items"][0]["source"] == "original"
    sample["messages"][-1]["content"] = "替换答案"
    sample["messages"][7]["tool_call_id"] = "unknown"
    sample["messages"][8]["tool_calls"][0]["function"]["arguments"] = '{"unexpected": 1}'
    sample["messages"][0]["content"] = "无环境"
    failed = {r["code"] for r in check_training(sample, node, verdict, 1) if r["status"] == "FAIL"}
    assert {"H03", "H04", "H05", "H06"} <= failed
    sample["tools"] = []
    assert any(r["code"] == "H02" and r["status"] == "FAIL"
               for r in check_training(sample, node, verdict, 1))


@pytest.mark.asyncio
async def test_preflight_stops_with_diagnostic(tmp_path, monkeypatch):
    monkeypatch.setattr(layout, "OUTPUT", tmp_path)
    plan = planner.plan(config.load("e2e_acceptance"))
    assert plan.steps[2].params["executor_mode"] == "agent"
    assert plan.steps[2].params["driver"] == "camofox"
    failed = StageResult("error", findings=(Finding("hermes_unavailable", "FATAL"),))
    await runner.execute(plan, handlers={"preflight": lambda ctx: failed})
    report = evaluate(plan, tmp_path / "report", live=True)
    assert report["status"] == "BLOCKED"
    assert "hermes_unavailable" in (tmp_path / "report/report.md").read_text("utf8")
    assert not report["eligible_for_scoring"]
    with pytest.raises(FileExistsError):
        evaluate(plan, tmp_path / "report")


@pytest.mark.parametrize(("score", "status"), [(5, "PASS"), (4, "PASS"), (3, "REVIEW"),
                                                (2, "FAIL"), (1, "FAIL"), (None, "REVIEW")])
def test_judge_and_decision(score, status):
    reply = {k: dict(score=score, line=1, message=0, reason="已核对") for k in CODES}
    client = SimpleNamespace(chat=lambda *a, **kw: json.dumps(reply))
    rows = [finding(k, "PASS", "ok") for k in CHECKS if k not in CODES]
    samples = [dict(messages=[{}])]
    assert decide(rows + judge(samples, [], client)) == status
    reply["S01"]["message"] = 9
    assert decide(rows + judge(samples, [], client)) == "REVIEW"
    assert decide(rows) == "REVIEW"
    assert decide(rows + [finding("H06", "FAIL", "bad"), finding("ENG02", "BLOCKED", "")]) == "FAIL"


@pytest.mark.asyncio
async def test_login_claim_does_not_erase_real_playback(lookup):
    archive = await lookup.run()
    archive["retrieval"]["answer"] += "。无需登录即可观看。"
    summary = evaluate_runs({"source": archive}).model_metrics["native"]
    task, = summary["rubric_v2"]["runs"]
    assert task["items"]["D4"]["reason"] == "unverified_claim"
    rows = []
    assert _outcome(summary["runs"][0], task, rows) == "PASS"
    assert [(row["code"], row["status"]) for row in rows] == [("H10", "REVIEW"), ("H09", "PASS")]


def test_no_e4_and_false_claim():
    rows = []
    run = dict(answer_quality=dict(complete=True, issues=[], urls=[]),
               business_success=False, task_branch="blocked")
    task = dict(nodes=[dict(role="target", playback_level="E3")], flags=[])
    assert _outcome(run, task, rows) == "BLOCKED"
    task["flags"] = ["F5"]
    assert _outcome(run, task, rows) == "FAIL"
