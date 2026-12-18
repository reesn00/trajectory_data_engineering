import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from trajectory_pipeline.evaluation.trajectory_eval.agent_baseline import baseline
from trajectory_pipeline.evaluation.trajectory_eval.agent_quality import grade_target
from trajectory_pipeline.evaluation.trajectory_eval.native import evaluate_runs
from trajectory_pipeline.executor.branches import RunLedger
from trajectory_pipeline.executor.hermes_pilot import visit_player
from trajectory_pipeline.executor.playback_assessment import assess_playback, coverage, requested_scope
from trajectory_pipeline.executor.steps.search import Candidate
from trajectory_pipeline.executor.steps.visit import VisitResult
from trajectory_pipeline.native_traces import project_run, rejection, verified_assessment
from trajectory_pipeline.perception.base import Decision, Q
from trajectory_pipeline.tests.unit.test_hermes_player import URL, _trace
from trajectory_pipeline.tests.unit.test_native_traces import archive


@pytest.mark.parametrize("prompt,series", [
    ("《星河》全五季", True), ("第1季至第5季", True), ("全集", True),
    ("第一季第1集", False), ("无需全集，只看第一集", False), ("all seasons", True),
])
def test_series_requirement(prompt, series):
    assert (requested_scope(prompt) == "series") is series


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt,answer,reason", [
    ("全集", True, "series_coverage_unverified"),
    ("全五季", False, "series_coverage_unverified"),
    ("第一集", False, "judge_conflict"),
    ("第一集", True, None),
])
async def test_verified_visit_preserves_judge_and_scope(prompt, answer, reason):
    trace = _trace()
    pilot = SimpleNamespace(allowed_hosts={"video.test"}, run=AsyncMock(return_value=trace))
    ledger = RunLedger(task_id="t")
    perceptor = Mock()
    perceptor.decide.return_value = Decision(
        Q.PLAYER_OK, answer, 1.0, "裁判原文", "llm", payload={"page_quotes": ["会员尊享全集"]},
    )
    result = await visit_player(
        pilot, perceptor, ledger, VisitResult(Candidate(URL, "星河", 1)),
        task_id="t", title="星河", goal=prompt, minimum=1, steps=6, seconds=30, wait_s=10,
        host_counts={}, max_per_host=1, events=[], calls=[],
    )
    outcome, = ledger.outcomes
    assert result.success is (reason is None)
    assert not outcome.is_negative_sample and outcome.report and outcome.reached
    assert "裁判原文" in outcome.evidence and outcome.page_quotes == ("会员尊享全集",)
    assessment = trace["meta"]["playback_assessment"]
    assert assessment["judge_answer"] is answer and assessment["review_reason"] == reason
    if reason:
        assert outcome.exit_signal == reason and outcome.branch == "unresolved"


def test_host_counts_playback_without_promoting_business_result(archive, tmp_path):
    archive.update(user_prompt="星河全五季", run_id="12345678")
    (tmp_path / "t__12345678.json").write_text(json.dumps(archive), encoding="utf8")
    report = baseline(tmp_path)
    assert report["by_host"]["video.test"]["verified"]["n"] == report["history"]["verified"]["n"] == 1
    assert report["history"]["success"]["n"] == 0


def test_series_does_not_pass_on_legacy_judge_success(archive):
    archive["user_prompt"] = "星河全五季"
    node = project_run(archive)[-1]
    assert verified_assessment(node)["coverage"] == "partial"
    assert rejection(node) == "series_coverage_unverified"
    metrics = evaluate_runs({"old.json": archive}).model_metrics["native"]["runs"][0]
    assert metrics["verified_targets"] == 1 and metrics["accepted_targets"] == 0
    assert not metrics["business_success"]


def test_historical_conflict_rechecks_proof(archive):
    archive["user_prompt"] = "全五季"
    archive["visits"][0]["success"] = False
    archive["outcomes"][-1]["branch"] = "component_unverified"
    del archive["visits"][0]["hermes_trace"]["meta"]["playback_assessment"]
    node = project_run(archive)[-1]
    result = grade_target(node, following=None, pool=set(), business_success=False)
    assert result["cause"] == "series_coverage_unverified"
    assert result["assessment"]["judge_answer"] is False
    assert "unsupported_success" not in result["issues"] and not result["negative"]
    assert rejection(node) == "visit_rejected"
    node["meta"]["execution"]["evidence"]["second"]["media"][0]["currentTime"] = 1
    assert verified_assessment(node) is None


@pytest.mark.parametrize("text,scope", [("播放", "page_only"), ("会员尊享全集", "player")])
def test_quote_scope_requires_three_local_observations(text, scope):
    sample = dict(text=text, scoped=True)
    proof = dict(price_samples=[sample, sample], price_final=sample)
    evidence = dict(final=dict(body_text="会员尊享全集"), media_proof=proof)
    args = dict(scope="series", title="星河", answer=False, quotes=["会员尊享全集"])
    result = assess_playback(evidence, **args)
    assert result["series_access"] == "membership_indicated" and result["quote_scope"] == scope
    del proof["price_final"]
    assert assess_playback(evidence, **args)["quote_scope"] == "unknown"


@pytest.mark.parametrize("body,found", [
    ("正在播放《星河》 第1集\n1-36\n37-72\n73-80\n02 03 04", True),
    ("正在播放《星河》 第1集\n1-36\n38-72\n02 03 04", False),
    ("星河 第1集\n选集\n54集全\n第1部\n1 2 3 查看全部(54)", True),
    ("星河 第1集\n选集\n54集全\n1 2 3 查看全部(12)", False),
    ("星河 第1集\n相关推荐\n选集\n54集全\n1 2 3 查看全部(54)", False),
    ("星河 第1集\n54集全", False),
])
def test_directory_scope_cannot_prove_full_access(body, found):
    page = dict(page_title="星河", body_text=body)
    scope = requested_scope("找到星河全集在线观看的可播放网址")
    assert scope == "directory"
    assert coverage(page, "星河", scope) == ("episode_directory" if found else "partial")
    for goal in ("在线观看全五季", "全集免费观看网址"):
        assert coverage(page, "星河", requested_scope(goal)) == "partial"


def test_replayed_scope_cannot_be_overridden_by_saved_summary(archive):
    archive["user_prompt"] = "星河全集入口"
    node = project_run(archive)[-1]
    node["meta"]["playback_assessment"]["coverage"] = "episode_directory"
    assert rejection(node) == "series_coverage_unverified"
    assert verified_assessment(node)["coverage"] == "partial"
