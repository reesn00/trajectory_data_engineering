import json
from types import SimpleNamespace

import pytest

from trajectory_pipeline.evaluation.acceptance.report import CHECKS, decide, finding
from trajectory_pipeline.evaluation.acceptance.scenarios import SCENARIOS, assess
from trajectory_pipeline.orchestration import e2e_suite, runner
from trajectory_pipeline.orchestration.e2e import scenario_plan
from trajectory_pipeline.orchestration.plugins.task_generation import sample
from trajectory_pipeline.taskgen.persona.library import load_library
from trajectory_pipeline.taskgen.sampler import sample_tasks


def test_all_real_plans_are_single_task_and_host_scoped():
    library = load_library()
    for key, spec in SCENARIOS.items():
        stages = runner.describe(scenario_plan(key, "e2e_test"))["stages"]
        params = {stage["id"]: stage["params"] for stage in stages}
        assert params["plan"]["n"] == 1
        batch = sample_tasks(1, seed=params["plan"]["seed"], library=library)
        assert batch.to_json(batch_id="e2e_test")["instances"][0]["title"] == spec.title
        assert params["run"]["executor_mode"] == "agent"
        assert params["run"]["driver"] == "camofox"
        assert tuple(params["run"]["hermes_target_hosts"]) == spec.hosts


@pytest.mark.parametrize("key", ["search", "login"])
def test_targeted_generation(tmp_path, key):
    stages = runner.describe(scenario_plan(key, "e2e_test"))["stages"]
    params = next(s["params"] for s in stages if s["id"] == "plan")
    ctx = SimpleNamespace(params=params, root=tmp_path, batch_id="e2e_test")
    sample(ctx)
    item, = json.loads((tmp_path / "plan.json").read_text("utf8"))["instances"]
    assert item["search_query"] == (SCENARIOS[key].entry_query or "哪吒之魔童降世 在线观看")
    assert item["provenance"]["original_prompt"] in item["prompt_text"]
    assert ("站内搜索框" if key == "search" else "登录才能观看") in item["prompt_text"]


def _case(key, calls, *, success=True, error=None, operations=(), flags=(), fixture=False, body=""):
    spec = SCENARIOS[key]
    ctx = dict(role="target", title=spec.title, url="https://" + spec.hosts[0], fixture=fixture,
               success=success, evidence=dict(error=error, blocked=dict(page_title=spec.title, body_text=body)))
    messages = []
    events = []
    for i, (name, receipt) in enumerate(calls):
        cid = str(i)
        call = dict(id=cid, function=dict(name=name))
        messages.extend([dict(role="assistant", tool_calls=[call]),
                         dict(role="tool", tool_call_id=cid, content=json.dumps(receipt))])
        events.extend([dict(kind="action_start", actor="hermes", node_id="n", action_id=cid,
                            original_call_id=cid), dict(kind="action_end", status="success", action_id=cid)])
    for i, name in enumerate(operations):
        aid = f"op{i}"
        events.extend([dict(kind="action_start", actor="browser_tool", name=name, action_id=aid,
                            parent_action_id="0"), dict(kind="action_end", status="success", action_id=aid)])
    node = dict(trajectory_id="n", meta=dict(execution=ctx, usage=dict(requests=1)), messages=messages)
    verdict = dict(trajectory_id="n", playback_level="E4" if success else "E1", flags=flags,
                   items=dict(B3=dict(controls=[(0, "observed")]), D3=dict(reason=error or "verified")))
    return assess(key, [node], dict(nodes=[verdict]), events)["status"]


@pytest.mark.parametrize(("operations", "expected"), [
    ((), "REVIEW"), (("type",), "REVIEW"), (("press", "type"), "REVIEW"), (("type", "press"), "PASS"),
])
def test_search_requires_submitted_browser_actions(operations, expected):
    assert _case("search", [("site_search", {})], operations=operations) == expected
    assert _case("search", [("site_search", {"error": "blocked"})], operations=operations) == "REVIEW"


def test_ad_before_positive_verification_and_same_visit():
    ad = ("site_inspect", dict(preroll=True, verified=False))
    main = ("verify_playback", dict(preroll=False, verified=True))
    assert _case("ad-main", [ad, main]) == "PASS"
    assert _case("ad-main", [main, ad]) == "REVIEW"
    assert _case("ad-main", [ad, ("site_back", {}), main]) == "REVIEW"
    assert _case("ad-main", [ad, main], success=False) == "FAIL"
    assert _case("ad-main", [ad, main], fixture=True) == "REVIEW"


def test_login_wall_and_unrelated_success():
    assert _case("login", [], success=False, error="login_wall", body="请登录后继续观看") == "PASS"
    assert _case("login", [], success=False, error="login_wall", body="登录后可同步观看历史") == "REVIEW"
    assert _case("login", []) == "REVIEW"
    assert _case("login", [], success=False, error="login_required") == "PASS"
    assert _case("login", [], error="login_required") == "FAIL"
    assert _case("login", [], success=False, error="login_required", flags=["F5"]) == "FAIL"


def test_no_green_when_scenario_not_observed():
    passed = [finding(k, "PASS", "") for k in CHECKS]
    for status in ("PASS", "REVIEW", "FAIL"):
        assert decide(passed + [finding("SC01", status, "")]) == status


def test_missing_and_changed_archives_are_not_passes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(e2e_suite, "_CAPTURES", (("capture.json", "bad", ("paywall",)),))
    layout = SimpleNamespace(ledger=tmp_path / "absent")
    monkeypatch.setattr(e2e_suite, "scenario_plan", lambda k, v: SimpleNamespace(layout=layout, batch_id=v))
    summary, code = e2e_suite.run_suite()
    assert code == 2 and summary["counts"] == {"REVIEW": len(SCENARIOS)}
    (tmp_path / "capture.json").write_text("{}", encoding="utf8")
    summary, code = e2e_suite.run_suite()
    assert code == 1 and summary["counts"]["FAIL"] == 1


@pytest.mark.parametrize("args", [["unknown=batch"], ["login="], ["search=x", "search=y"]])
def test_invalid_suite_selection(args):
    with pytest.raises(ValueError):
        e2e_suite.run_suite(args)
