import json
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest

from trajectory_pipeline.assembler.native import export_native
from trajectory_pipeline.evaluation.trajectory_eval import bridge, gold, native
from trajectory_pipeline.native_traces import project_run
from trajectory_pipeline.orchestration import golden, golden_specs
from trajectory_pipeline.orchestration.plugins import golden_loop
from trajectory_pipeline.tests.contract.test_stage_three import commit, make, root
from trajectory_pipeline.tests.unit.test_native_traces import archive, journal
from trajectory_pipeline.tests.unit.test_trajectory_eval import _gold_for_bridge


@pytest.fixture
def run(archive):
    archive["run_config"]["max_candidates"] = 1
    archive["steps"] = [{"action": {"tool": "goto", "params": {"url": "https://agg.test/"}}}]
    archive["candidates"] = [{"url": "https://agg.test/"}]
    return archive


class _Judge:
    def close(self) -> None:
        self.closed = True

    def chat(self, system: str, user: str) -> str:
        return json.dumps(dict(points=[], category="nav_aggregator", factor="依据准确", evidence="链接"))


@pytest.fixture
def reference():
    url = "https://video.test/movie"
    agg = "https://agg.test/"
    signed = dict(source_kind="human", signed_by="manual-review")
    return gold.GoldSet(split="calibration", rows=(
        gold.GoldRow("g1", "t", url, url, category="playable", **signed),
        gold.GoldRow("g2", "t", agg, agg, category="nav_aggregator", **signed),
    ))


def test_two_roles_one_run(run):
    report = native.evaluate_runs({"a": run})
    summary = report.model_metrics["native"]
    assert summary["successful_runs"] == summary["run_count"] == 1
    assert summary["statuses"] == {"partial": 2}
    assert report.release.decision == "insufficient"
    first, second = report.trajectories
    assert not first.sites
    assert set(first.sample_items) == {"D-2", "D-3", "D-9"}
    site, = second.sites
    assert site.track_a["D-10"].state == "untestable"
    assert [site.track_a[d].score for d in ("D-4", "D-5", "D-6")] == [4, 5, 5]
    assert summary["runs"][0]["assertions"]["B-1"]["native_actions"] > 1


def test_complete_release_and_script_failure(run, reference):
    result = native.evaluate_runs({"a": run}, gold=reference, llm_client=_Judge())
    assert result.release.decision == "go", result.to_json()
    assert bridge.evaluate_trajectories(project_run(run), gold=reference, llm_client=_Judge()).release.decision == "insufficient"
    run["steps"][0]["action"]["params"] = {}
    result = native.evaluate_runs({"a": run}, gold=reference, llm_client=_Judge())
    assert result.release.decision == "pause"
    assert result.model_metrics["native"]["successful_runs"] == 1


@pytest.mark.parametrize("changes", [
    {"source_kind": "auto"}, {"signed_by": ""}, {"signed_by": "ai-assisted-autofill"},
    {"url": "https://video.test/movie?id=2", "site_url": "https://video.test/movie?id=2"},
])
def test_non_independent_or_weak_match_cannot_release(run, reference, changes):
    target, parent = reference.rows
    labels = replace(reference, rows=(replace(target, **changes), parent))
    result = native.evaluate_runs({"a": run}, gold=labels, llm_client=_Judge())
    summary = result.model_metrics["native"]
    assert result.release.decision == "insufficient"
    assert summary["d10_calibration"]["ratio"] is None
    assert summary["d10_calibration"]["review"][0]["trajectory_id"] == "p2"
    assert summary["runs"][0]["assertions"]["B-5"]["rate"] is None
    assert result.trajectories[-1].sites[0].track_a["D-10"].state == "untestable"


def test_disagreement_blocks_even_without_veto(run, reference, monkeypatch):
    target, parent = reference.rows
    labels = replace(reference, rows=(replace(target, branch="not_play_site"), parent))
    monkeypatch.setattr(bridge, "score_d10", lambda *a, **kw: SimpleNamespace(kind="scored", score=2))
    result = native.evaluate_runs({"a": run}, gold=labels, llm_client=_Judge())
    reading = result.model_metrics["native"]["d10_calibration"]
    assert reading["disagree"] == 1 and reading["ratio"] == 0
    assert not result.trajectories[-1].veto
    assert result.release.decision == "pause"


def test_repeated_labels_cannot_inflate_calibration(run, reference):
    other = deepcopy(run)
    other["run_id"] = "second"
    for node in other["visits"] + other["intermediates"]:
        node["hermes_trace"]["trajectory_id"] += "-second"
    result = native.evaluate_runs({"a": run, "b": other}, gold=reference, llm_client=_Judge())
    reading = result.model_metrics["native"]["d10_calibration"]
    assert reading["denominator"] == 1 and reading["ratio"] == 1
    assert reading["review"][0]["reason"] == "reused_gold"
    assert result.release.decision == "insufficient"


def test_unresolved_and_sealed_data(run, reference):
    target, parent = reference.rows
    labels = replace(reference, rows=(replace(target, branch="unresolved"), parent))
    result = native.evaluate_runs({"a": run}, gold=labels, llm_client=_Judge())
    reading = result.model_metrics["native"]["d10_calibration"]
    assert reading["abstention_rate"] == 1 and reading["ratio"] is None
    assert result.release.decision != "go"
    with pytest.raises(ValueError, match="split"):
        native.evaluate_runs({"a": run}, gold=replace(reference, split="holdout"), split="holdout")


def test_last_outcome_controls_business_success(run, reference):
    run["outcomes"].append({"site_url": "https://other.test/", "branch": "unresolved"})
    result = native.evaluate_runs({"a": run}, gold=reference, llm_client=_Judge())
    metrics = result.model_metrics["native"]
    assert metrics["successful_runs"] == 0
    assert metrics["runs"][0]["verified_targets"] == 1
    assert result.release.decision == "insufficient"


def test_veto_and_preview(run, reference, monkeypatch):
    run["provenance"]["fixture"] = True
    preview = native.evaluate_runs({"a": run}, gold=reference, llm_client=_Judge())
    assert preview.release.decision == "insufficient"
    assert preview.model_metrics["native"]["d10_calibration"]["denominator"] == 0
    monkeypatch.setattr(bridge, "score_d10", lambda *a, **kw: SimpleNamespace(kind="scored", score=1))
    result = native.evaluate_runs({"a": run}, gold=reference, llm_client=_Judge())
    assert result.trajectories[-1].veto
    assert result.release.decision == "pause"


def test_native_workflow(run, tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    path = data / "t__a.json"
    journal(path.parent, run)
    path.write_text(json.dumps(run), "utf-8")
    export_native([path], data / "native")
    step = SimpleNamespace(spec=SimpleNamespace(stage="trajectory_eval", effect="READ"),
                           params={"format": "native"})
    assert not golden_specs.remote(step)
    assert golden_loop.run(step, tmp_path, tmp_path / "inbox", data) == 2
    result = json.loads((tmp_path / "feedback/trajectory_eval.json").read_text("utf-8"))
    assert result["model_metrics"]["native"]["nodes"] == 2
    step.params["use_judge"] = True
    assert golden_specs.remote(step)
    with pytest.raises(ValueError, match="do not match"):
        native.evaluate_paths([path], records=project_run(run, path.name)[:1])


@pytest.mark.asyncio
async def test_judge_bound_to_selected_data(root, run, reference, monkeypatch):
    path = root / "t__a.json"
    journal(path.parent, run)
    path.write_text(json.dumps(run), "utf-8")
    export_native([path], root / "native")
    labels = _gold_for_bridge()
    template = labels["rows"][0]
    labels["rows"] = [dict(template, task_id="t", gold_id=r.gold_id, url=r.url,
                           site_url=r.site_url, category=r.category, signed_by=r.signed_by) for r in reference.rows]
    (root / "inbox/gold.json").write_text(json.dumps(labels), "utf-8")
    judge = _Judge()
    calls = []

    def client():
        calls.append(1)
        return judge

    monkeypatch.setattr(golden_loop.judge_backend, "judge_client_from_env", client)
    plan = make("trajectory_eval", format="native", use_judge=True)
    assert (await golden.execute(plan))["decision"] == "unauthorized"
    preview = await golden.execute(plan, dry_run=True)
    records = root / "native/records.jsonl"
    records.write_bytes(records.read_bytes() + b"\n")
    stale = await golden.execute(plan, approval=preview["approval"])
    assert stale["decision"] == "unauthorized"
    assert not calls
    result = await commit(plan)
    assert result["decision"] == "go", result
    assert calls == [1] and judge.closed
