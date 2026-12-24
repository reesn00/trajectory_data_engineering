import json
import subprocess
import sys

import pytest

from scripts import check_callgraph
from scripts.callgraph.adapters import CLI, _registry
from scripts.callgraph.baseline import compare
from scripts.callgraph.graph import path_to
from scripts.callgraph.profile import record
from scripts.callgraph.reachability import analyze
from scripts.callgraph.report import query, summarize, write_report
from scripts.callgraph.scanner import scan
from trajectory_pipeline.orchestration.registry import SPECS


@pytest.fixture(scope="module")
def current():
    return analyze(scan())


def test_static_registry_matches_live_registry():
    expected = {(s.plugin, s.stage): s.handler.removeprefix("trajectory_pipeline.") for s in SPECS}
    assert _registry(scan()) == expected


def test_profiles_and_hermes(current):
    agent = current.profiles["agent_delivery"]
    scripted = current.profiles["scripted_delivery"]
    assert "refine.refiner:refine_body" in scripted - agent
    assert "executor.steps.visit:visit_site" in scripted - agent
    assert "executor.retrieval_worker:run_retrieval" in agent - scripted
    assert "evaluation.trajectory_eval.rubric_v2:audit_run" in agent - scripted
    assert "orchestration.e2e:run_case" in current.profiles["e2e"] - agent
    assert "evaluation.goto_trace:main" in current.profiles["diagnostics"] - agent
    assert "rationale.writer:write_one" in agent
    path = path_to(current.parents, "executor.retrieval:Retrieval.exchange")
    assert "executor.hermes_channel:serve_worker" in path
    assert "executor.orchestrator:Orchestrator.run" in path
    assert "collection:preflight" not in path


def test_sdk_and_batch_cli_have_separate_roots(current):
    sdk = current.profiles["sdk"]
    agent = current.profiles["agent_delivery"]
    assert CLI not in sdk
    assert {"orchestration.sdk:Pipeline.configure", "orchestration.sdk:_merge",
            "orchestration.sdk:Pipeline.resume", "orchestration.sdk:Pipeline.retry",
            "orchestration.sdk:Pipeline.rollback"} <= sdk - agent
    assert sdk <= current.profiles["all"]
    assert path_to(current.parents, "orchestration.runner:execute") == [
        CLI, "orchestration.sdk:Pipeline.run", "orchestration.sdk:Pipeline._execute",
        "orchestration.runner:execute",
    ]
    assert "orchestration.runner:execute" not in current.profiles["governance"]
    assert "orchestration.golden:execute" not in agent


def test_query_and_exports(current, tmp_path):
    result = query(current, "callers", "executor.hermes_player:verified_playback", 1)
    assert "executor.retrieval:Retrieval._assess" in result["direct"]
    assert result["entry_path"][0] == CLI
    assert result["direct"] == result["members"]
    assert query(current, "module", "refine", None)["profiles"]["agent_delivery"] == 0
    with pytest.raises(ValueError):
        query(current, "callees", "unknown", 1)
    trace = tmp_path / "trace.json"
    trace.write_text(json.dumps(dict(scope="current_thread", nodes={CLI: 1},
                                     edges=[[CLI, "unknown", 1]])), encoding="utf8")
    report = summarize(current, "collect_delivery", runtime=trace)
    assert report["runtime"]["missing_edges"] == [(CLI, "unknown")]
    write_report(tmp_path, current, report, result)
    assert json.loads((tmp_path / "graph.json").read_bytes())["edges"]
    assert (tmp_path / "graph.dot").read_text("utf8").startswith("digraph")
    assert "__CALLGRAPH_DATA__" not in (tmp_path / "report.html").read_text("utf8")


def test_profile_restores_previous_hook(tmp_path):
    trace = tmp_path / "runtime.json"
    previous = sys.getprofile()
    with pytest.raises(RuntimeError), record(trace):
        raise RuntimeError
    assert sys.getprofile() is previous
    assert json.loads(trace.read_bytes())["scope"] == "current_thread"


def test_git_baseline_does_not_execute_source(tmp_path, monkeypatch):
    def git(*args):
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True, capture_output=True)

    git("init")
    folder = tmp_path / "trajectory_pipeline/orchestration"
    folder.mkdir(parents=True)
    source = folder / "cli.py"
    source.write_text("def main(): retained()\ndef retained(): pass\nraise RuntimeError()\n", "utf8")
    git("add", ".")
    git("-c", "user.name=Test", "-c", "user.email=test@example.org",
        "commit", "--no-gpg-sign", "-m", "test")
    source.write_text("def main(): pass\ndef retained(): pass\n", "utf8")
    old = analyze(scan("HEAD", tmp_path), "all")
    new = analyze(scan(root=tmp_path), "all")
    assert compare(old, new)["newly_unreachable"] == ["orchestration.cli:retained"]
    assert source.read_text("utf8").startswith("def main")
    monkeypatch.setattr(check_callgraph, "scan", lambda base=None: scan(base, tmp_path))
    options = ["--full", "--base", "HEAD", "--out", str(tmp_path / "report")]
    assert check_callgraph.main(options) == 0
    assert check_callgraph.main([*options, "--fail-on-new"]) == 1
    assert check_callgraph.main(["--base", "not-a-revision", "--full"]) == 2
