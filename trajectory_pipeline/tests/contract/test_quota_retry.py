"""Faults at the provider boundary and explicit retries of committed snapshots."""
import httpx
import pytest

from trajectory_pipeline.evaluation import service
from trajectory_pipeline.evaluation.scorers.code_scorer import D2Verdict
from trajectory_pipeline.llm import client as llm
from trajectory_pipeline.orchestration import config, planner, runner
from trajectory_pipeline.orchestration.plugins.trajectory_synthesis import quality
from trajectory_pipeline.orchestration.retry import retry
from trajectory_pipeline.refine import refiner
from trajectory_pipeline.tests.contract.flow_fixtures import build, deliver, delivery, flow, read


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("message,exhausted", [
    ("已达到本月用量上限，请升级套餐或购买积分补充用量", True),
    ("insufficient_quota", True), ("per minute rate limit", False),
])
def test_quota_stops_peers_without_retaining_error(monkeypatch, stream, message, exhausted):
    calls = []

    def respond(request):
        calls.append(1)
        return httpx.Response(429, json={"error": {"message": message + " secret-marker"}})

    monkeypatch.setattr(llm.LLMClient, "_stream_support", lambda self: llm.StreamSupport(stream, False, ""))
    cfg = llm.LLMConfig(base_url="https://offline.test", model="offline", stream=stream)
    breaker = llm.CircuitBreaker()
    with httpx.Client(transport=httpx.MockTransport(respond)) as transport:
        for _ in range(2):
            client = llm.LLMClient(cfg, breaker=breaker)
            client._client = transport
            assert client.chat("system", "user") is None
            assert "secret-marker" not in client.last_call_error + breaker.reason()
            breaker.record_ok()
    assert len(calls) == (1 if exhausted else 2)
    assert breaker.open is exhausted
    breaker.reset()
    assert not breaker.open


def test_thresholds_count_union_once():
    def entry(source, chunks=0):
        return {"source": source, "chunks_failed": chunks}
    entries = [entry("llm")] * 8 + [entry("failed", 2), entry("llm", 1), entry("not_needed")]
    assert quality(entries, {}) == (10, 1, 2, False)
    assert quality(entries, {"max_failure_rate": 0.09})[-1]
    assert quality(entries, {"max_degraded_rate": 0.19})[-1]
    assert quality([entry("failed")], {"max_failure_rate": 1, "max_degraded_rate": 1})[-1]


@pytest.mark.asyncio
async def test_repair_only_failed_groups(delivery, monkeypatch):
    _, calls = delivery
    cfg = config.load("scripted_delivery")
    cfg.stages[0].params["n"] = 2
    plan = planner.plan(cfg)
    good = refiner.refine_body

    def quota(client, *args, **kwargs):
        if "refine" in calls:
            client.breaker.trip_quota(429)
            return refiner.RefineOutcome("failed", call={"chunks": 1}, error="http:429")
        return good(client, *args, **kwargs)

    monkeypatch.setattr(refiner, "refine_body", quota)
    result = await deliver(plan)
    row = result["stages"]["refine"]
    assert row["status"] == "failed" and row["findings"][0]["code"] == "quota_exhausted"
    assert result["stages"]["build_samples"]["status"] == "not_run"
    source = plan.layout.ledger.read_bytes()
    preview = await retry(plan, 1, dry_run=True)
    assert preview["refine_groups"] == preview["reused_groups"] == 1
    assert not (plan.layout.root.parent / preview["destination"]).exists()
    calls.clear()
    monkeypatch.setattr(refiner, "refine_body", good)
    repaired = await retry(plan, 1)
    assert repaired["decision"] == "go", repaired["stages"]
    assert repaired["stages"]["refine"]["metrics"]["calls"] == 1
    assert calls.count("refine") == 1 and "open" not in calls
    assert plan.layout.ledger.read_bytes() == source
    with pytest.raises(FileExistsError):
        await retry(plan, 1)


@pytest.mark.asyncio
async def test_d2_retry_preserves_scored_units_and_checks_receipt(delivery, monkeypatch):
    _, calls = delivery
    cfg = config.load("scripted_delivery")
    cfg.stages[0].params["n"] = 2
    plan = planner.plan(cfg)
    seen = []

    def score(unit, *, llm_client):
        seen.append(unit.sample_id)
        if len(seen) == 1:
            return D2Verdict(None, "undetermined", cause="llm")
        return D2Verdict(5, "scored")

    monkeypatch.setitem(service.SCORERS, "d2", score)
    result = await deliver(plan)
    assert result["decision"] == "blocked" and len(seen) == 2
    assert (await runner.execute(plan, resume=True))["decision"] == "blocked"
    assert len(seen) == 2
    calls.clear()
    info = await retry(plan, 1, dry_run=True)
    assert info["missing_d2"] == info["reused_d2"] == 1 and info["refine_chunks"] == 0
    repaired = await retry(plan, 1)
    assert repaired["decision"] == "go", repaired["stages"]
    assert seen[2:] == seen[:1] and "refine" not in calls and "open" not in calls
    assert (await retry(plan, 1, resume=True))["decision"] == "go"
    assert len(seen) == 3
    scores = plan.layout.members("scores")
    scores.write_bytes(scores.read_bytes() + b" ")
    with pytest.raises(ValueError):
        await retry(plan, 1, dry_run=True)


def test_stream_probe_quota_is_not_cached(monkeypatch):
    calls = []
    cfg = llm.LLMConfig(base_url="https://probe.test", model="offline", stream=True)

    def probe(config):
        calls.append(config.model)
        return llm.StreamSupport(False, False, "quota:429")

    monkeypatch.setattr(llm, "probe_stream_support", probe)
    monkeypatch.setattr(llm.LLMClient, "_ensure_client", lambda self: pytest.fail("post after probe"))
    for _ in range(2):
        client = llm.LLMClient(cfg)
        assert client.chat("system", "user") is None
        assert client.breaker.quota_exhausted and client.last_attempts == 0
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_quota_during_collection_stops_new_tasks(flow, monkeypatch):
    from trajectory_pipeline import collection
    cfg, calls = flow
    cfg.stages[0].params["n"] = 2
    plan = planner.plan(cfg)
    original = collection.execute_batch

    async def quota(*args, **kw):
        kw["breaker"].trip_quota(429)
        return await original(*args, **kw)

    monkeypatch.setattr(collection, "execute_batch", quota)
    report = await runner.execute(plan)
    assert report["stages"]["run"]["findings"][0]["code"] == "quota_exhausted"
    assert calls.count("open") == 2  # preflight plus first task
    assert len(read(plan.layout.ledger.parent / "collection.json")["tasks"]) == 1


@pytest.mark.asyncio
async def test_retry_partial_fallback_and_chain_failed_retries(delivery, monkeypatch):
    plan, calls = delivery
    good = refiner.refine_body

    def fallback(*args, **kw):
        return refiner.RefineOutcome("llm", lines=("需要订阅",), call={"chunks": 1},
                                     chunks_failed=1)

    monkeypatch.setattr(refiner, "refine_body", fallback)
    first = await deliver(plan)
    assert first["stages"]["refine"]["findings"][0]["code"] == "refine_quality"
    assert (await retry(plan, 1))["decision"] == "blocked"
    monkeypatch.setattr(refiner, "refine_body", good)
    assert (await retry(plan, 2))["decision"] == "go"
    assert calls.count("refine") == 1
    with pytest.raises(ValueError):
        await retry(plan, 3, dry_run=True)


@pytest.mark.parametrize("param,value", [("max_failure_rate", -0.01), ("max_degraded_rate", 1.1),
                                          ("max_failure_rate", True)])
def test_gate_options_are_strict(param, value):
    cfg = config.load("scripted_delivery")
    cfg.stages[5].params[param] = value
    with pytest.raises(ValueError):
        planner.plan(cfg)
