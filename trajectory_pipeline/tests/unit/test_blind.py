import json
from unittest.mock import Mock

import pytest

from trajectory_pipeline.evaluation.trajectory_eval import blind, gold, native
from trajectory_pipeline.tests.unit.test_native_traces import archive


@pytest.fixture
def review(archive, tmp_path):
    archive.update(batch_id="batch", run_id="12345678",
                   provenance={"captured_at": "2026-12-17T04:00:00+00:00"})
    path = tmp_path / "t__12345678.json"
    path.write_text(json.dumps(archive), encoding="utf8")
    card, = blind.review_cards([path])
    human = dict(source_kind="human", signed_by="manual-review",
                 reviewed_at="2026-12-17T06:00:00+00:00",
                 rows=[dict(id=card["id"], category="playable", playback="verified", note="人工")])
    client = Mock()
    client.chat.return_value = json.dumps(dict(category="playable", playback="verified", note="独立"))
    answer = blind.judge_card(card, client, "judge")
    prompt = json.loads(client.chat.call_args.args[1])
    assert prompt == card["evidence"]
    assert not {"messages", "success", "outcomes", "human", "trajectory_id", "error"} & prompt.keys()
    return path, human, answer


def test_calibration_cannot_cross_trajectories(review):
    path, human, _ = review
    data = blind.calibration_gold([path], human)
    parsed = gold.parse_gold(data)
    label, = parsed.usable_rows()
    match = dict(task_id=label.task_id, url=label.url)
    assert not gold.match_gold(parsed, **match).usable
    assert not gold.match_gold(parsed, **match, trajectory_id="another").usable
    assert gold.match_gold(parsed, **match, trajectory_id="p2").usable
    result = native.evaluate_runs({path.name: json.loads(path.read_text())}, gold=data)
    assert result.model_metrics["native"]["d10_calibration"]["agree"] == 1
    data["rows"][0]["trajectory_id"] = ""
    assert not gold.parse_gold(data).usable_rows()


def test_raw_disagreement_and_abstention(review):
    path, human, answer = review
    human["rows"][0].update(category="ambiguous", playback="unverified")
    answer["playback"] = "unverified"
    result = blind.compare_reviews([path], human, [answer])
    assert result["metrics"]["category"]["hits"] == 0
    assert result["metrics"]["playback"]["hits"] == 1
    assert result["metrics"]["playback"]["kappa"] is None
    with pytest.raises(ValueError):
        blind.calibration_gold([path], human)


@pytest.mark.parametrize("change", ["auto", "unsigned", "time", "duplicate", "missing",
                                    "archive", "evidence", "prompt", "invalid_label"])
def test_reject_invalid_comparisons(review, change):
    path, human, answer = review
    if change == "auto":
        human["source_kind"] = "auto"
    elif change == "unsigned":
        human["signed_by"] = "ai-assisted-autofill"
    elif change == "time":
        human["reviewed_at"] = "2026-12-17"
    elif change == "duplicate":
        human["rows"] *= 2
    elif change == "missing":
        human["rows"] = []
    elif change == "archive":
        path.write_bytes(path.read_bytes() + b" ")
    elif change == "evidence":
        answer["evidence_sha256"] = "changed"
    elif change == "prompt":
        answer["instruction_sha256"] = "changed"
    else:
        answer["playback"] = "unknown"
    with pytest.raises(ValueError):
        blind.compare_reviews([path], human, [answer])
