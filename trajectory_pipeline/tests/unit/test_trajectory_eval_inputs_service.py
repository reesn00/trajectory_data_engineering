"""轨迹评估输入、拒绝条件与发布决策。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from trajectory_pipeline.evaluation.trajectory_eval import inputs
from trajectory_pipeline.evaluation.trajectory_eval import report as rpt
from trajectory_pipeline.evaluation.trajectory_eval.bridge import evaluate_trajectories

_OBS = {
    "page_title": "琅琊榜 全集",
    "url": "https://v.a.com/v/1",
    "body_text": "琅琊榜 全集\n第 1 集",
    "interactive_elements": [],
    "links": [{"text": "第 1 集", "href": "https://v.a.com/v/1"}],
    "video_tag_count": 0,
    "iframe_count": 0,
    "degraded": [],
    "truncated": {"source": False, "view": False},
}

_TOOLS = [{
    "type": "function",
    "function": {
        "name": "goto",
        "description": "打开 URL",
        "parameters": {"type": "object", "properties": {}},
    },
}]


def _messages() -> list[dict]:
    return [
        {"role": "system", "content": "SYSTEM_PROMPT_MARKER_ABC"},
        {"role": "user", "content": "找琅琊榜"},
        {
            "role": "assistant",
            "content": "先打开页面看看",
            "tool_calls": [{
                "id": "call_0",
                "type": "function",
                "function": {
                    "name": "goto",
                    "arguments": json.dumps(
                        {"url": "https://v.a.com/v/1"}, ensure_ascii=False),
                },
            }],
        },
        {
            "role": "tool",
            "tool_call_id": "call_0",
            "content": json.dumps(_OBS, ensure_ascii=False),
        },
        {"role": "assistant", "content": "找到了，可以看。"},
    ]


def _record(trajectory_id: str = "T001__run1") -> dict:
    return {
        "schema_version": 1,
        "trajectory_id": trajectory_id,
        "task_id": "T001",
        "title": "琅琊榜",
        "created_at": "2026-12-01T00:00:00+08:00",
        "driver": "camofox",
        "tool_surface": "",
        "messages": _messages(),
        "tools": _TOOLS,
        "meta": {},
    }


def _write_views(
    root: Path,
    sample_id: str = "T001__run1",
    *,
    with_meta: bool = True,
    messages_view: list | None = None,
) -> Path:
    views = root / "views"
    views.mkdir(parents=True, exist_ok=True)
    view = {"sample_id": sample_id, "messages": _messages(), "tools": _TOOLS}
    (views / f"{sample_id}_openai.json").write_text(
        json.dumps(view, ensure_ascii=False), encoding="utf-8")
    if with_meta:
        meta = {
            "task_id": "T001",
            "title": "琅琊榜",
            "tool_surface": "camofox-1",
            "source_archive": f"{sample_id}.json",
        }
        (views / f"{sample_id}_meta.json").write_text(
            json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    (views / f"{sample_id}_messages.json").write_text(
        json.dumps(messages_view if messages_view is not None else [],
                   ensure_ascii=False),
        encoding="utf-8",
    )
    return views


def test_views_report(tmp_path):
    views = _write_views(tmp_path)
    loaded = inputs.load_views(views, verify=False)
    payload = evaluate_trajectories(loaded.records).to_json()
    assert payload["release_decision"]["decision"] == rpt.DECISION_INSUFFICIENT
    assert payload["scorer_fingerprint"].endswith("llm:absent")
    assert len(payload["trajectories"]) == 1
    assert payload["trajectories"][0]["status"] == "partial"
    assert "SYSTEM_PROMPT_MARKER_ABC" not in json.dumps(payload)


@pytest.mark.parametrize("case", ["projection", "empty", "no_meta"])
def test_invalid_views(tmp_path, case):
    if case == "empty":
        views = tmp_path
    else:
        views = _write_views(tmp_path, with_meta=case != "no_meta")
    with pytest.raises(inputs.InputError):
        inputs.load_views(views, verify=case == "projection")


def test_one_missing_meta_pauses_release(tmp_path):
    root = tmp_path
    views = _write_views(root)
    # 第二份视图没有 meta：该行必须 invalid，但整批照常出报表
    view = {"sample_id": "T002__run1", "messages": _messages(), "tools": _TOOLS}
    (views / "T002__run1_openai.json").write_text(
        json.dumps(view, ensure_ascii=False), encoding="utf-8")
    payload = evaluate_trajectories(inputs.load_views(views, verify=False).records).to_json()
    rows = {r["trajectory_id"]: r for r in payload["trajectories"]}
    assert rows["T002__run1"]["status"] == "invalid"
    assert payload["release_decision"]["decision"] == rpt.DECISION_PAUSE


def test_record_and_limit(tmp_path):
    path = tmp_path / "records.jsonl"
    path.write_text(json.dumps(_record()), encoding="utf-8")
    assert len(inputs.load_record(path).records) == 1
    path.write_text("\n".join(json.dumps(_record(f"T00{i}__run")) for i in range(3)), encoding="utf-8")
    assert len(inputs.load_records(path, limit=2).records) == 2


def test_bad_line(tmp_path):
    path = tmp_path / "records.jsonl"
    path.write_text(json.dumps(_record()) + "\n{", encoding="utf-8")
    with pytest.raises(inputs.InputError):
        inputs.load_records(path)


def test_duplicate_id_is_rejected_by_evaluator():
    with pytest.raises(ValueError, match="trajectory_id 重复"):
        evaluate_trajectories([_record(), _record()])


def test_archives补齐driver与run_config(tmp_path):
    views = _write_views(tmp_path)
    archive = tmp_path / "T001__run1.json"
    archive.write_text(json.dumps({
        "task_id": "T001",
        "title": "琅琊榜",
        "created_at": "2026-12-02T00:00:00+08:00",
        "driver": "camofox",
        "run_config": {"max_candidates": 10},
        "candidates": ["https://v.a.com/v/1"],
    }, ensure_ascii=False), encoding="utf-8")

    loaded = inputs.load_views(
        views, tmp_path, verify=False)
    record = loaded.records[0]
    assert record["driver"] == "camofox"
    assert record["created_at"] == "2026-12-02T00:00:00+08:00"
    assert record["meta"]["run_config"] == {"max_candidates": 10}
    assert record["meta"]["candidates"] == ["https://v.a.com/v/1"]


def test_金标不可用抛错(tmp_path):
    views = _write_views(tmp_path)
    gold = tmp_path / "gold.json"
    gold.write_text(json.dumps({
        "schema_version": 1, "gold_version": "2026-12-01",
        "split": "calibration", "gold_basis": "historical",
        "gold_freshness_hours": None, "rows": ["不是对象"],
    }, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(inputs.InputError):
        inputs.load_gold(gold)
