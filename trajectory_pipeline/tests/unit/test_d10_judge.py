"""D-10 **因子 B（依据陈述）LLM 裁判接线层**的单元测试。

覆盖：
  1. 因子 A 的状态**由代码算**（agree / disagree / undetermined），不从行里读；
  2. 现场取用「站点步区间的末条观察」；读不到 ⇒ 正常行落 ``scored_unverified``
     （4 档），``negative_pool`` / 依据文本缺失仍落 ``undetermined``；
  3. 五档映射（一致 × 依据准确 = 5；不一致 × 成因正确 = 2）；
  4. 裁判自报「无法判定」/ 契约外取值 ⇒ 不出分档（``None``，**不落 1 档**）；
  5. 默认只读调参池，封存面必须显式 ``--show-sealed``；
  6. 没配 LLM ⇒ 退 2，不静默跑成整批 undetermined；
  7. 落盘形状（jsonl + report）。
"""

from __future__ import annotations

import json

from trajectory_pipeline.evaluation.calibration import d10_judge


# ── helpers ────────────────────────────────────────────────────────


class FakeClient:
    """最小 LLM client：把固定 JSON 当回答。"""

    def __init__(self, payload):
        self.payload = payload

    def chat(self, system: str, user: str) -> str:  # noqa: ARG002
        return json.dumps(self.payload, ensure_ascii=False)


def _obs(body="页面有 video 标签", elements=1):
    return {
        "url": "https://x.test/",
        "page_title": "P",
        "body_text": body,
        "video_tag_count": 1,
        "iframe_count": 0,
        "elements_total": elements,
        "interactive_elements": [{"tag": "a", "label": "播放"}][:elements],
        "degraded": [],
        "truncated": False,
    }


def _row(*, gold="success", branch="playable", split="calibration", gid="T__r__u"):
    return {
        "golden_id": gid,
        "source_kind": "archive_outcome",
        "url": "https://x.test/",
        "site_url": "https://x.test/",
        "split": split,
        "golden": {"label": gold, "label_label": "可播", "note": ""},
        "code": {
            "branch": branch,
            "branch_label": "成功",
            "evidence": "页面有 video 标签",
            "question": "site.find_play_control",
        },
    }


def _located(observations, *, url_found=True, start=0, end=None):
    end = len(observations) if end is None else end
    return {
        "url_found": url_found,
        "sample": {"six": {"observations": list(observations)}},
        "site": {"step_start": start, "step_end": end},
        "note": "" if url_found else "存档里没有匹配该 url 的访问点",
    }


# ── 因子 A 由代码算 ────────────────────────────────────────────────


def test_一致时因子A状态为agree():
    case = d10_judge.build_case(_row(gold="success", branch="playable"))
    assert case.state == "agree"
    assert case.gold_label == "success"
    assert case.code_branch == "playable"


def test_不同等价类时因子A状态为disagree():
    case = d10_judge.build_case(_row(gold="success", branch="blocked"))
    assert case.state == "disagree"


def test_缺结论时因子A状态为undetermined():
    case = d10_judge.build_case(_row(gold="", branch="unresolved"))
    assert case.state == "undetermined"


# ── 现场：末条观察 ─────────────────────────────────────────────────


def test_取站点步区间的末条观察(monkeypatch):
    observations = [_obs("第一步"), _obs("第二步"), _obs("得出结论那一刻")]
    monkeypatch.setattr(
        d10_judge, "locate_sample", lambda row, p2_root=None: _located(observations)
    )
    observation, note = d10_judge.observation_for_row(_row())
    assert note == ""
    assert observation["body_text"] == "得出结论那一刻"


def test_定位不到现场给None与原因(monkeypatch):
    monkeypatch.setattr(
        d10_judge, "locate_sample", lambda row, p2_root=None: _located([], url_found=False)
    )
    observation, note = d10_judge.observation_for_row(_row())
    assert observation is None
    assert "没有匹配" in note


def test_步区间为空也算读不到现场(monkeypatch):
    monkeypatch.setattr(
        d10_judge,
        "locate_sample",
        lambda row, p2_root=None: _located([_obs()], start=0, end=0),
    )
    observation, note = d10_judge.observation_for_row(_row())
    assert observation is None
    assert "切片为空" in note


# ── 五档映射 ───────────────────────────────────────────────────────


def test_一致且依据准确记5档(monkeypatch):
    monkeypatch.setattr(
        d10_judge, "locate_sample", lambda row, p2_root=None: _located([_obs()])
    )
    client = FakeClient({"factor": "依据准确", "evidence": "video 标签", "confidence": 0.9})
    verdicts, summary = d10_judge.judge_rows([_row()], llm_client=client)
    assert verdicts[0]["score"] == 5
    assert verdicts[0]["kind"] == "scored"
    assert verdicts[0]["state"] == "agree"
    assert summary["scored"] == 1


def test_不一致且成因正确记2档(monkeypatch):
    monkeypatch.setattr(
        d10_judge, "locate_sample", lambda row, p2_root=None: _located([_obs()])
    )
    client = FakeClient({"factor": "成因判断正确", "evidence": "站点已下线", "confidence": 0.8})
    verdicts, _ = d10_judge.judge_rows(
        [_row(gold="success", branch="blocked")], llm_client=client
    )
    assert verdicts[0]["score"] == 2
    assert verdicts[0]["state"] == "disagree"


def test_裁判自报无法判定不出分档(monkeypatch):
    monkeypatch.setattr(
        d10_judge, "locate_sample", lambda row, p2_root=None: _located([_obs()])
    )
    client = FakeClient({"factor": "无法判定", "evidence": "材料不足", "confidence": 0.0})
    verdicts, summary = d10_judge.judge_rows([_row()], llm_client=client)
    assert verdicts[0]["score"] is None
    assert verdicts[0]["kind"] == "undetermined"
    assert summary["undetermined"] == 1


def test_契约外取值不出分档(monkeypatch):
    monkeypatch.setattr(
        d10_judge, "locate_sample", lambda row, p2_root=None: _located([_obs()])
    )
    # 一致状态下「成因判断正确」不在合法取值里 —— 不许猜档。
    client = FakeClient({"factor": "成因判断正确", "evidence": "x", "confidence": 0.5})
    verdicts, _ = d10_judge.judge_rows([_row()], llm_client=client)
    assert verdicts[0]["score"] is None


def test_观察读不到时给保守4档并标注未核(monkeypatch):
    """rubric v1.6：因子 A 已判定 + 现场不可用 ⇒ 4 档，但必须标 unverified。"""
    monkeypatch.setattr(
        d10_judge, "locate_sample", lambda row, p2_root=None: _located([], url_found=False)
    )
    client = FakeClient({"factor": "依据准确", "evidence": "x", "confidence": 0.9})
    verdicts, summary = d10_judge.judge_rows([_row()], llm_client=client)
    assert verdicts[0]["score"] == 4
    assert verdicts[0]["kind"] == "scored_unverified"
    assert verdicts[0]["observation_found"] is False
    assert any("依据未核" in r for r in verdicts[0]["reasons"])
    assert summary["scored"] == 0
    assert summary["unverified"] == 1
    assert summary["unverified_reasons"]


def test_负样本池行不给保守档(monkeypatch):
    """negative_pool 按设计没有 P1 存档——给 4 会系统性抬高均值。"""
    monkeypatch.setattr(
        d10_judge, "locate_sample", lambda row, p2_root=None: _located([], url_found=False)
    )
    client = FakeClient({"factor": "依据准确", "evidence": "x", "confidence": 0.9})
    row = _row()
    row["source_kind"] = "negative_pool"
    verdicts, summary = d10_judge.judge_rows([row], llm_client=client)
    assert verdicts[0]["score"] is None
    assert verdicts[0]["kind"] == "undetermined"
    assert "negative_pool" in verdicts[0]["reasons"][0]
    assert summary["unverified"] == 0


def test_依据文本缺失不给保守档(monkeypatch):
    """依据文本缺失是轨迹侧缺陷，不是「不可核」——给 4 会把缺陷洗成合格。"""
    monkeypatch.setattr(
        d10_judge, "locate_sample", lambda row, p2_root=None: _located([], url_found=False)
    )
    client = FakeClient({"factor": "依据准确", "evidence": "x", "confidence": 0.9})
    row = _row()
    row["code"]["evidence"] = ""
    verdicts, _ = d10_judge.judge_rows([row], llm_client=client)
    assert verdicts[0]["score"] is None
    assert verdicts[0]["kind"] == "undetermined"
    assert "依据陈述" in verdicts[0]["reasons"][0]


# ── 封存面纪律 ─────────────────────────────────────────────────────


def test_默认只读调参池():
    rows = [
        _row(gid="a", split="calibration"),
        _row(gid="b", split="holdout"),
        _row(gid="c", split="regression"),
    ]
    selected = d10_judge.select_rows(rows)
    assert [r["golden_id"] for r in selected] == ["a"]


def test_破封后才读封存面():
    rows = [_row(gid="a", split="calibration"), _row(gid="b", split="holdout")]
    selected = d10_judge.select_rows(rows, sealed=True)
    assert {r["golden_id"] for r in selected} == {"a", "b"}


def test_未冻结行不筛档():
    rows = [_row(gid="a", split=""), _row(gid="b", split="")]
    assert len(d10_judge.select_rows(rows)) == 2


def test_档只记在行级split时也要筛封存面():
    """v18 的站点条目不带 split，档记在行的 ``__split__`` 上。

    不回填就会把 holdout / regression 静默读进来——那等于拿封存面调参。
    """
    trajectory_row = {
        "__split__": "calibration",
        "task_id": "T",
        "run_id": "r",
        "site_outcomes": [
            {"golden_id": "a", "golden": {"label": "success"}, "code": {}},
            {"golden_id": "b", "golden": {"label": "success"}, "code": {}},
        ],
    }
    selected = d10_judge.select_rows([trajectory_row])
    assert [r["golden_id"] for r in selected] == ["a", "b"]
    assert all(r["split"] == "calibration" for r in selected)

    trajectory_row["__split__"] = "holdout"
    assert d10_judge.select_rows([trajectory_row]) == []
    assert len(d10_judge.select_rows([trajectory_row], sealed=True)) == 2


# ── 没配 LLM ───────────────────────────────────────────────────────


def test_没配LLM退2(monkeypatch, capsys):
    monkeypatch.setattr(d10_judge, "load_frozen_rows", lambda root, version: [_row()])
    monkeypatch.setattr(d10_judge, "judge_client_from_env", lambda: None)
    code = d10_judge.run(version=18, out="should-not-write.jsonl")
    assert code == 2
    assert "TRAJECTORY_LLM_*" in capsys.readouterr().err


# ── 落盘 ───────────────────────────────────────────────────────────


def test_逐行读数与报告落盘(monkeypatch, tmp_path):
    monkeypatch.setattr(d10_judge, "load_frozen_rows", lambda root, version: [_row()])
    monkeypatch.setattr(
        d10_judge, "locate_sample", lambda row, p2_root=None: _located([_obs()])
    )
    client = FakeClient({"factor": "依据准确", "evidence": "video 标签", "confidence": 0.9})
    out = tmp_path / "d10_judge.jsonl"
    code = d10_judge.run(version=18, out=out, llm_client=client)
    assert code == 0

    lines = out.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert row["dimension"] == "d10"
    assert row["score"] == 5

    report = json.loads(
        (tmp_path / d10_judge.D10_JUDGE_REPORT).read_text(encoding="utf-8")
    )
    assert report["rows"] == 1
    assert report["scope"] == "calibration"
    assert report["sealed_shown"] is False


def test_报告保留保守未核原因(monkeypatch, tmp_path):
    monkeypatch.setattr(d10_judge, "load_frozen_rows", lambda root, version: [_row()])
    monkeypatch.setattr(
        d10_judge, "locate_sample", lambda row, p2_root=None: _located([], url_found=False)
    )
    client = FakeClient({"factor": "依据准确", "evidence": "x", "confidence": 0.9})
    code = d10_judge.run(
        version=18, out=tmp_path / "d10_judge.jsonl", llm_client=client
    )
    assert code == 0
    report = json.loads(
        (tmp_path / d10_judge.D10_JUDGE_REPORT).read_text(encoding="utf-8")
    )
    assert report["unverified"] == 1
    assert report["unverified_reasons"]
    assert report["by_score_unverified"] == {"4": 1}
