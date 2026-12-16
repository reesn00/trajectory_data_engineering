"""``score_d10`` 的路径测试（rubric v1.6 的保守档边界）。

接线层（``test_d10_judge.py``）测的是「取行 / 取现场 / 落盘」；这里直接钉
打分器本身的分支：

  - 因子 A 未判定 / 状态非法 / 无 LLM / 依据文本缺失 ⇒ ``None``；
  - 因子 A 已判定 + 现场不可用 ⇒ ``score=4, kind="scored_unverified"``；
  - ``negative_pool``（按设计无存档）⇒ 仍 ``None``；
  - 现场可用时照旧走 LLM，``kind="scored"``。

⚠️ 保守档是**缺省值**，不是第二个判据来源——这里同时钉住 ``kind`` 与
``confidence``，防止下游把「未核的 4」读成「验证过的 4」。
"""

from __future__ import annotations

import json

from trajectory_pipeline.evaluation.scorers.d10_scorer import (
    CONFIDENCE_NONE,
    CONSERVATIVE_TIER,
    D10Case,
    KIND_SCORED,
    KIND_SCORED_UNVERIFIED,
    KIND_UNDETERMINED,
    score_d10,
)


class FakeClient:
    """最小 LLM client：固定 JSON / 或抛指定异常。"""

    def __init__(self, payload=None, *, exc: Exception | None = None):
        self.payload = payload
        self.exc = exc

    def chat(self, system: str, user: str) -> str:  # noqa: ARG002
        if self.exc is not None:
            raise self.exc
        return json.dumps(self.payload, ensure_ascii=False)


def _obs(**kw):
    base = {
        "url": "https://x.test/",
        "page_title": "P",
        "body_text": "页面有 video 标签",
        "video_tag_count": 1,
        "iframe_count": 0,
        "elements_total": 1,
        "interactive_elements": [{"tag": "a", "label": "播放"}],
        "degraded": [],
        "truncated": False,
    }
    base.update(kw)
    return base


def _case(**kw) -> D10Case:
    base = dict(
        state="agree",
        site_url="https://x.test/",
        code_branch="playable",
        code_branch_label="成功",
        code_evidence="页面有 video 标签",
        code_question="site.find_play_control",
        gold_label="success",
        gold_label_label="可播",
        gold_note="",
        observation=_obs(),
    )
    base.update(kw)
    return D10Case(**base)


# ── fail-closed 分支 ───────────────────────────────────────────────


def test_因子A未判定不出分档():
    verdict = score_d10(
        _case(state="undetermined"),
        llm_client=FakeClient({"factor": "依据准确"}),
    )
    assert verdict.score is None
    assert verdict.kind == KIND_UNDETERMINED


def test_非法状态不出分档():
    verdict = score_d10(
        _case(state="not_a_state"),
        llm_client=FakeClient({"factor": "依据准确"}),
    )
    assert verdict.score is None
    assert verdict.kind == KIND_UNDETERMINED


def test_没有LLM不出分档():
    verdict = score_d10(_case(), llm_client=None)
    assert verdict.score is None
    assert verdict.kind == KIND_UNDETERMINED


def test_依据文本缺失不给保守档():
    """即使现场也读不到，依据缺失仍是轨迹缺陷，不能洗成 4。"""
    verdict = score_d10(
        _case(observation=None, code_evidence=""),
        llm_client=FakeClient({"factor": "依据准确"}),
    )
    assert verdict.score is None
    assert verdict.kind == KIND_UNDETERMINED
    assert "依据陈述" in verdict.reasons[0]


# ── 保守档（v1.6） ────────────────────────────────────────────────


def test_现场不可用给保守4档并标注未核():
    verdict = score_d10(
        _case(observation=None),
        llm_client=FakeClient({"factor": "依据准确"}),
    )
    assert verdict.score == CONSERVATIVE_TIER == 4
    assert verdict.kind == KIND_SCORED_UNVERIFIED
    # 缺省值没有「裁判置信度」——0.0 明确表示不是裁判结论
    assert verdict.confidence == CONFIDENCE_NONE
    joined = "".join(verdict.reasons)
    assert "依据未核" in joined
    assert "没有观察存档" in joined


def test_观察降级给保守4档():
    verdict = score_d10(
        _case(observation=_obs(degraded=["video_tag_count"])),
        llm_client=FakeClient({"factor": "依据准确"}),
    )
    assert verdict.score == 4
    assert verdict.kind == KIND_SCORED_UNVERIFIED


def test_负样本池行现场不可用仍不出档():
    verdict = score_d10(
        _case(observation=None, observation_expected=False),
        llm_client=FakeClient({"factor": "依据准确"}),
    )
    assert verdict.score is None
    assert verdict.kind == KIND_UNDETERMINED
    assert "negative_pool" in verdict.reasons[0]


# ── 正常路径 ──────────────────────────────────────────────────────


def test_现场可用时照旧走LLM():
    verdict = score_d10(
        _case(),
        llm_client=FakeClient(
            {"factor": "依据准确", "evidence": "video 标签", "confidence": 0.9}
        ),
    )
    assert verdict.score == 5
    assert verdict.kind == KIND_SCORED
    assert verdict.factor == "依据准确"


def test_LLM异常不出分档():
    verdict = score_d10(
        _case(),
        llm_client=FakeClient(exc=RuntimeError("boom")),
    )
    assert verdict.score is None
    assert verdict.kind == KIND_UNDETERMINED
    assert "LLM 调用异常" in verdict.reasons[0]
