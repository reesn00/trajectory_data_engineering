from __future__ import annotations

import json

from trajectory_pipeline.evaluation.scorers.code_scorer import screen_d2, score_d2
from trajectory_pipeline.rationale import gates


class _Ns:
    """``score_d2`` 的最小样本替身（只要 ``actions`` / ``observations``
    两个属性；actions 内的条目吃 Mapping 形态）。"""

    def __init__(self, actions, observations):
        self.actions = actions
        self.observations = observations


class _D2Judge:
    """D-2 的假 judge：对代码筛疑点一律判「误报」，不补新断裂。"""

    def __init__(self, n_points: int) -> None:
        self.n_points = n_points
        self.prompts: list[tuple[str, str]] = []

    def chat(self, system: str, user: str) -> str:
        self.prompts.append((system, user))
        return json.dumps(
            {
                "points": [
                    {"index": i, "is_break": False, "reason": ""}
                    for i in range(self.n_points)
                ],
                "new_breaks": [],
            },
            ensure_ascii=False,
        )


class TestD2守卫:
    def test_点击目标不在观察里不再是D2判据(self):
        """v1.4 明确去掉「点击目标是否在观察元素清单里」：即使 target
        label 查不到，只要动作链没有时序断裂，D-2 仍是 5 分。
        该事实归 D-5 处置链与 B-2 覆盖完整性，不再由本维扣分。"""
        sample = _Ns(
            actions=[{"tool": "click", "origin": "model",
                      "target": {"tag": "a", "label": "不存在的按钮"}}],
            observations=[{
                "url": "https://x.test/", "body_text": "欢迎光临",
                "interactive_elements": [
                    {"ref": "e1", "tag": "a", "label": "首页"},
                ],
                "links": [],
            }],
        )
        screen = screen_d2(sample)
        assert screen.kind == "screenable" and screen.points == ()
        verdict = score_d2(sample, llm_client=_D2Judge(0))
        assert verdict.kind == "scored" and verdict.score == 5

    def test_纯导航样本也能出分(self):
        """只有一步 goto 的 agent 样本同样有动作链：落点与目标一致
        ⇒ 代码筛无疑点，LLM 判无断裂 ⇒ 5 分。旧口径在这里只能判 null。"""
        sample = _Ns(
            actions=[{"tool": "goto", "origin": "model",
                      "params": {"url": "https://x.test/"}}],
            observations=[{"url": "https://x.test/", "body_text": "x"}],
        )
        screen = screen_d2(sample)
        assert screen.kind == "screenable" and screen.points == ()
        verdict = score_d2(sample, llm_client=_D2Judge(0))
        assert verdict.kind == "scored" and verdict.score == 5


def test_first_step_without_history():
    obs = {"url": "https://x.test/", "body_text": "本站有 功夫 全集",
           "interactive_elements": [], "elements_total": 0}
    result = gates.gate(
        "这是 v.qq.com 的页面。", action_tool="goto",
        observations=[obs], step_index=0, exempt="功夫",
    )
    assert not [f for f in result.findings if f.severity == "hard"]
    assert any("首步无历史观察" in u for u in result.undeterminable)
