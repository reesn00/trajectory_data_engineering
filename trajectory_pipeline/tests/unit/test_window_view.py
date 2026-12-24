"""历史窗口视图的裁剪与记账。"""

from __future__ import annotations

import pytest

from trajectory_pipeline.assembler import observation_view, views


def _win(obs, **kw):
    """窗口档必须**显式**给——默认档 2026-12-07 起是 ``semantic``。"""
    return observation_view.render(
        obs, mode=observation_view.VIEW_MODE_WINDOW, **kw,
    )


def _elems(n, *, start=0):
    return [
        {"ref": f"e{i + 1}", "role": "link", "name": f"入口{i}"}
        for i in range(start, start + n)
    ]


def _links(n, *, start=0):
    return [
        {"text": f"条目{i}", "href": f"https://x.test/p{i}"}
        for i in range(start, start + n)
    ]


def _obs(**kw):
    base = {
        "url": "https://x.test", "page_title": "测试页", "body_text": "",
        "degraded": [], "interactive_elements": [], "links": [],
        "video_tag_count": 0, "iframe_count": 0,
    }
    base.update(kw)
    return base


class Test默认档:
    def test_默认是semantic_无旁挂回退full(self):
        out = observation_view.render(_obs(body_text="短"))
        assert out["semantic_fallback"] is True
        assert out["view_mode"] == observation_view.VIEW_MODE_FULL

    def test_render_all默认同款(self):
        out = observation_view.render_all([_obs(body_text="短")])
        assert out[0]["semantic_fallback"] is True
        assert out[0]["view_mode"] == observation_view.VIEW_MODE_FULL

    def test_没切时不谎报(self):
        out = _win(_obs(body_text="短"))
        assert out["truncated"] == {"source": False, "view": False}
        assert out["limits"] == {
            "body_chars": None, "elements": None, "links": None,
            "body_lines_dropped": None, "elements_dropped": None,
            "links_dropped": None, "cropped": False,
        }

    def test_空观察也走semantic(self):
        out = observation_view.render(None)
        assert out["view_mode"] == observation_view.VIEW_MODE_SEMANTIC
        assert "observation_missing" in out["degraded"]

    def test_显式window仍可给(self):
        out = _win(_obs(body_text="短"))
        assert out["view_mode"] == observation_view.VIEW_MODE_WINDOW
        assert out["semantic_fallback"] is False

    def test_认不出的模式直接报错(self):
        with pytest.raises(ValueError):
            observation_view.render(_obs(), mode="不存在的模式")


class Test窗口宽度:
    def test_普通回执按正文4000元素50链接20(self):
        body = "字" * 5000
        out = _win(_obs(
            body_text=body, interactive_elements=_elems(80), links=_links(40),
        ))
        assert out["body_text"] == body[:4000]
        assert out["interactive_elements"] == [
            {"role": e["role"], "name": e["name"]} for e in _elems(80)[:50]
        ]
        assert out["links"] == _links(40)[:20]

    def test_snapshot读按6000字(self):
        body = "字" * 7000
        out = _win(_obs(
            read="snapshot", body_text=body,
            interactive_elements=_elems(80), links=_links(40),
        ))
        assert out["body_text"] == body[:6000]
        assert out["interactive_elements"] == []
        assert out["links"] == []

    def test_interactive读按200条(self):
        out = _win(_obs(
            read="interactive", body_text="不渲染",
            interactive_elements=_elems(250), links=_links(40),
        ))
        assert len(out["interactive_elements"]) == 200
        assert out["body_text"] == ""
        assert out["links"] == []

    def test_links读按200条(self):
        out = _win(_obs(
            read="links", body_text="不渲染",
            interactive_elements=_elems(80), links=_links(250),
        ))
        assert len(out["links"]) == 200
        assert out["body_text"] == ""
        assert out["interactive_elements"] == []

    def test_窗口内不挑内容(self):
        """噪声、重复项、空名字、``javascript:`` 链接**都留着**——
        agent 当时看到的就是这些，训练侧不替它预筛。"""
        elems = [
            {"role": "link", "name": "首页"},
            {"role": "link", "name": "播放"},
            {"role": "link", "name": "播放"},
            {"role": "link", "name": ""},
        ]
        links = [
            {"text": "", "href": "javascript:void(0)"},
            {"text": "播放", "href": "https://x.test/play"},
            {"text": "播放", "href": "https://x.test/play"},
        ]
        out = _win(_obs(
            body_text="首页\n登录", interactive_elements=elems, links=links,
        ))
        assert out["body_text"] == "首页\n登录"
        assert [e["name"] for e in out["interactive_elements"]] == ["首页", "播放", "播放", ""]
        assert out["links"] == links

    def test_不用keep把窗口外的目标补回来(self):
        """``keep`` 是 ``semantic`` 档的口径（目标无条件补回）；``window``
        档只按窗口切——目标在不在窗口里是**运行时事实**。"""
        elems = _elems(80)
        out = _win(
            _obs(interactive_elements=elems), keep=("入口79",),
        )
        assert len(out["interactive_elements"]) == 50
        assert "入口79" not in [e["name"] for e in out["interactive_elements"]]

    def test_不消费精炼旁挂(self):
        from trajectory_pipeline.common import refine_sidecar, view_candidates

        body = "第一行\n第二行"
        obs = _obs(body_text=body)
        elements = [
            (c.role, c.name) for c in view_candidates.element_candidates(
                obs["interactive_elements"], filter_noise=False,
                deduplicate=False, drop_short=False,
            )
        ]
        key = refine_sidecar.selection_key(body, elements=elements, links=[])
        index = {key: {
            "kept": ["第一行"], "elements": [], "links": [],
            "source": "llm", "protocol": refine_sidecar.ENTRY_PROTOCOL,
        }}
        out = _win(obs, refined=index)
        assert out["body_text"] == body
        assert out["body_refined"] is False
        assert out["semantic_fallback"] is False
        assert out["view_mode"] == observation_view.VIEW_MODE_WINDOW


class Test记账:
    def test_切过就置view真并记上限(self):
        out = _win(_obs(body_text="字" * 5000))
        assert out["truncated"] == {"source": False, "view": True}
        assert out["limits"]["body_chars"] == 4000
        assert out["limits"]["cropped"] is True
        assert out["body_chars"] == 4000

    def test_元素链接切过记条数(self):
        out = _win(_obs(
            body_text="短", interactive_elements=_elems(80), links=_links(40),
        ))
        assert out["truncated"]["view"] is True
        assert out["limits"]["elements"] == 50
        assert out["limits"]["elements_dropped"] == 30
        assert out["limits"]["links"] == 20
        assert out["limits"]["links_dropped"] == 20

    def test_上游截断与本层分列(self):
        cut = _win(_obs(body_text="字" * 5000, truncated=True))
        assert cut["truncated"] == {"source": True, "view": True}
        only_source = _win(_obs(body_text="短", truncated=True))
        assert only_source["truncated"] == {"source": True, "view": False}

    def test_契约形状不漂(self):
        out = _win(_obs(
            body_text="字" * 5000, interactive_elements=_elems(80), links=_links(40),
        ))
        assert set(out["limits"]) == {
            "body_chars", "elements", "links", "body_lines_dropped",
            "elements_dropped", "links_dropped", "cropped",
        }
        assert set(out["truncated"]) == {"source", "view"}
        assert out["body_refined"] is False
        assert out["elements_refined"] is False
        assert out["links_refined"] is False

    def test_训练文本带裁剪标记(self):
        cut = _win(_obs(
            body_text="字" * 5000, interactive_elements=_elems(80), links=_links(40),
        ))
        assert "[内容不完整: 本次裁剪]" in views.render_observation(cut)
        whole = _win(_obs(body_text="短"))
        assert "内容不完整" not in views.render_observation(whole)
