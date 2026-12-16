"""语义渲染：只允许 LLM 删除，任何失败都完整保留原文。"""

from __future__ import annotations

import pytest

from trajectory_pipeline.assembler import observation_view
from trajectory_pipeline.common import refine_sidecar, view_candidates


_BODY = "\n".join([
    "《让子弹飞》高清在线观看", "主演：姜文 周润发", "无关第一行内容",
    "首页", "京ICP备12345号",
])
_ELEMENTS = [
    {"role": "button", "name": "立即播放"},
    {"role": "link", "name": "相关推荐"},
    {"role": "button", "name": "选集"},
]
_LINKS = [
    {"text": "正片", "href": "https://x.test/play"},
    {"text": "花絮", "href": "https://x.test/behind"},
]


def _obs(**kw):
    base = {
        "url": "https://x.test", "page_title": "测试页", "body_text": _BODY,
        "degraded": [], "interactive_elements": list(_ELEMENTS),
        "links": list(_LINKS), "video_tag_count": 0, "iframe_count": 0,
    }
    base.update(kw)
    return base


def _candidates(obs):
    _has_body, has_elements, has_links = view_candidates.read_blocks(obs.get("read"))
    elements = [
        (c.role, c.name) for c in view_candidates.element_candidates(
            list(obs.get("interactive_elements") or ()), filter_noise=False,
            deduplicate=False, drop_short=False,
        )
    ] if has_elements else []
    links = [
        (c.text, c.href) for c in view_candidates.link_candidates(
            list(obs.get("links") or ()), filter_noise=False, deduplicate=False,
        )
    ] if has_links else []
    return elements, links


def _selection_key(obs, *, body=None):
    body = str(obs.get("body_text") or "") if body is None else body
    elements, links = _candidates(obs)
    return refine_sidecar.selection_key(body, elements=elements, links=links)


def _semantic_index(
    body=_BODY, *, kept=None, elements=None, links=None,
    source="llm", protocol=refine_sidecar.ENTRY_PROTOCOL, obs=None,
):
    observation = _obs(body_text=body) if obs is None else obs
    return {_selection_key(observation, body=body): {
        "kept": list(kept or []), "elements": list(elements or []),
        "links": list(links or []), "source": source, "protocol": protocol,
    }}


def _render(index=None, **kw):
    return observation_view.render(
        _obs(**kw.pop("obs_kw", {})), refined=index,
        mode=observation_view.VIEW_MODE_SEMANTIC, **kw,
    )


class Test逐字重建:
    def test_正文只保留选中行不自动补任务相关行(self):
        out = _render(_semantic_index(kept=["主演：姜文 周润发"]), focus=("让子弹飞",))
        assert out["body_text"] == "主演：姜文 周润发"
        assert out["body_refined_lines"] == 1

    def test_按页面顺序重建(self):
        out = _render(_semantic_index(kept=["无关第一行内容", "主演：姜文 周润发"]))
        assert out["body_text"] == "主演：姜文 周润发\n无关第一行内容"

    def test_行首行尾空白逐字保留(self):
        body = "  有空白的内容  \n其他内容"
        out = _render(
            _semantic_index(body, kept=["  有空白的内容  "], obs=_obs(body_text=body)),
            obs_kw={"body_text": body},
        )
        assert out["body_text"] == "  有空白的内容  "

    def test_元素链接逐字来自原文(self):
        out = _render(_semantic_index(
            kept=["主演：姜文 周润发"],
            elements=[{"role": "button", "name": "立即播放"}],
            links=[{"text": "正片", "href": "https://x.test/play"}],
        ))
        assert out["interactive_elements"] == [{"role": "button", "name": "立即播放"}]
        assert out["links"] == [{"text": "正片", "href": "https://x.test/play"}]

    def test_长正文与全部元素链接都没有硬上限(self):
        body = "\n".join(f"第 {i} 行内容内容内容内容内容内容内容" for i in range(200))
        out = _render(_semantic_index(
            body, kept=body.splitlines(), elements=_ELEMENTS, links=_LINKS,
            obs=_obs(body_text=body),
        ), obs_kw={"body_text": body})
        assert out["body_text"] == body
        assert out["interactive_elements"] == _ELEMENTS
        assert out["links"] == _LINKS


class Test完整兜底:
    @pytest.mark.parametrize("index", [
        None,
        _semantic_index(kept=["主演：姜文 周润发"], source="failed"),
        _semantic_index(kept=["主演：姜文 周润发"], protocol=refine_sidecar.ENTRY_PROTOCOL_LEGACY),
        _semantic_index(kept=["原文里没有的这一行"]),
        _semantic_index(kept=["主演：姜文 周润发"], elements=[{"role": "button", "name": "编造的按钮"}]),
        _semantic_index(kept=["主演：姜文 周润发"], links=[{"text": "正片", "href": "https://x.test/fake"}]),
        _semantic_index(kept=[]),
    ])
    def test_优化不可用等于full原文(self, index):
        plain = observation_view.render(_obs(), mode=observation_view.VIEW_MODE_FULL)
        out = _render(index)
        assert out["body_text"] == plain["body_text"] == _BODY
        assert out["interactive_elements"] == plain["interactive_elements"] == _ELEMENTS
        assert out["links"] == plain["links"] == _LINKS
        assert out["view_mode"] == observation_view.VIEW_MODE_FULL
        assert out["semantic_fallback"] is True
        assert out["truncated"] == {"source": False, "view": False}
        assert out["limits"]["cropped"] is False

    def test_读步没有候选也可以合法优化(self):
        out = _render(_semantic_index(
            "", kept=[], obs=_obs(read="interactive", body_text="", interactive_elements=_ELEMENTS),
            elements=[_ELEMENTS[0]],
        ), obs_kw={"read": "interactive", "body_text": ""})
        assert out["semantic_fallback"] is False
        assert out["interactive_elements"] == [_ELEMENTS[0]]


class Test重复与噪声:
    def test_重复候选按编号去重且重建只输出一份(self):
        body = "重复行\n其他内容\n重复行"
        out = _render(
            _semantic_index(body, kept=body.splitlines(), obs=_obs(body_text=body)),
            obs_kw={"body_text": body},
        )
        assert out["body_text"] == "重复行\n其他内容"

    def test_规则噪声可以保留也可以删除(self):
        kept = ["主演：姜文 周润发", "首页"]
        out = _render(_semantic_index(kept=kept))
        assert out["body_text"] == "主演：姜文 周润发\n首页"
        out = _render(_semantic_index(kept=["主演：姜文 周润发"]))
        assert "首页" not in out["body_text"]

    def test_重复元素链接只输出首个匹配项(self):
        elems = [{"role": "link", "name": "播放"}, {"role": "link", "name": "播放"}]
        links = [{"text": "正片", "href": "https://x.test/play"}] * 2
        out = _render(_semantic_index(
            kept=["主演：姜文 周润发"], elements=elems[:1], links=links[:1],
            obs=_obs(interactive_elements=elems, links=links),
        ), obs_kw={"interactive_elements": elems, "links": links})
        assert out["interactive_elements"] == elems[:1]
        assert out["links"] == links[:1]


class Test记账:
    def test_模式与回退留痕(self):
        out = _render(_semantic_index(kept=["主演：姜文 周润发"]))
        assert out["view_mode"] == observation_view.VIEW_MODE_SEMANTIC
        assert out["semantic_fallback"] is False

    def test_limits还是七个键(self):
        out = _render(_semantic_index(kept=["主演：姜文 周润发"]))
        assert set(out["limits"]) == {
            "body_chars", "elements", "links", "body_lines_dropped",
            "elements_dropped", "links_dropped", "cropped",
        }
        assert out["limits"]["body_lines_dropped"] is None

    def test_truncated还是两个键(self):
        out = _render(_semantic_index(kept=["主演：姜文 周润发"]))
        assert set(out["truncated"]) == {"source", "view"}

    def test_full档完整保留且不谎报回退(self):
        """``full`` 档逐字保留。默认档 2026-12-07 起是 ``semantic``，
        窗口档的契约在 ``test_window_view.py``——这里显式传 ``full``。"""
        plain = observation_view.render(_obs(), mode=observation_view.VIEW_MODE_FULL)
        assert plain["view_mode"] == observation_view.VIEW_MODE_FULL
        assert plain["semantic_fallback"] is False
        assert plain["body_text"] == _BODY
        assert plain["truncated"]["view"] is False

    def test_认不出的模式直接报错(self):
        with pytest.raises(ValueError):
            observation_view.render(_obs(), mode="不存在的模式")


class Test候选集键:
    def test_候选集相同键相同(self):
        args = dict(elements=[("button", "立即播放")], links=[("正片", "https://x.test/play")])
        assert refine_sidecar.selection_key("正文", **args) == refine_sidecar.selection_key("正文", **args)

    def test_正文相同元素链接不同键不同(self):
        obs_a = _obs(links=[{"text": "正片", "href": "https://a.test/play"}])
        obs_b = _obs(links=[{"text": "正片", "href": "https://b.test/play"}])
        assert _selection_key(obs_a) != _selection_key(obs_b)

    def test_各自找各自的记录不回退(self):
        obs_a = _obs(links=[{"text": "正片", "href": "https://a.test/play"}])
        obs_b = _obs(links=[{"text": "正片", "href": "https://b.test/play"}])
        index = {
            _selection_key(obs_a): {
                "kept": ["主演：姜文 周润发"], "elements": [],
                "links": [{"text": "正片", "href": "https://a.test/play"}],
                "source": "llm", "protocol": refine_sidecar.ENTRY_PROTOCOL,
            },
            _selection_key(obs_b): {
                "kept": ["主演：姜文 周润发"], "elements": [],
                "links": [{"text": "正片", "href": "https://b.test/play"}],
                "source": "llm", "protocol": refine_sidecar.ENTRY_PROTOCOL,
            },
        }
        for obs, href in ((obs_a, "https://a.test/play"), (obs_b, "https://b.test/play")):
            out = observation_view.render(obs, refined=index, mode=observation_view.VIEW_MODE_SEMANTIC)
            assert out["semantic_fallback"] is False
            assert out["links"] == [{"text": "正片", "href": href}]

    def test_找不到自己那份回退全文(self):
        obs_a = _obs(links=[{"text": "正片", "href": "https://a.test/play"}])
        obs_b = _obs(links=[{"text": "正片", "href": "https://b.test/play"}])
        out = observation_view.render(
            obs_b, refined=_semantic_index(kept=["主演：姜文 周润发"], obs=obs_a),
            mode=observation_view.VIEW_MODE_SEMANTIC,
        )
        assert out["semantic_fallback"] is True
        assert out["links"] == obs_b["links"]

    def test_语义模式不按正文哈希兜底(self):
        index = {refine_sidecar.body_key(_BODY): {
            "kept": ["主演：姜文 周润发"], "elements": [], "links": [],
            "source": "llm", "protocol": refine_sidecar.ENTRY_PROTOCOL,
        }}
        assert _render(index)["semantic_fallback"] is True


class Test保真口径:
    def test_动作目标无条件补回(self):
        out = _render(_semantic_index(kept=["无关第一行内容"]), keep=("主演：姜文 周润发",))
        assert out["body_text"].splitlines() == ["主演：姜文 周润发", "无关第一行内容"]

    def test_动作目标是元素时元素也补回(self):
        out = _render(
            _semantic_index(kept=["主演：姜文 周润发"], elements=[_ELEMENTS[0]]), keep=("选集",),
        )
        assert [e["name"] for e in out["interactive_elements"]] == ["立即播放", "选集"]

    def test_精炼侧与渲染侧候选键一致(self):
        from trajectory_pipeline.refine.batch import _refine_inputs
        from trajectory_pipeline.refine import reader

        obs = _obs()
        archive = {"steps": [{
            "action": {"tool": "click", "target": {"name": "立即播放"}},
            "observation": obs, "error": "",
        }]}
        spec = reader.iter_observations(archive)[0]
        body, _cand, _limit, elements, links = _refine_inputs(spec, semantic=True)
        assert refine_sidecar.selection_key(body, elements=elements, links=links) == _selection_key(obs)

    def test_读步候选键与整页不同(self):
        from trajectory_pipeline.refine.batch import _refine_inputs
        from trajectory_pipeline.refine import reader

        obs = _obs(read="interactive")
        spec = reader.iter_observations({"steps": [{"observation": obs}]})[0]
        body, _cand, _limit, elements, links = _refine_inputs(spec, semantic=True)
        assert links == []
        assert refine_sidecar.selection_key(body, elements=elements, links=links) != _selection_key(_obs())
