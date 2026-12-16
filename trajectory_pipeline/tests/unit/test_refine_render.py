"""语义精炼：模型只做删除，渲染层逐字重建，失败保留全文。"""

from __future__ import annotations

from trajectory_pipeline.assembler import observation_view, task_view, views
from trajectory_pipeline.common import refine_sidecar, view_candidates


def _obs(**kw):
    base = {
        "url": "https://x.test", "page_title": "测试页", "body_text": "",
        "degraded": [], "interactive_elements": [], "links": [],
        "video_tag_count": 0, "iframe_count": 0,
    }
    base.update(kw)
    return base


_BODY = "\n".join([
    "《让子弹飞》高清在线观看", "主演：姜文 周润发", "无关第一行内容",
    "无关第二行内容", "无关第三行内容",
])


def _index(obs, kept):
    body = str(obs.get("body_text") or "")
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
    key = refine_sidecar.selection_key(body, elements=elements, links=links)
    return {key: {
        "selection_key": key, "body_key": refine_sidecar.body_key(body),
        "kept": list(kept), "elements": [], "links": [],
        "source": "llm", "protocol": refine_sidecar.ENTRY_PROTOCOL,
    }}


def _semantic(obs, kept, **kw):
    return observation_view.render(
        obs, refined=_index(obs, kept), mode=observation_view.VIEW_MODE_SEMANTIC, **kw,
    )


class Test精炼重建:
    def test_full档不消费legacy正文哈希旁挂(self):
        out = observation_view.render(
            _obs(body_text=_BODY), refined={refine_sidecar.body_key(_BODY): ["主演：姜文 周润发"]},
            mode=observation_view.VIEW_MODE_FULL,
        )
        assert out["body_text"] == _BODY
        assert out["view_mode"] == observation_view.VIEW_MODE_FULL
        assert out["body_refined"] is False

    def test_按选中的行重建(self):
        out = _semantic(_obs(body_text=_BODY), ["主演：姜文 周润发"])
        assert out["body_text"] == "主演：姜文 周润发"
        assert out["body_refined"] is True

    def test_重建按页面顺序且逐字来自原文(self):
        out = _semantic(_obs(body_text=_BODY), ["无关第三行内容", "主演：姜文 周润发"])
        assert out["body_text"] == "主演：姜文 周润发\n无关第三行内容"
        assert all(line in _BODY.splitlines() for line in out["body_text"].splitlines())

    def test_对不上原文整条回退全文(self):
        obs = _obs(body_text=_BODY)
        out = _semantic(obs, ["原文里没有的这一行"])
        assert out["body_text"] == _BODY
        assert out["body_refined"] is False
        assert out["semantic_fallback"] is True
        assert out["view_mode"] == observation_view.VIEW_MODE_FULL
        assert out["truncated"]["view"] is False

    def test_没有精炼时逐字保留(self):
        out = observation_view.render(
            _obs(body_text=_BODY), mode=observation_view.VIEW_MODE_FULL,
        )
        assert out["body_text"] == _BODY
        assert out["body_refined"] is False
        assert out["body_refined_lines"] == 0
        assert out["body_refined_dropped"] == 0

    def test_动作目标无条件补回且只留一份(self):
        out = _semantic(
            _obs(body_text=_BODY), ["无关第一行内容"], keep=("主演：姜文 周润发",),
        )
        assert out["body_text"].splitlines() == ["主演：姜文 周润发", "无关第一行内容"]
        out = _semantic(
            _obs(body_text=_BODY), ["主演：姜文 周润发"], keep=("主演：姜文 周润发",),
        )
        assert out["body_text"] == "主演：姜文 周润发"


class Test精炼留痕:
    def test_三个字段如实报(self):
        out = _semantic(_obs(body_text=_BODY), ["主演：姜文 周润发"])
        assert out["body_refined"] is True
        assert out["body_refined_lines"] == 1
        assert out["body_refined_dropped"] == 4

    def test_噪声与精炼删除是两笔账(self):
        body = _BODY + "\n首页\n京ICP备12345号"
        out = _semantic(_obs(body_text=body), ["主演：姜文 周润发"])
        assert out["limits"]["body_lines_dropped"] is None
        assert out["body_refined_dropped"] == 6

    def test_契约形状不漂(self):
        out = _semantic(_obs(body_text=_BODY), ["主演：姜文 周润发"])
        assert set(out["limits"]) == {
            "body_chars", "elements", "links", "body_lines_dropped",
            "elements_dropped", "links_dropped", "cropped",
        }
        assert set(out["truncated"]) == {"source", "view"}
        assert out["limits"]["cropped"] is False


class Test两段投影同款:
    def test_P3与T的精炼回执逐字同款(self):
        obs = _semantic(_obs(body_text=_BODY), ["主演：姜文 周润发"])
        assert task_view._render_observation_text(obs) == views.render_observation(obs)
        assert "[内容已精简: 保留 1 行]" in views.render_observation(obs)

    def test_没精炼时不带标记也不带裁剪标记(self):
        obs = observation_view.render(
            _obs(body_text=_BODY), mode=observation_view.VIEW_MODE_FULL,
        )
        assert "内容已精简" not in views.render_observation(obs)
        assert "内容不完整" not in views.render_observation(obs)
