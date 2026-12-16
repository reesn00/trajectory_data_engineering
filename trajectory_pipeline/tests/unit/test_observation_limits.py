"""训练观察全文保真：规则不裁剪，语义失败保留原文。"""

from __future__ import annotations

from trajectory_pipeline.assembler import observation_view, task_view, views


def _obs(**kw):
    base = {
        "url": "https://x.test",
        "page_title": "测试页",
        "body_text": "",
        "degraded": [],
        "interactive_elements": [],
        "links": [],
        "video_tag_count": 0,
        "iframe_count": 0,
    }
    base.update(kw)
    return base


def _links(n):
    return [{"text": f"条目{i}", "href": f"https://x.test/p{i}"} for i in range(n)]


def _elems(n):
    return [{"role": "link", "name": f"入口{i}"} for i in range(n)]


def _render(obs, **kw):
    """本文件盯的是 ``full`` 档的全文保真，所以**显式**传 ``full``。

    ⚠️ 默认档 2026-12-07 起是 ``semantic``（模型选行重建，无旁挂回退完整
    原文），不显式传的话本文件的每一条都会变成在测语义档。窗口档的契约在
    ``test_window_view.py``。
    """
    return observation_view.render(
        obs, mode=observation_view.VIEW_MODE_FULL, **kw,
    )


class Test正文全文保真:
    def test_导航噪声与任务无关内容都保留(self):
        body = "\n".join([
            "首页", "登录", "京ICP备12345号", "Copyright © 2024",
            "《让子弹飞》高清在线观看", "主演：姜文", "1 某条热搜新闻",
        ])
        out = _render(_obs(body_text=body), focus=("让子弹飞",))
        assert out["body_text"] == body
        assert out["view_mode"] == observation_view.VIEW_MODE_FULL
        assert out["limits"]["body_lines_dropped"] is None

    def test_超长正文不截断(self):
        body = "\n".join(f"推荐内容第{i}条" for i in range(200)) + "\n《让子弹飞》正片在线观看"
        out = _render(_obs(body_text=body))
        assert out["body_text"] == body
        assert out["body_chars"] == len(body)
        assert out["limits"]["body_chars"] is None
        assert out["limits"]["cropped"] is False
        assert out["truncated"] == {"source": False, "view": False}

    def test_空正文不编内容(self):
        out = _render(_obs(body_text=""))
        assert out["body_text"] == ""
        assert out["body_source"] == "missing"


class Test元素链接全文保真:
    def test_噪声与重复项都保留(self):
        elems = [
            {"role": "link", "name": "首页"},
            {"role": "link", "name": "播放"},
            {"role": "link", "name": "播放"},
            {"role": "button", "name": "立即播放"},
        ]
        links = [
            {"text": "", "href": "javascript:void(0)"},
            {"text": "播放", "href": "https://x.test/play"},
            {"text": "播放", "href": "https://x.test/play"},
        ]
        out = _render(_obs(interactive_elements=elems, links=links))
        assert out["interactive_elements"] == elems
        assert out["links"] == links
        assert out["limits"]["elements_dropped"] is None
        assert out["limits"]["links_dropped"] is None

    def test_超量元素链接不截断(self):
        elems = _elems(100)
        links = _links(100)
        out = _render(_obs(interactive_elements=elems, links=links))
        assert out["interactive_elements"] == elems
        assert out["links"] == links
        assert out["limits"]["cropped"] is False

    def test_动作目标不改变全文顺序(self):
        elems = _elems(30) + [{"role": "button", "name": "播放正片"}]
        links = _links(30) + [{"text": "正片", "href": "https://x.test/play"}]
        out = _render(
            _obs(interactive_elements=elems, links=links),
            keep=("播放正片", "https://x.test/play"),
        )
        assert out["interactive_elements"] == elems
        assert out["links"] == links


class Test动作无效标记:
    def test_与采集降级分列(self):
        out = _render(
            _obs(degraded=["links_empty"]), action_error="click 失败: 元素不在页面上",
        )
        assert out["degraded"] == ["links_empty"]
        assert out["action_error"] == "click 失败: 元素不在页面上"

    def test_P3回执带标记(self):
        text = views.render_observation(_obs(action_error="click 失败: 元素不在页面上"))
        assert "[本步动作无效: click 失败" in text
        assert "[采集降级" not in text

    def test_T回执带标记(self):
        text = task_view._render_observation(_obs(), action_error="press 失败: 按键不支持")
        assert "[本步动作无效: press 失败" in text

    def test_空观察也带标记(self):
        out = _render(None, action_error="goto 失败: 导航超时")
        assert out["action_error"] == "goto 失败: 导航超时"
        assert "observation_missing" in out["degraded"]


class Test读步:
    def test_snapshot保留完整正文(self):
        body = "字" * 5000
        out = _render(_obs(read="snapshot", body_text=body))
        assert out["read"] == "snapshot"
        assert out["body_text"] == body
        assert out["limits"]["cropped"] is False

    def test_links读只留完整链接块(self):
        links = _links(100)
        out = _render(
            _obs(read="links", body_text="不渲染", interactive_elements=_elems(3), links=links),
        )
        assert out["read"] == "links"
        assert out["body_text"] == ""
        assert out["interactive_elements"] == []
        assert out["links"] == links

    def test_interactive读只留完整元素块(self):
        elems = _elems(100)
        out = _render(
            _obs(read="interactive", body_text="不渲染", interactive_elements=elems, links=_links(3)),
        )
        assert out["read"] == "interactive"
        assert out["body_text"] == ""
        assert out["links"] == []
        assert out["interactive_elements"] == elems

    def test_P3读回执带读标记且不排counts(self):
        text = views.render_observation(_obs(read="links", links=_links(2)))
        assert "[读取: 链接]" in text
        assert "→ https://x.test/p0" in text
        assert "video 标签" not in text

    def test_T与P3的读回执逐字同款(self):
        obs = _obs(read="interactive", interactive_elements=_elems(2))
        assert task_view._render_observation(obs) == views.render_observation(obs)


class Test批量对齐:
    def test_内容与回执按下标对齐(self):
        obs = [_obs(body_text="甲全文"), _obs(body_text="乙全文")]
        out = observation_view.render_all(
            obs, action_errors=["", "click 失败"],
        )
        assert [x["body_text"] for x in out] == ["甲全文", "乙全文"]
        assert out[1]["action_error"] == "click 失败"
