"""搜索之后的「本次搜索抽到的候选站点」块（P3 与 T 共用一份模板）。

盯三件事：

1. **模板口径**（:mod:`assembler.task_context`）：只列落地页、去重、空标题、
   标题里的换行、空 ``user_prompt`` ⇒ 不发消息；
2. **块的位置**：挂在**搜索之后那条观察**末尾——**不在首轮 user** 里
   （网址是搜出来的，不是用户给的）；
3. **P3 与 T 逐字一致**——两段投影不互相 import，靠共用模板 + 这条测试。
"""

from __future__ import annotations

import json

from trajectory_pipeline.assembler import (
    builder,
    schema,
    task_context,
    task_view,
    views,
)


def _obs(url="https://s.test/?q=1"):
    return {
        "url": url, "page_title": "页面", "body_text": "正文",
        "interactive_elements": [], "links": [], "degraded": [],
        "truncated": False, "video_tag_count": 0, "iframe_count": 0,
    }


def _p2(*, user_prompt="给个能看正片的", site_outcomes=()):
    """P2 样本夹具：步 0 = 搜索步，步 1 = 站点步（site-1 的区间是 [1,2)）。"""
    return {
        "sample_id": "T001__abc123", "task_id": "T001", "title": "功夫",
        "tool_surface": "camofox-1",
        "six": {
            "system_prompt": "系统提示词",
            "tools": [{"name": "goto", "params": ["url"], "instruction": "打开网址"}],
            "user_prompt": user_prompt,
            "actions": [
                {"tool": "goto", "params": {"url": "https://s.test/?q=1"},
                 "target": None, "origin": "model"},
                {"tool": "goto", "params": {"url": "https://a.test"},
                 "target": None, "origin": "model"},
            ],
            "observations": [_obs(), _obs("https://a.test")],
            "rationales": [],
        },
        "site_outcomes": list(site_outcomes),
        "outcome": None, "reflection": None, "gate": {},
        "rationale_missing": True, "degraded_from": [],
    }


def _site(url, title="", landed=None):
    """``landed=None`` ⇒ 落地页与候选同址；``landed=""`` ⇒ **没有落地页**。"""
    return {"index": 1, "url": url,
            "landed_url": url if landed is None else landed,
            "site_title": title, "outcome": None,
            "step_start": 1, "step_end": 2, "outcome_index": -1}


def _p1(*, user_prompt="给个能看正片的", visits=(), candidates=()):
    return {
        "task_id": "T001", "title": "功夫", "user_prompt": user_prompt,
        "driver": "camofox", "search_url": "https://s.test/?q=1",
        "search_observation": _obs(),
        "steps": [{"action": {"tool": "goto", "params": {"url": "https://s.test/?q=1"},
                              "origin": "model", "target": None},
                   "observation": _obs(), "error": ""}],
        "candidates": list(candidates),
        "visits": list(visits),
        "outcomes": [], "ledger": None, "warnings": [], "provenance": {},
    }


def _visit(url, landed=None):
    """``landed=None`` ⇒ 落地页与候选同址；``landed=""`` ⇒ **没有落地页**。"""
    return {
        "url": url, "landed_url": url if landed is None else landed,
        "success": True, "notes": [],
        "steps": [{"action": {"tool": "goto", "params": {"url": url},
                              "origin": "model", "target": None},
                   "observation": _obs(url), "error": ""}],
        "site_obs": _obs(url), "player_obs": None,
    }


def _blocks(texts):
    """从若干条消息里挑出候选站点块（表头之后的部分）。"""
    out = []
    for text in texts:
        if not isinstance(text, str):
            continue
        if task_context.CANDIDATE_HEADER in text:
            out.append(text[text.index(task_context.CANDIDATE_HEADER):])
    return out


class Test模板:
    def test_按顺序编号且带标题(self):
        block = task_context.candidate_block([
            ("https://a.test", "甲站"), ("https://b.test", ""),
        ])
        assert block == "本次搜索抽到的候选站点：\n1. https://a.test（甲站）\n2. https://b.test"

    def test_按落地页去重且空落地页不列(self):
        block = task_context.candidate_block([
            ("https://a.test", "甲"), ("", "空"), ("https://a.test", "重复"),
        ])
        assert block == "本次搜索抽到的候选站点：\n1. https://a.test（甲）"

    def test_标题里的换行折成空格(self):
        block = task_context.candidate_block([("https://a.test", "  多行\n标题 ")])
        assert block == "本次搜索抽到的候选站点：\n1. https://a.test（多行 标题）"

    def test_没有候选就是空串(self):
        assert task_context.candidate_block([]) == ""
        assert task_context.candidate_block([("", "x")]) == ""

    def test_首轮user逐字是原话(self):
        """网址是**搜出来的**，不是用户给的——首轮 user 不许挂候选块。"""
        assert task_context.first_user_content("原话") == "原话"

    def test_空user_prompt不发消息(self):
        """P3 第 4 条判断不变：用户一句话都不说不是合法事实。"""
        assert task_context.first_user_content("") == ""


class TestP3:
    def test_首轮user逐字是原话(self):
        msgs = views.to_openai_messages(_p2(site_outcomes=[
            _site("https://a.test", "甲站"), _site("https://b.test", "乙站"),
        ]))
        assert msgs[1] == {"role": "user", "content": "给个能看正片的"}

    def test_候选块挂在搜索之后那条观察末尾(self):
        msgs = views.to_openai_messages(_p2(site_outcomes=[
            _site("https://a.test", "甲站"), _site("https://b.test", "乙站"),
        ]))
        # openai 序列：system / user / assistant / tool(搜索步观察) / …
        # 步 0 = 搜索步（工具回执），步 1 = 站点步。
        assert task_context.CANDIDATE_HEADER in msgs[3]["content"]
        assert task_context.CANDIDATE_HEADER not in msgs[5]["content"]

    def test_块里只列落地页(self):
        msgs = views.to_openai_messages(_p2(site_outcomes=[
            _site("https://a.test", "甲站"),
            _site("https://b.test", "乙站", landed=""),   # 导航超时 ⇒ 无落地页
        ]))
        block = _blocks([m["content"] for m in msgs])[0]
        assert "https://a.test" in block
        assert "https://b.test" not in block

    def test_messages视图与openai视图同一份块(self):
        sample = _p2(site_outcomes=[_site("https://a.test", "甲站")])
        assert _blocks([m["content"] for m in views.to_messages(sample)]) == \
            _blocks([m["content"] for m in views.to_openai_messages(sample)])

    def test_没有候选时首轮user逐字不变(self):
        msgs = views.to_openai_messages(_p2(site_outcomes=[]))
        assert msgs[1] == {"role": "user", "content": "给个能看正片的"}

    def test_空user_prompt有候选也不发消息(self):
        msgs = views.to_openai_messages(_p2(
            user_prompt="", site_outcomes=[_site("https://a.test", "甲站")],
        ))
        assert [m["role"] for m in msgs][0] == "system"
        assert all(m["role"] != "user" or "给个能看正片的" not in (m["content"] or "")
                   for m in msgs)


class TestT:
    def test_首轮user逐字是原话(self):
        archive = _p1(
            visits=[_visit("https://a.test"), _visit("https://b.test")],
            candidates=[{"url": "https://a.test", "text": "甲站", "rank": 1, "host": "a.test"}],
        )
        msgs = task_view.to_task_openai_messages(archive)
        assert msgs[1] == {"role": "user", "content": "给个能看正片的"}

    def test_候选块挂在搜索之后那条观察末尾(self):
        archive = _p1(
            visits=[_visit("https://a.test")],
            candidates=[{"url": "https://a.test", "text": "甲站", "rank": 1, "host": "a.test"}],
        )
        msgs = task_view.to_task_openai_messages(archive)
        # openai 序列：system / user / assistant / tool(搜索步观察) / …
        # 步 0 = 搜索步（tool 回执），步 1 = 站点步。
        assert task_context.CANDIDATE_HEADER in msgs[3]["content"]
        assert task_context.CANDIDATE_HEADER not in msgs[5]["content"]

    def test_被排除平台的访问点不列(self):
        archive = _p1(visits=[_visit("https://a.test"), _visit("https://b.test")])
        blocked = {"site-2": "哔哩哔哩"}
        original = task_view._excluded_unit_map
        task_view._excluded_unit_map = lambda _archive: blocked
        try:
            msgs = task_view.to_task_openai_messages(archive)
        finally:
            task_view._excluded_unit_map = original
        block = _blocks([m["content"] for m in msgs])[0]
        assert "https://a.test" in block
        assert "https://b.test" not in block

    def test_没有落地页的访问点不列(self):
        archive = _p1(visits=[_visit("https://a.test", landed="")])
        msgs = task_view.to_task_openai_messages(archive)
        assert not _blocks([m["content"] for m in msgs])

    def test_没有访问点时首轮user逐字不变(self):
        msgs = task_view.to_task_openai_messages(_p1())
        assert msgs[1] == {"role": "user", "content": "给个能看正片的"}


class Test两段投影一致:
    def test_同一份P1的T与P3候选块逐字相同(self, tmp_path):
        archive = _p1(
            visits=[_visit("https://a.test"), _visit("https://b.test")],
            candidates=[
                {"url": "https://a.test", "text": "甲站", "rank": 1, "host": "a.test"},
                {"url": "https://b.test", "text": "乙站", "rank": 2, "host": "b.test"},
            ],
        )
        path = tmp_path / "T001__abc123.json"
        path.write_text(json.dumps(archive, ensure_ascii=False), encoding="utf-8")
        p2 = builder._sample_to_json(schema.split_archive(path)[0])
        p3_blocks = _blocks([m["content"] for m in views.to_openai_messages(p2)])
        t_blocks = _blocks([
            m["content"] for m in task_view.to_task_openai_messages(archive)
        ])
        assert p3_blocks == t_blocks
        assert "1. https://a.test（甲站）" in p3_blocks[0]
        assert "2. https://b.test（乙站）" in p3_blocks[0]
