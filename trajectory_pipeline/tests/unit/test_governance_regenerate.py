from __future__ import annotations

import json

import pytest

from trajectory_pipeline.orchestration.plugins import governance


# ── 夹具 ──────────────────────────────────────────────────────────


def _obs(i: int = 0):
    return {
        "url": f"https://s{i}.test",
        "page_title": f"页{i}",
        "body_text": f"第{i}页正文",
        "truncated": False,
        "degraded": [],
        "video_tag_count": 0,
        "iframe_count": 0,
        "interactive_elements": [],
        "links": [],
    }


def _step(tool: str = "goto", rationale=None):
    return {
        "action": {"tool": tool, "params": {"url": "u"}, "origin": "model"},
        "observation": _obs(),
        "error": "",
        "rationale": rationale,
    }


def _arc(**over):
    base = {
        "schema_version": "2",
        "task_id": "T001",
        "title": "功夫",
        "user_prompt": "有没有能看正片的",
        "steps": [_step("goto", {"status": "written",
                                 "rationale": {"text": "旧口径：我看到了页面",
                                               "conclusion": "旧结论"}})],
        "visits": [{
            "url": "https://a.test",
            "landed_url": "https://a.test",
            "success": False,
            "notes": [],
            "steps": [_step("goto", {"status": "written",
                                     "rationale": {"text": "旧", "conclusion": "旧"}})],
            "site_obs": _obs(),
            "player_obs": None,
        }],
        "outcomes": [{"url": "https://a.test", "branch": "no_play_control",
                      "site_url": "https://a.test", "play_page_url": "",
                      "evidence": "e", "branch_label": "x", "question": "",
                      "source": "rule", "fallback_used": False,
                      "reached_play_page": False, "page_quotes": [],
                      "is_negative_sample": True}],
        "warnings": [],
    }
    base.update(over)
    return base


class _FakeWriter:
    def close(self):
        pass

    """替身 writer：逐步 + 反思两个入口，都记录调用。"""

    def __init__(self, fail: bool = False) -> None:
        self.calls: list[dict] = []
        self.reflect_calls: list[dict] = []
        self.fail = fail

    def __call__(self, **kw):
        self.calls.append(kw)
        if self.fail:
            raise RuntimeError("后端抖了一下")
        return {"status": "written",
                "rationale": {"text": f"新动机{len(self.calls)}", "conclusion": "c"},
                "reason": "", "degraded": []}

    def reflect(self, **kw):
        self.reflect_calls.append(kw)
        return {"status": "written",
                "rationale": {"text": "新总结", "conclusion": "新结论"},
                "reason": "", "degraded": []}


def _run(tmp_path, **over):
    """写一份 P1 存档，返回路径。"""
    arc = _arc(**over)
    p = tmp_path / "T001__abc123.json"
    p.write_text(json.dumps(arc, ensure_ascii=False), encoding="utf-8")
    return p


@pytest.fixture()
def _patch_writer(monkeypatch):
    """把 ``_make_rationale_writer`` 换成替身。"""
    holder: dict = {}

    def _make(breaker):
        return holder.get("writer"), ""

    monkeypatch.setattr(governance, "make_rationale_writer", _make)
    return holder


# ── 功能 ──────────────────────────────────────────────────────────


class Test重建:
    def test_每个unit的每一步都重写(self, tmp_path, _patch_writer):
        w = _FakeWriter()
        _patch_writer["writer"] = w
        p = _run(tmp_path)
        governance.regenerate(tmp_path, {"only_old": False, "max_calls": 10})
        arc = json.loads(p.read_text(encoding="utf-8"))
        # 搜索单元 1 步 + 站点单元 1 步
        assert len(w.calls) == 2
        assert arc["steps"][0]["rationale"]["rationale"]["text"] == "新动机1"
        assert arc["visits"][0]["steps"][0]["rationale"]["rationale"]["text"] == "新动机2"
        # 旧口径文本确实被换掉了——留着就是混批训练
        assert "旧口径" not in p.read_text(encoding="utf-8")

    def test_原生think步永不重写(self, tmp_path, _patch_writer):
        """R0-3 的离线侧：``regenerate-rationales`` 直接改 JSON，绕过
        ``attach_rationale`` 的守卫；默认口径（``only_old=False``）若整段
        重写，agent 决策当时的证据就会被事后文本顶掉。"""
        w = _FakeWriter()
        _patch_writer["writer"] = w
        native = {"status": "written",
                  "rationale": {"text": "原生 think", "conclusion": ""},
                  "reason": "native-think", "degraded": []}
        arc = _arc(steps=[_step("goto", native)])
        p = tmp_path / "T001__abc123.json"
        p.write_text(json.dumps(arc, ensure_ascii=False), encoding="utf-8")
        governance.regenerate(tmp_path, {"only_old": False, "max_calls": 10})
        got = json.loads(p.read_text(encoding="utf-8"))
        assert got["steps"][0]["rationale"] == native
        # 站点单元那一旧步照常重写（只有原生 think 被跳过）
        assert len(w.calls) == 1
        assert got["visits"][0]["steps"][0]["rationale"]["rationale"]["text"] == "新动机1"

    def test_每个unit落一条reflection(self, tmp_path, _patch_writer):
        w = _FakeWriter()
        _patch_writer["writer"] = w
        p = _run(tmp_path)
        governance.regenerate(tmp_path, {"only_old": False, "max_calls": 10})
        arc = json.loads(p.read_text(encoding="utf-8"))
        assert arc["reflection"]["rationale"]["conclusion"] == "新结论"
        assert arc["visits"][0]["reflection"]["rationale"]["conclusion"] == "新结论"
        assert len(w.reflect_calls) == 2

    def test_历史是动作观察对且不含本步(self, tmp_path, _patch_writer):
        """动作前动机口径：第 i 步拿到的是前 i 步的 ``(动作, 观察)``。"""
        w = _FakeWriter()
        _patch_writer["writer"] = w
        arc = _arc(steps=[_step("goto"), _step("click"), _step("goto")])
        p = tmp_path / "T001__abc123.json"
        p.write_text(json.dumps(arc, ensure_ascii=False), encoding="utf-8")
        governance.regenerate(tmp_path, {"only_old": False, "max_calls": 10})
        # 前三条是搜索单元的 3 步（第 i 步拿到前 i 条历史），
        # 第四条是站点单元的首步（历史为空）。
        assert [len(c["history"]) for c in w.calls] == [0, 1, 2, 0]
        assert all(isinstance(h, tuple) and len(h) == 2
                   for c in w.calls for h in c["history"])

    def test_站点单元拿到最终判定(self, tmp_path, _patch_writer):
        w = _FakeWriter()
        _patch_writer["writer"] = w
        p = _run(tmp_path)
        governance.regenerate(tmp_path, {"only_old": False, "max_calls": 10})
        site_reflect = w.reflect_calls[-1]
        assert site_reflect["outcome"]["branch"] == "no_play_control"
        # 搜索单元没有 outcome——与「有判定但为空」分开
        assert w.reflect_calls[0]["outcome"] is None


class TestOnlyOld:
    """``--only-old``：整批重跑时**不许把已经写好的文本重新掷骰子**。

    没有它，一轮后端抖动就能把上一轮的好数据换成 ``unavailable``，
    而这批数据是要拿去做 CoT SFT 的。
    """

    def test_已跨代的档一个字节都不动(self, tmp_path, _patch_writer):
        w = _FakeWriter()
        _patch_writer["writer"] = w
        # 两代标记都在（unit 级 reflection 键）→ 已跨代
        arc = _arc()
        arc["reflection"] = {"status": "written",
                             "rationale": {"text": "已写", "conclusion": "c"}}
        arc["visits"][0]["reflection"] = {"status": "written",
                                          "rationale": {"text": "已写",
                                                        "conclusion": "c"}}
        p = tmp_path / "T001__abc123.json"
        p.write_text(json.dumps(arc, ensure_ascii=False), encoding="utf-8")
        before = p.read_text(encoding="utf-8")
        governance.regenerate(tmp_path, {"only_old": True, "max_calls": 10})
        assert p.read_text(encoding="utf-8") == before
        assert w.calls == []
        assert w.reflect_calls == []
        # 连备份都不建：没写盘就没有「改之前」的东西要留

    def test_旧口径单元整段重写(self, tmp_path, _patch_writer):
        w = _FakeWriter()
        _patch_writer["writer"] = w
        p = _run(tmp_path)          # 没有 reflection 键 = 旧口径
        governance.regenerate(tmp_path, {"only_old": True, "max_calls": 10})
        arc = json.loads(p.read_text(encoding="utf-8"))
        assert len(w.calls) == 2
        assert arc["steps"][0]["rationale"]["rationale"]["text"] == "新动机1"
        assert arc["visits"][0]["reflection"]["status"] == "written"

    def test_半截单元只补没写成的那几步且不重写总结(self, tmp_path, _patch_writer):
        """已跨代但有步骤没写成（上一轮后端抖过）：补缺，**不重掷**
        已写好的那几步与那份总结。"""
        arc = _arc(steps=[
            _step("goto", {"status": "written",
                           "rationale": {"text": "已写好的动机", "conclusion": "c"}}),
            _step("click", {"status": "unavailable", "rationale": None,
                            "reason": "后端抖了一下", "degraded": []}),
        ])
        arc["reflection"] = {"status": "written",
                             "rationale": {"text": "已写的总结", "conclusion": "c"}}
        arc["visits"] = []                 # 只看搜索单元，别把站点步数算进来
        p = tmp_path / "T001__abc123.json"
        p.write_text(json.dumps(arc, ensure_ascii=False), encoding="utf-8")
        w = _FakeWriter()
        _patch_writer["writer"] = w
        governance.regenerate(tmp_path, {"only_old": True, "max_calls": 10})
        assert len(w.calls) == 1, "只该补那一条没写成的"
        assert w.reflect_calls == [], "总结已写好，不该重掷"
        after = json.loads(p.read_text(encoding="utf-8"))
        assert after["steps"][0]["rationale"]["rationale"]["text"] == "已写好的动机"
        assert after["steps"][1]["rationale"]["status"] == "written"
