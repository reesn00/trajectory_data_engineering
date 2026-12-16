"""正文精炼（方案 25）——**只可能漏，不可能造**。

这一组盯的是精炼层的四条硬保证：

1. **解析**：模型只报行号；输出里混进任何非数字 ⇒ 整条作废
   （「15 是行号还是行数」分不清时，宁可不精炼）；
2. **保真**：下一步动作的目标必须保住——丢了就是「教模型编目标」；
3. **回退**：任何一步不对 ⇒ 整条作废，渲染层走完整保留原文；
4. **旁挂**：写得进、读得出、坏文件当没有（旁挂是派生物，不是证据）。
"""

from __future__ import annotations

import ast
from pathlib import Path

from trajectory_pipeline.common import body_lines, refine_sidecar
from trajectory_pipeline.refine import prompt as refine_prompt
from trajectory_pipeline.refine import reader as refine_reader
from trajectory_pipeline.refine import refiner as refine_refiner


class _FakeClient:
    """假 LLM 客户端——只记「被叫了几次、回的什么」。"""

    def __init__(self, reply: str | None = "1,2"):
        self.reply = reply
        self.calls: list[tuple[str, str]] = []
        self.cfg = type("Cfg", (), {"model": "fake"})()
        self.last_usage = {}
        self.last_latency_ms = 1
        self.last_call_error = ""

    def chat(self, system: str, user: str, **kw) -> str | None:
        self.calls.append((system, user))
        return self.reply


class _SeqClient(_FakeClient):
    """按调用顺序逐条回话的假客户端（分段测试用）。

    序列用完后返回 ``None``——「后面几段没回话」正是安全回退要覆盖的场景。
    """

    def __init__(self, replies: list[str | None]):
        super().__init__()
        self._replies = list(replies)

    def chat(self, system: str, user: str, **kw) -> str | None:
        self.calls.append((system, user))
        return self._replies.pop(0) if self._replies else None


class Test提示词口径:
    def test_提示词不许出现摘要类的词(self):
        """「总结 / 概括 / 提炼 / 摘要」会把模型从「选行」推向「写摘要」——
        摘要的失效模式是不可验证的（改写 ⇒ 幻觉无法逐字核对）。"""
        for word in ("总结", "概括", "提炼", "摘要"):
            assert word not in refine_prompt.REFINE_SYSTEM, word

    def test_提示词只输出编号(self):
        assert "只输出编号" in refine_prompt.REFINE_SYSTEM

    def test_候选行编号从1开始(self):
        payload = refine_prompt.build_user_payload(["甲", "乙"], max_lines=5)
        assert "1. 甲" in payload
        assert "2. 乙" in payload
        assert "最多保留 5 行" in payload


class Test解析:
    def test_纯编号能解析(self):
        picked, err = refine_refiner.parse_selection("3,7,12", 20)
        assert err == ""
        assert picked == [3, 7, 12]

    def test_中文逗号与分号也能解析(self):
        picked, err = refine_refiner.parse_selection("3、7；12", 20)
        assert err == ""
        assert picked == [3, 7, 12]

    def test_代码块围栏剥掉再解析(self):
        picked, err = refine_refiner.parse_selection("```\n3,7\n```", 20)
        assert err == ""
        assert picked == [3, 7]

    def test_混进文字整条作废(self):
        """「共 15 行」——15 是行号还是行数？分不清就整条作废。"""
        picked, err = refine_refiner.parse_selection("共 15 行", 20)
        assert picked == []
        assert err

    def test_行号越界整条作废(self):
        """越界 = 模型看错了行数表。把「第 37 行」当成「第 7 行」会选出
        一份**看起来合法**、实际与任务无关的正文。"""
        picked, err = refine_refiner.parse_selection("99", 20)
        assert picked == []
        assert "越界" in err

    def test_零与负号也是越界(self):
        picked, err = refine_refiner.parse_selection("0", 20)
        assert picked == []
        assert err

    def test_没回话是失败不是空结果(self):
        picked, err = refine_refiner.parse_selection("", 20)
        assert picked == []
        assert err
        picked, err = refine_refiner.parse_selection(None, 20)
        assert picked == []
        assert err

    def test_重复行号去重(self):
        picked, err = refine_refiner.parse_selection("3,3,7", 20)
        assert err == ""
        assert picked == [3, 7]

    def test_允许空选择时空串合法(self):
        """分段精炼里「本段全是噪声、一个都不选」是正常结果（提示词第 6 条），
        必须与「模型没回话」（``None``）区分开。"""
        picked, err = refine_refiner.parse_selection("", 10, allow_empty=True)
        assert picked == []
        assert err == ""
        picked, err = refine_refiner.parse_selection(None, 10, allow_empty=True)
        assert picked == []
        assert err


class Test保真判据:
    def test_动作目标没保住要报错(self):
        cands = ["无关内容", "点击这里播放正片"]
        err = refine_refiner.validate_selection([1], cands, keep=("播放正片",))
        assert "操作目标" in err

    def test_候选里本来就没有目标不算丢(self):
        """页面上根本没有目标文本，不是「被模型丢了」。"""
        cands = ["无关内容", "别的行"]
        assert refine_refiner.validate_selection([1], cands, keep=("不存在",)) == ""

    def test_任务词命中的行全丢要报错(self):
        cands = ["《让子弹飞》在线观看", "无关内容"]
        err = refine_refiner.validate_selection([2], cands, focus=("让子弹飞",))
        assert err

    def test_全选则无错(self):
        cands = ["《让子弹飞》在线观看", "点击播放"]
        assert refine_refiner.validate_selection(
            [1, 2], cands, focus=("让子弹飞",), keep=("点击播放",),
        ) == ""


class Test精炼入口:
    def test_正文在预算内不发请求(self):
        """**不选就没有**——候选行本来就在预算内 ⇒ 一次请求都不发。"""
        client = _FakeClient()
        out = refine_refiner.refine_body(client, "短正文", limit=320)
        assert out.source == "not_needed"
        assert client.calls == []

    def test_模型没回话整条作废(self):
        client = _FakeClient(reply=None)
        out = refine_refiner.refine_body(client, "字" * 5000, limit=320)
        assert out.source == "failed"
        assert out.lines == ()
        assert out.error

    def test_输出不纯整条作废(self):
        client = _FakeClient(reply="我选了第 3 行")
        out = refine_refiner.refine_body(client, "字" * 5000, limit=320)
        assert out.source == "failed"

    def test_成功时只保留选中的行(self):
        body = "\n".join(["《让子弹飞》在线观看", "无关第一行", "无关第二行"])
        client = _FakeClient(reply="1")
        out = refine_refiner.refine_body(client, body, focus=("让子弹飞",),
                                         limit=20)
        assert out.source == "llm"
        assert out.lines == ("《让子弹飞》在线观看",)
        assert len(client.calls) == 1

    def test_保留的行逐字来自原文(self):
        """**只可能漏，不可能造**——模型加不了一个原文没有的词。"""
        body = "\n".join([f"第{i}行内容" for i in range(1, 40)])
        client = _FakeClient(reply="1,2,3")
        out = refine_refiner.refine_body(client, body, limit=20)
        assert out.source == "llm"
        for line in out.lines:
            assert line in body.splitlines()

    def test_动作目标被丢掉就整条作废(self):
        body = "\n".join([f"第{i}行内容" for i in range(1, 40)])
        client = _FakeClient(reply="2")
        out = refine_refiner.refine_body(client, body, keep=("第1行内容",),
                                         limit=20)
        assert out.source == "failed"

    def test_候选行不再按行数截断(self):
        """⚠️ H-41：原来有「最多 200 行」的上限 ⇒ 第 201 行之后的候选行
        模型**根本没看到**，却仍算在 ``dropped`` 里 ⇒ 账上写着「模型丢的」，
        实际是「我们自己没给它看」。两种结论在同一个数字里分不开。

        现在的口径：**超预算就分段**，但每一条候选都会被展示
        （``candidates_shown == candidates``），只是可能分在多次请求里。
        """
        body = "\n".join([f"第{i}行内容" for i in range(1, 400)])
        client = _FakeClient(reply="1")
        out = refine_refiner.refine_body(client, body, limit=20)
        assert out.source == "llm"
        shown_lines = sum(payload.count("\n") for _s, payload in client.calls)
        assert shown_lines >= 399, "399 条候选都要被展示（可跨段）"
        assert out.candidates == 399
        assert out.candidates_shown == 399
        assert out.chunks_total >= 1

    def test_候选超预算时分段而不是fail_closed(self):
        """原先「装不下就整条放弃」的 fail-closed 已由**分段**取代：
        大页面切成多段逐段精炼，每段都完整展示给模型。"""
        body = "\n".join([f"第{i}行内容" for i in range(1, 20000)])
        client = _FakeClient(reply="1")
        out = refine_refiner.refine_body(client, body, limit=20)
        assert out.source == "llm"
        assert len(client.calls) > 1, "大候选应当分多段发请求"
        assert out.candidates == 19999
        assert out.candidates_shown == 19999
        assert out.chunks_total == len(client.calls)

    def test_动作目标只落在某段也要全局校验(self):
        """``keep`` 只在最后一段：fake 每段只回 ``1`` ⇒ 目标没被选中
        ⇒ 全局校验（合并之后）应报「操作目标没保住」，而不是按段误判。"""
        body = "\n".join([f"第{i}行内容" for i in range(1, 20000)])
        client = _FakeClient(reply="1")
        out = refine_refiner.refine_body(
            client, body, keep=("第19999行内容",), limit=20,
        )
        assert len(client.calls) > 1, "分段后应当真的发了请求"
        assert out.source == "failed"
        assert "操作目标" in out.error

    def test_需不需要精炼的判据与真调用一致(self):
        short = "短正文"
        assert refine_refiner.needs_refine(short, 320) is False
        long_body = "\n".join([f"第{i}行内容" for i in range(1, 200)])
        assert refine_refiner.needs_refine(long_body, 320) is True


class Test分段精炼:
    """分段安全回退：失败段整段保留、成功段用选择、全局校验一次。"""

    @staticmethod
    def _body(n: int = 400) -> str:
        return "\n".join([f"第{i}行内容" for i in range(1, n)])

    def test_小页仍走单段快路径(self):
        body = "\n".join([f"第{i}行内容" for i in range(1, 50)])
        client = _FakeClient(reply="1")
        out = refine_refiner.refine_body(client, body, limit=20)
        assert out.source == "llm"
        assert out.chunks_total == 1
        assert out.chunks_failed == 0
        assert len(client.calls) == 1

    def test_失败段整段保留其余段用选择(self):
        # 399 行 → 两段（300 + 99）。第一段不回话 ⇒ 整段保留。
        client = _SeqClient([None, "1"])
        out = refine_refiner.refine_body(client, self._body(), limit=20)
        assert out.source == "llm"
        assert out.chunks_total == 2
        assert out.chunks_failed == 1
        # 300 行整段保留 + 第二段选 1 行
        assert len(out.lines) == 301
        assert "第1行内容" in out.lines
        assert "第300行内容" in out.lines
        # 第二段只选了段内第 1 项（第 301 行），第 399 行没被选
        assert "第399行内容" not in out.lines
        for line in out.lines:
            assert line in self._body().splitlines(), "只能漏，不可能造"

    def test_某段空输出是合法选择(self):
        """提示词第 6 条：一个都不选时输出空字符串。这**不是**没回话。"""
        client = _SeqClient(["", "1"])
        out = refine_refiner.refine_body(client, self._body(), limit=20)
        assert out.source == "llm"
        assert out.chunks_failed == 0
        assert len(out.lines) == 1

    def test_全段失败整条作废(self):
        client = _SeqClient([None, None])
        out = refine_refiner.refine_body(client, self._body(), limit=20)
        assert out.source == "failed"
        assert out.chunks_failed == out.chunks_total
        assert "全部分段失败" in out.error

    def test_分段账合并记录(self):
        client = _SeqClient([None, "1"])
        out = refine_refiner.refine_body(client, self._body(), limit=20)
        assert out.call.get("chunks") == 2
        assert out.call.get("chunks_failed") == 1

    def test_计划段数与真实调用数一致(self):
        """``--max-calls`` 按真实段数预算 ⇒ 估计值必须等于实际调用数。"""
        body = self._body()
        est = refine_refiner.estimate_calls(body, semantic=True)
        client = _FakeClient(reply="1")
        out = refine_refiner.refine_body(client, body, limit=20)
        assert est == out.chunks_total == len(client.calls)


class Test旁挂:
    def test_读写往返(self, tmp_path):
        key = refine_sidecar.selection_key("正文")
        payload = refine_sidecar.make_payload(
            "T001__abc.json",
            {key: {"selection_key": key, "body_key": refine_sidecar.body_key("正文"),
                   "source": "llm", "kept": ["正文"],
                   "dropped": 3, "candidates": 4, "error": "", "call": {}}},
            prompt_version=refine_prompt.REFINE_PROMPT_VERSION,
        )
        path = refine_sidecar.sidecar_path(tmp_path, "T001__abc.json")
        refine_sidecar.write_sidecar(path, payload)
        blob = refine_sidecar.read_sidecar(path)
        assert blob is not None
        assert blob["archive"] == "T001__abc.json"
        assert blob["prompt_version"] == refine_prompt.REFINE_PROMPT_VERSION
        assert refine_sidecar.index_by_body(blob) == {
            refine_sidecar.body_key("正文"): ["正文"],
        }

    def test_v4旧档读侧显式作废(self, tmp_path):
        path = tmp_path / "x.refined.json"
        path.write_text(
            '{"schema_version": "refine.v4", "entries": {}}', encoding="utf-8",
        )
        assert refine_sidecar.read_sidecar(path) is None

    def test_当前版本是v5(self):
        assert refine_sidecar.SIDECAR_SCHEMA_VERSION == "refine.v5"

    def test_坏JSON当没有(self, tmp_path):
        path = tmp_path / "x.json"
        path.write_text("{不是 JSON", encoding="utf-8")
        assert refine_sidecar.read_sidecar(path) is None

    def test_文件不存在当没有(self, tmp_path):
        assert refine_sidecar.read_sidecar(tmp_path / "nope.json") is None

    def test_空保留行不进索引(self):
        """失败的条目（kept 为空）不进索引——渲染层于是走完整保留原文。"""
        key = refine_sidecar.selection_key("正文")
        blob = {"schema_version": refine_sidecar.SIDECAR_SCHEMA_VERSION,
                "entries": {key: {"selection_key": key,
                                  "body_key": refine_sidecar.body_key("正文"),
                                  "kept": []}}}
        assert refine_sidecar.index_by_body(blob) == {}

    def test_索引按候选集键定位而不是步号(self):
        a = refine_sidecar.selection_key("甲")
        b = refine_sidecar.selection_key("乙")
        assert a != b
        blob = {"schema_version": refine_sidecar.SIDECAR_SCHEMA_VERSION,
                "entries": {a: {"selection_key": a,
                                "body_key": refine_sidecar.body_key("甲"),
                                "kept": ["甲"]},
                            b: {"selection_key": b,
                                "body_key": refine_sidecar.body_key("乙"),
                                "kept": ["乙"]}}}
        index = refine_sidecar.index_by_body(blob)
        assert index[refine_sidecar.body_key("甲")] == ["甲"]
        assert index[refine_sidecar.body_key("乙")] == ["乙"]

    def test_旁挂不长得像P1存档(self):
        """**实测踩过的坑**：旁挂与 P1 存档同在产物根下。

        - **名字**：不能顶着 ``<task>__<run>.json``（P1 的形状约定）——
          否则按名扫存档的消费者会把它当存档收走。
        - **形状**：顶层不能有 ``steps``/``visits``/``run_config``——
          P1 的 ``steps`` 是**列表**，旁挂的顶层键叫 ``entries``（**映射**）。
          不卡住的话，按形状筛存档的扫描器会把它收进来，
          然后在 ``st.get("action")`` 上炸掉。
        """
        path = refine_sidecar.sidecar_path("X", "T001__abc12345.json")
        assert path.name == "T001__abc12345.refined.json"
        assert not path.name.endswith(".json") or path.name.endswith(
            refine_sidecar.SIDECAR_SUFFIX)

        payload = refine_sidecar.make_payload("T001__abc12345.json", {})
        for key in ("steps", "visits", "run_config"):
            assert key not in payload, f"旁挂顶层有 {key}：会被当 P1 存档收走"
        assert isinstance(payload.get("entries"), dict)

    def test_load_index目录没给就是空(self):
        assert refine_sidecar.load_index(None, "T001__abc.json") == {}


class Test读P1:
    def test_正文为空的观察不进清单(self):
        archive = {"steps": [{"action": {}, "observation": {"body_text": "  "}}]}
        assert refine_reader.iter_observations(archive) == []

    def test_规则模式下正文为空仍然不进清单(self):
        """⚠️ **零回归**：规则模式只精炼正文 ⇒ 没正文就没得选。
        语义模式的判据变了，**这一条一个字没改**。"""
        archive = {"steps": [{
            "action": {},
            "observation": {
                "read": "interactive",
                "body_text": "",
                "interactive_elements": [{"role": "button", "name": "立即播放"}],
            },
        }]}
        assert refine_reader.iter_observations(archive) == []

    def test_语义模式下正文为空但有元素的观察进清单(self):
        """⚠️ **读步观察**（``read=interactive`` / ``links``）**只采了被读的
        那一块** ⇒ 正文**天然是空的**。

        按老规矩跳过 ⇒ **语义精炼对读步观察完全失效** ⇒ 那一步只能退回
        完整保留原文，无法由模型去噪 ⇒ 正是本方案要解决的缺口
        （H-41 阶段 3 实测：19 条真回退里 **15 条**是这一条）。
        """
        archive = {"steps": [{
            "action": {},
            "observation": {
                "read": "interactive",
                "body_text": "",
                "interactive_elements": [{"role": "button", "name": "立即播放"}],
            },
        }]}
        specs = refine_reader.iter_observations(archive, semantic=True)
        assert len(specs) == 1
        assert specs[0].body == ""

    def test_语义模式下正文为空但有链接的观察进清单(self):
        archive = {"steps": [{
            "action": {},
            "observation": {
                "read": "links",
                "body_text": "",
                "links": [{"text": "正片", "href": "https://x.test/play"}],
            },
        }]}
        specs = refine_reader.iter_observations(archive, semantic=True)
        assert len(specs) == 1

    def test_语义模式下三块都空的观察不进清单(self):
        """没有候选 ⇒ 不值得发请求（也不该在旁挂里塞一条「失败」）。"""
        archive = {"steps": [{
            "action": {},
            "observation": {
                "url": "https://x.test",
                "read": "interactive",
                "body_text": "",
                "interactive_elements": [],
                "links": [],
            },
        }]}
        assert refine_reader.iter_observations(archive, semantic=True) == []

    def test_语义模式下按渲染层的口径判哪几块可精炼(self):
        """⚠️ **唯一真源**：``read_blocks`` 说了算——``snapshot`` 只渲染正文
        ⇒ 它那些元素**不算候选**（渲染层不会渲染它们 ⇒ 模型选了也白选）。

        两边各判一次 ⇒ 漂了 ⇒ 渲染层逐字核对不过 ⇒ 整条回退。
        """
        archive = {"steps": [{
            "action": {},
            "observation": {
                "read": "snapshot",
                "body_text": "",
                "interactive_elements": [{"role": "button", "name": "立即播放"}],
            },
        }]}
        assert refine_reader.iter_observations(archive, semantic=True) == []

    def test_正文按与渲染层同一份挑法取(self):
        """挑错了就是「按 A 的哈希去查 B 的精炼」——查不到，白跑一趟。"""
        archive = {"steps": [{"action": {},
                              "observation": {"body_preview": "老存档正文"}}]}
        specs = refine_reader.iter_observations(archive)
        assert specs and specs[0].body == "老存档正文"

    def test_保真口径取并集(self):
        """本单元内下一个可见动作 + 下一单元第一个可见动作——两边都要保住。"""
        archive = {
            "steps": [
                {"action": {"tool": "click", "target": {"name": "第一步"}},
                 "observation": {"body_text": "正文一"}},
                {"action": {"tool": "click", "target": {"name": "本单元下一步"}},
                 "observation": {"body_text": "正文二"}},
            ],
            "visits": [{
                "steps": [{
                    "action": {"tool": "click", "target": {"name": "下一单元"}},
                    "observation": {"body_text": "正文三"},
                }],
            }],
        }
        specs = refine_reader.iter_observations(archive)
        assert specs[0].keep == ("本单元下一步", "下一单元")
        assert specs[1].keep == ("下一单元",)

    def test_infrastructure步不占保真名额(self):
        """开合标签页是执行器自己的动作，模型永远不该输出它——
        它也不该占「下一步动作目标」的名额（同 P2 的 ``_observation_keeps``）。"""
        archive = {
            "steps": [
                {"action": {"tool": "click", "target": {"name": "第一步"}},
                 "observation": {"body_text": "正文一"}},
                {"action": {"tool": "new_tab", "origin": "infrastructure",
                            "target": {"name": "会话标签"}},
                 "observation": {"body_text": "正文二"}},
                {"action": {"tool": "click", "target": {"name": "真下一步"}},
                 "observation": {"body_text": "正文三"}},
            ],
        }
        specs = refine_reader.iter_observations(archive)
        # infrastructure 被跳过 ⇒ 目标是它**后面**那个可见动作
        assert specs[0].keep == ("真下一步",)
        assert specs[1].keep == ("真下一步",)
        assert all("会话标签" not in s.keep for s in specs)


class Test规则与地基同源:
    def test_候选行与渲染层用的是同一份规则(self):
        """两份实现漂了不报错——只是「给模型看的候选集」与「渲染时剔掉的集」
        对不上，精炼结果里会多出本该剔掉的行。"""
        body = "首页\n京ICP备12345号\n《让子弹飞》在线观看"
        assert body_lines.candidate_lines(body) == ["《让子弹飞》在线观看"]
        assert body_lines.noise_dropped(body) == 2


class Test预算用尽:
    """``budget:`` 开头的那一类失败——**换预算能好**。

    真实批次踩到过（2026-11-13，62 条里 1 条）：推理模型的**思考与正文
    共用** ``max_tokens``，思考吃光预算 ⇒ ``finish_reason=length`` +
    ``content=null``——**请求成功、正文为空**，看着像「后端坏了」。
    """

    BUDGET_ERR = ("budget:max_tokens 用尽（finish_reason=length，"
                  "content 为空）；调大 TRAJECTORY_LLM_MAX_TOKENS")

    #: 39 行正文（远超 20 字预算 ⇒ 值得发请求），且「1,2」在行号范围内
    #:（**一行**正文会让「1,2」越界——那测的是另一件事）。
    BODY = "\n".join(f"第{i}行内容" for i in range(1, 40))

    def _client(self, *, first_error: str, retry_reply: str | None = "1,2",
                max_tokens: int = 8192):
        class _C:
            def __init__(self) -> None:
                self.calls: list[int | None] = []
                self.cfg = type("Cfg", (), {"model": "fake",
                                            "max_tokens": max_tokens})()
                self.last_usage: dict = {}
                self.last_latency_ms = 1
                self.last_call_error = ""

            def chat(self, system, user, *, max_tokens=None):
                self.calls.append(max_tokens)
                if len(self.calls) == 1:
                    self.last_call_error = first_error
                    return None
                if retry_reply is None:
                    self.last_call_error = first_error
                    return None
                self.last_call_error = ""
                return retry_reply

        return _C()

    def test_预算用尽会换大预算重试一次(self):
        client = self._client(first_error=self.BUDGET_ERR)
        out = refine_refiner.refine_body(client, self.BODY, limit=20)
        assert out.source == "llm"
        assert len(client.calls) == 2
        assert client.calls[0] is None, "第一次走客户端自己的配置预算"
        assert client.calls[1] == refine_refiner.RECOMMENDED_MAX_TOKENS, (
            "重试必须换大预算——重发同一个预算结果一样"
        )

    def test_重试预算从配置推而不是写死(self):
        """配置 16384 ⇒ 重试 32768。写死一个数必然在某个后端上不够。"""
        client = self._client(first_error=self.BUDGET_ERR, max_tokens=16384)
        refine_refiner.refine_body(client, self.BODY, limit=20)
        assert client.calls[1] == 32768

    def test_两次调用的账要合并(self):
        """重试是**两次真实调用**——只记第二次就把第一次藏起来了。"""
        client = self._client(first_error=self.BUDGET_ERR)
        out = refine_refiner.refine_body(client, self.BODY, limit=20)
        assert out.call["retried"] is True
        assert out.call["retry_max_tokens"] == (
            refine_refiner.RECOMMENDED_MAX_TOKENS)
        assert out.call["error"] == ""
        assert out.call["latency_ms"] == 2, "两次各 1ms ⇒ 2ms"

    def test_重试也失败就整条作废(self):
        """只重试**一次**：预算一直不够说明这模型话多，再试就是烧钱。"""
        client = self._client(first_error=self.BUDGET_ERR, retry_reply=None)
        out = refine_refiner.refine_body(client, self.BODY, limit=20)
        assert out.source == "failed"
        assert out.lines == ()
        assert "budget:" in out.error
        assert len(client.calls) == 2

    def test_别的失败不重试(self):
        """``http:500`` 是后端过载（客户端内部已经重试过）——换预算没用，
        再发一次只是烧钱。"""
        client = self._client(first_error="http:500")
        out = refine_refiner.refine_body(client, self.BODY, limit=20)
        assert out.source == "failed"
        assert out.error == "http:500"
        assert len(client.calls) == 1, "只有预算用尽才重试"

    def test_客户端不认max_tokens也不崩(self):
        """第三方/假客户端可能不收 ``max_tokens`` ⇒ 这次重试**没发生**，
        账本也**不能**标成「重试过」。"""

        class _NoKw:
            def __init__(self) -> None:
                self.cfg = type("Cfg", (), {"model": "fake",
                                            "max_tokens": 8192})()
                self.last_usage: dict = {}
                self.last_latency_ms = 1
                self.last_call_error = ""

            def chat(self, system, user):        # 不收 max_tokens
                self.last_call_error = Test预算用尽.BUDGET_ERR
                return None

        out = refine_refiner.refine_body(_NoKw(), self.BODY, limit=20)
        assert out.source == "failed"
        assert "budget:" in out.error
        assert not out.call.get("retried"), "没发生的重试不许记账"


class Test流式账本:
    """流式读数进账：**缺键 = 非流式**，那是一个事实，不是缺数据。

    ⚠️ 这几个数回答的问题只有流式能答：「这次调用多久看到第一个字节」
    「两次收包最长隔了多久」——非流式下一次调用是黑盒，失败时只知道
    「600s 到了」。
    """

    def test_帧数不许冒充请求数(self):
        """``chunks`` 在精炼账里说的是**分段请求数**；SSE 帧数只能叫
        ``stream_chunks``。

        撞名过一次：实机跑批时 13281 个 SSE 帧被 CLI 报成
        「13281 次 LLM 请求」（计划只要 33 次）。
        """
        c = _FakeClient()
        c.last_stream_stats = {
            "streamed": True, "ttft_ms": 10, "stream_chunks": 402,
            "max_gap_ms": 30,
        }
        ledger = refine_refiner._call_ledger(c)
        assert ledger["stream_chunks"] == 402
        assert "chunks" not in ledger, (
            "客户端的帧数不许占用精炼层的 ``chunks``（分段请求数）"
        )

    def test_分段账attempts与帧数求和(self):
        """分段路径的合并口径：请求数与帧数**求和**，间隔取最大，
        TTFT 取第一段（第二段的首字不是这次调用多久看到第一个字）。"""
        merged = refine_refiner._merge_many_ledgers(
            [
                {"latency_ms": 100, "error": "", "attempts": 1,
                 "streamed": True, "ttft_ms": 100, "stream_chunks": 50,
                 "max_gap_ms": 30, "usage_in_stream": True},
                {"latency_ms": 200, "error": "", "attempts": 2,
                 "streamed": True, "ttft_ms": 90, "stream_chunks": 70,
                 "max_gap_ms": 60, "usage_in_stream": False},
            ],
            chunks=2, chunks_failed=0,
        )
        assert merged["attempts"] == 3
        assert merged["stream_chunks"] == 120
        assert merged["max_gap_ms"] == 60
        assert merged["ttft_ms"] == 100
        assert merged["chunks"] == 2
        assert merged["usage_in_stream"] is False

    def test_账上记真正发出的请求数(self):
        """``attempts`` = 真正打出去的 HTTP 请求数（含客户端内部重试）。"""
        c = _FakeClient()
        c.last_attempts = 3
        assert refine_refiner._call_ledger(c)["attempts"] == 3
        # 拿不到这个数（第三方假客户端）时不补 0——那是缺数据。
        assert "attempts" not in refine_refiner._call_ledger(_FakeClient())

    def test_合并账attempts相加(self):
        merged = refine_refiner._merge_ledgers(
            {"latency_ms": 1, "error": "", "attempts": 3},
            {"latency_ms": 1, "error": "", "attempts": 2},
            retry_max_tokens=16384,
        )
        assert merged["attempts"] == 5

    def test_非流式不追加键(self):
        ledger = refine_refiner._call_ledger(_FakeClient())
        assert "streamed" not in ledger
        assert "ttft_ms" not in ledger
        assert "chunks" not in ledger

    def test_流式追加读数(self):
        c = _FakeClient()
        c.last_stream_stats = {
            "streamed": True, "ttft_ms": 1240, "stream_chunks": 812,
            "max_gap_ms": 95, "usage_in_stream": True,
        }
        ledger = refine_refiner._call_ledger(c)
        assert ledger["streamed"] is True
        assert ledger["ttft_ms"] == 1240
        assert ledger["stream_chunks"] == 812
        assert ledger["max_gap_ms"] == 95
        assert ledger["usage_in_stream"] is True

    def test_首字没到是None不是0(self):
        """一个字节都没到就失败 ⇒ ``ttft_ms=None``。补 0 会把「没看到」
        说成「首字 0ms」，那是一个假读数。"""
        c = _FakeClient()
        c.last_stream_stats = {
            "streamed": True, "ttft_ms": None, "stream_chunks": 0, "max_gap_ms": 0,
        }
        assert refine_refiner._call_ledger(c)["ttft_ms"] is None

    def test_合并账chunks求和gap取最大ttft取第一次(self):
        first = {
            "latency_ms": 1000, "error": "", "streamed": True,
            "ttft_ms": 300, "stream_chunks": 5, "max_gap_ms": 80,
            "usage_in_stream": True,
        }
        second = {
            "latency_ms": 2000, "error": "", "finish_reason": "stop",
            "streamed": True, "ttft_ms": 900, "stream_chunks": 7,
            "max_gap_ms": 120, "usage_in_stream": False,
        }
        merged = refine_refiner._merge_ledgers(
            first, second, retry_max_tokens=16384,
        )
        assert merged["stream_chunks"] == 12
        assert merged["max_gap_ms"] == 120
        assert merged["ttft_ms"] == 300, (
            "TTFT 只答第一段——重试的「首字」不是这次调用多久看到第一个字"
        )
        assert merged["usage_in_stream"] is False, "以最后一次调用为准"


class Test输出被截断:
    """H-41：``finish_reason="length"`` 且**正文非空**。

    客户端**刻意**不因此作废（散文类调用拿到半截也有用，``chat()``
    的返回行为一字不动），但**选行类调用**不行：编号表只回了一半 ⇒
    剩下的行模型**根本没表态** ⇒ 当成「模型只想要第 1 行」就会
    **静默丢掉**后面所有内容。

    ⇒ 归一成 ``budget:`` 错误 ⇒ 走「换大预算重试一次」那条路。
    """

    BODY = "\n".join(f"第{i}行内容" for i in range(1, 40))

    def _client(self, *, finishes=("length", "stop"), reply="1,2",
                max_tokens: int = 8192):
        class _C:
            def __init__(self) -> None:
                self.calls: list[int | None] = []
                self.cfg = type("Cfg", (), {"model": "fake",
                                            "max_tokens": max_tokens})()
                self.last_usage: dict = {}
                self.last_latency_ms = 1
                self.last_call_error = ""
                self.last_finish_reason = ""
                self._finishes = list(finishes)
                self._reply = reply

            def chat(self, system, user, *, max_tokens=None):
                self.calls.append(max_tokens)
                self.last_call_error = ""
                self.last_finish_reason = (
                    self._finishes.pop(0) if self._finishes else "stop"
                )
                return self._reply

        return _C()

    def test_第一次截断会换大预算重试(self):
        client = self._client(finishes=("length", "stop"))
        out = refine_refiner.refine_body(client, self.BODY, limit=20)
        assert out.source == "llm"
        assert len(client.calls) == 2
        assert client.calls[1] == refine_refiner.RECOMMENDED_MAX_TOKENS

    def test_重试仍截断就整条作废(self):
        """换预算这条路走到头 ⇒ 整条作废 ⇒ 渲染层走完整保留原文。
        **绝不「差不多地」用一半**——半个编号表比没有编号表更糟。"""
        client = self._client(finishes=("length", "length"))
        out = refine_refiner.refine_body(client, self.BODY, limit=20)
        assert out.source == "failed"
        assert out.lines == ()
        assert "budget:" in out.error
        assert len(client.calls) == 2

    def test_账本记下finish_reason(self):
        """账本取**第二次**的 ``finish_reason``（描述最后一次调用）。"""
        client = self._client(finishes=("length", "stop"))
        out = refine_refiner.refine_body(client, self.BODY, limit=20)
        assert out.call["finish_reason"] == "stop"

    def test_已在顶就不重试(self):
        """预算已经到硬顶 ⇒ 换不出更大的 ⇒ 重发同一个预算结果必然一样
        ⇒ **不烧钱**，整条直接作废。"""
        from trajectory_pipeline.llm.client import MAX_OUTPUT_TOKENS

        client = self._client(finishes=("length",), max_tokens=MAX_OUTPUT_TOKENS)
        out = refine_refiner.refine_body(client, self.BODY, limit=20)
        assert out.source == "failed"
        assert "budget:" in out.error
        assert len(client.calls) == 1, "已经在顶 ⇒ 不该再发一次"

    def test_重试预算要封顶(self):
        """抬过某些后端的单请求上限 ⇒ 400 ⇒ 4xx 不重试 ⇒ 一次可恢复的
        失败被变成不可恢复的失败，还会推进熔断计数。"""
        from trajectory_pipeline.llm.client import MAX_OUTPUT_TOKENS

        client = self._client(finishes=("length", "stop"), max_tokens=100000)
        refine_refiner.refine_body(client, self.BODY, limit=20)
        assert client.calls[1] == MAX_OUTPUT_TOKENS


class Test模块边界:
    def test_精炼层不import装配层(self):
        """**方向不能反**：精炼是**上游**的一步（它产出训练语料要用的东西），
        装配层是下游。精炼 import 装配层就把「320 这个数」的权威拖进两层
        ——而那个数在渲染层裁（`observation_view`），精炼层只能**转发**。"""
        pkg = Path(refine_refiner.__file__).parent
        for path in sorted(pkg.glob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    mods = [node.module or ""]
                elif isinstance(node, ast.Import):
                    mods = [a.name for a in node.names]
                else:
                    continue
                for mod in mods:
                    assert "assembler" not in mod, (
                        f"{path.name} import 了 {mod}：方向反了"
                    )

    def test_精炼层不import执行端(self):
        """精炼读 P1 按**文件格式**读，不 import executor——
        执行端改 dataclass 不该让「重建一批精炼」失败。"""
        pkg = Path(refine_refiner.__file__).parent
        for path in sorted(pkg.glob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    mods = [node.module or ""]
                elif isinstance(node, ast.Import):
                    mods = [a.name for a in node.names]
                else:
                    continue
                for mod in mods:
                    assert "executor" not in mod, (
                        f"{path.name} import 了 {mod}：精炼层绑死在执行端版本上"
                    )
