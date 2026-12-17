"""模块 3 的**契约测试**——七不变式。

与 ``tests/unit/`` 的分工：
    unit/         测某个函数在这个输入下返回什么
    contract/     测**任何** Perceptor 实现（含将来的 LLMPerceptor）都必须满足什么

所以这里的夹具是**参数化**的：今天只灌 :class:`RulePerceptor`，
W3 写完 :class:`LLMPerceptor` 后往 ``IMPLEMENTATIONS`` 里加一行，
八条不变式自动对它生效——这是「切实现时 executor 的 git diff 必须为空」
的前提：不变式由测试强制，而不是靠自觉。

七不变式（方案 01 号文档 §3）：
    I1 evidence 可溯源 / I2 confidence∈[0,1] / I3 幂等 / I4 fail-closed
    I5 无副作用 / I6 decision 型题 payload 完整且 ref 可溯源 / I7 answer=True 时 payload 非空
"""

from __future__ import annotations

import copy
import json

import pytest

from trajectory_pipeline.perception import questions
from trajectory_pipeline.perception import llm_perceptor as lp
from trajectory_pipeline.perception.base import (
    Decision,
    InteractiveElement,
    Observation,
    Q,
)
from trajectory_pipeline.perception.rule_perceptor import (
    RulePerceptor,
    classify_trailer,
    is_trailer_only,
    is_trailer_suspect,
)
from trajectory_pipeline.tests.fakes import FakeLLM, llm_perceptor

#: 契约适用的实现。
#:
#: LLM 版接的是**假后端**（``tests/fakes.py``）——契约测试绝不打真网络：
#: 它要的是七不变式**每次都成立**，而真后端会超时、限流、换版本漂输出，
#: 那些都会让门禁变成随机失败。LLM 的语义能力由真实验证负责，
#: 见 ``trajectory_pipeline/perception/probe_llm.py``。
#:
#: 注意 ``functools.partial`` 而不是裸类：契约测试用 ``impl()`` 无参构造，
#: 而 ``LLMPerceptor`` 需要一个 client。
IMPLEMENTATIONS = [
    pytest.param(RulePerceptor, id="rule"),
    pytest.param(lambda: llm_perceptor(), id="llm"),
]

ALL_QUESTIONS = list(questions.REGISTRY)


def obs(**kwargs) -> Observation:
    """构造观察。默认给一个「有内容但无播放控件」的页面。"""
    base = dict(url="https://x.test/", page_title="T", body_text="正文")
    base.update(kwargs)
    return Observation(**base)


def elements(*pairs: tuple[str, str, str]) -> tuple[InteractiveElement, ...]:
    return tuple(InteractiveElement(ref=r, role=t, name=l) for r, t, l in pairs)


# ═══════════════════════════════════════════════════════════════════════
# 注册表本身的契约
# ═══════════════════════════════════════════════════════════════════════


class TestRegistry:
    def test_每道题都绑定了负分支(self):
        """不加这道约束，「我判 false 归哪支」就会散进控制流然后漏掉一支。"""
        for qid, spec in questions.REGISTRY.items():
            assert spec.negative_branch, f"{qid} 未绑定 negative_branch"
            assert spec.id == qid, f"注册表 key 与 Question.id 不一致: {qid}"

    def test_失败分支全集是二十一条(self):
        """2026-10-12 阶段 1：10 → 13（10 旧 − Login墙合并态 + 4 新）。
        2026-10-16 路径 B/C：13 → 20（+ 注册表负分支五支 + 站内搜索
        代码判定两支）。
        ``login_wall_or_blocked`` 已弃用，不进 ``all_branches()``——
        它不再要求有产出，但 ``record()`` 按 ``DEPRECATED_BRANCHES``
        单独放行历史路径（visit.py ② 不传 payload 仍落合并态）。"""
        assert questions.all_branches() == {
            "not_play_site",
            "no_play_control",
            "component_unverified",  # 四道题各一支
            "unreachable_hard",
            "wrong_content",
            "trailer_only",  # 代码判定
            "trailer_suspect",
            "unresolved",  # 兜底
            "player_unverified",  # 判断点④ 判不出来，
            # 但播放页就在眼前
            "subscription_wall",  # 判断点④ 的细分：
            # 有播放页但需付费
            # （2026-10-10 口径裁定）
            # 2026-10-12 阶段 1 的 payload 细分四支：
            "login_required",  # ②：登录后可免费看
            "blocked",  # ②：地区/验证码/反爬
            "broken",  # ②：404；媒体损坏见 media_signal
            "partial_free",  # ④：试看/预告后付费
            # 2026-10-16 路径 B/C 的注册表负分支五支：
            "not_aggregator",  # ①B/⑤ 共用：候选不是聚合站
            "aggregator_no_entries",  # ⑥：聚合站页无正式入口
            "not_article",  # ①C：候选不是文章/社区页
            "article_no_links",  # ⑥C：文章页无引荐外链
            "no_site_search",  # ⑦：站点首页无站内搜索框
            # 2026-10-16 路径 B/C 的站内搜索代码判定两支：
            "site_search_no_results",  # 提交成功但结果页无子候选
            "site_search_routed",  # 路由记账（NON_SAMPLE，不入池）
        }

    def test_未知_id_抛_KeyError(self):
        """返回 None 会让调用方的 `if q is None` 把「拼错 id」当成
        「这题不需要判定」静默跳过——最难查的一类 bug。"""
        with pytest.raises(KeyError):
            questions.get("不存在的题")

    def test_置信阈值在合法区间(self):
        for spec in questions.REGISTRY.values():
            assert 0.0 <= spec.confidence_threshold <= 1.0


# ═══════════════════════════════════════════════════════════════════════
# 七不变式 —— 对所有实现强制
# ═══════════════════════════════════════════════════════════════════════


@pytest.mark.parametrize("impl", IMPLEMENTATIONS)
class TestInvariants:
    def test_i1_evidence_可溯源(self, impl):
        """evidence 必须指向**具体判据**（ref / 数量 / 词表命中），
        而不是「我认为」。空 evidence 或复述答案的一律不合格。"""
        cases = [
            (
                Q.FIND_PLAY_CONTROL,
                obs(interactive_elements=elements(("e1", "a", "播放"))),
            ),
            (
                Q.FIND_PLAY_CONTROL,
                obs(interactive_elements=elements(("e1", "a", "首页"))),
            ),
            (Q.PLAYER_OK, obs(video_tag_count=1)),
            (Q.PLAYER_OK, obs(video_tag_count=0, iframe_count=0)),
        ]
        for qid, o in cases:
            d = impl().decide(qid, o)
            assert d.evidence.strip(), f"{qid} evidence 为空"
            assert len(d.evidence) > 5, f"{qid} evidence 过短，不足以溯源"

    def test_i2_confidence_在零一之间(self, impl):
        for qid in ALL_QUESTIONS:
            for o in (
                obs(),
                obs(interactive_elements=elements(("e1", "a", "播放"))),
                obs(video_tag_count=3, iframe_count=1),
            ):
                c = impl().decide(qid, o).confidence
                assert 0.0 <= c <= 1.0, f"{qid} confidence 越界: {c}"

    def test_i3_幂等(self, impl):
        """同一 (question, obs) 重复判定必须同答案。

        不幂等 = 判分不可复现 = 同一份素材两次评测两个结论。
        """
        cases = [
            (
                Q.FIND_PLAY_CONTROL,
                obs(
                    interactive_elements=elements(
                        ("e1", "a", "预告片"), ("e2", "a", "正片")
                    )
                ),
            ),
            (Q.PLAYER_OK, obs(video_tag_count=2)),
        ]
        for qid, o in cases:
            answers = {impl().decide(qid, o).answer for _ in range(5)}
            assert len(answers) == 1, f"{qid} 不幂等: {answers}"

    def test_i4_能力不可用时_answer_为_none_而非_false(self, impl):
        """**False 是一个结论**，说「这里没有播放控件」；
        None 是「我判不出来」。把二者合并会让负样本池被不确定性污染，
        且这种污染在报表上看不出来（都表现为「判了 false」）。

        注意前提：这里的「不可用」指的是**采集降级**。
        「采集成功 + 页面上确实 0 个交互元素」是**确定性事实**，判 False 合法，
        见下面的 ``test_i4_采集成功时判_false_是合法结论``。
        """
        for qid in ALL_QUESTIONS:
            o = obs(degraded=("browser_interactive_elements", "browser_links"))
            d = impl().decide(qid, o)
            assert d.answer is not False, (
                f"{qid} 在采集降级下判了 False——应 fail-closed 返回 None"
            )

    def test_i4_采集成功时判_false_是合法结论(self, impl):
        """反例护栏：**别把 I4 读成「永不判 False」**。
        采集成功且页面确实没有播放控件时，False 是货真价实的结论，
        强行返回 None 会让负样本池永远空——那不是 fail-closed，是躺平。"""
        d = impl().decide(
            Q.FIND_PLAY_CONTROL,
            obs(
                interactive_elements=elements(("e1", "a", "首页"), ("e2", "a", "登录"))
            ),
        )
        assert d.answer is False
        assert questions.negative_branch_of(Q.FIND_PLAY_CONTROL) == "no_play_control"

    def test_i5_无副作用(self, impl):
        """decide 不得改动传入的 obs（Observation 是 frozen，但内部对象
        仍可能被就地改）。"""
        o = obs(
            interactive_elements=elements(("e1", "a", "播放")),
            links=(),
            video_tag_count=1,
        )
        before = copy.deepcopy(o)
        p = impl()
        for qid in ALL_QUESTIONS:
            p.decide(qid, o)
        assert o == before, f"decide 改动了传入的 Observation（{qid}）"

    def test_i6_decision_型题_payload_完整且_ref_可溯源(self, impl):
        """decision 型题（① ③）必须给出 ref，且该 ref 必须**真的存在于**
        obs 里——否则代码拿着它去 click 会点空或点错。"""
        for qid, spec in questions.REGISTRY.items():
            if spec.answer_type != "decision":
                continue
            o = obs(
                interactive_elements=elements(
                    ("e1", "a", "首页"), ("e7", "button", "立即播放")
                )
            )
            d = impl().decide(qid, o)
            if not d.answer:
                continue
            ref = d.payload.get("ref", "")
            if not ref:
                continue  # trailer_only 场景本就无 ref
            known = {e.ref for e in o.interactive_elements}
            assert ref in known, f"{qid} 回传的 ref={ref!r} 不在观察里（已知 {known}）"

    def test_i7_answer_true_时_payload_非空(self, impl):
        """answer=True 必须带 payload——控制流要靠它行动
        （① 要 url 列表，③ 要 ref，④ 要 media_count）。"""
        for qid in ALL_QUESTIONS:
            o = obs(
                interactive_elements=elements(("e7", "button", "立即播放")),
                video_tag_count=1,
                iframe_count=1,
            )
            d = impl().decide(qid, o)
            if d.answer is True:
                assert dict(d.payload), f"{qid} answer=True 但 payload 为空"

    def test_从不向调用方抛异常(self, impl):
        """契约要求失败一律转 answer=None。上层控制流没有 try/except，
        感知层抛异常会直接把整批运行打断。"""
        p = impl()
        for qid in ALL_QUESTIONS:
            for o in (obs(), obs(body_text=""), obs(video_tag_count=-1)):
                d = p.decide(qid, o)
                assert isinstance(d, Decision)


# ═══════════════════════════════════════════════════════════════════════
# 业务规则：预告片（用户明确的判据）
# ═══════════════════════════════════════════════════════════════════════


class TestTrailerRule:
    """用户业务规则原文：播放按钮或剧集按钮上的文本是「预告片」时，
    说明播放资源不存在。"""

    @pytest.mark.parametrize(
        "label",
        [
            "预告片",
            "预告",
            "抢先看",
            "影视预告",
            "第 1 集 预告片",
            "预告视频",
            "花絮",
            "片花",
            "Trailer",
            "official trailer",
            "TEASER",
            "Preview",
            "先导片",
        ],
    )
    def test_命中(self, label):
        assert is_trailer_only(label) is True

    @pytest.mark.parametrize(
        "label",
        [
            "播放",
            "立即播放",
            "正片",
            "第 3 集",
            "免费观看",
            "在线观看",
            "高清",
            "抢先看正片",
            "预告 · 第 1 季 正片",
            "",
            "登录",
        ],
    )
    def test_未命中(self, label):
        assert is_trailer_only(label) is False

    def test_预告片_误杀边界(self):
        """「预告」二字可能出现在**非预告资源**的按钮上。
        误杀代价高于漏杀：漏杀只是多走一次播放页拿到 component_unverified，
        误杀是把一条正样本标成 trailer_only 直接丢弃。"""
        # 正片旁证优先于预告词——这是第一道防线
        assert is_trailer_only("预告 · 正片") is False
        assert is_trailer_only("抢先看正片") is False

    def test_解说页链接判_suspect_而非_only(self):
        """已知的能力上限：「观看 trailer 解析」这类**解说页链接**，在词表层
        与真正的预告控件无法区分（都是「含 trailer 二字的短文本」）。

        刻意**不堆排除词表**——那只会把一种误判换成另一种。判成 ``suspect``
        交人工兜底（失败分支表的 ``trailer_suspect``），W3 由 LLM 判语义。"""
        assert classify_trailer("观看 trailer 解析") == "suspect"
        assert is_trailer_suspect("观看 trailer 解析") is True
        assert is_trailer_only("观看 trailer 解析") is False

    def test_整体即预告词判_only(self):
        assert classify_trailer("预告片") == "only"
        assert classify_trailer("Trailer") == "only"
        assert classify_trailer("第 1 集 预告片") == "only"  # 修饰词不算实义残留
        assert classify_trailer("预告 · 正片") == "none"

    def test_全预告时返回_trailer_only_而不误杀(self):
        """候选里混着预告和正片时必须选正片——反过来会把好站点误杀。"""
        p = RulePerceptor()
        d = p.decide(
            Q.FIND_PLAY_CONTROL,
            obs(
                interactive_elements=elements(
                    ("e1", "a", "预告片"), ("e2", "a", "第 1 季 正片")
                )
            ),
        )
        assert d.answer is True
        assert d.payload["trailer_only"] is False
        assert d.payload["ref"] == "e2"

    def test_只有预告时标_trailer_only(self):
        p = RulePerceptor()
        d = p.decide(
            Q.FIND_PLAY_CONTROL,
            obs(
                interactive_elements=elements(
                    ("e1", "a", "预告片"), ("e2", "button", "抢先看")
                )
            ),
        )
        assert d.answer is True
        assert d.payload["trailer_only"] is True
        assert d.payload["ref"] == ""  # 无正片控件，代码不该去点预告

    def test_播放历史不算播放控件(self):
        p = RulePerceptor()
        d = p.decide(
            Q.FIND_PLAY_CONTROL,
            obs(
                interactive_elements=elements(
                    ("e1", "a", "播放历史"), ("e2", "a", "观看记录")
                )
            ),
        )
        assert d.answer is False  # 这是真结论：页面确实没有播放入口
        assert questions.negative_branch_of(Q.FIND_PLAY_CONTROL) == "no_play_control"


# ═══════════════════════════════════════════════════════════════════════
# 真实站点回归：2026-10-08 端到端实测出的两个假阳性
# ═══════════════════════════════════════════════════════════════════════


class TestRealSiteRegressions:
    """下面两条都是**真实跑出来的**，不是推演出来的。

    假阳性的危害比假阴性大：它会进 P1 存档、被当成「规则版判对了」，
    之后所有基于这批素材的统计基线都建在错的数上。
    """

    def test_星期四不算剧集控件(self):
        """hao123 首页的「星**期**四」曾被判成剧集项。

        早期版本用单字词表 ``("集","话","期","章","回")``，而这五个字在中文
        日常用语里密度高到毫无区分度（星期 / 期间 / 对话 / 机会）。
        剧集项必须带结构——「第 N 集」或 ``EP01`` / ``S01E02`` 编号形态。"""
        for label in ("星期四", "每日期间", "对话", "机会", "返回首页"):
            p = RulePerceptor()
            d = p.decide(
                Q.FIND_PLAY_CONTROL,
                obs(interactive_elements=elements(("e1", "a", label))),
            )
            assert d.answer is False, f"{label!r} 被误判成播放控件"

    def test_带结构的剧集项仍要命中(self):
        """收紧不是把召回一起砍掉——有编号形态的剧集项仍应命中。
        「全24集」与「全 24 集」两种写法都要过：UI 文案里都常见，
        正则里量词之间写死相邻会在带空格的那一半上直接漏掉。"""
        for label in (
            "第 12 集",
            "第3话",
            "全 24 集",
            "全24集",
            "正片",
            "连载至 30 集",
            "第 1 季 正片",
            "EP05",
            "S01E02",
        ):
            p = RulePerceptor()
            d = p.decide(
                Q.FIND_PLAY_CONTROL,
                obs(interactive_elements=elements(("e1", "a", label))),
            )
            assert d.answer is True, f"{label!r} 未命中播放控件"

    def test_导航站的满屏iframe_不算播放器(self):
        """hao123（纯导航站）实测 ``iframe_count=15``，曾被判成播放页。

        iframe 可以是广告 / 埋点 / 地图 / 天气，**数量与「是不是播放器」无关**。
        真要判得看 src 与尺寸，那是启发式阈值——拿不准的东西不该当判据。"""
        d = RulePerceptor().decide(Q.PLAYER_OK, obs(video_tag_count=0, iframe_count=15))
        assert d.answer is None, "只有 iframe 时判 True 就是把导航站当播放页"
        assert d.payload["iframe_count"] == 15  # 诊断信息仍然留着
        assert d.payload["media_count"] == 0

    def test_有video标签时不判成功(self):
        """**媒体计数不许许诺成功**（2026-10-23 · M-26）。

        规则版原来在 ``video_tag_count >= 1`` 时直接判 ``True``（= 成功）——
        那是**护栏越权**：代码层可以否，不能许。规则版没有 LLM 可让，
        而 ``False`` 更糟（会把「能看但判不出」写成真负样本进池）
        ⇒ 唯一不撒谎的取值是 ``None``（落 ``player_unverified``，
        不进负样本池，在人工复核队列里）。"""
        d = RulePerceptor().decide(Q.PLAYER_OK, obs(video_tag_count=1, iframe_count=15))
        assert d.answer is None
        assert d.fallback_used is True
        assert d.payload["media_count"] == 1

    def test_零个交互元素不判无播放控件(self):
        """实测 iqiyi / ixigua / sohu 三站都是「正文 0 字符 + 元素 0 个」。

        obscura 对空页面返回**哨兵文本** ``No interactive elements on this
        page.``——不是错误，所以 :attr:`Observation.degraded` 抓不到它。
        而视频站的播放按钮几乎必然是 JS 渲染的，采到 0 个元素的绝大多数
        情况是「页面还没渲染完」。把它判成 False，三站全被写成
        ``no_play_control`` 负样本——**采集失败被写成了业务结论**。
        """
        d = RulePerceptor().decide(
            Q.FIND_PLAY_CONTROL, obs(interactive_elements=(), body_text="")
        )
        assert d.answer is None, "0 个元素被当成了「页面确实没有播放控件」"
        assert d.fallback_used is True

    def test_有元素但没命中才是真负样本(self):
        """与上一条互为对照：不能把「判 False」这条路整个封死。
        采到了元素、只是都不像播放控件——那才是货真价实的 no_play_control。"""
        d = RulePerceptor().decide(
            Q.FIND_PLAY_CONTROL,
            obs(
                interactive_elements=elements(("e1", "a", "登录"), ("e2", "a", "注册")),
                body_text="请登录",
            ),
        )
        assert d.answer is False

    def test_页面已有video时不判无播放控件(self):
        """实测 tv.sohu.com：title=「功夫 - 搜狐视频」、``video_tag_count=1``，
        200 个元素没一个命中词表，于是被写成 no_play_control——
        一个**能看**的站点进了负样本池。

        负样本池的全部价值是「这里真的看不了」。页面自带 ``<video>`` 时，
        「没有播放控件」这句话与观察自相矛盾，只能说「按钮没认出来」。"""
        d = RulePerceptor().decide(
            Q.FIND_PLAY_CONTROL,
            obs(
                interactive_elements=elements(
                    ("e1", "a", "首页"), ("e2", "a", "登录"), ("e3", "a", "下载客户端")
                ),
                video_tag_count=1,
            ),
        )
        assert d.answer is None, "有 <video> 的页面被判成「没有播放控件」"
        assert d.fallback_used is True

    def test_没有video时_no_play_control_照旧(self):
        """与上一条互为对照：没有 video 佐证时，真负样本还得能出得来。"""
        d = RulePerceptor().decide(
            Q.FIND_PLAY_CONTROL,
            obs(
                interactive_elements=elements(("e1", "a", "首页"), ("e2", "a", "登录")),
                video_tag_count=0,
            ),
        )
        assert d.answer is False
        assert d.fallback_used is False


# ═══════════════════════════════════════════════════════════════════════
# W1 的能力边界必须显式可见
# ═══════════════════════════════════════════════════════════════════════


class TestW1CapabilityBoundary:
    def test_语义题_fail_closed(self):
        """W1 规则版不具备语义能力，必须返回 None。
        真的判了 True/False 才是 bug——那会造出有代码背书的假信号。"""
        p = RulePerceptor()
        for qid in (Q.SELECT_PLAY_SITES, Q.IS_REACHABLE):
            d = p.decide(qid, obs(body_text="请登录后观看"))
            assert d.answer is None, f"{qid} 在规则版里判了 {d.answer}"
            assert d.fallback_used is True

    def test_播放器无组件时返回_none_而非_false(self):
        """JS/canvas 播放器不产生 <video>——把「没测到」记成「没有」
        会把好站点误杀成 component_unverified 负样本。"""
        d = RulePerceptor().decide(Q.PLAYER_OK, obs(video_tag_count=0, iframe_count=0))
        assert d.answer is None

    def test_存在性判定标了_fallback(self):
        """media_count>0 只是存在性，不是「能播」。这个信号必须可被下游识别，
        否则人工复核会把规则版的正样本当成语义判定结果。

        ⚠️ 2026-10-23（M-26）：规则版现在**不判成功**了（``None``）——
        「有播放组件」只能当**必要条件**，不能当充分条件。"""
        d = RulePerceptor().decide(Q.PLAYER_OK, obs(video_tag_count=1))
        assert d.answer is None
        assert d.fallback_used is True
        assert d.payload["media_count"] == 1

    def test_decision_可_json_序列化(self):
        """P1 存档要求 Decision 直落盘；不可序列化会在写盘时才炸。"""
        p = RulePerceptor()
        d = p.decide(
            Q.FIND_PLAY_CONTROL, obs(interactive_elements=elements(("e1", "a", "播放")))
        )
        json.dumps(
            {"answer": d.answer, "payload": dict(d.payload), "evidence": d.evidence},
            ensure_ascii=False,
        )


class TestTitleLinkSufficiency:
    """① 的**判别力**预检：链接文本里没有片名，就别问模型。

    实测（2026-10-09，bing 搜索页）：``links[].text`` 只有面包屑
    （``qq.com https://v.qq.com › cover``），32 条链接**无一条**含片名；
    片名在 ``body_text`` 里（一份观察含「功夫」16 次）却与 URL 无对应。
    模型在这种输入下答「检索摘要未显示作品标题」是**对输入的准确描述**，
    但它随后按契约 fail-closed 成 ``False``，而 ``not_play_site`` 是
    负样本分支——**错标签就进了池子**，且实测已与同 URL 的成功记录矛盾。

    ``fail-closed`` 的 ``None`` 不入池而 ``False`` 入池，区别不在模型，
    在**有没有能力判**——而 fail-closed 的定义正是「没能力判就返回 ``None``」。
    """

    def _obs_links(self, *texts):
        from trajectory_pipeline.perception.base import LinkItem

        return obs(
            links=tuple(
                LinkItem(t, f"https://s{i}.test/x") for i, t in enumerate(texts)
            )
        )

    def test_链接全无片名时fail_closed(self):
        p = llm_perceptor()
        d = p.decide(
            Q.SELECT_PLAY_SITES,
            self._obs_links(
                "qq.com https://v.qq.com › cover", "iqiyi.com https://www.iqiyi.com"
            ),
        )
        assert d.answer is None, "输入不支持本题时判 False = 往池里写错标签"
        assert not p._client.calls, "预检就该拦住，不该发请求"
        assert "功夫" in d.evidence

    def test_链接含片名时照常问(self):
        """预检不能把 ① 一刀切死——有判别力时它必须还能用。"""
        p = llm_perceptor()
        d = p.decide(
            Q.SELECT_PLAY_SITES, self._obs_links("功夫 (普通话版)_高清完整版_腾讯视频")
        )
        assert d.answer is True
        assert p._client.calls, "有判别力时不该被预检拦住"

    def test_有片名与没片名混存时照常问(self):
        """只要有一条能对上就够了——引擎结果里常混着导航链接。"""
        p = llm_perceptor()
        d = p.decide(
            Q.SELECT_PLAY_SITES, self._obs_links("Privacy and Cookies", "功夫 在线观看")
        )
        assert d.answer is True
        assert p._client.calls

    def test_没绑片名时不问(self):
        """没目标片名就无从匹配——这不是「判为否」，是问错了题。"""
        p = llm_perceptor(title="")
        d = p.decide(Q.SELECT_PLAY_SITES, self._obs_links("随便什么"))
        assert d.answer is None
        assert not p._client.calls
        assert "片名" in d.evidence

    def test_预检只对第一题生效(self):
        """②③④ 的判据不是「URL↔片名」，别让这条预检误伤它们。"""
        p = llm_perceptor()
        d = p.decide(Q.IS_REACHABLE, self._obs_links("没有任何片名"))
        assert d.answer is not None or p._client.calls


class TestNoHardcodedBudget:
    """生产调用点**不得自带** ``max_tokens``。

    这条不是洁癖，是一个已经踩过的坑：``_ask`` 曾写死 600，而本机后端
    是推理模型——**思考与正文共用同一个预算**，600 全花在思考上，正文
    一个字没吐（``content: null`` + ``finish_reason=length``）。客户端按
    红线不读 ``reasoning_content``，于是每一道题都只表现为一句
    ``shape:ValueError``，症状像「LLM 判不了」，实则预算不够——没人会
    顺着这条线索去改那个数字。

    预算归 :class:`LLMConfig` 管；生产调用点各写各的，就等于把这件事
    又散回每个文件。
    """

    def test_每道题都不带预算(self):
        p = llm_perceptor()
        for qid in ALL_QUESTIONS:
            p.decide(qid, obs(interactive_elements=elements(("e1", "a", "播放"))))
        assert p._client.calls, "没有任何请求，这条测试是空的"
        assert p._client.budgets == [None] * len(p._client.calls)

    def test_预算用尽时原因可行动(self):
        """假后端回「预算用尽」，evidence 里必须能看出该调哪个变量。

        问的是 ``IS_REACHABLE``：``PLAYER_OK`` 在 ``video_tag_count>0`` 时
        **原来**走代码事实短路、压根不发请求（那条短路 2026-10-23 · M-26
        已删——媒体计数不许许诺成功），现在两题都会发请求，但这条测的是
        「预算用尽时原因可行动」，用 ``IS_REACHABLE`` 更直接。
        """
        p = llm_perceptor(budget_exhausted=True)
        d = p.decide(Q.IS_REACHABLE, obs())
        assert p._client.calls, "没有发出请求，这条测试是空的"
        assert d.answer is None
        assert "TRAJECTORY_LLM_MAX_TOKENS" in d.evidence


class TestNullIsNotMalformed:
    """提示词要求「证据不足时 answer 给 null」——**合规的 null 不是格式错误**。

    两者落到同一个分支（``unresolved``）、采集结果完全一样，但下一步动作
    完全不同：合规 null 说明模型判不出来（补采集 / 换模型 / 调提示词），
    格式坏说明模型想答没答对（调解析容错）。曾经两者都写成一句
    「无法解析为布尔」，于是人工复核一律当成后者去调解析层。
    """

    @pytest.mark.parametrize("qid", [Q.IS_REACHABLE, Q.PLAYER_OK])
    def test_合规null说清是契约(self, qid):
        p = llm_perceptor(answer_null=True)
        d = p.decide(qid, obs(video_tag_count=0))
        assert d.answer is None
        assert "按契约" in d.evidence
        assert "格式偏离" not in d.evidence

    @pytest.mark.parametrize("qid", [Q.IS_REACHABLE, Q.PLAYER_OK])
    def test_缺字段也说清是契约(self, qid):
        p = llm_perceptor(answer_missing=True)
        d = p.decide(qid, obs(video_tag_count=0))
        assert d.answer is None
        assert "按契约" in d.evidence
        assert "格式偏离" not in d.evidence

    @pytest.mark.parametrize("qid", [Q.IS_REACHABLE, Q.PLAYER_OK])
    def test_格式偏离说清是格式(self, qid):
        p = llm_perceptor(answer_garbage="大概是吧")
        d = p.decide(qid, obs(video_tag_count=0))
        assert d.answer is None
        assert "格式偏离" in d.evidence
        assert "按契约" not in d.evidence

    def test_判不出来时保留模型自述(self):
        """模型说「我判不了」时通常仍说得出**为什么**。丢掉它，
        这一站就彻底没有依据了——人工复核只剩一个光秃秃的 null。"""
        p = llm_perceptor(answer_null=True)
        d = p.decide(Q.IS_REACHABLE, obs())
        assert "模型自述" in d.evidence
        assert "页面主体为空" in d.evidence

    def test_格式偏离也保留模型自述(self):
        p = llm_perceptor(answer_garbage="42")
        d = p.decide(Q.PLAYER_OK, obs(video_tag_count=0))
        assert "模型自述" in d.evidence

    def test_判得出来时不受影响(self):
        """这条改动只碰 fail-closed 路径——正常的 True/False 不许被改。"""
        p = llm_perceptor(answers={Q.IS_REACHABLE: True})
        d = p.decide(Q.IS_REACHABLE, obs())
        assert d.answer is True
        assert "LLM 判 True" in d.evidence


class TestZeroElementsBothImplementations:
    """**两个实现必须同一口径**：0 个交互元素时都不判 False。

    实测（2026-10-09 m.ixigua.com/video/6582085495839261192）：正文 100
    字符、元素 0 个，LLM 版判 False、理由「未提供任何可交互控件 ref」，
    于是记成 ``no_play_control`` **负样本**——而页面正文里就写着
    「立即播放」，西瓜视频上有这条片子。

    规则版当时**已经**防住了（``not obs.interactive_elements`` → None），
    只有 LLM 版漏。两版口径不一致的后果不是「LLM 版差」，
    而是「换 ``--perceptor`` 就换一批标签」，而报表上完全看不出来。

    ⚠️ **别拿「有正文」当「渲染完了」的证据**：正文与元素来自两个独立的
    tool，前者成功不代表后者也成功。这条测试就是钉住这个错误的推论。
    """

    @pytest.mark.parametrize("make", IMPLEMENTATIONS)
    def test_有正文但0元素时fail_closed(self, make):
        d = make().decide(
            Q.FIND_PLAY_CONTROL, obs(interactive_elements=(), body_text="立即播放")
        )
        assert d.answer is None, "0 元素被当成了「页面确实没有播放控件」"

    @pytest.mark.parametrize("make", IMPLEMENTATIONS)
    def test_理由要指出正文与元素的矛盾(self, make):
        """证据得让人看出这是采集问题而不是业务判断——
        只写「未找到播放控件」的话，读的人会去调词表，而词表没问题。"""
        d = make().decide(
            Q.FIND_PLAY_CONTROL, obs(interactive_elements=(), body_text="立即播放")
        )
        assert "0 个交互元素" in d.evidence

    @pytest.mark.parametrize("make", IMPLEMENTATIONS)
    def test_采到元素时照旧能判(self, make):
        """反例护栏：守卫不是封死这条分支。采到了元素、只是没命中，
        那才是货真价实的 no_play_control。"""
        d = make().decide(
            Q.FIND_PLAY_CONTROL,
            obs(interactive_elements=elements(("e1", "a", "登录")), body_text="请登录"),
        )
        assert d.answer is False


class TestSufficiencyRunsBeforeTheModel:
    """预检必须**在请求发出之前**——否则它只是给结论换了个说法。"""

    def test_0元素时不发请求(self):
        fake = FakeLLM()
        lp.LLMPerceptor(fake).decide(
            Q.FIND_PLAY_CONTROL, obs(interactive_elements=(), body_text="立即播放")
        )
        assert fake.calls == [], "0 元素还去问模型，等于花钱买一个猜"
