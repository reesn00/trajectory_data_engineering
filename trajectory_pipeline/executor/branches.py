"""失败分支账本——**负样本池的唯一入池口**。

为什么单开一个模块：控制流里有十几条 ``rec(negative, "xxx")``，而「负样本池
少一支」是**静默失效**——报表上分部数字都在，就是有一支永远是 0，
没人知道是那支不产出还是那支没接。所以这里做两件事：

1. **入池时校验**：分支名不在注册表的 20 条之内 → 抛错，不落盘。
   新增分支忘了同步 ``perception/questions.py`` 会当场炸，而不是攒一批脏数据。
   已弃用分支（``questions.DEPRECATED_BRANCHES``）**单独放行**——历史路径
   仍可能产出合并态 ``login_wall_or_blocked``，不能把旧调用点当场炸掉。
2. **入池时必带证据**：``Decision.evidence`` 是负样本的**唯一**解释。
   一条没有 evidence 的负样本，在人工复核时无法与「代码 bug 导致的失败」区分，
   等于把排查成本转嫁给标注员。

另外记账四支「不进负样本池」的分支与真负样本**分开统计**（I4 的直接后果）：
``unresolved`` / ``player_unverified`` / ``trailer_suspect`` 都不是「这里看不了」，
混进负样本会污染负样本纯度——它会让负样本纯度这个指标失去意义，
而指标失效是察觉不到的。三支之间也不合并：成因不同，要修的东西就不同，
见 :data:`NON_SAMPLE_BRANCHES` 的说明。第四支 ``site_search_routed``
（2026-10-16 路径 B/C）是另一回事：路由**记账**不是结论，见该常量说明。

第五类在 :data:`COLLECTION_SIDE_BRANCHES`（2026-10-26 · R1）：``blocked``
**有题意但证据强度不成立**——一次反爬拦截对「这站能不能看」零信息，
出负样本池、进人工复核队列。它与上面四支是**两张表**，理由见该常量。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping
from urllib.parse import urlparse

from trajectory_pipeline.perception import questions
from trajectory_pipeline.perception.base import Decision, Observation
# 2026-10-15 INC43：付费墙强弱信号表移到感知层（与 PAYWALL_WORDS 同源），
# 这里反向导入再导出——executor → perception 单向依赖不破，且旧引用
# （``branches.STRONG_PAYWALL_KEYWORDS`` 等）继续解析。
from trajectory_pipeline.perception.rule_perceptor import (
    ACCESS_DEFECT_KINDS,
    PRICE_PATTERN,
    STRONG_PAYWALL_KEYWORDS,
    WEAK_PAYWALL_KEYWORDS,
    access_evidence,
    infer_access_defect,
    login_gate_evidence,
    subscription_wall_evidence,
)
# 2026-10-16 方案 12 阶段 G：``_same_page``（同页守卫的三特征比对）所有权
# 迁入 executor.gatekeeper——它与死循环检测同属「同页/同域机械事实」这一类
# 判定，统一拦截点收在那里。这里反向导入再导出（与上方 INC43 同款迁移
# 姿势）：本模块 ``precondition_failed`` 与 site_search / test_branches 的
# 旧引用继续解析，与 d4_scorer 的同源对照测试不受影响（对照的是行为，
# 不是实现位置）。
from trajectory_pipeline.executor.gatekeeper import Verdict, _same_page  # noqa: F401

#: 分支 → 人读标签。落进 P1 存档，Label Studio 与报表直接用，
#: 不在下游做二次翻译（翻译一次就多一次走样的机会）。
#:
#: 2026-10-12 阶段 1：登录墙合并态拆为 ``login_required`` / ``blocked``
#: （+ ``broken`` 承接 404）。原 ``login_wall_or_blocked`` **保留但弃用**
#: ——历史存档要展示，故不删；新代码路径不再主动产出它。全部合法值
#: （13 活跃 + 1 deprecated + success）= 15 类。**⚠️ 这是 2026-10-12 的
#: 历史口径**——当前口径见下一条（2026-10-26 回填，别按这行数）。
#:
#: 2026-10-16 路径 B/C：+7 支发现链分支（聚合站两支、文章链两支、
#: 站内搜索三支），活跃 13 → 20，全部合法值 = 22 类。
BRANCH_LABELS: Mapping[str, str] = {
    "not_play_site": "不是播放站点",
    # ⚠️ **这一支的口径在 2026-10-27 收窄过**（M-44 裁定，owner）：
    # 现在**只**收「**机器码证明**站点本身不可达」的失败——DNS 解析
    # 不出来 / 连接被拒（判据见 ``executor/browser/nav_failure.py``，
    # 码表建在实测原文上）。
    # 「超时 / 打断 / 建页失败 / 会话失效 / 快照失败」这些
    # 「**这次没打开**」的形态**降** ``unresolved``（**不进池**）——
    # 它们证明不了站点不可达，而池里那条断言是「**这里真的看不了**」。
    # ⇒ 标签文本跟着改：**「超时」已经不属于这一支了**。
    # ⚠️ **历史存档与黄金集里那 41 行仍带旧文本**——**不回填**
    # （新旧两代口径不可直接比，见 ``executor/branch_eras.py`` 的 e6）。
    "unreachable_hard": "站点不可达（DNS 解析失败 / 连接被拒）",
    "login_wall_or_blocked": "登录墙 / 验证码 / 地区限制（deprecated：已拆分为细分）",
    "no_play_control": "页面上没有播放控件",
    "wrong_content": "播放页内容为目标影片的解说、影评或剪辑",
    "trailer_only": "只有预告片，播放资源不存在",
    "trailer_suspect": "疑似预告（词表判不准，待人工）",
    "component_unverified": "点开后没有可验证的播放组件",
    "player_unverified": "有播放组件，但确认不了能不能用",
    "subscription_wall": "Subscription-based playback（有播放页，但需订阅/付费）",
    "unresolved": "感知层未给出结论（fail-closed）",
    "login_required": "登录后可免费观看（agent 无登录态）",
    "blocked": "地区限制 / 验证码 / 反爬环境阻断",
    "broken": "内容损坏（404 / 媒体不可解码 / duration=0）",
    "partial_free": "有免费部分（试看/预告），完整内容需付费",
    # ── 路径 B/C 发现链（2026-10-16）────────────────────────────
    # 前两支是聚合站链（①B 选站 + ⑤ 确认 / ⑥ 选入口），中间两支是
    # 文章链（①C 选文 / ⑥C 选外链），后三支是站内搜索链。
    "not_aggregator": "候选不是影视聚合站 / 导航站",
    "aggregator_no_entries": "聚合站页面上没有正式影视站入口",
    "not_article": "候选不是文章 / 社区讨论页",
    "article_no_links": "文章页没有可引荐的影视站外链",
    "no_site_search": "首页型候选没有站内搜索框",
    "site_search_no_results": "站内搜索未产出任何子候选",
    "site_search_routed": "首页经站内搜索派发子候选（路由记账，非结论）",
}


def branch_label_of(branch: str | None) -> str:
    """分支 → **人读标签**。``None``（判成功）→ 「成功」。

    ⚠️ **凡是改 ``branch`` 的地方都必须同时改 ``branch_label``**——
    标签是分支的**中文名**，两者必须同源。改一个不改另一个 ⇒ 记录
    自相矛盾（「分支是未判定、标签却写着「付费墙」」），而下游取的是
    **行内**的 ``branch_label``
    （:func:`evaluation.golden.builder._code_block` →
    :func:`evaluation.golden_ls.exporter` 的标签文本）⇒ 矛盾一路传到
    LS 的人核卡上：**人看到的是「付费墙」，机器读到的分支却是「未判定」**。

    ⇒ 这个函数是**唯一**的取值入口：:mod:`executor.downgrade` 与
    :mod:`executor.relabel` 两个「改分支」的工具都走它，
    :mod:`executor.label_sync` 修历史存量时也走它。
    """
    return BRANCH_LABELS.get(branch or "", "成功")


#: 这些分支**不是**真负样本，是「没判出来」。单独统计，不进负样本池。
#:
#: 三支的成因**互不相同**，混在一支里报表就分不出该修什么：
#:   ``unresolved``         感知层没给出结论（环节①–④，连播放页都没到）
#:   ``player_unverified`` 环节⑦ 判不出来，**但控件点了、播放页就在眼前**
#:                         ——不确定的是「组件能不能用」，是页面证据不足
#:   ``trailer_suspect``    词表判不准，需要语义判断
#:
#: ``site_search_routed``（2026-10-16 路径 B/C）是第四支，成因与上面
#: 三支都不同：它**不是「没判出来」**，站内搜索成功派发了子候选，
#: 后续结论由子候选自己的 visit 记。它记录的是**路由去向**——
#: 「这个首页型候选的处理走了站内搜索这条路」。混进负样本会把
#: 「成功进入处理流程」记成「这里看不了」。
NON_SAMPLE_BRANCHES = frozenset(
    {
        "unresolved",
        "trailer_suspect",
        "player_unverified",
        "site_search_routed",
    }
)

#: 采集侧账：**这次没看到**，不是「这里看不了」。不进负样本池，
#: 但**进人工复核队列**。
#:
#: 为什么单开一张表而不并进 :data:`NON_SAMPLE_BRANCHES`：那张表的语义是
#: 「**无题的兜底分支**」（``test_branches`` 钉死它不能与
#: ``questions.negative_branch`` 相交），而 ``blocked`` 是判断点 ② 的
#: **有题**负分支——它的问题**不是「没题」，是证据强度不成立**：
#: 一次 ``blocked`` 只说明「这一次没进去」。
#:
#: 实测（2026-10-26 · ``research/probes/cf_access_boundary.py``，R0）：
#: 同一 camoufox 指纹、同一天、10 个存档里判过 CF 挑战的目标 × 2 轮 →
#: **12 可进入 / 8 仍被拦**——同一指纹、同一小时内，10 台里有 6 台
#: 当天就进得去。
#: ⇒ 单次拦截**对「这个站能不能看」零信息**，把它写进负样本池等于把
#: 采集能力的上限写成站点性质；更糟的是四周前同一批里 4 条 CF 挑战页
#: 被记成了 ``no_play_control``（挑战页当然没有播放控件）——**理由通顺的
#: 假负样本**，人工也未必看得出。
#:
#: 口径（owner 裁定 2026-10-26 · O-a/O-b）：出负样本池、进复核队列。
#: 设计依据与四条负样本判据见
#: ``docs/设计方案/20-反爬拦截与金标观测面.md`` §3.5 / §5 R1。
#:
#: ⚠️ **``unreachable_hard`` 不在本表，而且**现在**有理由**不在了
#: （2026-10-27 · M-44 裁定）：收窄之后这一支是「**机器码证明**站点
#: 本身不可达」（DNS 解析不出来 / 连接被拒）⇒ 那是**站点侧**的事实，
#: 不是采集侧的事实 ⇒ **就该**当真负样本留在池里。
#: ⚠️ **但存量那一批仍在池里**：它们是**旧口径**判出来的（超时 / 打断
#: / 建页失败都收在这一支）⇒ 出池另走 **Q-23**（owner 已裁定：
#: 「存量另走出池这条路」，本轮只改**新行**）。
#: ⇒ 两件事分开记：**新行**按新口径（留在池里），
#: **存量行**按 Q-23 处理。
#:
#: 消费点：:attr:`SiteOutcome.is_negative_sample`（P1 并池的唯一闸门）、
#: ``integrity._check_archive``（并池核对）、``cli`` 的域通过率报表、
#: ``review_queue``（该进队列）、``relabel.check_target``（不能改成这个目标）。
COLLECTION_SIDE_BRANCHES = frozenset({"blocked"})


#: **出口阶段词表**——控制流在哪一段停下来（没有判断点作答）。
#:
#: 与 ``branch`` 的分工：分支回答「这个站能不能看」，阶段回答「我们走到
#: 哪一步就停了」。``unresolved`` 是这两件事都答不上来的总称，于是诊断
#: 「该不该放弃」时看不出「没找到控件」与「预算耗尽」的区别——这一轴就是
#: 为此加的。
#:
#: ⚠️ 只对**过程级出口**填（预算 / 超时 / 后端 / 契约 / 导航 / 快照 /
#: tab / 拦截 / 降级）。判断点自己作答的记账（``record_from`` 的正常路径、
#: 成功记录）**本来就有** ``question``，不需要这一轴。
EXIT_STAGES: frozenset[str] = frozenset(
    {
        "visit.navigate",            # 进站导航失败
        "visit.snapshot",            # 导航成功但取不到快照
        "visit.tab",                 # 开独立 tab 失败（执行层故障）
        "visit.no_obs",              # agent 报到达但没有可判观察
        # 找播放控件被判「有」却没回传 ref（P0-2，2026-11-24）：契约违规，
        # 动作**没有发出去** ⇒ 记 unresolved 而不是 component_unverified。
        "visit.contract",
        "agent.intercept",           # 进站 / 动作后被 gatekeeper 收口
        "agent.dead_loop",           # 原地打转（同一动作反复不前进）
        "agent.budget",              # 步数 / llm_calls 预算耗尽
        "agent.backend",             # 后端未作答
        "agent.contract",            # 动作指令连续解析失败
        "agent.gave_up",             # 模型自报放弃
        # 定位词来自另一页（P0-1 S5）：接线错误收口。
        # ⚠️ 它**不进** ``agent.*`` 的其余几条：那些是「模型/adapter 的
        # 行为走到头了」，这一条是**执行链把两份页级状态拼错了**。
        "agent.stale_context",
        "player.guard",              # 前置事实核降级
        "site_search.contract",      # 站内搜索调用方拼装错误
        "site_search.fill",          # 填词失败
        "site_search.submit",        # 回车 / 按钮提交失败
        "site_search.snapshot",      # 提交后取不到结果页
        "aggregator.navigate",       # 中间页导航失败
        "aggregator.snapshot",       # 中间页快照失败
        "orchestrator.timeout",      # 站点遍历超时
        "orchestrator.exception",    # 站点遍历异常
        "intermediate.timeout",      # 中间页访问超时
        "intermediate.exception",    # 中间页访问异常
    }
)

#: **出口信号词表**——停下时页面/进度处在什么状态。
#:
#: ``exit_stage`` 说的是**原因**（预算 / 超时 / 导航失败），这一轴说的是
#: **客观进展**：一页上到底有没有可点控件、点完到底换没换页。两者分开才
#: 能回答用户的问题：「是没找到控件、没换页，还是预算耗尽」——预算耗尽
#: 是阶段，控件/换页是信号，一次出口可以同时命中（预算耗尽 + 从没换页）。
EXIT_SIGNALS: frozenset[str] = frozenset(
    {
        "no_interactive",   # 整条轨迹没在页面上看到过可交互控件
        "no_navigation",    # 动过，但 URL 从未变过（没换页）
        "none",             # 有进展 / 进度不构成结论
        "navigation",       # 导航本身失败
        "snapshot",         # 观察取不到
        "tab",              # 独立 tab 开不出来
        "timeout",          # 超时
        "backend",          # 后端没答
        "contract",         # 输出契约 / 动作指令不可解析
        "dead_loop",        # 原地打转
        "intercept",        # 被拦（登录墙 / 付费墙 / 反爬 / 验证码）
        "precondition",     # 前置事实不成立，负标签降级
        "action",           # 动作执行失败（驱动报错，页面未动）
        "exception",        # 未分类异常
        # 定位词来自另一页（P0-1 S5）：我们拿旧页的清单点了新页。
        # ⚠️ **不是站点事实，也不是动作失败**——这一页上有没有那个元素
        # 根本没被问过。它单列，是因为这类接线 bug 的最大危害是「静默」：
        # 折进 ``action`` 就会读成「点了很多次点不动」，一条理由通顺的假负样本。
        "stale_context",
    }
)


class UnknownBranch(KeyError):
    """分支名不在注册表内。控制流写错就当场炸，不静默落盘。"""


@dataclass(frozen=True, slots=True)
class SiteOutcome:
    """一个站点的最终归宿。

    ``branch`` 只在负向时非空；正向成功记 ``branch=None``。

    **三个 URL 字段各管一层，不合并**——这是 rubric v1.1 D-6
    「站点 URL / 播放页 URL」两条必填能履约的前提：

        :attr:`site_url`      候选链接（搜索结果给的地址）。**恒有值**
        :attr:`url`           **结论形成处**的地址。
                              ⚠️ 它的值**取决于控制流走到哪一步**：
                              导航失败时是候选 URL、找控件失败时是
                              ``landed_url``、到播放页时是 ``player_obs.url``。
                              合并成一个字段时，读档的人必须回查控制流
                              才知道它指哪一层。
        :attr:`play_page_url` 播放页地址。**未走到播放页时为空**，
                              此时 D-6 的「播放页 URL」不适用、不扣分。
    """

    url: str
    branch: str | None
    evidence: str
    question: str = ""
    source: str = "rule"
    fallback_used: bool = False
    reached: bool = False  # 是否走到了播放页
    site_url: str = ""
    play_page_url: str = ""

    #: **过程级出口**的三轴留痕（2026-11-23 · fail-closed 出口带上判断点）。
    #:
    #: 分支 ``unresolved`` 把「没找到控件」「没换页」「预算耗尽」「后端
    #: 没答」全收在一支里，诊断时看不出该修哪一处。三轴把它们分开：
    #:
    #: - :attr:`exit_stage`：控制流停在哪一段（:data:`EXIT_STAGES`）；
    #: - :attr:`exit_signal`：停下时的客观进展（:data:`EXIT_SIGNALS`）；
    #: - :attr:`exit_question`：本该回答、但**没走到**的判断点 id。
    #:
    #: ⚠️ ``exit_question`` **不是** ``question``：后者是**真的问过**的
    #: 判断题（有 ``Decision`` 才有值），前者是「计划中的下一题」，只用于
    #: 诊断文本。D-5 的分支↔判断点配对**只认** ``question``——把
    #: ``exit_question`` 填进 ``question`` 会造出「没问过却按问过打分」的
    #: 假 5 分或假低分，污染校准。
    #:
    #: 判断点自己作答的记账（决策型负分支、成功记录）三轴**留空**：
    #: 那条结论已经有 ``question``，不需要「没走到哪道题」。
    exit_stage: str = ""
    exit_signal: str = ""
    exit_question: str = ""
    #: 被前置事实核**降级**前的分支（本该贴的那条负标签）。
    #: 只有 ``[记账降级]`` 那条路径会填；它让读档的人不必再解析
    #: ``evidence`` 文本（旧口径 :func:`branch_eras.guard_downgrades`
    #: 就是靠正则捞的，新档直接读字段）。
    downgraded_from: str = ""

    #: 终局自报的**原文**（agent 模式下 ``done=true`` 那一步的 ``report``）。
    #: ``None`` = 没这份自报：scripted 路径不产它、历史存档没有这个键。
    #:
    #: ⚠️ 与 :attr:`evidence` 的分工：``evidence`` 是**代码整理的**结论叙述
    #: （放弃形态拼过 ``why_shape``、降级形态拼了「本该记 X」），而这里要的是
    #: **模型自己说了什么**。P2 的终局验收判「答复有没有兑现输出契约」时
    #: 必须读这一份——读 ``evidence`` 等于判渲染器（审查 13 号 P1-1）。
    #: 历史报告格式：``reached`` 必填
    #: 布尔、``why`` 必填字符串、链接类任务 ``selected`` 是 ``[{url, why}]``。
    report: Mapping[str, Any] | None = None

    #: 2026-10-12 增量二十：LLM 在 ``page_quotes`` 字段单独回传的"页面
    #: 原文短语"列表（与 ``evidence`` 自述**严格分开**——后者是模型推断）。
    #:
    #: **来源**（按现状）：
    #:
    #: - LLM 版：``LLMPerceptor._is_reachable`` / ``_player_ok`` 把
    #:   ``_quote_list(data)`` 放进 ``Decision.payload["page_quotes"]``；
    #:   :meth:`RunLedger.record` / :meth:`RunLedger.record_from` 在
    #:   落 :class:`SiteOutcome` 时把它**提升**到独立字段，避免被
    #:   payload MappingProxyType 吞掉。
    #: - 规则版：W1 规则版无 LLM 原文短语，**永为空**——但保留字段以让
    #:   落盘 schema 不分 perceptor 类型，人工复核 / 报表 / 重跑都能
    #:   同一份 JSON 看。
    #:
    #: **JSON 形态**：落盘时是 list（与 LLM 的约定一致），反序列化时
    #: 仍为 list。空也写出 ``[]``——读档侧拿不到"未填"和"填了空数组"
    #: 的区别时，行为与现状一致（落空就当空）。
    #:
    #: **元组而非列表**：``SiteOutcome`` 是 ``frozen=True, slots=True``，
    #: 元组不可变，与 dataclass 不变式一致。JSON 序列化时 ``list(...)``。
    page_quotes: tuple[str, ...] = ()

    @property
    def is_negative_sample(self) -> bool:
        """这个结局能不能当「这里真的看不了」入池。

        两段排除，成因不同、处置也不同：

        - ∉ :data:`NON_SAMPLE_BRANCHES` ——「**没判出来**」（无题的兜底分支）；
        - ∉ :data:`COLLECTION_SIDE_BRANCHES` ——「**这次没看到**」
          （有题意，但证据强度不成立：一次拦截不构成站点性质）。

        两者都不进池，但**只有第二类进人工复核队列**——它是可复核的
        现场（存档里有挑战页原文），不是待补代码能力的窟窿。
        """
        if self.branch is None:
            return False
        return (self.branch not in NON_SAMPLE_BRANCHES
                and self.branch not in COLLECTION_SIDE_BRANCHES)

    def to_json(self) -> dict[str, Any]:
        return {
            "url": self.url,
            "site_url": self.site_url,
            "play_page_url": self.play_page_url,
            "branch": self.branch,
            "branch_label": BRANCH_LABELS.get(self.branch or "", "成功"),
            "evidence": self.evidence,
            # 2026-10-12 增量二十：``page_quotes`` 落盘。空时写 ``[]``
            # 而不是省略——读档侧拿不到"未填"和"填了空数组"的区别时，
            # 行为与现状一致；显式空数组让单测断言更直接（不需要
            # ``assert "page_quotes" in j or j["page_quotes"] == []``）。
            "page_quotes": list(self.page_quotes),
            "question": self.question,
            "source": self.source,
            "fallback_used": self.fallback_used,
            "reached_play_page": self.reached,
            "is_negative_sample": self.is_negative_sample,
            # 2026-11-23：过程级出口三轴 + 降级原分支。**空也写出**——
            # 与 ``question`` 同口径：键在、值为空 = 这条结论有判断点
            # （或没有过程级出口），与「老存档压根没这个键」不同物
            # （后者由 P2 的 ``p1_missing_fields`` 区分）。
            "exit_stage": self.exit_stage,
            "exit_signal": self.exit_signal,
            "exit_question": self.exit_question,
            "downgraded_from": self.downgraded_from,
            # 终局自报原文（P1-1）。``None`` 表示**没有这份自报**
            # （scripted 路径 / 历史存档），与「报了但内容为空」不同物。
            # 历史存档没有这个键 ⇒ P2 侧记进 ``p1_missing_fields``。
            "report": dict(self.report) if self.report is not None else None,
        }


@dataclass
class RunLedger:
    """一次运行（一个 task）的分支记账。

    刻意**不做并发安全**：W1 控制流是串行的（每站点一个 tab，顺序遍历）。
    真要并行时再上锁——现在上锁是给不存在的问题写代码。
    """

    task_id: str
    outcomes: list[SiteOutcome] = field(default_factory=list)
    #: 未经感知层判定的站点数（候选来自代码层启发式，不是 LLM 选的）。
    #: 这个数字单独报出来，是为了不让「W1 跑出的候选」被误读成
    #: 「规则版能选出正确站点」——它不能。
    heuristic_candidates: int = 0

    # ── 记一笔 ──────────────────────────────────────────────────────

    def record(
        self,
        url: str,
        branch: str | None,
        evidence: str,
        *,
        decision: Decision | None = None,
        reached: bool = False,
        site_url: str = "",
        play_page_url: str = "",
        # 2026-10-12 增量二十：``page_quotes`` 显式传参时优先用显式值；
        # 否则从 ``decision.payload["page_quotes"]`` 提升（LLM 路径）。
        # 显式空元组 ``()`` 等价于"不要 page_quotes"——绝大多数调用点
        # 走默认 ``()`` 走 Decision 透传。
        page_quotes: tuple[str, ...] | None = None,
        #: 过程级出口留痕（见 :attr:`SiteOutcome.exit_stage`）。判断点
        #: 自己作答的记账不传；只有「没走到判断点」的收口才传。
        exit_stage: str = "",
        exit_signal: str = "",
        exit_question: str = "",
        downgraded_from: str = "",
        report: Mapping[str, Any] | None = None,
    ) -> SiteOutcome:
        """记一个站点结果并返回它。分支名非法时抛 :class:`UnknownBranch`。"""
        if (
            branch is not None
            and branch not in questions.all_branches()
            # 已弃用分支仍在历史路径产出（visit.py ② 不传 payload 时落
            # 合并态 login_wall_or_blocked），**放行**而不是抛错。
            and branch not in questions.DEPRECATED_BRANCHES
        ):
            raise UnknownBranch(
                f"未知失败分支 {branch!r}；注册表 "
                f"{len(questions.all_branches())} 条为 "
                f"{sorted(questions.all_branches())}"
            )
        # 2026-10-12 增量二十：``page_quotes`` 解析——见 :attr:`SiteOutcome.page_quotes`。
        # 三层兜底（显式 > decision.payload > 空），与其它字段（question /
        # source 等）同源路径保持一致。**归一为元组**以贴合 frozen dataclass。
        resolved_quotes = _resolve_page_quotes(page_quotes, decision)
        outcome = SiteOutcome(
            url=url,
            branch=branch,
            evidence=evidence,
            question=decision.question if decision else "",
            source=decision.source if decision else "rule",
            fallback_used=decision.fallback_used if decision else False,
            reached=reached,
            site_url=site_url,
            play_page_url=play_page_url,
            page_quotes=resolved_quotes,
            exit_stage=exit_stage,
            exit_signal=exit_signal,
            exit_question=exit_question,
            downgraded_from=downgraded_from,
            report=dict(report) if report is not None else None,
        )
        self.outcomes.append(outcome)
        return outcome

    def record_from(
        self,
        url: str,
        decision: Decision,
        *,
        reached: bool = False,
        obs: Observation | None = None,
        pre_obs: Observation | None = None,
        site_url: str = "",
        play_page_url: str = "",
        report: Mapping[str, Any] | None = None,
    ) -> SiteOutcome:
        """按 Decision 记账：``answer is None`` → ``unresolved``，
        否则按该题绑定的负分支记。

        这条映射写在 :func:`decision_branch` 里而不是散在控制流，
        是为了让「判 false 归哪支」只有一处定义。

        ## ``obs`` / ``pre_obs`` 存在的理由：负分支的**前置事实**要核
        分支名是**结论的标签**，而每条负分支的定义里都带着一个前置事实
        ——``component_unverified`` 的前提是「**到了播放页**，且播放页上
        没有可验证的播放组件」（2026-10-10 rubric 口径裁定：按决策树
        第四行「播放页无 video/组件 → 排除」理解，不按「有 video 标签
        但播放器未正常加载」）。``pre_obs`` 是点击**前**的站点页观察，
        ``obs`` 是点击后的观察——守卫核的是「点击到底有没有把页面
        带进播放页」。

        ⚠️ 判据刻意**不是** ``video_tag_count``。真实视频站普遍全是
        iframe/JS 播放器，真播放页上 ``video=0`` 是常态——拿它当
        「不在播放页」的信号，会把「到了播放页确实没组件」的合法排除
        一起杀掉。

        实测（2026-10-09 www.mgtvtv.com/tv/32080/）：点击前后两次观察的
        正文与元素数**完全相同**（390 字 / 37 元素 / video=0），说明点击
        根本没把页面带进播放页；模型判 False 的原话是「仍显示影片详情和
        『立即播放』按钮，并非实际播放页」。映射只看「模型说了 False」，
        于是贴上 ``component_unverified``——而它有片、有播放按钮，
        只是我们没点进去。

        负样本池的全部价值是「这里真的看不了」。贴错标签不是噪声小一点，
        是**把可看的站写成看不了的**——而这类样本一旦进池，
        人工也未必再看得出它是错的（理由写得通顺、结论看着专业）。

        所以：**前置事实不成立就降级为 ``unresolved``**，交人工，
        而不是硬贴一条负分支。``obs`` / ``pre_obs`` 为 ``None``
        （调用方没传）一律放行——守卫不反向把老调用方的记账打成
        unresolved，那种「忘了传」的错误由本 docstring 提醒，
        不在守卫里做第二次猜测。

        ⚠️ **环节⑦ 的 ``answer=None`` 不用本方法**，走
        :meth:`record_unresolved_reached`。那里的 ``None`` 说的是
        「组件能不能用」判不出来，与这里的「能不能判」不是一回事。
        """
        if decision.answer is None:
            branch = "unresolved"
        elif decision.answer is True:
            # **成功不是失败分支**（``decision_branch`` 的同一条口径）。
            # 原先这里落到 ``negative_branch_of(question)``，
            # 于是 ``answer=True`` 会把一条成功记成 ``component_unverified``——
            # 而没有测试断言 branch，那条错分支一直没被发现
            # （``test_决策来源透传`` 只断言 source/fallback_used）。
            branch = None
        else:
            # **走 decision_branch 而不是自己推导**——同一道题要能落不同分支
            # （④ 的「点了没组件」与「卡在付费」都由 PLAYER_OK 问出），
            # 两处各推一次的话，payload 里那个标记就只在一半路径上生效。
            # D-5 的映射表与注册表不同源已经吃过一次亏（避坑指南 §1.1）。
            branch = decision_branch(decision)
            reason = precondition_failed(branch, obs, pre_obs, decision)
            if reason:
                return self.record(
                    url,
                    "unresolved",
                    f"{decision.evidence}\n"
                    f"[记账降级] 本该记 {branch}，但{reason}——"
                    f"该分支的前置事实不成立，不贴这条负标签",
                    decision=decision,
                    reached=reached,
                    site_url=site_url,
                    play_page_url=play_page_url,
                    # **不是**「没问过」：decision 在，question 照留（D-5
                    # 仍按它核配对）；降级只说明「贴标签的前置事实不成立」。
                    # 阶段写 ``player.guard`` 是因为今天只有环节⑦ 能触发
                    # 降级（:data:`BRANCH_PRECONDITION` 里的五支都在播放
                    # 判定链上）；换成别的链路时把 stage 从这里改准。
                    exit_stage="player.guard",
                    exit_signal="precondition",
                    downgraded_from=branch,
                    report=report,
                )
        return self.record(
            url,
            branch,
            decision.evidence,
            decision=decision,
            reached=reached,
            site_url=site_url,
            play_page_url=play_page_url,
            report=report,
        )

    def record_unresolved_reached(
        self,
        url: str,
        decision: Decision,
        *,
        site_url: str = "",
        play_page_url: str = "",
        report: Mapping[str, Any] | None = None,
    ) -> SiteOutcome:
        """环节⑦：判不出来**且已站在播放页上**时记账，落 ``player_unverified``。

        为什么必须与 :meth:`record_from` 的 ``unresolved`` 分开：
        两者都不是负样本，但**责任方不同**——

            环节①–④ 的 None   连播放页都没到。不确定的是「能不能到」，
                              是代码能力不足（``unresolved``）
            环节⑦ 的 None     控件点了、快照拿到了、播放页就在眼前，
                              只是判不了能不能播。不确定的是「组件能不能用」，
                              是页面证据不足（``player_unverified``）

        混在一支里的代价是**复核队列失去分工**：队列只收这两支，
        而「请帮我看看这个页面能不能播」与「这个站就是这种情况」是两种待办，
        前者要人补判据，后者要人看页面。

        这条改动的**净影响很小**，别当成大重构：
        ``player_unverified`` 既不是负样本又已在 ``REVIEW_BRANCHES`` 的
        来源支内，所以 ``negative.jsonl`` 变、复核队列条数不变，
        只是标签从「感知层未给出结论」变成更准的描述。

        ⚠️ 本方法**只接受 ``answer=None``**。传了 True/False 进来会记错分支，
        所以当场抛——这是内部调用点，调用方拼错应该炸，
        而不是安静地产生一条错误标注。
        """
        if decision.answer is not None:
            raise ValueError(
                f"record_unresolved_reached 只接受 answer=None，收到 "
                f"{decision.answer!r}（question={decision.question}）"
            )
        return self.record(
            url,
            "player_unverified",
            decision.evidence,
            decision=decision,
            reached=True,
            site_url=site_url,
            play_page_url=play_page_url,
            report=report,
        )

    # ── 报表 ────────────────────────────────────────────────────────

    @property
    def succeeded(self) -> int:
        return sum(1 for o in self.outcomes if o.branch is None)

    def by_branch(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for o in self.outcomes:
            if o.branch:
                counts[o.branch] = counts.get(o.branch, 0) + 1
        return counts

    def negative_samples(self) -> list[SiteOutcome]:
        return [o for o in self.outcomes if o.is_negative_sample]

    def summary(self) -> dict[str, Any]:
        """覆盖率报表。

        ``missing_branches`` 是给**人**看的：二十条里有哪条这一批一条都没产出。
        它比「各分支数量」更能说明问题——数量为 0 可能只是样本少，
        而 missing 会直接指向「这条路径没接上」。
        已弃用分支（``questions.DEPRECATED_BRANCHES``）**不在** missing 里：
        它不再要求有产出，miss 会说成「没接上」，而那是设计好的。

        ⚠️ **跨批次比较分支分布前先看批次边界**：
        ``player_unverified`` 是 2026-10-09 新增的分支，历史存档里的
        等价情形仍记作 ``unresolved``（不回填，理由见 :mod:`executor.archive`
        「并池是写入时的动作，不是读取时的推导」）。于是边界之前
        ``unresolved`` 高、之后 ``player_unverified`` 高，
        不记批次就会读成「fail-closed 修好了」，而真相只是换了分类。
        """
        counts = self.by_branch()
        seen = {o.branch for o in self.outcomes if o.branch}
        return {
            "task_id": self.task_id,
            "total_sites": len(self.outcomes),
            "succeeded": self.succeeded,
            "negative_samples": len(self.negative_samples()),
            "by_branch": counts,
            "missing_branches": sorted(questions.all_branches() - seen),
            "heuristic_candidates": self.heuristic_candidates,
        }


#: 负分支的**前置事实**：贴这条标签之前，页面状态必须真的满足它的前提。
#:
#: ``component_unverified`` 的前提是「**到了播放页**，且页面上没有可验证的
#: 播放组件」（rubric 决策树第四行，2026-10-10 口径裁定）。点击前后
#: 同一个页面时，前提里「到了播放页」那半句不成立——这次点击没有产生
#: 新证据，结论是「语法通顺、语义空洞」的，而空洞的负标签比没有标签坏得多：
#: 它进了池，看着像一条正经的失败样本，人也未必再看得出它是空的。
#:
#: 值是「不成立时的说明」，用在 :meth:`RunLedger.record_from` 的降级路径里。
#: **没有前置事实的分支不进这张表**——表要短，
#: 长得跟分支表一样长就没人维护了。
BRANCH_PRECONDITION: Mapping[str, str] = {
    "component_unverified": (
        "「播放页上没有可验证的播放组件」说的是**到了播放页**之后没有组件，"
        "而这次点击没有把页面带进播放页，结论没有新证据支撑"
    ),
    "subscription_wall": (
        "「有播放页但需订阅/付费」要求页面**明说**不给钱/不订阅/不换端"
        "就看不了正片（门禁语境：订阅后观看 / 开通会员观看 / "
        "试看 N 分钟后需订阅）——页面上挂着「开通会员」字样**不算**，"
        "那是导航栏广告；纯续费营销也不是（人工复核 2026-10-21："
        "池里 12 条 subscription_wall 没有一条站得住，"
        "成因全是 CTA 裸命中与地区限制）"
    ),
    # 2026-10-12 阶段 1：② 拆分的 login_required / blocked 与 ④ 拆分的
    # partial_free 同样要「确实到了目标页/播放页」，否则导航栏文案会被
    # 当成墙（与 subscription_wall 同款坑，风险 5 明写必须复用同页守卫）。
    "login_required": (
        "「登录后可免费观看」要求页面**明写**「登录之后才能看」这种条件式"
        "语序（门禁语境 ``login_gate_evidence``）——站点页导航栏里孤立的"
        "「请登录」不是登录墙，那是给已登录用户的提示或登录入口按钮。"
        "（2026-11-26 · H-26 缺口②：这条以前只有文案、没有可执行核，"
        "agent 路径上按门禁的裸折算直接贴）"
    ),
    "blocked": (
        "「地区限制/验证码/反爬」同样要求**确实到了目标页**——"
        "站点入口页的弹窗不是环境阻断。这次点击没有产生新证据，"
        "就没有依据贴这条标签"
    ),
    "partial_free": (
        "「有免费部分需付费看完整」要求**媒体信号**成立：页面上有媒体元素、"
        "两次采样的 currentTime **真推进**、且仍低于试看上限"
        "（``media_signal_evidence``，阈值取探针既有常量）——"
        "**纯续费营销 CTA / 会员到期提醒**是付费墙挽留营销，"
        "不是「试看 N 分钟 / 前 N 集免费」形态，那种走 subscription_wall。"
        "（2026-11-26 · H-51：这条以前只有文案、没有可执行核）"
    ),
    # ``broken`` 是**条件式**的，不进同页守卫集合：404 形态无需「到了
    # 播放页」前置（URL 本身就是证据，页面即 404）；媒体损坏形态需要，
    # 但由 ``media_signal`` 暴露给人工复核，不经 ``decision_branch``
    # 自动产出。
    #
    # 2026-11-26 · H-49 邻居项：``broken`` 的**错误页形态**补上了可执行核
    # （:func:`error_page_evidence`，与收口路径 ``terminal_shape_branch``
    # 同一个函数）；**媒体损坏形态仍无可执行核**——那道核在媒体层
    # （:func:`media_probe` / :func:`ffprobe.to_branch`），不在页面文本上。
    "broken": (
        "「内容损坏」分两种：404 形态要求页面**就是**那张错误页"
        "（结构事实：没有可交互元素、没有 video 标签，"
        "``error_page_evidence``）——URL 或正文里提到 404 不算；"
        "媒体不可解码/duration=0 形态由 media_signal 暴露、人工复核核验"
    ),
}


#: **同页守卫覆盖的分支集合**（2026-10-19 增量六十·方案 X 窄化后 = 1 支）。
#:
#: 原守卫集合是 5 支（``component_unverified`` / ``subscription_wall`` /
#: ``login_required`` / ``blocked`` / ``partial_free``）。收窄的根据：
#: ``component_unverified`` 是「已落地播放页但无组件」的兜底，需要
#: 「点击前后是否换页」做**强证据**确认；其余 4 支是「落地即结论」语义，
#: 与「点击前后是否变」**无关**，守卫对它们是过度延伸。
#:
#: ⚠️ **这四条的前置事实核验没有因此消失**——它们各自的判据在
#: :data:`BRANCH_PRECONDITION` 与 :func:`precondition_failed` 里各有一段
#: （``subscription_wall`` 走**门禁语境** ``paywall_evidence``，另外三条走
#: 「确实到了目标页」的落地证据）。收窄的只是**同页**这一条机械判据。
#:
#: **为什么把它提成常量**：这条集合是「分支口径断点」的一部分
#: （2026-10-19），而 :mod:`trajectory_pipeline.executor.branch_eras`
#: 的登记项要跟**代码现状**对账——提成常量后那份对账可以被 contract
#: 测试盯住，而不是靠人记得。
SAME_PAGE_GUARD_BRANCHES: frozenset[str] = frozenset({"component_unverified"})


# 2026-10-13 增量三十二 · D10 偏差修缮：付费墙同页守卫的**强信号旁路**。
#
# ⚠️ **2026-10-21（H-16 修复①）这段旁路已经退役**——本模块原来的
# ``_has_strong_paywall_signal`` **已删除**，因为它**没有调用点**：
# 同页守卫在 2026-10-19 增量六十·方案 X 里已窄化为只覆盖
# ``component_unverified``（见 :func:`precondition_failed` 末段），
# 而 ``subscription_wall`` 的降级改由**门禁语境**判据
# （:func:`~trajectory_pipeline.perception.rule_perceptor.paywall_evidence`）
# 核前置事实——比「强弱关键词组合」严得多（人工复核判强弱组合是**营销**）。
#
# 强弱信号本身**没有退役**：它仍是
# :func:`trajectory_pipeline.executor.gatekeeper.is_paywall` 的判据
# （拦截口径，与「分支前置事实」是两回事），唯一所有者仍在
# :mod:`trajectory_pipeline.perception.rule_perceptor`。
#
# 留这一段是**历史说明**（当初为什么有旁路、为什么退役），不是活代码。



# ``_same_page`` 已迁入 executor/gatekeeper.py（方案 12 阶段 G，
# 见文件头再导出说明）。以下为该迁移前的原 docstring 要点存档：
# rubric D-4 边界规则的可机械形态，与 evaluation.scorers.d4_scorer 的
# 同名判定同源同规则（url / 元素数 / 正文三特征）但不 import，
# 两处漂移由 test_branches 的对照测试钉住。


def _resolve_page_quotes(
    explicit: tuple[str, ...] | None,
    decision: Decision | None,
) -> tuple[str, ...]:
    """page_quotes 三层兜底解析（2026-10-12 增量二十）。
    优先级：显式参数 > decision.payload[page_quotes] > 空元组。
    不做 evidence 反推——那是独立增量，不要污染 P4a 边界。
    """
    if explicit is not None:
        return _coerce_quotes(explicit)
    if decision is not None:
        raw = decision.payload.get("page_quotes") if decision.payload else None
        if raw is not None:
            return _coerce_quotes(raw)
    return ()

def _coerce_quotes(raw: Any) -> tuple[str, ...]:
    """把 page_quotes 的任意可迭代输入归一成 tuple[str, ...]。
    边界：None / 非可迭代 -> ()；元素非字符串 -> 丢掉；空串 -> 丢掉。
    与 LLMPerceptor._quote_list 同款宁少勿错过滤。
    """
    if raw is None:
        return ()
    if isinstance(raw, (list, tuple)):
        return tuple(s for s in (str(x) for x in raw) if s)
    try:
        return tuple(s for s in (str(x) for x in raw) if s)
    except TypeError:
        return ()


_INTERCEPT_BRANCHES = {
    Verdict.LOGIN_WALL: "login_required",
    Verdict.PAYWALL: "subscription_wall",
    Verdict.BLOCKED_CF: "blocked",
    Verdict.CAPTCHA: "blocked",
}
GATEKEEPER_DECIDED_BRANCHES = frozenset(_INTERCEPT_BRANCHES.values())


def guarded_branch(
    verdict: Verdict | None, obs: Observation | None
) -> tuple[str, str, str]:
    branch = _INTERCEPT_BRANCHES.get(verdict, "unresolved")
    if branch == "unresolved":
        return branch, "", ""
    failed = precondition_failed(branch, obs)
    if not failed:
        return branch, "", ""
    return "unresolved", (
        f"[记账降级] 本该记 {branch}，但{failed}——"
        f"该分支的前置事实不成立，不贴这条负标签"
    ), branch


def precondition_failed(
    branch: str | None, obs: Observation | None, pre_obs: Observation | None = None,
    decision: Decision | None = None,
) -> str:
    """这条分支的前置事实成立吗？不成立返回说明串，成立返回空串。

    **两条路径共用这一份核**：scripted 路径走 :meth:`RunLedger.record_from`，
    agent 路径走 :func:`guarded_branch`
    ——各写一份判据必然漂，而漂移的表现是「一处认了、另一处没认」。

    ``obs`` / ``pre_obs`` 为 ``None``（调用方没传）一律放行——**这是有意的**：
    降级逻辑不能反过来把老调用方的记账打成 unresolved，
    而那种「忘了传 obs」的错误由 :meth:`RunLedger.record_from` 的
    形参文档提醒，不在这里做第二次猜测。

    2026-10-13 增量三十二：D10 偏差修缮——``subscription_wall`` 曾有
    一条「LLM 给出强付费墙信号就旁路同页守卫」的通道。该通道在
    **2026-10-19 增量六十·方案 X** 随同页守卫窄化（同守卫集合从 5 条
    缩到 1 条）而**失去拦截对手**，随后在 2026-10-21（H-16 修复①）
    随 ``_has_strong_paywall_signal`` 一并删除——**今天没有这条旁路**。

    2026-10-21（H-16 修复①）新增 ``subscription_wall`` 的**前置事实核验**：
    这条分支的前提是「页面**明说**不给钱/不订阅就看不了正片」，
    而不是一个「页面上有会员字样」。核验用**门禁语境**判据
    （:func:`~trajectory_pipeline.perception.rule_perceptor.subscription_wall_evidence`
    = 判据一 ``paywall_evidence`` ∪ 判据二 ``paywall_price_evidence``）——
    与感知层同源（不另写一份词表：两份判据必然漂，而漂移的表现是
    「一处认了、另一处没认」）。⚠️ 判据一本身仍是**救济路径**与评分器
    的入口，它**不吸收**判据二——两条判据只在这里汇合成一条。
    """
    if obs is None or branch is None:
        return ""
    if not (obs.body_text or "").strip():
        # 「**连正文都没读到**」⇒ 核无从成立，不是核判了不成立（2026-11-26）。
        #
        # 前置事实核的前提是「有一份页面原文可读」。正文为空时每一道判据都
        # 返回空——而「空」同时能读成「这一页确实不是登录墙」与「这一页还
        # 没读到」。不区分这两种空，等于让**采集缺件**被记成本条分支的
        # **否定**：负样本掉出池子，理由却听起来处处在理。
        #
        # 与 ``obs is None`` 的放行同一条口径：**调用方没给证据，核就不下
        # 结论**；「忘了传 obs」的错误由调用点的形参文档盯，不在这里猜。
        # ⚠️ 真正的「空正文页」（站点就返回一张白页）不受影响：它有标题、
        # 有元素或没有——判据读的是整份观察，不是一行正文。
        return ""
    if branch == "subscription_wall":
        # 前置事实：付费墙证据在场。输入源两个都是**页面原文**——
        # 采集到的正文（``obs.body_text``）与模型回传的引文
        # （``payload["page_quotes"]``）；**不是** evidence（那是模型自述）。
        #
        # ⚠️ **认两条判据**（2026-11-04）：``subscription_wall_evidence``
        # = 门禁语境（判据一）+ **订阅价目门禁**（判据二）。
        # 只认判据一时，真付费墙页（youku《功夫》/ fun.tv / mgtv）会因
        # 「没写『订阅后观看』那种措辞」被降级成 ``unresolved`` ⇒ 掉出池子
        # （台账 §M-37 记的副作用）。判据二的口径与实测见
        # :func:`~trajectory_pipeline.perception.rule_perceptor.paywall_price_evidence`。
        quotes = decision.payload.get("page_quotes") if decision else None
        quoted = " ".join(str(q) for q in (quotes or ()))
        hit = (subscription_wall_evidence(obs.body_text or "")
               or subscription_wall_evidence(quoted))
        if not hit:
            return (
                f"页面里没有付费墙门禁证据——"
                f"{BRANCH_PRECONDITION[branch]}"
            )
    if branch in SAME_PAGE_GUARD_BRANCHES:
        if pre_obs is None:
            return ""
        if _same_page(pre_obs, obs):
            return (
                f"点击播放控件前后是同一个页面"
                f"（url={obs.url}，元素数 / 正文也全同）——"
                f"{BRANCH_PRECONDITION[branch]}"
            )
    if branch == "login_required":
        # 前置事实：页面**明写**「登录之后才能看」（门禁语境）。
        #
        # 2026-11-26 · H-26 缺口②：这条以前**只有文案、没有可执行核**
        # ⇒ agent 路径上门禁判「像登录墙」就直接贴标签。判据与拦截侧
        # **同一个函数**（``rule_perceptor.login_gate_evidence``）：
        # 条件式语序 + 排除「已登录用户」提示。
        #
        # ⚠️ **不用 ``login_gate_phrase``**：它只查词表短语的空白容忍版，
        # 「请登录」单独就命中——2026-11-25 实测存量含登录短语的 22 个
        # 正文**全是导航/弹幕孤立词**。
        quotes = decision.payload.get("page_quotes") if decision else None
        quoted = " ".join(str(q) for q in (quotes or ()))
        hit = (login_gate_evidence(obs.body_text or "")
               or login_gate_evidence(quoted))
        if not hit:
            return (
                f"页面里没有登录门语境证据（登录 + 之后/后可/后才能 这类"
                f"条件式语序）——{BRANCH_PRECONDITION[branch]}"
            )
    if branch == "broken":
        # 前置事实：这一页**就是**错误页（结构事实，不是词表）。
        #
        # 2026-11-26 · H-49 邻居项：``broken`` 以前**只有文案、没有可执行核**
        # ——判据其实一直在（:func:`error_page_evidence`，Q-25 甲那批实测
        # 1224 个观察、49 条正文命中 ``not_found`` 全是真错误页、假阳 0），
        # 只是**只挂在收口路径上**（``terminal_shape_branch``），agent 的
        # 门禁折算（``_FALLCLOSED_BRANCH``）与 ② 的 ``not_found`` 折成分支
        # 时走不到它。⇒ 这里补上，两处**同一个函数**。
        #
        # ⚠️ **404 形态的「URL 即证据」半边不在这里核**：``decision_branch``
        # 只在页面正文**已命中** ``not_found`` 形态时才折出 ``broken``；
        # 而「连正文都没读到」的观察在函数入口就放行（那一段的说明见上）
        # ——两件事都不用再判一遍。
        #
        # ⚠️ **归因对象**（「最后一页是不是候选站」）不在这里核：agent 路径
        # 的收口已经在 :func:`terminal_shape_branch` 里按主机比过。scripted
        # 路径的 ``obs`` 就是站内那一页（``RunLedger.record_from`` 的调用方
        # 已把它落在候选站里）。
        if error_page_evidence(obs):
            return ""
        return (
            f"这一页不是错误页（{_error_page_evidence_miss(obs)}）"
            f"——{BRANCH_PRECONDITION[branch]}"
        )
    if branch == "partial_free":
        # 前置事实：**媒体信号**在场（owner 裁定 2026-11-26 · H-51）。
        #
        # ⚠️ **以前这一支完全没有核**：② / ④ 的 ``paywall_type=preview|trial``
        # 是模型看页面文本给的，模型说「试看」就贴 ``partial_free`` 进池。
        # 而试看页与「视频就是短」的页在文本上同形——媒体信号能分开它们。
        #
        # ⚠️ **没采到信号时不判**（与正文为空放行同口径）：``media_sample_*``
        # 都是 ``None`` ⇒ 这一批/这一页没跑媒体采样 ⇒ 核无从成立，
        # 不能读成「不是试看」。真有信号但**不成立** ⇒ 降级 ``unresolved``。
        first = getattr(obs, "media_sample_first", None)
        second = getattr(obs, "media_sample_second", None)
        if first is None and second is None:
            return ""
        if media_signal_evidence(first, second):
            return ""
        why = _media_signal_miss(first, second)
        return f"媒体信号不成立（{why}）——{BRANCH_PRECONDITION[branch]}"
    # 2026-10-19 增量六十·方案 X：同页守卫窄化为只覆盖 component_unverified。
    #
    # 原守卫集合含 5 条分支（component_unverified / subscription_wall /
    # login_required / blocked / partial_free）。其中 component_unverified
    # 是「已落地播放页但无组件」的兜底，需要「点击前后是否换页」做**强证据**
    # 确认；其他 4 条是「落地即结论」语义（subscription_wall 落地到付费墙
    # 页就是付费墙、login_required 落地到登录页就是登录墙、blocked 落地到
    # 404/地区/反爬就是阻断、partial_free 落地到试看页就是试看付费墙），
    # 与「点击前后是否变」**无关**。
    #
    # 实测（跨 4 批 300 行 recollect，46 行同页守卫触发）——100% 都是
    # player 落地页形态（/play/ /movie/ /article/ /title/ /v/ /zy/ /journal/
    # /guocanju/ /y/），没有「列表→详情同页」真降级发生。守卫触发的
    # 全部是误伤：subscription_wall 真付费墙（增量三十二 + INC44 强信号
    # 旁路已修）、login_required 真登录墙、blocked 真阻断、partial_free
    # 真试看——都该按金标分支落池。
    #
    # 风险:`partial_free` 的 nav-bar CTA 形态（增量三十二：mgtv 详情页 +
    # 「开通会员」广告 + LLM 判 False「仍在详情页」）。4 批 300 行核对
    # 0 命中——该形态在黄金集**完全没出现过**，X 改后在当前数据下 0 风险。
    # 防回潮:TestBranchPreconditionNavBar / TestBranchPreconditionSinglePage
    # 单测封回归。
    #
    # 重要:`subscription_wall` 的强付费墙信号旁路**已随守卫缩窄退役**
    # （2026-10-19 增量六十·方案 X 缩窄守卫集合 ⇒ 旁路失去拦截对手；
    # 2026-10-21 H-16 修复① 删除 ``_has_strong_paywall_signal``）。
    # ``subscription_wall`` 今天**不再被同页守卫拦**，它的降级由上面那段
    # **门禁语境**前置事实核验负责。
    return ""


#: ② 的 ``access_control_type`` → 22 分支封闭集里的名字。**唯一一处**。
#:
#: 两条路共用这张表：
#:
#: - :func:`decision_branch`——脚本化 / LLM 感知层那条（模型答②，payload 带细分）；
#: - :func:`terminal_shape_branch`——agent 自报放弃 / 预算耗尽那条
#:   （owner 裁定 2026-10-28 · 台账 **Q-25 甲**：收口前对最后一页正文
#:   跑一次感知层现成判据）。
#:
#: ⚠️ **两张表必然漂，漂起来的表现是「同一页，一个说 404 一个说不可达」**——
#: 而这种不一致在报表上看不出异常（两个都是负分支）。
ACCESS_DEFECT_BRANCH: Mapping[str, str] = MappingProxyType({
    "login": "login_required",
    "region": "blocked",
    "captcha": "blocked",
    "anti_bot": "blocked",
    "not_found": "broken",
    "paywall": "subscription_wall",
})

#: **Q-25 甲护栏（:func:`terminal_shape_branch`）能产出的分支全集**。
#:
#: 推导自两张表，不是手抄的清单：
#: :func:`~trajectory_pipeline.perception.rule_perceptor.infer_access_defect`
#: **只**返回 :data:`~trajectory_pipeline.perception.rule_perceptor.ACCESS_DEFECT_KINDS`
#: 里的四类（**不含** ``login``、**不含** ``paywall``），再经
#: :data:`ACCESS_DEFECT_BRANCH` 折成分支 ⇒ 护栏**只可能**产两支：
#: ``blocked``（region/captcha/anti_bot）与 ``broken``（not_found）。
#:
#: 这张表是**给下游用的**：``evaluation.scorers.d5_scorer`` 要登记
#: 「question 为空的合法组合」（代码层确定性事实核没有判断题可配对）。
#: 真源放在这里——复制一份进评分器就是**两处各写一个产地**，漏登记那一支
#: ⇒ 它在 agent 存档里会被判成「映射外的组合」（真跑 2026-10-28 那批
#: 15 条 ``broken`` 就是这么被门禁拦下的）。
TERMINAL_SHAPE_BRANCHES: frozenset[str] = frozenset(
    ACCESS_DEFECT_BRANCH[k] for k in ACCESS_DEFECT_KINDS
)


def error_page_evidence(obs: Observation | None) -> str:
    """「这一页**就是**那张错误页」的**判据**：成立返回描述，不成立返回空串。

    与 :func:`~trajectory_pipeline.perception.rule_perceptor.login_gate_evidence`
    同款形态——返回**给 evidence 用的描述**不是布尔值：凡是靠它贴分支的
    地方，理由里必须指认判据，否则半年后没人说得清「凭什么算错误页」。

    ⚠️ **为什么需要这道核**：``broken`` **进负样本池**（真负样本）⇒
    判错就是**训练信号被污染**（教「这个站看不了」，其实页面正常）。
    而正文里出现「已下架」「Not Found」这类词的**正常页**并不罕见
    （详情页里别片的角标、页脚的错误码说明）⇒ 光看正文命中不够。

    ⚠️ **判据是结构事实，不是词表，也不是阈值**：错误页**没有任何可交互
    元素**（``elements_total == 0``）也**没有视频载体**
    （``video_tag_count == 0``）；正常内容页实测 28–200 个元素。
    实测（2026-10-28 · 全库 1224 个观察）：正文命中 ``not_found`` 的
    **49 条全部是真错误页**（正文「404 Not Found nginx」「403 Forbidden
    nginx」「Internal Server Error」，正文长 13–21 字），**假阳 0 条**；
    而这 49 条**全部**满足上面两条结构事实 ⇒ 这道核**在当前语料上零代价**，
    它挡的是**将来**那种「正常页里恰好提到 404」的形态。

    ⚠️ **刻意不用正文长度当判据**：长度是阈值，而阈值掩盖不了
    「站点只返回了 6 个字」这件事（见 :func:`decision_branch` 的说明）。

    ⚠️ **两处共用这一份**（2026-11-26 · H-49 邻居项）：本函数
    （:func:`terminal_shape_branch` 的收口路径）与
    :func:`precondition_failed` 的 ``broken`` 支（贴标签路径）。各写一份
    必然漂，而漂移的表现是「一处降级了、另一处照贴」。
    """
    if obs is None:
        return ""
    if obs.degraded:
        return ""
    if obs.elements_total:
        return ""
    if obs.video_tag_count:
        return ""
    return ("错误页结构：没有可交互元素、没有 video 标签"
            "（``elements_total=0`` / ``video_tag_count=0``）")


def _error_page_evidence_miss(obs: Observation) -> str:
    """``error_page_evidence`` 不成立时的**说明**（降级理由用）。

    与判据函数**同源同序**：先 ``degraded``、再 ``elements_total``、
    再 ``video_tag_count``——顺序变了理由就指错前置条件。
    """
    if obs.degraded:
        return f"观察有降级项 {list(obs.degraded)}，正文不是完整页面"
    if obs.elements_total:
        return f"这一页有 {obs.elements_total} 个可交互元素，不是错误页"
    if obs.video_tag_count:
        return f"这一页有 {obs.video_tag_count} 个 video 标签，不是错误页"
    return ""



def _page_is_error_page(obs: Observation) -> tuple[bool, str]:
    """:func:`error_page_evidence` 的 ``(成立, 不成立的说明)`` 形态。

    只为 :func:`terminal_shape_branch` 的既有调用形状保留（它要把
    「为什么不成立」写进依据文本）；判据本体**只在**
    :func:`error_page_evidence` 一处。
    """
    hit = error_page_evidence(obs)
    if hit:
        return True, ""
    return False, _error_page_evidence_miss(obs)


def media_signal_evidence(
    first: Mapping[str, Any] | None,
    second: Mapping[str, Any] | None,
) -> str:
    """``partial_free`` 的**媒体信号判据**：空串 = 信号不成立（不能据此贴标签）。

    owner 裁定（2026-11-26 · H-51）：「``partial_free`` 的核用 ``media_signal``，
    要有执行核」。判据是**探针那一句话**，不是另造一条文本词表：

    - 页面上**有**媒体元素（``media_count > 0``）；
    - 两次采样 ``currentTime`` **真推进**（间隔 :data:`media_probe.PROBE_WAIT_S`，
      阈值 :data:`media_probe.TIMEUPDATE_PROGRESS_THRESHOLD_S`）；
    - ``currentTime`` 仍**低于** :data:`media_probe.PARTIAL_FREE_MAX_CURRENT_TIME_S`
      ——「往前播了，但只播了这么点」就是试看形态；
    - 没有 ``media_error``（那是 ``broken`` 的形态，不是试看）。

    ⚠️ **两帧都要**：「真推进」是**差分**。暂停在 0 秒的页与试看页在单帧上
    完全同形——这就是为什么这条核不是单帧可判的。

    ⚠️ **为什么不是「页面上写着『试看 6 分钟』」**：文本判据是**第三份词表**
    （已有一份 ``PAYWALL_WORDS``、一份 ``PAYWALL_PRICE_*``），而且 ② / ④ 的
    ``paywall_type=preview`` 本来就是模型看文本说的——拿文本再核一遍文本，
    核等于没核。媒体信号是**独立于模型自述的页面事实**。

    ⚠️ **阈值是探针既有常量，不是这里新定的**：这是 owner 裁定「用
    ``media_signal``」的题中之义——判据跟着信号走，阈值只有一个出处。

    Args:
        first: 第一帧 ``MEDIA_PROBE_JS`` 的原始返回。
        second: 第二帧（间隔后）的原始返回；缺（只采到一帧）时按单帧处理
            ⇒ ``timeupdate_progress`` 恒不成立（**没测过 ≠ 没推进**）。
    """
    from trajectory_pipeline.executor.probe.media_probe import (  # noqa: PLC0415
        PARTIAL_FREE_MAX_CURRENT_TIME_S,
        TIMEUPDATE_PROGRESS_THRESHOLD_S,
        signal_from_samples,
    )

    if first is None and second is None:
        return ""
    sig, count = signal_from_samples(first, second)
    if count <= 0:
        return ""
    if sig.media_error is not None and sig.media_error > 0:
        return ""
    if not sig.timeupdate_progress or sig.current_time_sec is None:
        return ""
    if sig.current_time_sec >= PARTIAL_FREE_MAX_CURRENT_TIME_S:
        return ""
    return (
        f"媒体信号：{count} 个媒体元素，currentTime {sig.current_time_sec:.1f}s "
        f"且真推进（阈值 {TIMEUPDATE_PROGRESS_THRESHOLD_S:.2f}s / 试看上限 "
        f"{PARTIAL_FREE_MAX_CURRENT_TIME_S:.0f}s）、无 media_error"
    )


def _media_signal_miss(
    first: Mapping[str, Any] | None,
    second: Mapping[str, Any] | None,
) -> str:
    """:func:`media_signal_evidence` 的「**为什么不成立**」——只给降级文案用。

    ⚠️ 读档的人要分得清「**没有媒体**」「**没播起来**」「**播过去了**」
    「**坏掉了**」——四条成因的处置完全不同（前一条是页面形态问题，后一条
    是 ``broken`` 的活）。写成一句笼统的「信号不成立」等于让人无从下手。
    """
    from trajectory_pipeline.executor.probe.media_probe import (  # noqa: PLC0415
        PARTIAL_FREE_MAX_CURRENT_TIME_S,
        signal_from_samples,
    )

    if first is None and second is None:
        return "没采到媒体帧"
    sig, count = signal_from_samples(first, second)
    if count <= 0:
        return "页面上没有媒体元素"
    if sig.media_error is not None and sig.media_error > 0:
        return f"媒体元素报错（error.code={sig.media_error}），那是 broken 的形态"
    if not sig.timeupdate_progress or sig.current_time_sec is None:
        have = "只有一帧" if second is None else "两帧 currentTime 没推进"
        return f"{have}——媒体没播起来（暂停 / 未加载 / 后端没给流）"
    return (
        f"currentTime 已 {sig.current_time_sec:.1f}s ≥ 试看上限 "
        f"{PARTIAL_FREE_MAX_CURRENT_TIME_S:.0f}s——那是能看，不是试看"
    )


def terminal_shape_branch(
    obs: Observation | None, *, site_url: str = ""
) -> tuple[str, str]:
    """收口前的**终局形态**判据（owner 裁定 2026-10-28 · 台账 **Q-25 甲**）。

    返回 ``(分支, 依据)``；**分支为空串 = 没有机器可判的终局形态**
    ⇒ 调用方落 ``unresolved``（fail-closed：不猜）。

    ⚠️ **只用页面自己的正文**（``obs.body_text``）——agent 的叙述是
    **模型自述**，不是页面证据（感知层词表的注释自己写着：
    「LLM evidence 是『结论+证据』混合，『视频不存在』经常是**模型自述结论
    而非页面文案**」）⇒ 子族②（拿叙述当证据）**不在本判据内**。

    ⚠️ **两道护栏**，一道管「凭什么落这条分支」、一道管「这句话说的是谁」：

    1. **前置事实**（:func:`_page_is_error_page`）——``broken`` 是**进池**的
       分支（真负样本），判错就是**训练信号被污染**；
    2. **归因对象**（``site_url``）——agent 能 ``goto`` **任意 URL** ⇒
       收口时它看着的那一页**可能压根不是候选站**。那一页是 404 不等于
       候选站是 404 ⇒ 主机对不上就落 ``unresolved``。

    ⚠️ **比主机必须拿「解析后的候选站」比，不是拿候选 URL 比**：候选 URL
    常常是搜索引擎的中转链（``www.baidu.com/link?url=<密文>``），而站点
    本身在跳转之后（实测 163/188 条当前代 give-up 的候选主机与落点主机
    不同）⇒ 拿候选 URL 比会把**全部**真阳性判成「归因对象不明」。
    传进来的 ``site_url`` 必须是**落地后的地址**（:attr:`Observation.url`
    就是它）。

    ⚠️ **前置事实不成立就降级**，并把「为什么不成立」写进依据——理由文本是
    审计记录，不能吞掉。
    """
    if obs is None:
        return "", ""
    body = obs.body_text or ""
    if not body.strip():
        return "", ""
    if site_url:
        obs_host = _host_of(obs.url)
        site_host = _host_of(site_url)
        if not obs_host or obs_host != site_host:
            return "", (
                f"最后一页不在候选站内（{obs.url or '（无 URL）'} vs {site_url}）"
                f"⇒ 归因对象不明 ⇒ 落 unresolved"
            )
    kind = infer_access_defect(body)
    if not kind:
        return "", ""
    branch = ACCESS_DEFECT_BRANCH.get(kind, "")
    if not branch:
        return "", ""
    hit = access_evidence(body, kind=kind) or kind
    if branch == "broken":
        ok, why = _page_is_error_page(obs)
        if not ok:
            return "", (
                f"页面正文命中终局形态 {kind}（{hit}），但前置事实不成立"
                f"（{why}）⇒ 落 unresolved"
            )
    return branch, f"页面正文命中终局形态 {kind}（{hit}）⇒ 落 {branch}"


def _host_of(url: str) -> str:
    """URL 的主机名（小写）；解析不了返回空串。"""
    try:
        return (urlparse(url).hostname or "").lower()
    except ValueError:
        return ""


def decision_branch(decision: Decision) -> str:
    """Decision → 分支名。``None`` → ``unresolved``，否则取题绑定的负分支。

    ``answer=True`` 返回空串——成功不是失败分支。

    2026-10-12 阶段 1 起，**payload 细分优先于题绑定**（设计文档 §3.3）：

    - ② ``access_control_type``：``login`` → ``login_required``，
      ``region``/``captcha``/``anti_bot`` → ``blocked``，
      ``not_found`` → ``broken``；
    - ④ ``paywall_type``：``preview``/``trial`` → ``partial_free``，
      其余仍由 ``paywall`` 大类落在 ``subscription_wall``；
    - **payload 均缺失时落 ``unresolved``**（2026-10-21，H-15，owner 裁定
      「只落 unresolved，不新开分支」）——见下面那段说明。

    ⚠️ **② 的兜底为什么不再落合并态**（2026-10-21 增量七十四，H-15）：
    ② 答 False 而 ``access_control_type`` 缺失（模型没给，或 ``page_quotes``
    里没有阻断关键词），**说明的是「我们分不清是哪一种拦截」**，
    **不是「有拦截」**。而旧的兜底把它落进 ``login_wall_or_blocked``
    ——那一支的语义是「登录墙 / 验证码 / 地区限制」，**三个前提一个都没观测到**。
    实测代价（第二轮双跑 B 面）：**10 条**因此被当成真负样本并进池，
    而 LLM 自己的 evidence 写的是「未加载出目标内容」「仅显示加载提示」
    ——**与分支名直接矛盾**；A 面（obscura）对同一批 URL 落的正是
    ``unresolved``。⇒ 那是**分支映射越权**，不是页面事实。
    现场重采（增量七十三）还证伪了「采集层没拿到内容」这个前提：
    那 10 条的页面**今天原样还在**，现场与存档逐字一致。

    ⇒ 正解是**兜底 fail-closed 落 ``unresolved``**（进复核队列、
    **不进负样本池**），**不是调阈值**（阈值改变不了「站点只返回了 6 个字」
    这个事实），**也不是新开分支**（owner 裁定：22 类封闭集不动）。

    ⚠️ **这条改动只碰 ②**：④ 的 ``component_unverified`` **照旧**——
    「点了但没组件」本身就是一条可判的负样本，它有
    :data:`BRANCH_PRECONDITION` 条目、有同页守卫，与 ② 的合并态不同源。
    """
    if decision.answer is True:
        return ""
    if decision.answer is None:
        return "unresolved"
    # ② 的细分（见 questions._BRANCH_QUESTION 注释）：登录后可免费看、
    # 地区/验证码/反爬、404，都与「环境导航失败」（unreachable_hard）分开。
    #
    # ⚠️ **映射表不在这里写死**：② 的这五种细分与
    # :func:`terminal_shape_branch`（agent 收口那条路）**共用**同一张
    # :data:`ACCESS_DEFECT_BRANCH`——两张表分开写必然漂，而漂起来的表现是
    # 「同一页，一个说 404 一个说不可达」，在报表上看不出异常。
    access = decision.payload.get("access_control_type")
    if isinstance(access, str):
        mapped = ACCESS_DEFECT_BRANCH.get(access, "")
        if mapped:
            # ② 的付费墙细分（2026-10-24 方案 19 A 类）：会员视频未登录/未付费时
            # 播放器报错（「发生了错误，请稍后再试」）而页面无显式「开通会员」
            # 门禁短语——LLM 在②把「看不了」的真因归为付费墙时，落订阅墙，
            # 与 login_required（登录后可免费）分开。
            return mapped
    # ④ 的细分（2026-10-12 阶段 1）：paywall_type 标明「有免费部分」时
    # 走 partial_free——试看/预告能看一部分，与整段锁死的订阅墙
    # （subscription_wall）成因不同，训练目标也不同。
    if decision.payload.get("paywall_type") in ("preview", "trial"):
        return "partial_free"
    # 付费墙是 ④ 的细分结论（见 questions.PAY_WALL）。payload 优先于题绑定
    # ——同一个 question 下要能区分「点了没组件」与「卡在付费」，
    # 而两者都由 PLAYER_OK 问出。
    if decision.payload.get("paywall"):
        return questions.PAY_WALL
    fallback = questions.negative_branch_of(decision.question)
    # ② 的合并态（``login_wall_or_blocked``）**不再兜底**——落 unresolved。
    # ⚠️ 判据是「**这一支是已弃用的合并态**」，不是「题是 ②」：
    # 前者是**语义**（合并态的语义是一整类拦截，而这里一个都没观测到），
    # 后者是**位置**（换题名就得重改一遍）。合并态集合见
    # :data:`questions.DEPRECATED_BRANCHES`。
    if fallback in questions.DEPRECATED_BRANCHES:
        return "unresolved"
    return fallback


def validate_observation_for_decision(obs: Observation, question: str) -> str:
    """判定前的观察可用性检查，返回告警原因（空串 = 无问题）。

    **不阻断**，只提示：阻断会把「采集降级」变成硬失败，而降级往往是
    单个 tool 超时，整站作废的代价远大于判个 None。

    多条问题**累积**返回而不是 early-return——降级和截断常常同时发生
    （比如 snapshot 预算被 CSS 吃光，既截断又可能连带影响后续采集），
    只报第一条等于让另半问题消失在存档里。
    """
    issues: list[str] = []
    if obs.degraded:
        issues.append(f"观察有降级项 {list(obs.degraded)}，{question} 可能被迫 None")
    if obs.truncated:
        issues.append(
            f"观察被截断（{obs.raw_len}/{obs.max_chars}），{question} 的判定置信度下降"
        )
    return "；".join(issues)
