"""逐站点遍历——一个候选站点的完整判断链。

这里是**控制流的主体**，但它只做编排：判断全部交给 :class:`Perceptor`，
失败分支全部交给 :class:`RunLedger`。本文件不含任何「什么算播放按钮」
的语义——那种东西一旦漏进来，切 Perceptor 实现时就会连带改这里，
而「切实现时 executor 的 git diff 必须为空」是模块 3 可替换的前提。

三条与直觉相反但都是实测/纪律要求的做法：

1. **点击后必须重新 observe**。不重新 observe 就拿旧观察判播放页，
   等于判的是**站点页**而不是播放页——一个非常常见的静默错误：
   代码明明点了，结论却完全没用到点击的结果。
2. **点击不抛异常**。元素不存在是业务事实（该站没播放控件），
   让它变成异常会把一个正常负样本变成一次运行失败。
3. **重定向不判负**。见 :mod:`.reachability`——那是语言层的题。

## 与 agent 链的分工（2026-10-17 方案 13 §3.7）

站内的那一段是两条链的**唯一**差别：本文件走七段固定序列，
:mod:`.agent_visit` 把「③ 找控件 → ⑤ 点击」换成 :func:`agent_loop`。
其余两段**抽成函数共用，不复制**：

- :func:`enter_site`（① 导航 + ② 观察）：进站是硬事实，两条链对
  「打不开算什么」必须给同一个答案，否则负样本池会混进两种成因的
  ``unreachable_hard``——它们是同一支分支，混了就看不出来；
- :func:`judge_player`（⑦ PLAYER_OK + 记账）：负样本纯度的最后一道
  闸（``component_unverified`` 的前置事实守卫）长在这段里，两条链
  各写一份的话闸只会在一条上生效，而漏掉的那条产出的假负样本
  **理由通顺、看着专业**，人工也未必看得出来。

``visit_site`` 本身**不删不改**——A3 的 fallback 与黄金基线都是它。
"""

from __future__ import annotations

from collections.abc import MutableMapping
from dataclasses import dataclass, field
from typing import Any, Mapping
from urllib.parse import urlparse

from trajectory_pipeline.executor import actions, task_events
from trajectory_pipeline.executor.actions import StepLog
from trajectory_pipeline.executor.browser.page_driver import (
    DriverError,
    DriverSessionError,
    PageContext,
    PageDriver,
)
from trajectory_pipeline.executor.branches import RunLedger
from trajectory_pipeline.executor.playback_assessment import assess_playback, requested_scope
from trajectory_pipeline.executor.steps import reachability, site_search as site_search_mod
from trajectory_pipeline.executor.steps.search import Candidate
# 2026-10-26（R1）：反爬/验证码页的机械识别。它必须跑在**任何语义判断
# 之前**——见 :func:`challenge_blocked`。
from trajectory_pipeline.executor.gatekeeper import detect_block
from trajectory_pipeline.perception.base import Observation, Perceptor, Q


@dataclass
class VisitResult:
    """一次站点遍历的结果。"""

    candidate: Candidate
    landed_url: str = ""
    site_obs: Observation | None = None
    player_obs: Observation | None = None
    success: bool = False
    notes: list[str] | None = None
    #: 动作流。P2 六件套第 ④⑤ 件的唯一数据源，语义见
    #: :mod:`trajectory_pipeline.executor.actions`。**不参与任何判定**——
    #: 本文件对「点了什么」的行动仍只看 ``control.payload['ref']``，
    #: 动作流是**记录**，不是控制输入（两者一旦耦合，改记录方式就改控制流）。
    steps: StepLog = field(default_factory=StepLog)
    #: **本站点单元的终局反思**（INC46）。与 ``steps`` 平级，
    #: 与 :attr:`~trajectory_pipeline.executor.orchestrator.RunRecord.reflection`
    #: 同款：LLM 产物，不进 ``outcomes``（那是采集事实层）。
    #: ``None`` = 没生成，与「生成了但内容是空的」不同——三态原样落盘。
    reflection: dict[str, Any] | None = None
    #: **站内搜索的结果**（2026-10-16 路径 B/C）。``None`` = 没走站内
    #: 搜索（direct 路径 / 深层链接候选 / 非首页落地）——与「走了但
    #: 四种归宿之一」是两回事，P1 落盘靠它区分「没启用」与「启用了
    #: 但 fail-closed」。``ROUTED`` 时 ``.selected`` 是派发的子候选，
    #: 由 orchestrator 追加进遍历队列。
    search: site_search_mod.SiteSearchResult | None = None
    #: 非空 = **没有真正遍历这个候选**：落地 host 已达到本次 run 的
    #: 访问上限（``RunConfig.max_per_host``）。它不产生 outcome、不进
    #: ``visits[]``，只记进 ``candidate_filter``——「跳过」不是一条结论。
    skipped_reason: str = ""
    hermes_trace: dict[str, Any] | None = None

    def note(self, text: str) -> None:
        if self.notes is None:
            self.notes = []
        self.notes.append(text)


async def visit_site(
    driver: PageDriver,
    perceptor: Perceptor,
    ledger: RunLedger,
    candidate: Candidate,
    *,
    max_chars: int | None = None,
    allow_site_search: bool = False,
    title: str = "",
    host_counts: MutableMapping[str, int] | None = None,
    max_per_host: int = 0,
) -> VisitResult:
    """遍历一个候选站点，把结果记进 ``ledger``。**本函数不抛异常**。

    任何异常都被折算成分支——包括看起来「不该发生」的类型。
    理由：批处理里一个站点的异常不该中断整批，而异常若穿透出去，
    上层就得写 try/except，而那正是「静默失败」的开始。
    """
    result = VisitResult(candidate=candidate)
    url = candidate.url

    # ── ① ② 进站：与 agent 链共用的那一段（见本文件头部分工说明）──
    site_obs = await enter_site(driver, ledger, result, max_chars=max_chars)
    if site_obs is None:
        return result
    result.skipped_reason = admit_landing_host(
        result, url, host_counts, max_per_host
    )
    if result.skipped_reason:
        return result

    # ── ①.5 反爬/验证码页：**先于任何语义判断**（2026-10-26 R1）──
    #    挑战页上没有 `<video>`、没有播放按钮、没有正文——无论走哪个
    #    判断点，它都会得到一个「看起来很正常」的否定结论
    #    （实测产出过 4 条 ``no_play_control``：CF 挑战页当然没有控件）。
    #    脚本链**没有**通过挑战的手段（agent 链有，见 :mod:`agent_loop`），
    #    所以这里不猜、不重试，按采集侧账记 ``blocked`` 并退出本站。
    if _record_challenge(ledger, result, site_obs, stage="进站"):
        return result

    # ── ③ 判断点 ②：页面是否正常访问（语言层）──────────────────
    #    **None 时不中断，继续往下走。** 这一点是实测逼出来的：
    #    W1 的规则版对 IS_REACHABLE 只会返回 None，若据此中断，
    #    整条链在第一步就断了——5 个真实候选站点全部落 unresolved，
    #    W1 验收要的「负样本池非空」一条都产不出来。
    #
    #    这不违反 fail-closed：**fail-closed 管的是「结论」不是「采集」**。
    #    继续走不等于断言「页面可达」，而是继续收集证据；最终分支仍按
    #    「有没有得到确定性结论」来定——拿不到就是 unresolved，
    #    拿到了（如下面 FIND_PLAY_CONTROL 判 False）就是货真价实的
    #    no_play_control，而「登录墙」与「无播放控件」在人工复核时
    #    本来就可由 evidence 区分。
    reachable = perceptor.decide(Q.IS_REACHABLE, result.site_obs)
    if reachable.answer is False:
        # ⚠️ **必须传 ``obs``**：前置事实核验（``branches.precondition_failed``）
        # 要拿观察里的**页面原文**核「门禁语境」——② 的付费墙救济路径
        # （``payload["paywall"]`` → ``subscription_wall``）也走这里。
        # 不传 obs ⇒ 核验被跳过（守卫的既有约定：调用方没传就放行），
        # 于是「② 判否 + 正文有门禁证据」这条路径的前置事实**从来没被核过**。
        ledger.record_from(result.landed_url, reachable, obs=result.site_obs,
                           site_url=url)
        result.note("IS_REACHABLE=False")
        return result
    if reachable.answer is None:
        result.note("IS_REACHABLE=None（不中断，继续采集）")

    # ── ③.5 首页分叉：站内搜索（路径 B/C，2026-10-16）──────────
    # 首页上的控件是**推荐位内容**，与目标片名无关——直接跑
    # FIND_PLAY_CONTROL 会把「首页推荐位」当播放控件判，产出理由
    # 通顺的假负样本（站里可能有，只是不在首页，§5.14 前置事实
    # 污染）。所以 B/C 路径的首页型候选跳过控件判定，先用站内
    # 搜索把片名定位到深层页面，子候选再走标准 visit 链。
    #
    # 判的是**落地页**（``landed_url``）不是候选 URL：候选是深层
    # 链接但被重定向回首页的形态，页面上看到的就是首页，控件同样
    # 是推荐位——判候选 URL 会漏掉这种。
    #
    # direct 路径不进来：它的首页候选在环节①已被 ``_drop_site_homepages``
    # 记 not_play_site 剔除（「找错站」与「站看不了」分开，见其
    # docstring），双重防线不重叠。
    if allow_site_search and site_search_mod.is_site_homepage(
        result.landed_url
    ):
        result.search = await site_search_mod.site_search(
            driver, perceptor, ledger, result.steps, candidate,
            result.site_obs, title, max_chars=max_chars,
        )
        return result

    # ── ④ 判断点 ③：找播放控件 ──────────────────────────────────
    control = perceptor.decide(Q.FIND_PLAY_CONTROL, result.site_obs)
    suspects = list(control.payload.get("trailer_suspect") or [])
    if suspects:
        # 词表判不准的疑似预告——记 suspect 交人工，不自动判负。
        # 自动判负会把「讲解预告的攻略页」误杀成负样本，
        # 而误杀是不可逆的：样本没了，且没人知道它曾存在。
        #
        # ⚠️ 这个判断**必须独立于 trailer_only**，不能嵌在里面。
        # 感知层在「候选全是预告」时给的是 ``trailer_only = not suspects``——
        # 两者互斥，所以嵌着写的话 ``trailer_suspect`` 这条分支永远走不到，
        # 疑似预告会掉进下面的「answer=True 但无 ref」去记成
        # ``component_unverified``（一条货真价实的负样本）。
        # 实测：这条不可达分支曾让 trailer_suspect 全程 0 次出现。
        ledger.record(
            result.landed_url, "trailer_suspect",
            f"候选控件疑似预告，词表判不准: {suspects}",
            decision=control, site_url=url,
        )
        result.note(f"trailer_suspect: {suspects}")
        return result
    if control.payload.get("trailer_only"):
        ledger.record(
            result.landed_url, "trailer_only",
            control.evidence, decision=control, site_url=url,
        )
        result.note("候选控件全为预告片")
        return result

    ref = str(control.payload.get("ref") or "")
    if control.answer is not True:
        # FIND_PLAY_CONTROL 拿不到确定性结论 → unresolved，负样本到此为止
        ledger.record_from(result.landed_url, control, obs=result.site_obs,
                           site_url=url)
        result.note(f"FIND_PLAY_CONTROL={control.answer}")
        return result
    if not ref:
        # I6 被违反：answer=True 却没有可点的 ref。
        #
        # ⚠️ **记 ``unresolved``，不记 ``component_unverified``**（P0-2，
        # 2026-11-24）。``component_unverified`` 的前置事实是「**到了播放页**
        # 且页面上没有可验证组件」（:data:`branches.BRANCH_PRECONDITION`），
        # 而这条路上**根本没点、没到播放页** ⇒ 前提不成立。
        #
        # 走 ``record`` 会**绕开 ``record_from`` 的前置事实核**，于是直接
        # 贴出一条负标签；而 ``component_unverified`` 在负样本池里 ⇒
        # 模型的契约违规被记成「这个站看不了」⇒ 训练信号被污染，且这类
        # 样本理由通顺、人工也未必看得出。
        #
        # 与另三条兄弟路径同口径（点击失败 :273、点击后快照失败 :290、
        # 开 tab 失败 :239）：**采集缺件 ≠ 业务负样本** ⇒ ``unresolved``
        # 在 ``NON_SAMPLE_BRANCHES`` 里，不进负样本池、进人工复核队列。
        # 证据原样留（``I6`` 那句是要复看的现场），只改分类。
        #
        # ``decision`` 照传：question 仍是 FIND_PLAY_CONTROL（D-5 按它核
        # 配对），降级只说明「贴标签的前置事实不成立」。
        ledger.record(
            result.landed_url, "unresolved",
            f"判定说有播放控件但未回传 ref（违反 I6，未到播放页）: "
            f"{control.evidence}",
            decision=control, site_url=url,
            # ``player.guard`` 不合适（那是环节⑦ 播放判定的降级）；
            # 这里停在「找控件」环节，前置事实是「没点」。
            exit_stage="visit.contract",
            exit_signal="contract",
            downgraded_from="component_unverified",
        )
        result.note("answer=True 但无 ref——契约违规，记 unresolved（不进负样本池）")
        return result

    # ── ⑤ 点击：每站点一个 tab，隔离会话 ─────────────────────────
    # 语义化目标在**点击之前**解析。
    tab = await open_tab(driver, url, result, max_chars=max_chars)
    if tab is None:
        # ⚠️ **开页失败 / 开页后读不到 = 执行层故障**（2026-11-11，all80
        # 事故 P0-2；2026-11-24 P0-1 补第二支）：
        # 退化到当前页会让这一站的观察与动作落在**上一个候选留下的页**上
        # ⇒ 判分是错的。⇒ 中止这一站，记 ``unresolved``
        # （采集缺件 ≠ 业务负样本 ⇒ 不进负样本池，等人看）。
        ledger.record(
            result.landed_url, "unresolved",
            f"开独立 tab 失败（执行层故障，不是站点打不开）: {url}",
            decision=control, site_url=url,
        )
        return result
    tab_id = tab.tab_id
    # ⚠️ **目标必须从新 tab 的观察里解析**（P0-1）：``site_obs`` 的元素表
    # 属于**入口页**，开 tab 之后当前页换了 ⇒ 拿它点会（在 aria 面上）
    # 被判成 stale，或在 ref 面上点到别的元素。
    #
    # ⚠️ 解析不出来也要照实记 ``target=None`` 并继续点——那说明 I6 被违反
    # （ref 溯源不到 interactive_elements），是**要留证的现场**，
    # 而 fail-closed 在这里的表现是「不编一个目标」，不是「不点」。
    target = actions.target_of(ref, tab.obs.interactive_elements)
    if target is None:
        result.note(f"ref={ref} 未在 interactive_elements 中找到（I6 存疑），"
                    f"动作流按 target=None 记录")
    try:
        step_click = result.steps.act(actions.click(target))
        try:
            await driver.click(**actions.target_params(
                tab.obs.element_vocabulary, target, ref=ref))
        except (DriverError, actions.UnaddressableTarget) as exc:
            result.steps.settle(step_click, error=f"点击失败: {exc}")
            # 2026-10-23（M-27）：点击**失败** ⇒ 从未到达播放页 ⇒
            # 「播放页上没有可验证的播放组件」这个结论**没有新证据支撑**
            # ——``component_unverified`` 的前置事实是「**到了播放页**」
            # （见 ``branches.BRANCH_PRECONDITION``）。⇒ 记 ``unresolved``：
            # **采集缺件 ≠ 业务负样本**（它在 ``NON_SAMPLE_BRANCHES`` 里
            # ⇒ **不进负样本池**，在人工复核队列里等人看）。
            # ⚠️ 同页守卫**在这条路上结构性无从触发**——它要点击前后
            # **两份**观察，而点击失败时只有一份（``pre_obs`` 有、``obs`` 没有）。
            # 证据**原样留证**（那是要复看的现场），只改**分类**。
            ledger.record(
                result.landed_url, "unresolved",
                f"点击 ref={ref} 失败: {exc}", decision=control, site_url=url,
            )
            result.note(f"点击失败: {exc}")
            return result

        # ── ⑥ 重新观察：判的是播放页，不是站点页 ────────────────────
        try:
            player_obs = await driver.observe(max_chars=max_chars)
        except DriverError as exc:
            result.steps.settle(step_click, error=f"点击后快照失败: {exc}")
            # 2026-10-23（M-27）：同上一段——**点击成功但快照取不到**，
            # 我们**不知道**那是不是播放页 ⇒ 同样缺「到了播放页」这个前置事实
            # ⇒ 记 ``unresolved``，不记 ``component_unverified``。
            # ⚠️ ``reached=True`` **不动**：点击确实成功了（只是快照没拿到），
            # 「到没到播放页」是另一条语义，不在本条范围内。
            ledger.record(
                result.landed_url, "unresolved",
                f"点击后取不到页面快照: {exc}", decision=control, reached=True,
                site_url=url,
                # play_page_url 留空：点击了但快照取不到，我们**不知道**那是
                # 不是播放页。按 D-6 的口径，「播放页 URL」在没到达播放页时
                # 不适用、不扣分——编一个出来才是把猜测写成事实。
            )
            result.note(f"点击后快照失败: {exc}")
            return result
        result.steps.settle(step_click, player_obs)

        # ── ⑦ 判断点 ④：播放页是否可用 ─────────────────────────────
        # 与 agent 链共用（pre_obs = 点击前的站点页观察，守卫靠「点击前后
        # 是否换页」核它）。
        judge_player(perceptor, ledger, result, player_obs,
                     pre_obs=result.site_obs)
        return result
    finally:
        # ⚠️ **本候选的页必须关**（2026-11-11，all80 事故 P0-2）：
        # 上游 tab 配额 = 100 且**跨 session 全局** ⇒ 每候选开一张不关
        # ⇒ 一条轨迹就吃光整批的配额 ⇒ 第 28 条起整批 429。
        await close_tab(driver, tab_id, result)


def _landing_host(url: str) -> str:
    try:
        return (urlparse(url).hostname or "").lower()
    except ValueError:
        return ""


def admit_landing_host(
    result: VisitResult,
    url: str,
    host_counts: MutableMapping[str, int] | None,
    max_per_host: int,
) -> str:
    """同一落地 host 的访问上限。返回非空 = 应跳过（原因串）。

    必须在 :func:`enter_site` **之后**调用：搜索引擎的密文中转链接在
    进站前拿不到目标 host，host 去重只能落在**落地之后**。
    """
    if host_counts is None or max_per_host <= 0:
        return ""
    host = _landing_host(result.landed_url or url)
    if not host:
        return ""
    seen = host_counts.get(host, 0)
    if seen >= max_per_host:
        return f"同 host 已访问 {seen} 个入口（{host}），本候选跳过"
    host_counts[host] = seen + 1
    return ""


async def enter_site(
    driver: PageDriver,
    ledger: RunLedger,
    result: VisitResult,
    *,
    max_chars: int | None = None,
) -> Observation | None:
    """① 导航 + ② 观察站点页。**进站段，两条执行链共用**。

    返回 ``None`` = 已经记过 ``unreachable_hard``，调用方直接返回即可。

    它落的是「这个 URL 打不打得开」这个**硬事实**，与「页面能不能看」
    （``IS_REACHABLE`` / gatekeeper 拦截）是两件事，谁都不该替谁下结论
    ——所以 agent 链也走这里：站都进不去的候选，没有让模型进来找
    播放控件的道理。

    ⚠️ 记账口径**写在本函数里**而不是留给调用方记：两条链对
    「进站失败算什么」必须给同一个答案，否则负样本池里会混进两种
    成因的 ``unreachable_hard``，而它们是同一支分支，混了看不出来。
    """
    url = result.candidate.url
    reach = await reachability.probe(driver, url)
    step_goto = result.steps.act(actions.goto(url))
    if not reach.reachable:
        # 记「试过且失败」。unreachable_hard 在动作流里若整段消失，
        # 负样本池里那条就会变成一条没有动作的判决，说不清模型该学什么。
        #
        # ⚠️ **只有「真·站点不可达」才记 unreachable_hard**（M-44 裁定，
        # owner 2026-10-27）。这一支的语义是「**这里真的看不了**」，
        # 进的是负样本池 ⇒ 判错就是**训练信号被污染**。而下面这些形态
        # **都只是「这一次没打开」**，证明不了站点不可达：
        #
        # - **执行层会话失效**：坏的是**我们的浏览器**，那个站点
        #   **一次都没被试过**；
        # - **超时**：站点可能只是慢；
        # - **打断**（``is interrupted by another navigation``）：
        #   **重定向确实发生了** ⇒ 站点是通的；
        # - **建页失败**：导航请求**从未发出**。
        #
        # ⇒ 全部降 ``unresolved``（**不进负样本池**）。
        #
        # ⚠️ **两个分支名都写成字面量**（不合成一个变量）：契约测试
        # ``test_questionless_producers`` 靠 AST 静态核「无题记账点的
        # 分支能不能静态确定」——写成变量就得去登记「动态产地」，
        # 而登记表是给「分支来源唯一」的那几处留的，不该拿来兜这一处。
        result.steps.settle(step_goto, error=reach.reason)
        if reach.proven_unreachable:
            ledger.record(
                url, "unreachable_hard", reach.reason, site_url=url,
                exit_stage="visit.navigate",
                exit_signal="navigation",
                exit_question=Q.IS_REACHABLE,
            )
        else:
            ledger.record(
                url, "unresolved", reach.reason, site_url=url,
                exit_stage="visit.navigate",
                exit_signal="navigation",
                exit_question=Q.IS_REACHABLE,
            )
        result.note(f"导航失败: {reach.reason}")
        return None

    try:
        obs = await driver.observe(max_chars=max_chars)
    except DriverError as exc:
        result.steps.settle(step_goto, error=f"快照失败: {exc}")
        # ⚠️ **导航已经成功了** ⇒ 站点**是通的**（哪怕快照没取到）。
        # 记 ``unreachable_hard`` 等于说「这个站打不开」——那是**错的**：
        # 我们**打开过**它。⇒ 记「没判出来」那一支（**不进池**）。
        ledger.record(
            url, "unresolved", f"导航成功但取不到快照: {exc}",
            site_url=url,
            exit_stage="visit.snapshot",
            exit_signal="snapshot",
            exit_question=Q.IS_REACHABLE,
        )
        result.note(f"快照失败: {exc}")
        return None
    result.steps.settle(step_goto, obs)
    result.site_obs = obs

    landing = reachability.check_landing(obs, url)
    result.landed_url = landing.landed_url or url
    if landing.redirected:
        result.note(landing.reason)
    return obs


def judge_player(
    perceptor: Perceptor,
    ledger: RunLedger,
    result: VisitResult,
    player_obs: Observation,
    *,
    pre_obs: Observation | None,
    verified_request: tuple[str, str] | None = None,
    report: Mapping[str, Any] | None = None,
) -> None:
    """⑦ 判断点 ④：播放页是否可用——**并记账**。两条执行链共用。

    ``pre_obs`` 是**进站观察**（点进播放页之前看到的那一页）。agent 链
    也传它，于是**落地即在播放页**的形态（深层链接候选，agent 一步没走
    就报「到了」）在守卫眼里是「没换页」——``PLAYER_OK`` 判 False 时
    会被 :func:`~trajectory_pipeline.executor.branches.precondition_failed`
    降级成 ``unresolved`` 而不是 ``component_unverified``。

    ⚠️ 这是**刻意的保守**，不是漏判：agent 说「到了」是自报，未经
    跨页证实。拿自报的前提去贴负标签，等于把「模型没找到播放页」
    写成「这个站看不了」——负样本池里最贵的一类错。让那批去
    ``unresolved``，人工复核时 transcript 与动作流都还在，丢的是
    一个负样本而不是一条假负样本。

    ``report``（2026-11-25 · P1-1）：agent 那一步的终局自报原文，
    **只透传不读**——它不参与 ``PLAYER_OK`` 的判定（判定读的是
    ``player_obs``，那是 agent 据以决策的那一页）。它落 P1，给 P2 的
    终局验收当「模型的最终回复」读。scripted 链不产它，默认 ``None``。

    ⚠️ ``report`` 只在**到了播放页之后**的记账上带：``reached`` 形态
    才有自报。放弃形态的自报由 ``agent_visit`` 直接记（不走本函数）。
    """
    result.player_obs = player_obs
    # ── ⑦.0 挑战页同样先于语义判断（2026-10-26 R1）──────────────
    #    点击后落到 CF 挑战页时，PLAYER_OK 会判 False 并落到
    #    ``component_unverified``——「到了播放页但没有可验证的播放组件」，
    #    理由通顺、看着专业，而真相是我们根本没看到那个播放页。
    #    agent 链在这一步之前已有 ``gatekeeper.intercept``（每次观察都扫），
    #    这里是**脚本链的唯一一道闸**；两条链共用本函数，加在这里不重复。
    if _record_challenge(ledger, result, player_obs, stage="播放页"):
        return
    player = task_events.decide(perceptor, Q.PLAYER_OK, player_obs)
    play_url = player_obs.url or result.landed_url
    if verified_request is not None:
        title, goal = verified_request
        trace = result.hermes_trace
        assessment = assess_playback(
            trace["evidence"], scope=requested_scope(goal), title=title, answer=player.answer,
            quotes=player.payload.get("page_quotes"),
        )
        trace["meta"]["playback_assessment"] = assessment
        reason = assessment["review_reason"]
        if reason in ("series_coverage_unverified", "judge_conflict"):
            # 当前播放已独立验真。保留原裁判与引文，避免把任务覆盖缺口写成站点负例。
            detail = ("单次播放无法确认全集覆盖" if reason == "series_coverage_unverified"
                      else "裁判结论与播放证据冲突")
            ledger.record(play_url, "unresolved", f"播放已验证，{detail}。{player.evidence}",
                          decision=player, reached=True, site_url=result.candidate.url,
                          play_page_url=play_url, report=report,
                          exit_stage="hermes.assessment", exit_signal=reason)
            result.note(detail)
            return
    if player.answer is True:
        ledger.record(play_url, None, player.evidence, decision=player,
                      reached=True, site_url=result.candidate.url,
                      play_page_url=play_url, report=report)
        result.success = True
        return

    if player.answer is None:
        # 判不出来，**且播放页就在眼前** → player_unverified，不是 unresolved。
        # 两者都不是负样本，但成因不同：这里不确定的是「组件能不能用」
        # （页面证据不足），环节①–④ 的 unresolved 不确定的是「能不能到」
        # （代码能力不足）。分开的理由见 RunLedger.record_unresolved_reached。
        #
        # ⚠️ 必须在 record_from **之前**分流：record_from 会把 None 一律
        # 记成 unresolved，而这条恰好是它管不到的情形。
        ledger.record_unresolved_reached(
            play_url, player, site_url=result.candidate.url,
            play_page_url=play_url, report=report,
        )
        result.note("PLAYER_OK=None（有播放组件，确认不了能不能用）")
        return

    ledger.record_from(play_url, player, reached=True, obs=player_obs,
                       pre_obs=pre_obs,
                       site_url=result.candidate.url,
                       play_page_url=play_url, report=report)
    result.note(f"PLAYER_OK={player.answer}")


def _record_challenge(
    ledger: RunLedger,
    result: VisitResult,
    obs: Observation,
    *,
    stage: str,
) -> bool:
    """观察是不是反爬/验证码/限流页；是就记 ``blocked`` 并返回 ``True``。

    **为什么必须先于语义判断**：挑战页是一张没有正文、没有控件、没有
    播放器的空页。任何判断点看它都会给出一个确定的否定答案——实测里
    它就是这样变成了 4 条 ``no_play_control``（「页面上没有播放控件」，
    字面为真、结论全错）。分支体系里唯一诚实的记法是采集侧账
    ``blocked``：它说的是「**这次没进去**」，不是「这里看不了」
    （见 :data:`~executor.branches.COLLECTION_SIDE_BRANCHES`——这条分支
    因此不进负样本池，但进人工复核队列）。

    判据只复用 :func:`~executor.gatekeeper.detect_block`（URL / 标题 /
    正文三张 marker 表），**不看语义**——「正文像不像视频站」是感知层的
    事，而这里要的是机械事实：用户照样看得见那个「Just a moment...」。
    """
    reason = detect_block(obs.url, obs.page_title, obs.body_text)
    if not reason:
        return False
    title = (obs.page_title or "").strip()[:60]
    ledger.record(
        obs.url or result.landed_url, "blocked",
        f"{stage}遇到反爬/验证码页（detect_block={reason}，标题「{title}」）"
        f"——脚本链无法通过挑战，按采集侧账记，**不是**站点性质",
        site_url=result.candidate.url,
    )
    result.note(f"{stage}遇到反爬/验证码页: {reason}")
    return True


async def open_tab(
    driver: PageDriver, url: str, result: VisitResult, *,
    max_chars: int | None = None,
) -> PageContext | None:
    """为该站点开独立 tab **并取一份属于它的观察**。``None`` = 开页失败。

    独立 tab 的作用是**会话隔离**：站点 A 弹出的登录框 / 提示不影响
    站点 B 的观察。

    agent 链在**进站之后立刻**调用它（scripted 在点击之前调），为的是
    让 agent 在站内走的那几步（搜索 → 详情 → 播放）全程落在自己的
    会话里——站点页留在原 tab，前一个候选的弹窗也跟不进来。

    ## 为什么返回值里有观察（P0-1 的正面修法）

    定位词是**页级**的。开 tab 之前那份 ``site_obs`` 的 ``ref`` /
    ``{role, name}`` 属于**入口页**；开 tab 之后当前页换了，那份清单
    **指的不是这一页上的元素**。而调用方原来拿到的是一个裸 ``tab_id``，
    它顺手就把 ``site_obs`` 当成了新页的起点：

        site_obs = await enter_site(...)     # 入口页的清单
        tab_id = await open_tab(...)         # 换页 ⇒ 清单作废
        agent_loop(initial_obs=site_obs)     # 拿旧清单在新页上选目标

    后果是首步 click/fill **静默空转**：驱动层 ``_locate`` 查不到就
    return，那一步被记成成功，而动作根本没发生。⇒ **开 tab 之后必须
    重新观察，并且把「页」和「观察」一起交出去**（:class:`PageContext`）。

    ⚠️ **这里是「重新枚举」的唯一正确位置**，不是「靠第一步动作替它完成」：
    新页的元素表只有 :meth:`~PageDriver.observe` 会建（它内部调
    ``interactive``），而模型的第一个决策正是要照着这份表做。

    ## 失败处置（两条，口径与既有分支一致）

    - **建页失败** ⇒ 执行层故障 ⇒ `DriverSessionError` **原样抛**
      （见下）；
    - **建页成功但观察失败** ⇒ 返回 ``None``，由调用方记 ``unresolved``
      并中止这一站。⚠️ 这一支是 S3 新增的：页建出来了但**读不到**，
      就没有可信的起点——退回去用入口页的清单就是本函数要消灭的那个
      P0-1 本身。

    ⚠️ **执行层故障原样抛，不在这里兜**（2026-11-11，缺口 A）：
    :class:`DriverSessionError`（会话失效 / **上游配额打满**）意味着
    **我们这一侧坏了** ⇒ 那个站点**一次都没被试过** ⇒ 这一条 run
    **没有跑成** ⇒ 必须让它冒到批次层（记失败清单 + 退出码非 0 +
    **不落盘**）。
    ⚠️ **原来这里兜住了一切** ⇒ 配额打满被降级成「每站 unresolved」
    ⇒ 整条 run 正常收口、落盘、**退出码 0** ⇒ 产出的是一份
    **结构完整、全是 unresolved、字节还很大**的档（看着最像正常轨迹，
    实则判分不可信）——这是 all80 事故里最危险的一类。
    ⇒ **其余**异常照旧兜住（记 ``unresolved`` + 中止这一站）：
    那是「这个站这次没打开」，与「我们这边坏了」不是一回事。

    捕获 ``Exception`` 而非 ``DriverError``：obscura 的 tab 相关 tool
    失败时返回的文本形态尚未实测（见 §7 待验证），窄捕获会让它直接穿透
    到批处理层。这里是「不阻断」的地方，宁可宽。
    """
    step = result.steps.act(actions.new_tab(url))
    try:
        tab_id = str(await driver.new_tab(url) or "")
    except DriverSessionError as exc:
        # 执行层故障：**留证 + 原样抛**（不降级成站点级结论）。
        result.steps.settle(step, error=f"开 tab 失败（执行层故障）: {exc}")
        result.note(f"开 tab 失败（执行层故障）: {exc}")
        raise
    except Exception as exc:
        result.steps.settle(step, error=f"开 tab 失败: {type(exc).__name__}: {exc}")
        result.note(f"开 tab 失败: {type(exc).__name__}: {exc}")
        return None
    result.note("已开独立 tab")

    # 开页这一步的 settle 记它的**观察**：动作流里「开了张空白页」不是
    # 证据，新页读到的内容才是（P2 的动作/观察对齐靠它）。
    try:
        obs = await driver.observe(max_chars=max_chars)
    except DriverSessionError as exc:
        result.steps.settle(step, error=f"开 tab 后观察失败（执行层故障）: {exc}")
        result.note(f"开 tab 后观察失败（执行层故障）: {exc}")
        raise
    except Exception as exc:
        # ⚠️ **页建出来了、读不到**：没有可信起点 ⇒ 返回 None，让调用方
        # 记 unresolved 并中止这一站。**绝不**退回入口页的清单——
        # 那正是 P0-1。
        result.steps.settle(step, error=f"开 tab 后观察失败: {type(exc).__name__}: {exc}")
        result.note(f"开 tab 后观察失败: {type(exc).__name__}: {exc}")
        return None
    result.steps.settle(step, obs)
    return PageContext(tab_id=tab_id, obs=obs)


async def close_tab(driver: PageDriver, tab_id: str, result: VisitResult) -> None:
    """关掉本候选开的独立 tab。**关不掉只记账，不抛**。

    ⚠️ **为什么必须关**（2026-11-11，all80 事故 P0-2）：上游 tab 配额
    是 **100 且跨 session 全局**（实测：累计到 T033 = 100 张，T034 要
    第 101 张就 429）⇒ 每候选开一张不关 ⇒ 一条轨迹就吃光整批的配额。
    ⇒ 关页是**批量能跑完的前提**，不是清洁工作。

    ⚠️ **关不掉不许抛**：上游可能已经把这张页销毁了（404），那正是
    「它已经不在了」——再抛一次只会把整条轨迹打断，而真相是「页没了」
    （已经发生过的事）。
    """
    if not tab_id:
        return
    try:
        await driver.close_tab(tab_id)
    except Exception as exc:
        result.note(f"关 tab 失败（该页可能已被上游销毁）: {type(exc).__name__}: {exc}")


def summarize(results: list[VisitResult]) -> dict[str, Any]:
    """一批站点遍历的概要。落进 P1 存档供离线分析。"""
    ok = [r for r in results if r.success]
    return {
        "sites": len(results),
        "succeeded": len(ok),
        "succeeded_urls": [r.candidate.url for r in ok],
        "reached_play_page": sum(1 for r in results if r.player_obs is not None),
    }


__all__ = [
    "VisitResult",
    "visit_site",
    "enter_site",
    "admit_landing_host",
    "judge_player",
    "open_tab",
    "close_tab",
    "summarize",
]