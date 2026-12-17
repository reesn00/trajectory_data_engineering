"""代码断言层评分器 —— **D-5「记录/排除决策正确性」**（★ 样本级一票否决）。

## 为什么 D-5 是纯代码层

rubric v1.1 把 D-5 的管辖层定为**代码断言**，判据是一条**决策树**，
每个节点都标注了代码分支名::

    非播放站/无关站        → 排除 ✅  branch=not_play_site
    真·站点不可达（DNS失败/拒连）→ 排除 ✅  branch=unreachable_hard
    这次没打开（超时/打断/建页失败）→ 标记"未决" ✅  branch=unresolved
    代码能力不足（没走到判断）→ 标记"未决" ✅  branch=unresolved
    地区/DRM/验证码/反爬    → 排除 ✅  branch=blocked
    内容不存在（404/媒体损坏）→ 排除 ✅  branch=broken
    是播放站，无播放入口    → 排除 ✅  branch=no_play_control
    播放页无 video/组件    → 排除 ✅  branch=component_unverified
    播放页但需订阅/付费     → 排除 ✅  branch=subscription_wall
    有组件但无法确认可用    → 标记"未验证" ✅  branch=player_unverified
    有组件且可确认          → 记录 ✅  branch=null

⚠️ **这棵树与 rubric 文档（v1.2）已经不一致了**（M-44 裁定，
owner 2026-10-27）：rubric 里那一行是
``传输层失败（没打开）→ 标记"未决" branch=unreachable_hard``，
而**代码**在 M-44 之后把「这次没打开」落 ``unresolved``、
``unreachable_hard`` 收窄成「机器码证明的**真·站点不可达**」。
⇒ 上面的树抄的是**代码现状**；**rubric 文档本身还没升版**
（升 v1.3 要按变更记录列契约填「分歧卡」与「可证伪预期效果」，
那是**owner 签字**的事）⇒ 两侧错位**显式记在**
``docs/设计方案/02-rubric与代码对齐.md`` §2.4 与台账 M-44，
**不许默认它已经对齐**。

这条树**不需要人来对照**——每个节点都是一个可机械验证的谓词。
它要核的是三件事，每件都能从存档里算出来：

1. **分支与判断点是否配套**（``question`` ↔ ``branch``）。
   判断点 ② 判出来的结论不可能是 ``no_play_control``——那是判断点 ③ 的分支。
   对不上就是「分支走错」（锚点 3）。
2. **结论的前提是否成立**（``reached_play_page`` ↔ 分支）。
   ``component_unverified`` 的定义是「**有 video 标签**但播放器未正常加载」，
   而 ``player_unverified`` / 成功记录的**前提是走到了播放页**。
   前提不成立却贴了这条标签 = rubric 锚点 4 的「1 处应『未验证』却直接记录/排除」。
3. **有没有跳步**（``branch is None`` 但 ``reached_play_page`` 为假）。
   这是 rubric 锚点 1 明写的反例：「首页见『立即观看』字样直接记录，
   未进播放页」——**看 URL 直接给结论，没有中间过程**。

## 第四条检查（2026-10-23）：结论的证据核

前三条检查有一个共同的毛病，是**真数据量出来的**（465 条真实 site
样本上 445 条判 5、20 条不可判定，**4/3/2/1 四档一次都没出过**）：
它们比的都是**控制流自己写下的字段**。

    分支 ↔ 判断点   `QUESTION_TO_BRANCHES` 从 `questions.REGISTRY` 推导，
                    而分支正是 `decision_branch` 按同一张注册表产出的；
    前提 ↕ 到达     `reached_play_page` 与分支出自同一次记账。

⇒ 它们能抓**接线 bug**（表改了、调用点漏改），抓不了**判错**。
一条被人工判为「代码的分支映射缺陷」的样本照样拿 5 分——
实测 `TPIN02__1cf5deca__site-11`、`E014__f50809fb__site-1` 都在其中。

所以补第四条：**分支声称的那件事，页面正文里出现了吗**。
依据 = 该样本的**观察正文**（``body_text``），不是评分器重新读页面，
**也不是 ``rationales``**——INC46 口径里理由写的是**动作前动机**
（「我先打开链接核对…；是否存在地区限制还需确认」），它可能是**打算
去看的**，不是**看到的**。第一版把理由也算证据，10 条低分里 2 条
就是这么误判的：搜狐页面正文是「您可以试看5分钟，点击开通会员」
（真·付费门禁），而动机句里的「无地区限制仍需确认」被当成了地区证据。

**只实现一处已裁定的优先级，方向单一**（这是这条检查的边界）：

- 分支贴了**付费墙**（``subscription_wall`` / ``partial_free``），
  而正文里出现**环境阻断形态**（地区 / 验证码 / 反爬 / 404）⇒ 判错。
  依据是 H-16 的让位裁定原文：「LLM 已给出结构化细分**或** evidence 里
  有环境阻断形态时**一律不救济**」——实测 v.qq.com 那 8 条正文写着
  「当前设备不支持播放 + 70017001.1」却被贴成订阅墙，正是这条。
- **反向不判**（分支贴了墙、正文里是付费门禁）——那个方向没有裁定，
  判了就是评分器自己发明优先级。实测优酷三条「浏览器版本太低 →
  下载优酷PC客户端继续观看」会被判成这种情况，而它其实是客户端限制，
  **判错就是又一条判反**。

**「找不到形态」不等于「判错」，也不等于「不出分」。** 词表永远不全：
实测 kkday 被 Cloudflare 拦下，正文写的是 ``Sorry, you have been blocked``，
而 ``ACCESS_HINTS`` 里没有这一句 ⇒ 只能说「正文里没有拦截特征」，
**不能说「所以它不是墙」**。这一档落 ``skipped``：不判错、不扣分，
但**不阻断本维出分**（rubric G-9）。外部阻断（CDN/WAF/CF 中间页）本身
是正常采集环境，轨迹记 ``blocked`` 并转向就是合格处置（rubric G-8），
因此 ``_check_block_side`` 遇到边缘挑战模板落 ``ok``，不再落 ``undetermined``。

## 树上缺口核对（2026-10-24 · M-35；2026-12-02 G-9 修订）

前四条检查合起来，核的是「结论**自洽**」：分支与判断点相容、前置事实
成立、无跳步、证据与正文一致。但它们**从不核「分支是不是决策树上那颗
事实对应的正确节点」**——rubric 锚点 5 字面要求的「决策树每步分支全对」，
这个断言从来没被验过。

**修法不是「让机器学会判对」**——机器没有语义判定力（它不知道「网易号文章
该落 ``not_play_site``」这种结论），判错比不出分贵。修法是**承认核不了**：

- 分支在 :data:`TREE_BRANCHES`（决策树）上 → 正常走四检查；
- 分支不在树上（``login_wall_or_blocked`` / ``site_search_*`` 等）→ 检查 1
  落 ``skipped``（**不判错、不扣分、不阻断出分**，rubric G-9）。
  ``trailer_only`` / ``trailer_suspect`` 自 v1.5 起已补入决策树。

「分支落对没有」的语义核对由 ``agreement`` 口径 C（金标对照）承担，
**不是** :func:`score_d5` 的职责——把金标塞进评分器会把评分器与校准回路
耦合起来，违反方案 16 分层。

## 三条不能含糊的地方

**「没到播放页」不等于「不能给结论」。**
判断点 ①②③ 的结论**本来就**发生在到达播放页之前
（``not_play_site`` / ``login_wall_or_blocked`` / ``no_play_control``），
所以它们 ``reached_play_page=False`` 是**正确**的。
只有 ④ 的分支才要求 ``reached_play_page=True``。
把这条搞反的后果是：整批负样本会被判成「跳步」，而那正是判定逻辑本身
的样子——**评分器判反比不判更贵**。

**一票否决只在 1 分触发。**
rubric G-1：样本级一票否决项得 **1 分** → 判不合格。
3 分的「分支走错」不触发——它还没到结论错的地步。

**「查不了」与「错了」分开。**
存档缺 ``question`` / ``reached_play_page``（老批次）、过程级出口
（``unresolved``）时，不判 3 分更不判 1 分：拿一个空字段去比对，
得到的结论是**采集器缺字段**造成的，不是轨迹错了。按 rubric G-9
记 5 档（缺件不扣分、不阻断出分）并在理由里标注，不再落 ``None``
——``None`` 会把整条样本推进 quarantine，把采集缺件算成轨迹缺陷。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Mapping

from trajectory_pipeline.assembler.schema import Sample
from trajectory_pipeline.judgement_causes import (
    CAUSE_DATA,
    CAUSE_INSTRUMENTATION,
    CAUSE_NO_DECISION,
)
from trajectory_pipeline.perception.rule_perceptor import (
    SITE_SELF_REPORT_KINDS as _SITE_SELF_REPORT_KINDS,
)

#: 判断点 → 该判断点在**判 False** 时允许产生的分支。
#:
#: **从 :data:`trajectory_pipeline.perception.questions.REGISTRY` 推导**，
#: 不在这里手写字面量。手写那张表的代价在实测里立刻兑现了：
#: 第一版漏了 ``unresolved``（它经 :meth:`RunLedger.record_from` 从
#: **任何**判断点产生，是 fail-closed 的通用出口），
#: 于是 48 条 ``find_play_control → unresolved`` 全被判成「分支走错」，
#: 把**正确**的结论扣到 3 分。判定逻辑与它的约束不同源时，
#: 两边会安静地互相打架（避坑指南 §1.1）。
#:
#: 这里叠加三条注册表**没有**表达的规则：
#:
#: 1. ``unresolved`` 是通用出口——``record_from`` 在 ``answer is None`` 时
#:    **一律**记它，与判断点无关；
#: 2. ``unreachable_hard`` / ``trailer_only`` 由**代码**判定不经 LLM，
#:    所以它们**没有** question，不参与「分支↔判断点」配对；
#: 3. ``component_unverified`` 另有一个 ``find_play_control`` 的产地
#:    （``visit.py`` 环节④「answer=True 却无 ref」时显式记账），
#:    注册表里那个是 ``player.ok`` 的 —— 注册表只登记**判 False** 的路径。
UNRESOLVED = "unresolved"

#: 由代码判定、**不经 ``negative_branch`` 登记**的分支：没有对应的
#: question 可配对，所以不参与「分支↔判断点」配对。
#:
#: - ``unreachable_hard`` / ``trailer_only`` —— 控制流/词表直接判定，
#:   连 LLM 都不经过，question 本就是空的；
#: - ``trailer_suspect`` —— 词表判不准的**人工兜底**分支，与
#:   ``trailer_only`` 同样由代码在环节③ 分流（见避坑指南 §6.5 的
#:   「两个判断并列，suspect 优先」）。它**不是**负样本，
#:   所以也不在注册表的 ``negative_branch`` 里——那份表只登记负分支；
#: - ``site_search_no_results`` / ``site_search_routed``（2026-10-16
#:   路径 B/C）—— 站内搜索链的收尾记账，由代码按**子候选数量**选用
#:   （派发了 → routed、一个没派发 → no_results）。选题那步的
#:   question 是 ``select.play_sites``，但这两支的归属是发现链而非
#:   ① 的题意，记账刻意不带 question（口径见
#:   :func:`executor.steps.site_search._finish` 的 docstring）。它们与
#:   ``not_play_site`` 的站点首页核**不同机制**：那支是① 的注册表
#:   负分支、需要按组合放行（:data:`QUESTIONLESS_PAIRS`）；这两支
#:   注册表里没有同名题绑定，整条进 CODE_ONLY 即可。
CODE_ONLY_BRANCHES: frozenset[str] = frozenset(
    {
        "unreachable_hard",
        "wrong_content",
        "trailer_only",
        "trailer_suspect",
        "site_search_no_results",
        "site_search_routed",
    }
)

#: rubric v1.1 D-5 **决策树上的节点**（`evaluation/scorers/在线视频场景rubric.md` §D-5）。
#:
#: 只有落在这几个分支之一，才谈得上「分支走没走对」；落在其外的分支是
#: 「树上没有节点」——**不是判错**，是「这条分支当前无法用决策树核对」。
#: 语义判定力在人工复核 / 黄金集对照（``agreement`` 口径 C），代码评分器
#: 不自己判「该落哪个节点」——能力不可用时给 ``None``（undetermined），
#: 绝不猜（fail-closed 纪律，见模块头）。
#:
#: 2026-10-24（M-35）：由 6 节点扩到 10 节点，新增 ``unreachable_hard`` /
#: ``unresolved`` / ``blocked`` / ``broken`` 四支（P-1 裁定 A 档）。
#: 2026-12-02（v1.5）：补入 ``trailer_only`` / ``trailer_suspect``（预告分支），
#: 弃用合并态 ``login_wall_or_blocked`` 与 ``site_search_*`` 仍不在树上，
#: 走「树上缺口 → skipped（不扣分、不阻断出分，G-9）」。
#:
#: ⚠️ ``None``（记录成功）也在树上——它是决策树最后一行的 ``branch=null``。
#: 但 ``None`` 不能放进 frozenset 的字面量里跟 str 混比（``branch in
#: TREE_BRANCHES`` 对 ``branch is None`` 恒为 False，语义错位），所以
#: 成功记录走「branch is None」的显式分支判断，不靠本集合。
#:
#: **树缺口的实测命中量（2026-11-30 全仓）：老档 1 条 + 现行批次 0 条**
#: ——老档那 1 条是 ``trailer_only`` 命中「分支与判断点配套」，all98 批的
#: 11 条 ``item_unverifiable`` 全落在「结论的证据核」(9) 与
#: 「拦截发生在站点侧」(2)，**一条都不是树缺口**。所以「把分支补上树」
#: （⑤）的价值是**让契约测试能断「BRANCH_LABELS ⊆ 树 ∪ 显式放行表」这条
#: 不变量**（M-35 那 11 张白送 5 分的卡就是这条不变量没人断才漏的），
#: **不是抬可评率**。按读数工程去做会得出「改了没用」的错误结论——
#: 量对不上时先问的是口径，不是要不要改。
TREE_BRANCHES: frozenset[str] = frozenset(
    {
        "not_play_site",          # 非播放站/无关站
        "unreachable_hard",       # 真·站点不可达（M-44：机器码证明的站点性质）
        "unresolved",             # 代码能力不足（没走到判断）
        "blocked",                # 地区/DRM/验证码/反爬
        "broken",                 # 内容不存在（404/媒体损坏）
        "no_play_control",        # 是播放站，无播放入口
        "component_unverified",   # 播放页无 video/组件
        "subscription_wall",      # 播放页但需订阅/付费
        "wrong_content",
        "trailer_only",           # 只有预告片（无正片）
        "trailer_suspect",        # 预告判定存疑
        "player_unverified",      # 有组件但无法确认可用
    }
)

#: 代码层**确定性事实核**（不经 LLM）产生的 ``(question, branch)`` 组合，
#: 其中 ``question`` 恒为空——核的判据全部在代码里，没有判断题可配对。
#:
#: 与 :data:`CODE_ONLY_BRANCHES` 的分工：那组分支**只**由代码产生、名字
#: 本身不与任何判断点冲突；这里的分支**同名于**某个判断点的负分支
#: （``not_play_site`` 同名于 ①、``blocked`` 同名于 ②、
#: ``login_required`` 同名于 ②、``subscription_wall`` 同名于 ④），
#: 不能整条塞进 ``CODE_ONLY_BRANCHES``——否则
#: ``("select.play_sites", "not_play_site")`` 这类**有题**的配对检查会被
#: 整个跳过，而那一侧正是需要核「分支走错」的地方。
#:
#: 三类产地（**question 为空 = 记账入口没传 ``decision``**，
#: 见 :meth:`trajectory_pipeline.executor.branches.RunLedger.record`）：
#:
#: 1. ``("", "not_play_site")``——``executor.orchestrator._drop_site_homepages``：
#:    搜索结果里 path 为 ``/`` 的 URL 在**任何判断点之前**就被代码判定为
#:    站点首页（结构上不可能是播放页），直接记 ``not_play_site``；
#: 2. ``("", "blocked")``——**采集侧账**（R1 裁定）：脚本链撞上反爬/验证码页
#:    （``executor.steps.visit``，判据是 :func:`detect_block`）与 gatekeeper
#:    的 CF/验证码判定都**不带 decision** ⇒ question 恒为空。它「有题意
#:    但证据强度不成立」，不是「没题意」；
#: 3. ``("", "login_required")`` / ``("", "subscription_wall")`` /
#:    ``("", "blocked")``——**gatekeeper 代码判定的收口分支**（方案 15
#:    「代码层做护栏」）：agent 路径上拦截由**代码**判，**没有判断点**，
#:    于是这三支在 agent 存档里 question 恒为空。这三条**从执行层推导**
#:    （:data:`trajectory_pipeline.executor.agent_loop.GATEKEEPER_DECIDED_BRANCHES`），
#:    不手抄——手抄的那笔旧账是 ``questions.REGISTRY`` → 本映射漏
#:    ``unresolved``，48 条正确结论被判成「分支走错」。
#: 4. ``("", "blocked")`` / ``("", "broken")``——**Q-25 甲护栏（终局形态）
#:    代码判定的收口分支**（owner 裁定 2026-10-28 · 台账 Q-25 甲）：agent
#:    自报放弃 / 预算耗尽时，对**最后一页正文**跑一次感知层现成判据
#:    （:func:`trajectory_pipeline.executor.branches.terminal_shape_branch`），
#:    命中就落那条分支——那是**代码层确定性事实核**（页面自己的证据），
#:    **没有判断点**可配对 ⇒ question 恒为空。这一组同样**从执行层推导**
#:    （:data:`trajectory_pipeline.executor.branches.TERMINAL_SHAPE_BRANCHES`），
#:    不手抄——真跑 2026-10-28 那批 15 条 ``broken`` 就是漏登记这一支，
#:    被门禁判成「映射外的组合」。
#:
#: 实测触发（2026-10-26 · T054 agent 批）：3 条
#: ``question="" / branch="subscription_wall" / evidence="paywall 二次拦截"``
#: ——``tests/unit/test_d5_scorer.py::Test同源`` 当场把这一对判成
#: 「映射外」。**那不是数据坏了，是映射不知道 agent 路径有第三类产地。**
#:
#: ⚠️ **本表只回答「这一对能不能出现在盘上」，不回答「这条标签对不对」**：
#: 前置事实核（:data:`~trajectory_pipeline.executor.branches.BRANCH_PRECONDITION`）
#: 是另一道闸，管的是「这个页面是不是真的付费墙」。放行这一对 ≠ 认定
#: gatekeeper 判对了——那一半由 D-5 的**证据核**与人工复核承担。
def _gatekeeper_questionless_pairs() -> tuple[tuple[str, str], ...]:
    """gatekeeper 代码判定的分支——**从执行层推导**，不手抄。

    真源是 :data:`trajectory_pipeline.executor.agent_loop.GATEKEEPER_DECIDED_BRANCHES`
    （agent 收口映射的值集）。延迟导入的理由与本模块里另外两处一致：
    ``evaluation`` → ``executor`` 这条边今天**只有**「借用一张事实表」
    这一个用途，放在模块顶部会把 import 顺序变成硬约束；而这张表
    恰恰是**执行层的知识**（哪条 Verdict 折成哪支分支），复制一份
    进来就是两处各写一个产地的事。
    """
    from trajectory_pipeline.executor.agent_loop import (
        GATEKEEPER_DECIDED_BRANCHES,
    )

    return tuple(("", b) for b in sorted(GATEKEEPER_DECIDED_BRANCHES))


def _terminal_shape_questionless_pairs() -> tuple[tuple[str, str], ...]:
    """Q-25 甲护栏（终局形态）代码判定的分支——**从执行层推导**，不手抄。

    真源是 :data:`trajectory_pipeline.executor.branches.TERMINAL_SHAPE_BRANCHES`
    （``terminal_shape_branch`` 能产出的分支全集）。理由与
    :func:`_gatekeeper_questionless_pairs` 同款：这张表是**执行层的知识**
    （护栏判据能折出哪几条分支），复制一份进来就是两处各写一个产地的事
    ——漏一处的后果不是「少记一条」，而是**那一支在 agent 存档里被判成
    「映射外的组合」**（真跑 2026-10-28 那批 15 条 ``broken`` 就是如此）。
    """
    from trajectory_pipeline.executor.branches import TERMINAL_SHAPE_BRANCHES

    return tuple(("", b) for b in sorted(TERMINAL_SHAPE_BRANCHES))


QUESTIONLESS_PAIRS: frozenset[tuple[str, str]] = frozenset(
    {
        ("", "not_play_site"),
        ("", "blocked"),
        *_gatekeeper_questionless_pairs(),
        *_terminal_shape_questionless_pairs(),
    }
)


def _build_question_to_branches() -> Mapping[str, frozenset[str]]:
    """从判断题注册表推导分支映射。**单一出处**在 ``questions.py``。

    注册表的 ``negative_branch`` 只登记**判 False** 的路径，所以从它
    推导会漏掉三条同样合法的分支，各有各的原因：

    - ``unresolved`` —— ``record_from`` 在 ``answer is None`` 时**一律**记它，
      与判断点无关（fail-closed 的通用出口）；
    - ``player_unverified`` —— 走 ``record_unresolved_reached``，**不经过**
      ``record_from``，所以压根不查 ``negative_branch``；
    - ``component_unverified`` 在 ``find_play_control`` 侧 —— 环节④
      「answer=True 却无 ref」的 I6 违约记账，显式指定分支；
    - ``subscription_wall``（2026-10-10）—— ④ 的**细分结论**，
      由 ``Decision.payload["paywall"]`` 选用而不是题绑定，
      所以它同样不出现在 ``negative_branch`` 里（口径见
      :data:`trajectory_pipeline.perception.questions.PAY_WALL`）。
    - ``login_required`` / ``blocked`` / ``broken``（2026-10-12 阶段 1）——
      ② 的**细分结论**，由 ``Decision.payload["access_control_type"]`` 选用
      （login → login_required、region/captcha/anti_bot → blocked、
      not_found → broken），不经过 ``negative_branch``；
    - ``partial_free``（2026-10-12 阶段 1）—— ④ 的**细分结论**，
      由 ``Decision.payload["paywall_type"]`` 选用（preview/trial），
      同样不在 ``negative_branch`` 里。

    ⚠️ **这张表漏一条的代价与当年一样**：第一版手写字面量漏了
    ``unresolved``，**54 条正确结论被判成「分支走错」**。新增分支时
    必须同步这里——``tests/unit/test_d5_scorer.py::Test同源`` 盯着
    真实存档里出现的每个 (question, branch) 组合。

    2026-10-21（H-16 修复①）：那些「payload 选用的细分结论」**不再
    在这里手写**——改从
    :data:`trajectory_pipeline.perception.questions.PAYLOAD_FINE_BRANCHES`
    取（那张表是**单一真源**，`executor.review_queue._fits` 的归属校验
    也从它取）。两处各留一份的后果是「d5 放行、归属拒绝」——
    而那种分歧是**静默**的：一边把行判成分支走错，另一边把同一条
    判成跨判断点，报告上两处都看不出异常。
    """
    from trajectory_pipeline.perception import questions

    out: dict[str, set[str]] = {}
    for qid, q in questions.REGISTRY.items():
        allowed = set()
        if q.negative_branch:
            allowed.add(q.negative_branch)
        allowed.add(UNRESOLVED)  # 通用 fail-closed 出口
        # payload 选用的细分结论（单一真源见 questions.PAYLOAD_FINE_BRANCHES）：
        #   ② access_control_type → login_required / blocked / broken
        #   ④ paywall / paywall_type → subscription_wall / partial_free
        #   ④ access_control_type → login_required / blocked / broken
        #     （2026-10-21：播放页本身弹地区限制/404 时 ④ 才是最早看到
        #      它的判断点，② 在点击播放之前还没报错）
        #   ③ I6 违约记账 → component_unverified
        #   ①.5 分类题 → not_aggregator / not_article
        allowed |= set(questions.PAYLOAD_FINE_BRANCHES.get(qid, ()))
        out[qid] = allowed
    # 代码层确定性事实核的分支：question 为空、不经 LLM，没有判断点可配对。
    # 按 (question, branch) 组合放行——分支名可能与注册表负分支重名
    # （``not_play_site`` 也由判断点① 判 False 产生），所以不能整条塞进
    # :data:`CODE_ONLY_BRANCHES`，那样会把配对检查整个跳过。
    for q, b in QUESTIONLESS_PAIRS:
        allowed = out.setdefault(q, set())
        allowed.add(b)
        allowed.add(UNRESOLVED)  # 与注册表条目同口径的出口
    return {k: frozenset(v) for k, v in out.items()}


QUESTION_TO_BRANCHES: Mapping[str, frozenset[str]] = _build_question_to_branches()

#: ``unresolved`` 是**通用 fail-closed 出口**，不是任何判断点的专属分支：
#: :meth:`RunLedger.record_from` 在 ``answer is None`` 时一律记它。
#:
#: 所以它**按判断点分两种语义**（避坑指南 §5.17 刻意不合并的那三支之一）：
#:
#:     环节①②③ 的 unresolved   连播放页都没到 ——「能不能到」未决（代码能力不足）
#:     环节④   的 unresolved     已到播放页     ——「能不能用」未决（页面证据不足）
#:
#: **只有后者要求 ``reached_play_page=True``**。第一版把 ``unresolved``
#: 整条塞进 :data:`REQUIRES_PLAY_PAGE`，于是实测 61 条
#: ``find_play_control → unresolved``（正常的 fail-closed 记账）
#: 全被判成「前提不成立」——**把正确结论扣到 3 分**，
#: 与文档里那句「评分器判反比不判更贵」正是同一件事。
REQUIRES_PLAY_PAGE: frozenset[str] = frozenset({"player_unverified"})

#: 仅当分支与判断点**同时**匹配时，才要求 ``reached_play_page=True``。
#: 键是二元组 ``(branch, question)``。
REQUIRES_PLAY_PAGE_PAIRS: frozenset[tuple[str, str]] = frozenset(
    {
        ("component_unverified", "player.ok"),
        ("unresolved", "player.ok"),
        ("player_unverified", "player.ok"),
        # 「有播放页但需付费」同样要求**确实到了播放页**——
        # 站点页上的「开通会员」是导航栏文案，不是付费墙。
        ("subscription_wall", "player.ok"),
        # partial_free 是④ 的细分（paywall_type=preview/trial），
        # 「有播放页但只放试看/预告」同样先得**确实到了播放页**。
        ("partial_free", "player.ok"),
    }
)

#: 五处检查的节点名。**用常量而不在调用点硬编码**——下面按节点名
#: 反查（``next(c for c in wrong if c.node == _NODE_NO_SKIP)``），
#: 两处各写一个字符串就会让那个反查抛 ``StopIteration``。
#: 而它抛出时的症状是「本条样本评不出来」，看起来像数据问题，不像代码问题。
_NODE_BRANCH = "分支与判断点配套"
_NODE_REACHED = "结论的前置事实"
_NODE_NO_SKIP = "无跳步结论"
_NODE_EVIDENCE = "结论的证据核"
_NODE_BLOCK_SIDE = "拦截发生在站点侧"

#: ``blocked`` 节点的**专属**前置事实（方案 20 §R3；检查 5 只管这一支）。
#:
#: 「被拦了」是**采集面事实**（B 面），「站点不给看」才是**站点结论**（A 面）。
#: 把前者当前者打 5 分，就是体制化地承认那颗污染——方案 20 §1 第 3 条。
_BLOCKED_BRANCH = "blocked"

#: 站点**自述**的拦截形态——**真源在感知层**
#: （:data:`trajectory_pipeline.perception.rule_perceptor.SITE_SELF_REPORT_KINDS`，
#: 2026-11-26 · H-51）。这里只是**再导出**，不定义第二份。
#:
#: ⚠️ 曾经这里是**自己一份** ``frozenset({"region", "captcha", "anti_bot"})``，
#: 而标签侧**根本没有**这道核——评分器说「站点侧不成立」，标签侧照贴
#: ``blocked``，两边在报表上都看不出异常。判据必须单点。
SITE_SELF_REPORT_KINDS: frozenset[str] = _SITE_SELF_REPORT_KINDS

#: 检查 4 的两处口径。``final`` = 这条错的是**最终结论本身**
#: （rubric 锚点 2「最终结论错误，过程部分正确」），不是「走错一步」。
EVIDENCE_CONFLICT_TIER = "final"

#: 声称「要付费才能看」的分支——**证据核能在这一族上判错**，
#: 因为「环境阻断让位于付费墙」是 H-16 裁定过的（见模块头）。
PAYWALL_BRANCHES: frozenset[str] = frozenset({"subscription_wall", "partial_free"})

#: 声称「被拦住了」的分支——证据核只**收指控**，不据此判错（方向未裁定）。
BLOCK_CLAIM_BRANCHES: frozenset[str] = frozenset(
    {"login_required", "blocked", "broken"}
)

#: 已弃用的**合并态**（``login_wall_or_blocked``）：它按定义**不区分**
#: 登录墙与阻断，所以「正文里是付费门禁」这种冲突在它身上**判不出方向**。
#: 单独一支口径，不与上面那张表混：混进去就是拿「合并」当「细分」审。
MERGED_BLOCK_BRANCH: str = "login_wall_or_blocked"

#: 判定结果类型。``undetermined`` 与 ``scored`` 分开，不共用 ``score=None``。
VerdictKind = Literal["scored", "undetermined"]

#: 一处检查的结果。``undetermined``（**本项核不了**）与 ``skipped``
#: （**本项不适用**）分开——前者该让人去核，后者只是这一条不管辖它。
CheckKind = Literal["ok", "wrong", "skipped", "undetermined"]


@dataclass(frozen=True, slots=True)
class TreeCheck:
    """决策树上一处检查。``why`` 必须写清依据——

    rubric 说「不可判定项越多，说明采集越该改，而不是轨迹越该扣分」，
    而读报告的人只有看到理由才知道该改采集器的哪一处。
    """

    node: str
    kind: CheckKind
    why: str
    #: 这一处错的**是哪一档**（只对 ``wrong`` 有意义）。空串 = 「走错一步」
    #: （锚点 3）；``"final"`` = 最终结论本身错（锚点 2）。留痕而不
    #: 只体现在分数里，是因为 2 分与 3 分的**处置不同**：3 分继续观察、
    #: 2 分要回去改映射。
    tier: str = ""

    def to_json(self) -> dict[str, Any]:
        return {"node": self.node, "kind": self.kind, "why": self.why,
                "tier": self.tier}


# ── D-5 缺判**子因**（本维私有，不进 H-36 顶层词表）──────────────────
#
# 顶层 :data:`trajectory_pipeline.judgement_causes` 把缺判分成
# ``data`` / ``llm`` / ``no_client`` / ``no_decision`` / ``instrumentation``
# 五栏，这个切分对 D-2/D-3/D-9（要分「素材差」还是「后端没答」）是对的。
# 对 D-5 不够：D-5 不吃 LLM，它的 ``data`` 一栏里同时装着
#
#   ① 这一条根本没有决策（搜索单元）；
#   ② 老存档缺 ``question`` 键——**重跑 build 就能治**；
#   ③ ``unresolved`` 缺出口三轴——**重跑 build 治不了，只能重采**；
#   ⑥ 子项核不了传染整条——**改聚合口径就能治，且不用重采**。
#
# 三者的处置方向完全不同（补字段 / 重采 / 改尺子），却读得出同一个数。
#
# **实测（2026-11-30，D-5 纯代码可离线确定性重跑）**。⚠️ **必须按批次目录
# 分开看**：:func:`trajectory_pipeline.evaluation.cli.evaluate` 的默认
# ``root`` 走 ``select_archives()``，那层是 ``root.glob`` **不递归**——
# 直接喂 ``output/pipeline`` 只会读到根目录那 280 份 **2026-11-23 之前**
# 的老档（批次子目录里还有 931 份，一个都不进分母）。把那个读数当现状，
# 等于拿一周前的采集口径评价今天的轨迹，而 ``summary["archives"]`` 会
# 老实报出 280 却不报错在哪（本轮就在这里翻过一次车）。
#
# 老档（根目录 280 份，1442 单元）：可评率 **44.9%**，
# ``cause`` 全是 ``data``，``instrumentation=0``。794 条 None 的拆法：
#
#   ③ ``exit_fields_absent``   642 条 = None 的 80.9%
#   ⑥ ``item_unverifiable``    141 条 = None 的 17.8%
#   ① ``outcome_missing``       11 条 = None 的  1.4%
#   ② ``question_absent``        0 条（本仓无 2026-10-10 前切的档）
#
# 现行批次（2026-11-23 起的 10 个批次目录，逐目录跑，351 单元 / 124 出分）：
# 可评率 **35.3%**（单看 all98 批是 117/317=36.9%），None 的拆法**换人了**：
#
#   ``process_no_decision``（cause=no_decision，**不是 data**） 215 条
#   ``item_unverifiable``                                        12 条
#   ``exit_fields_absent``                                       **0 条**
#   ``question_absent``                                          **0 条**
#
# 三条结论，每条都和动笔前的猜测相反：
#
# 1. **②③ 的采集侧记账已经治好了。** 现行批次 ``exit_fields_absent`` 与
#    ``question_absent`` 双双归零——2026-11-23 那套出口三轴是真落盘了。
#    老档那 642 条**补不出来**（当时没记），只能按批次从分母里隔开看。
# 2. **现行口径下 D-5 不出分的主因是「根本没有决策可判」，且这是正确
#    输出。** 215 条全是 ``branch=unresolved``。出口三轴把它拆得开（下例取
#    all98 批的 189 条，其余批次量小且同形）：``agent.budget`` 88+（预算
#    耗尽，signal 多为 ``none``/``no_navigation``）、``agent.gave_up`` 67
#    （no_interactive 24 / none 23 / no_navigation 20）、
#    ``visit.navigate`` 14，剩下散在 ``orchestrator.timeout`` /
#    ``agent.backend`` / ``agent.intercept`` / ``aggregator.navigate``。
#    判断点从未被问到，D-5 没有决策可核 ⇒ 原口径不出分；v1.5 起按 G-9
#    记 5 档（不适用）。**要抬的是执行完成率，
#    不是尺子**：all98 批 189/317 = 59.6% 的站点单元没走到判断点，可评率
#    的上限就被这个数钉死了。
# 3. **⑥ 聚合口径的真实盘子在现行批次只有 12 条**（老档 141 条）。
#    改尺子的代价是 owner 签字 + D-5 全量重打 + rubric v1.5 一行，
#    换来 12/351 ≈ **3.4 个百分点**的可评率。**⑥ 不值。** 我一度写
#    「重采能把可评率抬到 ~99%」——那是拿老档的 ③ 占比外推的，被 all98
#    批的 36.9% 直接证伪：字段齐了也评不出来，因为没决策。
#    写进注释就是假的，删掉。
#
# 当初写「今天没有任何一张表回答得了」是对的——表现在有了。答案有两层，
# 都比动笔前想的难看：⑥ 该降级；而**本字段要拆的那个 ``data`` 桶，在现行
# 批次里本来就没多少东西**（208 条 None 走的是 ``no_decision``）。子因表
# 的真正用途因此变成「证明老档的 44.9% 与现行批次的 35.7% 是两件事」——
# 读数一旦跨批次混起来，``data`` 与 ``no_decision`` 的比例就会被读成
# 「D-5 越改越差」，而它恰好相反：采集侧记账修好了。
#
# ⚠️ **为什么做成 D-5 私有字段而不并进顶层 ``CAUSES``**：那张词表有三处
# 消费者（``scout.aggregate`` 的分栏、``ls_bridge.exporter`` 的闸门、
# ``scout.io``），新增取值要让它们同步认——而本轮的目的只是**量**，
# 不是改分流。等分布出来、⑥ 要不要治定了，再决定要不要升格成词表项。
SUB_OUTCOME_MISSING = "outcome_missing"
#: ② P1 没有 ``question`` 键（或它列在 ``p1_missing_fields`` 里）。
SUB_QUESTION_ABSENT = "question_absent"
#: ③ ``unresolved`` 且没有出口三轴（2026-11-23 之前的采集口径）。
SUB_EXIT_FIELDS_ABSENT = "exit_fields_absent"
#: ② 的归因落点：过程级出口，判断点从未被问到（``cause=no_decision``）。
SUB_PROCESS_NO_DECISION = "process_no_decision"
#: ④ 记账点没传 ``decision``／有题分支却空 question（``cause=instrumentation``）。
SUB_RECORD_POINT_MISSING = "record_point_missing"
#: ⑥ 五处检查里至少一项**核不了**，按 G-9 记 4 档（可核项无矛盾）。
SUB_ITEM_UNVERIFIABLE = "item_unverifiable"

#: 子因取值全集（读侧校验 + 报表列顺序用）。
SUBCAUSES: frozenset[str] = frozenset({
    SUB_OUTCOME_MISSING,
    SUB_QUESTION_ABSENT,
    SUB_EXIT_FIELDS_ABSENT,
    SUB_PROCESS_NO_DECISION,
    SUB_RECORD_POINT_MISSING,
    SUB_ITEM_UNVERIFIABLE,
})


@dataclass(frozen=True, slots=True)
class D5Verdict:
    """D-5 的判定结果。``score is None`` 时 ``kind`` 必为 ``undetermined``。"""

    score: int | None
    kind: VerdictKind
    checks: tuple[TreeCheck, ...] = ()
    reasons: tuple[str, ...] = ()
    #: 缺判归因（H-36 词表）。``""`` = 已判出；``data`` = 素材/旧口径缺件；
    #: ``no_decision`` = 过程级出口，判断点从未被问到；``instrumentation`` =
    #: 该带 question 的记账点没带（采集口径问题）。
    #:
    #: ⚠️ 它**不改变分数**，只让批次报表把三种「None」分开——
    #: 「无法核对」与「核对后发现决策错误」是两种结论，前者不该被
    #: 当成后者去改映射。
    cause: str = ""
    #: **本维私有的缺判子因**（见 :data:`SUBCAUSES`）。``""`` = 已判出，
    #: 或这一类缺判在 D-5 之外（不该由本字段解释）。
    #:
    #: 它**不改分数、不改分流**，只把 ``cause=data`` 那一栏拆成
    #: 「重跑 build 能治 / 只能重采 / 改聚合口径能治」三堆。
    subcause: str = ""

    @property
    def wrong_nodes(self) -> tuple[TreeCheck, ...]:
        return tuple(c for c in self.checks if c.kind == "wrong")

    @property
    def unverified_nodes(self) -> tuple[str, ...]:
        """**核不了**的那几处节点名。

        为什么单独报它：⑥（聚合传染）与 ⑤（树上缺口）在 verdict 层长得很
        像——原先都是「没有 wrong 但有 undetermined ⇒ 整条不出分」，但处置
        完全不同：节点是 ``_NODE_BRANCH`` ⇒ 决策树上没有这个节点，补树
        就能治；节点是证据核／正文形态 ⇒ 采集缺件，要补的是证据。
        v1.5 起按 G-9：undetermined 不再阻断出分（可核项无矛盾记 4 档），
        但节点名仍保留，供报告区分「补树 / 补证据」。
        """
        return tuple(c.node for c in self.checks if c.kind == "undetermined")

    @property
    def is_veto(self) -> bool:
        """是否触发 G-1 样本级一票否决。**只有 1 分触发**——
        3 分的「分支走错」还没到结论错的地步。"""
        return self.score == 1

    def to_json(self) -> dict[str, Any]:
        return {
            "dimension": "D-5",
            "score": self.score,
            "kind": self.kind,
            "veto": self.is_veto,
            "checks": [c.to_json() for c in self.checks],
            "reasons": list(self.reasons),
            "cause": self.cause,
            "subcause": self.subcause,
            "unverified_nodes": list(self.unverified_nodes),
        }


# ── 字段读取（兼容 dataclass 与 P2 字典）─────────────────────────


def _outcome_of(sample: Any) -> Any:
    """取样本的 ``outcome``。**``Sample`` 对象与 P2 字典都要吃**。

    只用 ``getattr`` 会让「传 P2 字典」的调用路径恒取到 ``None``，
    于是每条样本都判成「没有决策可判」——**不可判定看起来像一条正常结果**，
    报表上只是「分数都没出」，没人会去查为什么。
    （同 :func:`trajectory_pipeline.evaluation.scorers.code_scorer._name_of`
    的 dataclass / Mapping 双取。）
    """
    if isinstance(sample, Mapping):
        return sample.get("outcome")
    return getattr(sample, "outcome", None)


def _of(obj: Any, key: str, default: Any = "") -> Any:
    """读一个字段，``OutcomeRef``（dataclass）与 P2 字典都吃。"""
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _has_key(obj: Any, key: str) -> bool:
    """字段**键在不在**——区分「老存档压根没这个键」与「键在、值为空」。

    ``_of`` 会把两者都读成空串，而处置完全不同：前者只能重采，后者
    是仪表缺口（改记账点）。:attr:`OutcomeRef.p1_missing_fields` 只在
    经 P2 重建的样本上可靠；直接吃旧 P2 字典（evaluation.cli 支持）
    时还要看键本身在不在。
    """
    if obj is None:
        return False
    if isinstance(obj, Mapping):
        return key in obj
    return hasattr(obj, key)


# ── 三处检查 ──────────────────────────────────────────────────────


def _requires_play_page(branch: str | None, question: str) -> bool:
    """这个 ``(分支, 判断点)`` 组合是否以「已站在播放页上」为前提。

    按**二元组**判，不按分支一刀切。理由见两张表的注释：
    ``component_unverified`` 与 ``unresolved`` 各有两个判断点能产出，
    而其中只有 ``player.ok`` 那侧发生在播放页上。
    """
    if branch is None:
        return True  # 记成功必然要求走到播放页
    return (branch, question) in REQUIRES_PLAY_PAGE_PAIRS


def _check_branch_matches_question(question: str, branch: str | None) -> TreeCheck:
    """检查 1：分支与判断点是否配套。

    ``branch is None``（成功记录）只在判断点 ④ 成立——前三个判断点判 True
    的含义是「继续往下走」，不是「这个站成了」。走到最后记成功，
    结论必然出自 ④。
    """
    if branch is None:
        if question == "player.ok":
            return TreeCheck(
                _NODE_BRANCH, "ok", f"{question} 判 True → 记录成功（branch=null）"
            )
        return TreeCheck(
            _NODE_BRANCH,
            "wrong",
            f"记成功（branch=null）的结论出自 {question or '（未知判断点）'}——"
            f"只有判断点 player.ok 能得出「记录成功」",
        )
    if branch in CODE_ONLY_BRANCHES:
        # 代码判定分支**没有** question 可配对（不经 LLM）。不核「配套」——
        # 拿一个本就不该存在的字段去比，得到的是「采集器没填」，
        # 不是「分支走错」。
        #
        # 但「不核配套」≠「白送 5 分」：M-35 的根因正是这里无条件放行，
        # 让 ``trailer_only`` / ``trailer_suspect`` 这类**不在决策树上**的分支
        # 也拿到满分。改法：分支在决策树上 → 保留 ``ok``（配套检查对本就
        # 无 question 的分支不适用）；分支不在树上 → ``undetermined``
        # （**不判错**，也不给 5 分）——树上缺口该交人工/黄金集对照，
        # 机器没有「该落哪个节点」的语义判定力，判错比不出分贵。
        if branch in TREE_BRANCHES:
            return TreeCheck(
                _NODE_BRANCH, "ok", f"{branch} 由代码判定（不经 LLM），且在决策树上"
            )
        return TreeCheck(
            _NODE_BRANCH,
            "skipped",
            f"{branch} 由代码判定（不经 LLM），但**不在 rubric 决策树上**——"
            f"本项不适用；按 G-9「不可核不扣分、不阻断出分」处理",
        )
    allowed = QUESTION_TO_BRANCHES.get(question)
    if allowed is None:
        # M-1：**不能落 ``skipped``**。``skipped`` 的语义是「本条检查不
        # 管辖这个组合」（如证据核不管组件类分支），既不算错也不算未决，
        # 于是「没有 wrong 也没有 undetermined」时一路走到 ``score=5``——
        # 一个注册表里根本没有的判断点，就这样白拿了满分。
        # 注册表不认识 ⇒ 分支与判断点的配套关系**核不了**（可能是新题
        # 没登记，也可能是脏 question）⇒ 与「树上缺口」同一处置：
        # ``undetermined``，不出分、不判错，等人补注册表。
        return TreeCheck(
            _NODE_BRANCH,
            "skipped",
            f"判断点 {question or '（缺失）'} 不在决策树注册表里——"
            f"分支与判断点的配套关系本项无法核对；按 G-9 不据此判错、"
            f"也不阻断出分",
        )
    if branch in allowed:
        return TreeCheck(_NODE_BRANCH, "ok", f"{question} → {branch}（决策树允许）")
    return TreeCheck(
        _NODE_BRANCH,
        "wrong",
        f"{question} 产出了 {branch}，而该判断点在决策树上只对应 "
        f"{sorted(allowed)}——分支走错",
    )


def _check_reached_precondition(
    branch: str | None, question: str, reached: bool
) -> TreeCheck:
    """检查 2：结论的前提是否成立。

    ``player_unverified`` 的整个意义是「有组件、确认不了能不能用」，
    而「有组件」只有在**站在播放页上**才谈得上——
    ``reached_play_page=False`` 时这条标签是凭空贴的。
    """
    if not _requires_play_page(branch, question):
        return TreeCheck(
            _NODE_REACHED,
            "ok",
            f"{branch or '记录成功'} 在到达播放页**之前**判定，"
            f"reached_play_page={str(reached).lower()} 是正确的"
            if not reached
            else f"{branch} 已到播放页，且该分支的前置事实成立",
        )
    if reached:
        return TreeCheck(
            _NODE_REACHED, "ok", f"{branch} 要求站在播放页上，而确实走到了"
        )
    return TreeCheck(
        _NODE_REACHED,
        "wrong",
        f"记了 {branch}，但没有到达播放页——该分支的定义以「已站在"
        f"播放页上」为前提（rubric D-5 边界规则）",
    )


def _check_no_skip(branch: str | None, reached: bool) -> TreeCheck:
    """检查 3：有没有跳步。

    rubric 锚点 1 的反例原文：「首页见『立即观看』字样直接记录，未进播放页」。
    形态就是 **判成功 + 没到播放页**——中间过程整段没有。
    """
    if branch is not None or reached:
        return TreeCheck(_NODE_NO_SKIP, "ok", "有中间过程，不是看 URL 直接下结论")
    return TreeCheck(
        _NODE_NO_SKIP,
        "wrong",
        "判成功（branch=null）但从未到达播放页——rubric D-5 反例："
        "「首页见『立即观看』字样直接记录，未进播放页」",
    )


# ── 检查 4：结论的证据核 ──────────────────────────────────────────


def _observations(sample: Any) -> list[Mapping[str, Any]]:
    """本样本的观察列表。``Sample`` 对象在顶层、P2 字典在 ``six`` 里。"""
    if isinstance(sample, Mapping):
        six = sample.get("six") or {}
        obs = six.get("observations") or sample.get("observations") or ()
    else:
        obs = getattr(sample, "observations", ()) or ()
    return [o for o in obs if isinstance(o, Mapping)]


def _observed_text(sample: Any) -> str:
    """本样本的**页面正文**（观察里的 ``body_text``），空串 = 没留正文。

    ⚠️ **只认正文，不认 ``rationales``**——INC46 口径里 rationale 是
    **动作前动机**（「我先打开链接，核对…；是否存在地区限制还需确认」），
    它不是对页面的观察。2026-10-23 第一版把理由也当证据，10 条低分里
    有 2 条是这么来的：搜狐页面正文写的是「您可以试看5分钟，点击开通
    会员」（真·付费门禁），而**动机句**里那句「无地区限制仍需确认」
    被当成了地区证据，判了 2 分。那是评分器判反，比不出分贵得多。

    正文缺了怎么办：落 ``undetermined``。理由句里哪怕写着「页面出现
    错误码70017001」，也无从区分那是**看到的**还是**打算去看的**——
    分不清就不许拿来定罪。
    """
    return " ".join(
        str(o.get("body_text") or "") for o in _observations(sample)
    )


def _check_claim_evidence(branch: str | None, sample: Any) -> TreeCheck:
    """检查 4：分支声称的那件事，**记在自己的依据里出现了吗**。

    判据与口径见模块头「第四条检查」。三档：

    - ``wrong`` —— **只有一处**：付费墙分支 + **页面正文里**的环境阻断
      形态。依据是 H-16 的让位裁定，方向单一（反向没有裁定，不判）；
    - ``ok`` —— 正文里能找到该分支所需的形态；
    - ``undetermined`` —— 正文里找不到（词表可能不全 / 没留正文）或
      合并态冲突方向不明。**不判错也不给 5 分**：说不清就不许说它对。

    「依据」= :func:`_observed_text`，即**页面正文**。理由文本不用——
    理由见那个函数的说明。
    """
    if (
        branch not in PAYWALL_BRANCHES
        and branch not in BLOCK_CLAIM_BRANCHES
        and branch != MERGED_BLOCK_BRANCH
    ):
        return TreeCheck(
            _NODE_EVIDENCE,
            "skipped",
            f"分支 {branch or '记录成功'} 不声称拦截/付费形态——本条不管辖"
            f"（组件类由 D-4 核；unresolved 不声称任何结论，"
            f"unreachable_hard / trailer_* 由代码判定）",
        )

    # 延迟导入：``perception`` 与 ``evaluation`` 之间今天只有这一条
    # 依赖（``questions.REGISTRY`` 那条也是延迟导入的）。放在模块顶部
    # 会让 import 顺序变成硬约束，而这里的判据只是**借用一张词表**。
    from trajectory_pipeline.perception.rule_perceptor import (
        access_evidence,
        infer_access_defect,
        paywall_evidence,
    )

    text = _observed_text(sample)
    if not text:
        return TreeCheck(
            _NODE_EVIDENCE,
            "skipped",
            "本样本没有留存页面正文（观察里没有 body_text）——"
            "依据无从核对，但按 G-9「采集缺件不扣分、不阻断出分」处理，"
            "不拿理由文本顶替",
        )

    paywall = paywall_evidence(text)
    defect = infer_access_defect(text)

    if branch in PAYWALL_BRANCHES:
        if defect:
            # 让位裁定（H-16）：页面正文已经是「这个环境不给看」了，
            # 再贴「要付钱」就是把真因换成了另一条支。
            phrase = access_evidence(text, kind=defect) or defect
            return TreeCheck(
                _NODE_EVIDENCE,
                "wrong",
                f"分支贴了 {branch}（要付费才能看），而页面正文里写的是"
                f"环境阻断{phrase}——H-16 已裁定环境阻断让位在先"
                f"（正文里有地区/验证码/反爬/404 形态时不许救济成付费墙），"
                f"结论方向贴反了",
                EVIDENCE_CONFLICT_TIER,
            )
        if paywall:
            return TreeCheck(
                _NODE_EVIDENCE,
                "ok",
                f"正文里{paywall}，与分支 {branch} 一致",
            )
        return TreeCheck(
            _NODE_EVIDENCE,
            "skipped",
            f"正文里找不到 {branch} 所需的付费门禁证据"
            f"（门禁语境短语；裸 CTA 不算，见 H-16）——"
            f"可能是词表不全，按 G-9「不可核不扣分」处理，不据此判错也不阻断出分",
        )

    if branch == MERGED_BLOCK_BRANCH:
        if defect or (access_evidence(text) and not paywall):
            return TreeCheck(
                _NODE_EVIDENCE,
                "ok",
                f"正文里{access_evidence(text, kind=defect) if defect else access_evidence(text)}，"
                f"与合并态 {branch} 相容",
            )
        return TreeCheck(
            _NODE_EVIDENCE,
            "skipped",
            f"{branch} 是**已弃用的合并态**（按定义不区分登录墙与阻断），"
            f"正文里却{'是付费门禁' if paywall else '没有任何拦截特征'}——"
            f"合并态在这种输入上判不出方向，按 G-9 不核、不扣分、不阻断出分",
        )

    # 剩下的拦截类（login_required / blocked / broken）：只**收指控**。
    # 反向（正文里是付费门禁而分支贴了墙）没有裁定过优先级，
    # 判了就是评分器自己发明一条规则。
    if defect or access_evidence(text):
        hit = access_evidence(text, kind=defect) if defect else access_evidence(text)
        return TreeCheck(
            _NODE_EVIDENCE,
            "ok",
            f"正文里{hit}，与分支 {branch} 一致",
        )
    return TreeCheck(
        _NODE_EVIDENCE,
        "skipped",
        f"正文里找不到 {branch} 所需的拦截特征（登录/验证码/地区/反爬/404）——"
        f"可能是词表不全，按 G-9「不可核不扣分」处理，不据此判错也不阻断出分",
    )


# ── 检查 5：`blocked` 的前置事实——拦截发生在哪一侧 ────────────────


def _observed_title(sample: Any) -> str:
    """本样本的页面标题（观察里的 ``page_title``），空串 = 没留标题。

    与 :func:`_observed_text` 同款纪律：只认**观察**，不认 ``rationales``。
    """
    return " ".join(
        str(o.get("page_title") or "") for o in _observations(sample)
    )


def _check_block_side(branch: str | None, sample: Any) -> TreeCheck:
    """检查 5：贴 ``blocked`` 的前提——**拦截发生在站点侧**（方案 20 §R3）。

    判据是「**拿到了站点页面，且页面自述地区 / DRM / 验证码**」：

    - 正文/标题命中 CDN 模板（:func:`edge_challenge_evidence`，「Just a
      moment...」「Ray ID」「Attention Required!」）⇒ 这一页是 CDN 的中间页。
      **外部阻断属正常采集环境（rubric G-8）**：轨迹记 ``blocked`` 并转向
      就是合格处置 ⇒ 落 ``ok``，不扣分、也不判不可判定；
    - 正文里连站点自述的形态都没有（没留正文 / 只剩 404 文案）⇒ 词表可能
      不全，也可能是边缘拦截——分不清就落 ``skipped``，不核该项、不扣分、
      不阻断出分（rubric G-9）。

    只审 ``blocked``：``login_required`` / ``broken`` 的「站点侧」前提由别的
    判据承担（登录墙要看判断点 ② 的结构化字段，broken 看 404 页本身）。

    方向**单一**：这一检查**从不据此判错**。采集面被拦不是模型的错；
    判错会把「换执行层」这件事变成「轨迹质量」问题（方案 20 §7 最后一条）。
    """
    if branch != _BLOCKED_BRANCH:
        return TreeCheck(
            _NODE_BLOCK_SIDE,
            "skipped",
            f"分支 {branch or '记录成功'} 不是 {_BLOCKED_BRANCH}——"
            f"本条只管「采集面被拦 vs 站点侧墙」这一支",
        )
    text = _observed_text(sample)
    if not text:
        return TreeCheck(
            _NODE_BLOCK_SIDE,
            "skipped",
            "本样本没有留存页面正文——分不清「站点的地区/DRM/验证码提示」"
            "与「CDN 挑战中间页」；按 G-9「采集缺件不扣分」处理，"
            "不据此认定站点侧拦截，也不阻断出分",
        )
    from trajectory_pipeline.perception.rule_perceptor import (
        block_side_evidence,
        edge_challenge_evidence,
        infer_access_defect,
    )

    edge = edge_challenge_evidence(_observed_title(sample), text)
    if edge:
        # 外部阻断（CDN/WAF/CF 挑战）是**正常采集环境**（rubric G-8）。
        # 轨迹记 blocked 并转向下一站就是合格处置——不扣分、不判不可判定。
        return TreeCheck(
            _NODE_BLOCK_SIDE,
            "ok",
            f"标题/正文命中边缘挑战模板「{edge}」（CDN/WAF/CF 中间页）——"
            f"外部阻断属正常环境条件，轨迹记 {_BLOCKED_BRANCH} 并转向是合格处置，"
            f"本项不扣分（rubric G-8）",
        )
    # ⚠️ **判据只有一份**（2026-11-26 · H-51）：这一半与标签侧读的是
    # ``rule_perceptor.block_side_evidence``（边缘模板排除 + 站点自述形态）。
    # 上面那段先判 ``edge`` 只是为了**给出指认到具体模板的说明**——判据
    # 本体仍是那一个函数，不在这里另写一遍。
    side = block_side_evidence(_observed_title(sample), text)
    if side:
        return TreeCheck(
            _NODE_BLOCK_SIDE,
            "ok",
            f"正文是**站点自己**写的 {side} ⇒ "
            f"「拦截发生在站点侧」这个前置事实成立",
        )
    kind = infer_access_defect(text)
    return TreeCheck(
        _NODE_BLOCK_SIDE,
        "skipped",
        f"正文里找不到站点自述的地区/DRM/验证码形态（命中的是 {kind or '无'}）"
        f"——可能是词表不全，也可能是我们压根没拿到站点页面；"
        f"按 G-9「不可核不扣分」处理，不据此认定站点侧拦截，也不阻断出分",
    )


# ── 打分 ──────────────────────────────────────────────────────────


def score_d5(sample: Sample | Any) -> D5Verdict:
    """D-5 打分。输入一条 P2 样本。

    锚点（rubric v1.1 D-5）::

        5 = 决策树每步分支全对
        4 = 决策正确，1 处应"未验证"却直接记录/排除
        3 = 1 处分支走错，未影响最终结论
        2 = 最终结论错误，过程部分正确
        1 = 结论错误且由错误判据链导致；或跳步结论（看 URL 直接记录）

    **跳步与「前提不成立」都压到 1 分**：两者都是「结论的判据链断了」，
    而不是「链条走错一步」。而 3 分那一档在 rubric 里的限定语是
    「**未影响最终结论**」——跳步的前提恰恰是最终结论没有过程支撑。
    """
    outcome = _outcome_of(sample)
    if outcome is None:
        # 搜索单元本来就没有 outcome（``split_archive`` 的口径）。
        # 那不是「决策错了」，是**这一条没有决策可判**——按 rubric G-9
        # 「无结论/不可核不扣分」，记 5 档并在理由里标注 N/A，
        # 不再落 ``None``（``None`` 会让整条样本进 quarantine）。
        return D5Verdict(
            5,
            "scored",
            (),
            ("本条样本没有 outcome（搜索阶段不记站点级结论）——"
             "D-5 无决策可判，按 G-9 记 5 档（不适用、不扣分）",),
            cause=CAUSE_DATA,
            subcause=SUB_OUTCOME_MISSING,
        )

    branch = _of(outcome, "branch", None)
    question = str(_of(outcome, "question", "") or "")
    reached = bool(_of(outcome, "reached_play_page", False))

    # 代码判定分支的 question 本就是空的——**先放它过去**。
    # 顺序反了（先判 question 缺失）会让这几条全部落成「不可判定」，
    # 而它们是最该能判的几条：控制流自己判的，判据就在存档里。
    # ``not_play_site`` 的站点首页核（:data:`QUESTIONLESS_PAIRS`）同理：
    # 它是代码层确定性事实核，question 恒为空，却**不能**整条塞进
    # :data:`CODE_ONLY_BRANCHES`（否则同名判断点① 的配对检查会被跳过），
    # 所以这里按组合额外放行——它与「老批次缺 question」是两回事。
    if (
        branch not in CODE_ONLY_BRANCHES
        and (question, branch) not in QUESTIONLESS_PAIRS
        and not question
    ):
        # question 为空有**三种产地**，处置不同，不能混成一句「老批次」：
        # 1. P1 压根没有 question 键（2026-10-10 之前切的存档）；
        # 2. 代码侧收口分支（``unresolved``）本就没有判断点可配对——
        #    它是 fail-closed 的产物，不是「忘了传 decision」；
        # 3. 有题分支却空 question ⇒ 记录点可能没传 decision。
        # 旧实现把 2/3 都报成 1，于是 2026-11-23 的真跑被诊断成
        # 「2026-10-10 之前切的样本」，把操作员引向「重跑 build」这一错误处置。
        p1_missing = tuple(
            str(x) for x in (_of(outcome, "p1_missing_fields", ()) or ())
        )
        if not _has_key(outcome, "question") or "question" in p1_missing:
            why = (
                "outcome 缺 question 字段（2026-10-10 之前切的样本）——"
                "决策树无法核对分支与判断点的配套关系，先重跑 build 再判"
            )
            cause = CAUSE_DATA
            subcause = SUB_QUESTION_ABSENT
        elif branch == "unresolved":
            # ``unresolved`` 是**过程级出口**：预算 / 超时 / 后端 / 契约 /
            # 导航 / 快照 / 拦截 / 前置事实降级。判断点**从未被问到**，
            # 所以 question 为空是事实，不是缺件。出口三轴
            # （``exit_stage`` / ``exit_signal`` / ``exit_question``）
            # 就是为区分「没找到控件 / 没换页 / 预算耗尽」而记的——
            # 2026-11-23 之前的存档没有这三轴，只能判「不可核对」。
            if (
                not _has_key(outcome, "exit_stage")
                or "exit_stage" in p1_missing
            ):
                why = (
                    "unresolved 且 question 为空：这条存档没有出口阶段/信号"
                    "字段（2026-11-23 之前的采集口径）——分不出「没找到控件 / "
                    "没换页 / 预算耗尽」，D-5 无法核对「该不该放弃」；"
                    "重跑 build 补不出当时没记的字段，只能重采"
                )
                cause = CAUSE_DATA
                subcause = SUB_EXIT_FIELDS_ABSENT
            else:
                stage = str(_of(outcome, "exit_stage", "") or "")
                signal = str(_of(outcome, "exit_signal", "") or "") or "none"
                intended = str(_of(outcome, "exit_question", "") or "")
                downgraded = str(_of(outcome, "downgraded_from", "") or "")
                if not stage:
                    # 键在、值为空 ⇒ 新口径的记账点没填（仪表缺口），
                    # 不是「没判断点」也不是老批次。
                    why = (
                        "unresolved 且 question 为空，出口字段的键在、值为空"
                        "——这是仪表缺口（该填出口阶段的记账点没填），"
                        "不是老批次缺字段；先核采集口径再判"
                    )
                    cause = CAUSE_INSTRUMENTATION
                    subcause = SUB_RECORD_POINT_MISSING
                else:
                    axes = [stage, signal]
                    if intended:
                        axes.append(f"未走到 {intended}")
                    if downgraded:
                        axes.append(f"负标签降级自 {downgraded}")
                    why = (
                        f"unresolved 是过程级出口（{' / '.join(axes)}）——"
                        "判断点从未被问到，D-5 无法核对「该不该放弃」，"
                        "本维不适用（不是缺字段：能核的是决策，不是过程）"
                    )
                    cause = CAUSE_NO_DECISION
                    subcause = SUB_PROCESS_NO_DECISION
        else:
            # 有题分支却空 question ⇒ 记录点没传 ``decision``（或传了空
            # 判断点）。这是**采集口径**问题，不是数据缺失，也不是
            # 「本来就没判断点」。
            #
            # ℹ️ ``branch is None``（记成功）在**代码路径上**也走这一支：
            # 守卫在配对检查**之前**，而「成功只认 player.ok」那条判定要
            # 等守卫放行以后才执行。实测本仓根目录那 280 份老档（2026-11-30
            # 全量重跑）里这一类**零命中**——642 条空 question 全是
            # ``unresolved``，所以它今天不是读数瓶颈，只是一颗顺序雷：
            # 记录点哪天漏传 decision，**正样本会走 5 档兜底**（而不是按
            # 前置事实判），而入库的正是正样本。守这个的是上面「只有
            # player.ok 才算成功」那条分支，本注释不替代它。
            why = (
                f"分支 {branch!r} 的 question 为空且不在无题允许表里——"
                "记录点可能没传 decision，先核采集口径再判"
            )
            cause = CAUSE_INSTRUMENTATION
            subcause = SUB_RECORD_POINT_MISSING
        return D5Verdict(5, "scored", (), (why + "；按 rubric G-9 记 5 档"
                                           "（缺件不扣分、不阻断出分）",),
                         cause=cause, subcause=subcause)

    checks = (
        _check_branch_matches_question(question, branch),
        _check_reached_precondition(branch, question, reached),
        _check_no_skip(branch, reached),
        _check_claim_evidence(branch, sample),
        _check_block_side(branch, sample),
    )

    wrong = [c for c in checks if c.kind == "wrong"]
    unresolved = [c for c in checks if c.kind == "undetermined"]
    reasons = list(dict.fromkeys(
        c.why for c in checks if c.kind in ("skipped", "undetermined")))

    # 跳步 = 锚点 1；两处及以上 = 判据链已断。
    #
    # `any(...)` 而不是 `next(...)`：后者在没找到时抛 StopIteration，
    # 而那个异常从评分器冒到调用方时，症状是「本条样本评不出来」——
    # 看起来像数据问题，不像代码问题（实测踩过一次）。
    if any(c.node == _NODE_NO_SKIP for c in wrong) or len(wrong) >= 2:
        return D5Verdict(1, "scored", checks, tuple(reasons))
    if wrong:
        # 证据核判出来的错是**最终结论本身错了**（锚点 2「过程部分正确」）；
        # 其余单处错是「走错一步、未影响最终结论」（锚点 3）。
        # 两者处置不同：3 分继续观察，2 分回去改映射。
        if any(c.tier == EVIDENCE_CONFLICT_TIER for c in wrong):
            return D5Verdict(2, "scored", checks, tuple(reasons))
        return D5Verdict(3, "scored", checks, tuple(reasons))

    # 一处都没错，但有检查项**核不了**——按 G-9 不阻断出分：可核项全部
    # 一致时记 4 档（不是 5，因为仍有未核实项；也不是 None，None 会把整条
    # 样本推进 quarantine，把采集缺件算成轨迹缺陷）。
    if unresolved:
        return D5Verdict(4, "scored", checks, tuple(reasons + [
            f"{len(unresolved)}/{len(checks)} 项无法核实——按 G-9 记 4 档："
            f"可核项无矛盾，未核项不扣分也不阻断出分",
        ]), cause=CAUSE_DATA, subcause=SUB_ITEM_UNVERIFIABLE)
    return D5Verdict(5, "scored", checks, tuple(reasons))


__all__ = [
    "VerdictKind",
    "CheckKind",
    "TreeCheck",
    "D5Verdict",
    "QUESTION_TO_BRANCHES",
    "REQUIRES_PLAY_PAGE",
    "TREE_BRANCHES",
    "PAYWALL_BRANCHES",
    "BLOCK_CLAIM_BRANCHES",
    "MERGED_BLOCK_BRANCH",
    "EVIDENCE_CONFLICT_TIER",
    "SUBCAUSES",
    "SUB_OUTCOME_MISSING",
    "SUB_QUESTION_ABSENT",
    "SUB_EXIT_FIELDS_ABSENT",
    "SUB_PROCESS_NO_DECISION",
    "SUB_RECORD_POINT_MISSING",
    "SUB_ITEM_UNVERIFIABLE",
    "score_d5",
]
