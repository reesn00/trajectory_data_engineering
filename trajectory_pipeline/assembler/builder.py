"""P2 落盘——``assembler.schema.split_archive`` 的产物写出。

设计纪律
--------

1. **切条逻辑不住这里。** :mod:`~trajectory_pipeline.assembler.schema`
   是 :func:`trajectory_pipeline.assembler.schema.split_archive` 的
   **唯一**所有者。builder 只负责「把内存里的 :class:`Sample` 变成磁盘上的
   JSON 文件」——切错了修 schema，不在 builder 里打补丁。
2. **读 P1 按文件格式，不 import executor。** 与 ``assembler/schema.py``
   同一条纪律。理由（见 ``01-架构总览.md`` §模块 5）：P1 贵、P2 便宜，
   重建一批 P2 必须独立于 executor 的当前版本。由
   ``tests/contract/test_p2_contract.py::TestNoExecutorImport`` 用 AST 强制。
3. **训练态观察走 :mod:`~trajectory_pipeline.assembler.observation_view`，
   不重新发明裁剪。** P1 是**取证态**（正文预算 200000 字符、200 元素、
200 链接——H-41 阶段 1 抬上来的数），P2 是**训练态**（默认 ``semantic``
   按精炼旁挂里模型选出的行逐字重建；``full`` 完整保留 P1；``window``
   按 agent 运行时回执的窗口投影）。两边各取
   所需，但裁剪规则只在 observation_view 一处。builder 调 ``render()``，
   不调 ``view.limits``。
   ⚠️ **观察是「渲染完再交给 ``to_json``」的**（方案 26 §6.3 #10）：
   :meth:`schema.Sample.to_json` 默认**不写观察**——P2 落盘的**唯一**路径
   就是本模块的 :func:`_sample_to_json`。
4. **写原子化。** 先写 ``.json.tmp``、``os.replace`` 覆盖目标。
   批次中断不会留下半截 P2 文件——而半截 P2 比缺 P2 更难查（文件名
   存在但读不出 JSON）。
5. **样本级错误不打断整批。** 一条样本序列化失败，**记进 ``skipped`` 返回**，
   后续样本继续；不让「这一条 body 里恰好有 U+FFFD」让整批重建作废。
   选档由调用方决定下一步（典型：记一行警告、重跑这条 source_archive）。

落盘形状
--------

::

    output/pipeline/samples/<sample_id>.json

``sample_id`` 已含 ``__``（``task_id__run_id__unit``），目录扁平无嵌套。
一份存档切出 N 条 → N 个文件、id 全在该 P1 唯一对应，**没有**「按 task
分组二级目录」。

返回
----

:class:`BuildReport`——按档案分别计切条数、跳过数、降级样本数。
调用方拿这份报告打日志 / 写进 batch metadata / 触发门禁。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from trajectory_pipeline.assembler import failclosed, observation_view, pool
from trajectory_pipeline.assembler.schema import (
    RATIONALE_ERA_POST_HOC,
    RATIONALE_ERA_PRE_ACTION,
    ActionView,
    Sample,
)
from trajectory_pipeline.common import refine_sidecar

#: 样本落盘根。**与 :data:`trajectory_pipeline.executor.archive.DEFAULT_ROOT`
#: 同根**：所有产物收在 ``trajectory_pipeline/output/pipeline/``，与
#: 存量 v1 的 ``output/`` 完全隔离（D8）。
#:
#: 刻意**自定字面量**而不 import executor：assembler 不 import executor 是
#: 契约（``tests/contract/test_p2_contract.py::TestNoExecutorImport``），
#: 改 executor 的产物根时**也**要同步改这里——靠人盯。
DEFAULT_SAMPLES_PARENT = "pipeline"
DEFAULT_SAMPLES_DIRNAME = "samples"

#: **缺件负样本线**的目录名。落在 ``output/pipeline/`` 下，**与
#: :data:`DEFAULT_SAMPLES_DIRNAME` 平级但不同名**。
#:
#: ⚠️ **必须与主池分开**：这条线里的样本是**故意阉割过的观察**（人造成
#: 的缺件），混进主池就是在教模型「这个站点没有播放控件」——那是**假
#: 事实**。主池的读侧（``storage.read_p3`` 之类）**扫不到这个目录**，
#: 训练方要显式挑才会用到它。
#:
#: ⚠️ **目录名带 ``failclosed``** 是为了让「池里多了个目录」这件事在
#: ``ls`` 下一眼可见——起个像 ``samples2`` 的名字 ⇒ 读的人以为
#: 「主池分了两批」⇒ 于是把两批混着训练。
DEFAULT_FAILCLOSED_DIRNAME = "failclosed_samples"


def failclosed_dir(root: str | Path | None = None) -> Path:
    """``failclosed_samples/`` 目录的绝对路径——**缺件负样本线**的落点。

    ⚠️ ``parents[1]`` 的坑同 :func:`samples_dir`（写成 ``parents[2]``
    会落到仓库根的 ``output/pipeline/``——CLAUDE.md 明令禁止碰的存量
    产物目录，而且**不报错**）。
    """
    if root is None:
        root = Path(__file__).resolve().parents[1] / "output" / DEFAULT_SAMPLES_PARENT
    return Path(root) / DEFAULT_FAILCLOSED_DIRNAME


def samples_dir(root: str | Path | None = None) -> Path:
    """``samples/`` 目录的绝对路径。

    ``root=None`` 时取 ``trajectory_pipeline/output/pipeline/samples/``——
    与 :data:`trajectory_pipeline.executor.archive.DEFAULT_ROOT` 同根，
    但**不走 executor 的 import 边界**（assembler 不 import executor 是契约）。

    ⚠️ **``parents[1]`` 不是 ``parents[2]``**：``__file__`` 在
    ``trajectory_pipeline/assembler/builder.py``，``parents[1]`` 才是
    ``trajectory_pipeline/`` 包根。写成 ``parents[2]`` 会落到**仓库根**的
    ``output/pipeline/``——CLAUDE.md 明令禁止碰的存量产物目录，
    而且**不报错**：``build_all`` 只是遍历到空目录、返回 0 条，
    看起来像「这批没切出样本」。由
    ``tests/unit/test_builder.py::Test产物根`` 盯住。
    """
    if root is None:
        root = Path(__file__).resolve().parents[1] / "output" / DEFAULT_SAMPLES_PARENT
    return Path(root) / DEFAULT_SAMPLES_DIRNAME


# ── 报告 ──────────────────────────────────────────────────────────

#: ``--rationale-era`` 的「不过滤」取值。**不写成空串**：空串在
#: :attr:`~trajectory_pipeline.assembler.schema.Sample.rationale_era`
#: 里已经有含义（**没有可判的 rationale**），拿它同时表示「全部」会让
#: 两个概念共用同一个字面量，而报表上分不出「筛了但没有」与「没筛」。
ERA_ALL = "all"


@dataclass(frozen=True, slots=True)
class RenderCounts:
    """**渲染模式**的记账（报表上必须看得见）。

    ⚠️ **语义模式整批静默回退**是本仓库最贵的那类 bug：回退后的产物与
    ``full`` **逐字一致** ⇒ 报表上看不出异常 ⇒ 读的人以为「语义渲染
    跑过了」，真相是「一条都没走通」。⇒ 回退**必须**单独计数并印出来
    （方案 26 §6.3 的「报账」纪律）。

    - ``total``：渲染出来的观察条数；
    - ``semantic``：**真走了语义渲染**的条数（模型选的内容进了语料）；
    - ``fallback``：**请求了语义模式但完整保留原文**的条数；
    - ``window``：**走了窗口投影**（默认档）的条数；
    - ``window_cut``：其中**真的被窗口切掉过东西**的条数（``truncated.view``
      为真 ⇒ 训练文本带 ``[内容不完整: 本次裁剪]``）。单列一笔：默认档下
      「没切」与「切了」在产物上只差一个标记，报表上不印就看不见。
    """

    total: int = 0
    semantic: int = 0
    fallback: int = 0
    window: int = 0
    window_cut: int = 0


@dataclass(frozen=True, slots=True)
class ArchiveBuildResult:
    """单份 P1 存档的落盘结果。"""

    archive: str
    sample_count: int = 0
    written: int = 0
    skipped: tuple[str, ...] = ()  # 序列化失败 / 被口径筛掉的 sample_id
    degraded: int = 0  # degraded_from 非空的条数
    negatives: int = 0  # outcome.branch ∈ 真负样本分支的条数
    #: 切出来的样本按 rationale 口径分代计数（**筛之前**的账）。
    #: 筛掉的也计进来：这份报表要说的是「这批数据是什么」，
    #: 而不只是「这次写了什么」。
    pre_action: int = 0
    post_hoc: int = 0
    era_skipped: int = 0  # 被 ``--rationale-era`` 筛掉的条数
    #: **访问级剔除**（方案 23 A10 / R4-2）：整条 unit 访问了任务声明的
    #: 被排除平台。``excluded_units`` 是条数，``excluded_detail`` 是
    #: ``(unit, platform)`` 明细——只报数会让「剔了哪些」不可审计。
    excluded_units: int = 0
    excluded_detail: tuple[tuple[str, str], ...] = ()
    #: **旧面默认不重渲染**（owner 裁定 2026-11-10）而没落盘的条数。
    #: 单独计数而不是混进 ``skipped``：处置不同（``--include-legacy``
    #: 才重建），混在一起印就等于没印。
    legacy_skipped: int = 0
    #: **判分不可信 ⇒ 不出样本**（2026-11-11，H-31）。单列而不是混进
    #: ``skipped``：处置不同（修好后端重跑，而不是重渲染这条），
    #: 而且它**不是「这条切不出来」**——P1 证据原样在盘上。
    judgement_untrusted: bool = False
    #: **缺用户轮次 ⇒ 不出样本**（fail-closed，2026-11-27）。单列而不是混进
    #: ``skipped``：处置不同（要重采/重生成带 ``user_prompt`` 的那条，而
    #: 不是重渲染），且它**不是「这条切不出来」**——P1 证据原样在盘上。
    #: ⚠️ 与 ``degraded`` 分开印：降级是「缺件但仍可用」，这里是「缺件且
    #: 不可用」，合并成一行会把两种结论读成一种。
    user_prompt_missing: int = 0
    #: **本轮该产出**的样本 id（通过了口径筛选 + 交付面）。
    #:
    #: ⚠️ **是「该产出」不是「写出了」**：默认不覆盖时已存在的文件是
    #: **跳过**而不是**没产出**——拿「写出的」当名单会把整池都判成残留。
    #: 这份名单是 H-33 清点交付目录的**唯一依据**。
    produced_ids: tuple[str, ...] = ()
    #: **语义渲染的记账**（H-41 阶段 2）。⚠️ **回退必须单独计数**——
    #: 回退后的产物与 full 模式 逐字一致，混进别的计数里就分不出来
    #: 「跑过了」与「压根没跑通」。
    semantic_observations: int = 0
    semantic_fallbacks: int = 0
    #: **窗口投影**（默认档）的观察条数，与其中**真的被窗口切过**的条数。
    #: 单列：默认档下「没切」与「切了」在产物上只差一个 ``truncated.view``，
    #: 报表上不印就看不见「这批训练观察有多少不是整页」。
    window_observations: int = 0
    window_cut: int = 0


@dataclass(frozen=True, slots=True)
class BuildReport:
    """整批落盘汇总。"""

    archives: tuple[ArchiveBuildResult, ...]
    total_samples: int = 0
    total_written: int = 0
    total_skipped: int = 0
    sample_dir: str = ""
    total_pre_action: int = 0
    total_post_hoc: int = 0
    total_era_skipped: int = 0
    #: 访问级剔除的总账（R4-2）：整条 unit 没了，不是单步。
    total_excluded_units: int = 0
    #: **旧面默认不重渲染**（owner 裁定 2026-11-10）而没落盘的总条数。
    #: 必须是报表上的**独立一行**——「池里 legacy 为空」有两种成因
    #: （没数据 / 有数据但按口径不渲染），混进别的计数里就分不出来了。
    total_legacy_skipped: int = 0
    #: **判分不可信（LLM 熔断）而没出样本的存档数**（H-31）。
    #: 单列一行：它与「切不出轨迹」「被反爬拦」是三件事，
    #: 处置各不相同（修后端重跑 / 补数据 / 换引擎加间隔）。
    total_judgement_untrusted: int = 0
    #: **缺用户轮次而没出样本的总条数**（fail-closed，2026-11-27）。
    #: 必须是报表上的**独立一行**：它与「降级 N 条」是两种结论
    #: （不可用 vs 缺件仍可用），融合成一栏就把「这批语料被挡掉多少」
    #: 读成「这批语料有多少是降级的」。
    total_user_prompt_missing: int = 0
    #: **语义渲染的观察条数**（H-41 阶段 2）：真走了语义渲染的条数。
    total_semantic_observations: int = 0
    #: **语义渲染回退的条数**（H-41 阶段 2）：请求了语义模式但**回退
    #: 完整保留原文**的条数。⚠️ 独立一行——回退的产物与 full 模式 逐字一致，
    #: 混进别的计数里就分不出「跑过了」与「压根没跑通」。
    total_semantic_fallbacks: int = 0
    #: **窗口投影**（默认档）的观察总条数，与其中**被窗口切过**的总条数。
    total_window_observations: int = 0
    total_window_cut: int = 0
    #: **因「不在本轮名单」被移进隔离区**的样本 id（H-33）。
    #: ⚠️ **这是报表上的独立一行**：交付目录里躺着多少「本轮没产出」的旧产物，
    #: **在 build 的输出里必须看得见**——否则读的人只能靠数目录才发现，
    #: 而它在报告上完全隐形。
    #:
    #: ⚠️ 用一个**清点结果对象**（:class:`trajectory_pipeline.assembler.pool.
    #: StaleSweep`）承载，而不是散成几个字段：它同时带
    #: **留了多少 / 移走了哪些 / 为什么没清点**——「没清点」与
    #: 「清点了、没有残留」在报表上**长得一模一样**，不捆在一起就分不出来。
    sweep: pool.StaleSweep | None = None

    @property
    def ok(self) -> bool:
        """没有任何样本被跳过。样本数与写出数相等就 OK。"""
        return self.total_skipped == 0

    @property
    def mixed_era(self) -> bool:
        """这一批里**两种口径同时存在**。

        混批不是「有点小瑕疵」：模型看到的是「有时可以未卜先知、有时不行」，
        而报表上表现为分数略降——比全错更难发现。所以调用方必须把它
        印出来，不能只在数字里存在（见 ``cmd_build``）。
        """
        return self.total_pre_action > 0 and self.total_post_hoc > 0

    def by_archive(self) -> Mapping[str, ArchiveBuildResult]:
        return {a.archive: a for a in self.archives}


# ── 单样本 → JSON ──────────────────────────────────────────────────


def _action_keep(action: ActionView) -> tuple[str, ...]:
    """一个动作的**可读目标**（点击名 / 导航网址），用于观察渲染保真。

    R1-2 的硬要求：下一步动作的目标必须在同一条训练回执里看得见。
    目标进 ``keep`` 后由 :func:`observation_view.render` 无条件保留；
    否则限量会把「点了一个观察里没有的东西」写进训练样本。
    """
    target = action.target or {}
    name = str(target.get("name") or target.get("label") or "").strip()
    url = str((action.params or {}).get("url") or "").strip()
    return tuple(x for x in (name, url) if x)


def _observation_keeps(actions: Sequence[ActionView], count: int) -> list[tuple[str, ...]]:
    """第 ``i`` 条观察之后**下一个可见动作**的目标。

    ``infrastructure`` 步不产生训练消息（P3 第 2 条判断），所以跳过它们。
    最后一条观察之后没有动作 ⇒ 空元组。
    """
    keeps: list[tuple[str, ...]] = []
    for i in range(count):
        keep: tuple[str, ...] = ()
        for action in actions[i + 1:]:
            if action.origin == "infrastructure":
                continue
            keep = _action_keep(action)
            if keep:
                break
        keeps.append(keep)
    return keeps


def _sample_to_json(
    sample: Sample,
    *,
    refined: Mapping[str, Any] | None = None,
    mode: str = observation_view.DEFAULT_VIEW_MODE,
) -> dict[str, Any]:
    """把 :class:`Sample` 序列化成可落盘 dict。

训练态观察是 :func:`observation_view.render` 的产物——默认按精炼旁挂
    里模型选出的行逐字重建（``semantic``，旁挂不可用时整条回退 ``full``），
    ``full`` 完整保留 P1 正文、元素和链接，``window`` 按运行时回执的窗口
    投影。**不**直接
    ``sample.to_json()`` 的 ``observations`` 字段，因为那条会保留 P1 全文——而 P2 是给模型看的，
    不是给门禁看的。

    ⚠️ **观察是「渲染完再交给 to_json」的**（H-41 阶段 2 · 方案 26 §6.3
    #10）：:meth:`schema.Sample.to_json` 现在**默认不写观察**——P2 落盘
    的**唯一**路径就是本函数。这样「规则裁过的正文」与「压根没裁过的
    全文」在产物上**不会长得一样**：前者带 ``limits`` 留痕，后者压根
    出不来。

    三条随样本传下去的口径（方案 23 R1）：

    - ``focus``：任务片名——正文摘要优先保留相关行；
    - ``keep``：**下一个可见动作的目标**——限量不许把它裁掉；
    - ``action_error``：本步动作的失败原因——与采集降级分列。

    ``refined`` 是**精炼旁挂索引**：按候选集哈希定位。
    有它且 ``mode="semantic"`` 时，按模型选择逐字重建；不可用则整条
    回退完整原文。见
    :func:`trajectory_pipeline.assembler.observation_view.render`。

    ``mode`` 是**渲染模式**：``window``（默认，按 agent 运行时回执的窗口
    投影）、``full``（完整保留原文）或 ``semantic``（模型只做删除，失败
    回退原文）。
    """
    raw_observations = list(sample.observations)
    focus = (sample.title,) if sample.title else ()
    keeps = _observation_keeps(list(sample.actions), len(raw_observations))
    errors = [
        sample.step_errors[i] if i < len(sample.step_errors) else ""
        for i in range(len(raw_observations))
    ]
    rendered = observation_view.render_all(
        raw_observations,
        focuses=[focus] * len(raw_observations),
        keeps=keeps,
        action_errors=errors,
        refined=refined,
        mode=mode,
    )
    return sample.to_json(observations=rendered)


# ── 单条样本落盘 ──────────────────────────────────────────────────


def _count_render_modes(observations: Any) -> RenderCounts:
    """数各渲染档的观察条数（语义成功 / 语义回退 / 窗口投影 / 窗口切过）。"""
    total = semantic = fallback = window = window_cut = 0
    for obs in observations or ():
        if not isinstance(obs, Mapping):
            continue
        total += 1
        if obs.get("semantic_fallback"):
            fallback += 1
        elif obs.get("view_mode") == observation_view.VIEW_MODE_SEMANTIC:
            semantic += 1
        elif obs.get("view_mode") == observation_view.VIEW_MODE_WINDOW:
            window += 1
            if (obs.get("truncated") or {}).get("view"):
                window_cut += 1
    return RenderCounts(
        total=total, semantic=semantic, fallback=fallback,
        window=window, window_cut=window_cut,
    )


def _write_one(
    sample: Sample,
    target_dir: Path,
    *,
    refined: Mapping[str, Any] | None = None,
    mode: str = observation_view.DEFAULT_VIEW_MODE,
) -> tuple[bool, str | None, RenderCounts]:
    """写一条样本到 ``target_dir / <sample_id>.json``。

    Returns:
        ``(ok, skip_reason, counts)``——写成功 ``(True, None, 计数)``；
        失败 ``(False, reason, 空计数)``，**不抛异常**，让整批不被一条
        样本卡住。
    """
    sample_id = sample.sample_id
    target = target_dir / f"{sample_id}.json"
    tmp = target_dir / f"{sample_id}.json.tmp"
    try:
        payload = _sample_to_json(sample, refined=refined, mode=mode)
        counts = _count_render_modes(
            (payload.get("six") or {}).get("observations")
        )
        blob = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        return False, f"序列化失败：{type(exc).__name__}: {exc}", RenderCounts()
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        tmp.write_text(blob, encoding="utf-8")
        os.replace(tmp, target)
    except OSError as exc:
        # 残留的 .tmp 留着无所谓——下次重建会覆盖。**不删**：删错了
        # 等于把唯一能恢复的中间产物一并擦掉。
        return False, f"写盘失败：{type(exc).__name__}: {exc}", RenderCounts()
    return True, None, counts


# ── 分支判定 ──────────────────────────────────────────────────────


#: 真负样本分支。**与 :data:`trajectory_pipeline.executor.branches.NON_SAMPLE_BRANCHES`
#: 和 :data:`trajectory_pipeline.executor.branches.COLLECTION_SIDE_BRANCHES`
#: 互补**：这里列的是「既不是『没判出来』、也不是『这次没看到』、
#: **确实进负样本池**」的那部分。
#:
#: 必须自己持有一份而**不 import executor**——P2 不 import executor 是契约
#: （P2 同样不 import 上游的 ``perception``：P2 在感知层下游）。
#: 两份表的**同步靠测试强制**（``tests/unit/test_builder.py`` 里
#: ``test_NEGATIVE_SAMPLE_BRANCHES与executor对得上``）——那张测试断言的是
#: **集合相等**，少一支多一支都红。
#:
#: ⚠️ **这张表少一支的后果是「报表少算」，不是「样本不入池」**——
#: 并池走 executor 侧
#: :attr:`~trajectory_pipeline.executor.branches.SiteOutcome.is_negative_sample`
#: （两段排除），与本表**各算各的**。2026-10-28 实测（同一批
#: **126 份存档 / 1227 条 P2 样本**，两张表各量一次）：旧窄表（7 支）
#: 报 **155** 条，本表（16 支）报 **322** 条 ⇒ **少算 167 条**
#: （128 ``subscription_wall`` + 37 ``login_wall_or_blocked``
#: + 2 ``trailer_only``）；``cli check-archives`` 用的是 executor 侧判据
#: ⇒ **两个报表对同一件事给出两个数**，读的人只能猜哪个对。
#: ⚠️ **补进去的 9 支里只有 3 支带样本**（其余 6 支在本语料里样本数为 0）
#: ⇒ 「改了表却没动数」是可能的 ⇒ **别拿条数当「改没改对」的证据**，
#: 要看**分支集合**。
#:
#: 改名要同时改 :mod:`trajectory_pipeline.executor.branches.BRANCH_LABELS`。
#:
#: ⚠️ **``blocked`` 不在这张表里**（2026-10-26 · R1）。``NON_SAMPLE_BRANCHES``
#: 之外还有**第二段排除**：executor 侧
#: :data:`trajectory_pipeline.executor.branches.COLLECTION_SIDE_BRANCHES`
#: ——「这次没看到」不是「这里看不了」。一次反爬拦截对站点性质零信息
#: （同一 camoufox 指纹、同一天，10 个判过 CF 挑战的目标里 6 个当天
#: 就进得去），而四周前同一机制产出的 4 条「CF 挑战页 ⇒ no_play_control」
#: 正是这套判据下最贵的那类假负样本。
NEGATIVE_SAMPLE_BRANCHES: frozenset[str] = frozenset(
    {
        # ── 判断点 ①：候选本身不是「这里看不了」的地方 ──
        "not_play_site",  # 不是播放站点
        "not_aggregator",  # 不是影视聚合站 / 导航站
        "aggregator_no_entries",  # 聚合站上没有正式影视站入口
        "not_article",  # 不是文章 / 社区讨论页
        "article_no_links",  # 文章页没有可引荐的影视站外链
        "no_site_search",  # 首页型候选没有站内搜索框
        "site_search_no_results",  # 站内搜索未产出任何子候选
        # ── 判断点 ②：站本身的问题 ──
        "unreachable_hard",  # 站点不可达（DNS 解析失败 / 连接被拒）
        "broken",  # 内容损坏（404 / 媒体不可解码 / duration=0）
        "login_required",  # 登录后可免费观看（agent 无登录态）
        "subscription_wall",  # 有播放页，但需订阅/付费
        # ── 判断点 ③：页面上没有播放控件 ──
        "no_play_control",
        # ── 判断点 ④：控件在，但确认不了能不能用 ──
        "component_unverified",
        "partial_free",  # 有免费部分（试看/预告），完整内容需付费
        "wrong_content",
        "trailer_only",  # 只有预告片，播放资源不存在
        # ── 已废弃的合并态：仍在池里（34 行）⇒ 仍算真负样本 ──
        "login_wall_or_blocked",
    }
)


def _sample_id_of_archive(archive_name: str) -> str:
    """存档文件名 → 它该有的 ``sample_id``（``<task_id>__<run_id>``）。

    与 :func:`trajectory_pipeline.assembler.schema.sample_id` +
    :func:`~trajectory_pipeline.assembler.schema.run_id_of` **同口径**
    （``.reviewed`` 不算 run_id 的一部分 ⇒ 复核档与原档映射到**同一个**
    sample_id）。

    用在 H-33 清点上：**本轮没点名的存档**，它的产物**不是**陈旧残留
    （它只是这轮没被构建）⇒ 得知道它对应哪个 id 才能**保守保留**它——
    **按存档名推**（id 与存档名同构，方案 23），不开文件读
    （读不出就猜了）。
    """
    stem = Path(archive_name).stem
    if stem.endswith(".reviewed"):
        stem = stem[: -len(".reviewed")]
    task_id = stem.split("__", 1)[0]
    run_id = stem.split("__", 1)[1] if "__" in stem else stem
    return f"{task_id}__{run_id}"


def _is_negative(branch: str | None) -> bool:
    """``branch`` 是不是真负样本。``None`` = 成功，不是负样本。"""
    return branch is not None and branch in NEGATIVE_SAMPLE_BRANCHES


# ── 单份 P1 → N 个 P2 ─────────────────────────────────────────────


def build_from_archive(
    archive_path: str | Path,
    *,
    root: str | Path | None = None,
    overwrite: bool = False,
    era_filter: str = ERA_ALL,
    include_legacy: bool = False,
    refined_dir: str | Path | None = None,
    mode: str = observation_view.DEFAULT_VIEW_MODE,
) -> ArchiveBuildResult:
    """把一份 P1 存档切成 N 条样本并落盘。

    Args:
        archive_path: P1 存档路径（``T001__<run_id>.json``，也可以是
            ``<run_id>.reviewed.json``——**由调用方决定读哪一份**，
            见 :func:`build_all`）。
        root: 输出根；``None`` 时取 executor 的 :data:`DEFAULT_ROOT`。
        overwrite: 目标 P2 已存在时是否覆盖。**默认 False**——重建批
            不该悄悄把别人刚标好的样本抹掉。批量重建时显式传 True。
        era_filter: 只落这一代口径的样本（:data:`ERA_ALL` = 不筛）。
            用它是为了**构建同口径批次**：混批的伤害见
            :attr:`BuildReport.mixed_era`。筛掉的记进 ``skipped``
            并单独计数，**不静默消失**。
        include_legacy: **旧面也渲染**（默认 False）。旧面是只读存量
            （owner 裁定 2026-11-10）：默认**不重渲染**——否则清过的
            legacy 池会自己长回来，而读的人只看到「又多了 N 份」。
            按需重建旧批次时显式传 True。
        refined_dir: **精炼旁挂目录**（方案 25）。``None`` = 不做精炼
            （默认，行为与今天逐字一致）；给了就按**存档名**读旁挂
            （``<refined_dir>/<archive>.json``），读不到 = 这份没精炼过
            ⇒ 这份保留完整原文。
        mode: **渲染模式**：``window``（默认，按 agent 运行时回执的窗口
            投影）、``full``（完整保留原文）或 ``semantic``（模型只做删除，
            失败回退原文）。

    Returns:
        单份存档的落盘结果。**异常只发生在档本身坏到切不出**（已
        :class:`P1ShapeError` 形态）；**写盘失败**走 :attr:`ArchiveBuildResult.skipped`。
    """
    p = Path(archive_path)
    # 分池（方案 23 R3-3）：交付面落 ``samples/``，旧面落
    # ``legacy/<surface>/samples/``。面来自样本自己的 ``tool_surface``
    # （P2 schema 折算，永远是具体面）——认不出的面 :func:`pool.pool_root` 抛。
    base_root = samples_dir(root).parent

    name = p.name
    #: **精炼旁挂**（方案 25）：读不到就是没精炼过（旁挂是派生物，
    #: 坏了就当没有）⇒ 这份走完整保留原文，行为与今天逐字一致。
    refined = refine_sidecar.load_index(refined_dir, name)
    split = _split_one(p)
    samples = list(split.samples)

    written = 0
    skipped: list[str] = []
    degraded = 0
    neg = 0
    era_skipped = 0
    legacy_skipped = 0
    user_prompt_missing = 0
    #: **本轮该产出**的样本 id（H-33 清点用）。见
    #: :attr:`ArchiveBuildResult.produced_ids` 的口径说明。
    produced: list[str] = []
    #: **语义渲染的记账**（H-41 阶段 2）：真走了语义渲染的条数 与
    #: **回退了完整保留原文**的条数。⚠️ 分两笔——回退后的产物与 full 模式
    #: 逐字一致，混在一起就看不出「语义渲染到底跑没跑通」。
    semantic_observations = 0
    semantic_fallbacks = 0
    #: **窗口投影**（默认档）的两笔账：走了窗口的条数 / 其中被切过的条数。
    window_observations = 0
    window_cut = 0
    # 分代账按**切出来的样本**记，不受过滤与 overwrite 影响：
    # 它描述的是「这份存档里有什么」。
    pre_action = sum(1 for s in samples
                     if s.rationale_era == RATIONALE_ERA_PRE_ACTION)
    post_hoc = sum(1 for s in samples
                   if s.rationale_era == RATIONALE_ERA_POST_HOC)
    for s in samples:
        if era_filter != ERA_ALL and s.rationale_era != era_filter:
            era_skipped += 1
            skipped.append(f"{s.sample_id} (rationale_era={s.rationale_era or '无'})")
            continue
        # 旧面默认**不重渲染**（owner 裁定 2026-11-10）：旧面是只读存量，
        # 不自己长回来。认不出的面在这里抛（``pool.should_render``）——
        # 不猜，也不静默当成「旧面」跳掉。
        if not pool.should_render(s.tool_surface, include_legacy=include_legacy):
            legacy_skipped += 1
            skipped.append(
                f"{s.sample_id} (旧面 {s.tool_surface}：{pool.LEGACY_SKIP_REASON})"
            )
            continue
        # ── **缺用户轮次 ⇒ 不出样本**（fail-closed，2026-11-27）──────
        # 没有用户开口那句，六件套第 ③ 件就是空的，而 system prompt 写着
        # 「拿到用户的诉求」⇒ 上下文自相矛盾：模型学到的是「在没有任何
        # 诉求的情况下自己去搜片名」。这不是「缺件但仍可用」，是**这条
        # 轨迹不该进训练集**——所以它**不**进 ``produced``（清点交付目录
        # 时它的旧产物该被移走，而不是按「本轮该产出」留下）。
        #
        # ⚠️ **不能拿 title 补**：补出来的那句是**用户没说过的话**，
        # 而 persona 的指代方式正是要测的偏差（persona/renderer.py「核心
        # 要求必须用 initial_request」）⇒ 补 = 伪造用户轮次。
        if not str(s.user_prompt or "").strip():
            user_prompt_missing += 1
            skipped.append(f"{s.sample_id} (缺用户轮次 user_prompt：不出样本)")
            continue
        # 过了口径筛选 + 交付面 ⇒ **本轮该产出**这条（哪怕这次没写盘——
        # 默认不覆盖时它已经躺在目录里，那不叫「没产出」，叫「跳过」）。
        produced.append(s.sample_id)
        out_dir = samples_dir(pool.pool_root(base_root, s.tool_surface))
        out_dir.mkdir(parents=True, exist_ok=True)
        if not overwrite and (out_dir / f"{s.sample_id}.json").exists():
            # 不覆盖：等价于「这条已落盘」。计入 skipped 以便调用方感知
            # 「没有真重建」。理由见 overwrite 默认值注释。
            skipped.append(s.sample_id)
            continue
        ok, reason, counts = _write_one(s, out_dir, refined=refined, mode=mode)
        if not ok:
            assert reason is not None
            skipped.append(f"{s.sample_id} ({reason})")
            continue
        written += 1
        semantic_observations += counts.semantic
        semantic_fallbacks += counts.fallback
        window_observations += counts.window
        window_cut += counts.window_cut
        if s.degraded_from:
            degraded += 1
        if s.outcome is not None and _is_negative(s.outcome.branch):
            neg += 1
    return ArchiveBuildResult(
        archive=name,
        sample_count=len(samples),
        written=written,
        skipped=tuple(skipped),
        degraded=degraded,
        negatives=neg,
        pre_action=pre_action,
        post_hoc=post_hoc,
        era_skipped=era_skipped,
        excluded_units=len(split.excluded),
        excluded_detail=split.excluded,
        judgement_untrusted=bool(getattr(split, "judgement_untrusted", False)),
        user_prompt_missing=user_prompt_missing,
        legacy_skipped=legacy_skipped,
        produced_ids=tuple(produced),
        semantic_observations=semantic_observations,
        semantic_fallbacks=semantic_fallbacks,
        window_observations=window_observations,
        window_cut=window_cut,
    )


def _split_one(p: Path):
    """对单文件调 :func:`split_archive_report` 并校验。坏档抛 :class:`P1ShapeError`。"""
    from trajectory_pipeline.assembler.schema import (
        P1ShapeError,
        SplitResult,
        split_archive_report,
    )

    try:
        return split_archive_report(p)
    except P1ShapeError:
        raise
    except (OSError, ValueError) as exc:
        # JSON 坏 / 文件读不到——门禁 :func:`check_archive` 会把它报成
        # FATAL。builder 这里照样抛出去，让上游能立刻看到。
        raise P1ShapeError(f"{p.name}: 读不出 P1 存档（{exc}）") from exc


# ── 全目录批量 ──────────────────────────────────────────────────


def build_all(
    source_root: str | Path | None = None,
    *,
    target_root: str | Path | None = None,
    overwrite: bool = False,
    archive_filter: Sequence[str] | None = None,
    era_filter: str = ERA_ALL,
    include_legacy: bool = False,
    prune_stale: bool = False,
    refined_dir: str | Path | None = None,
    mode: str = observation_view.DEFAULT_VIEW_MODE,
) -> BuildReport:
    """把一批 P1 存档全切全落。

    Args:
        source_root: 读 P1 的根，``None`` = executor 的 :data:`DEFAULT_ROOT`。
        target_root: 写 P2 的根，``None`` = 同上。
        overwrite: 同 :func:`build_from_archive`。
        archive_filter: 只处理这些 archive 名（不含目录）。``None`` = 全部
            （按文件名排序）。**不传 ``__`` 的探测取证自动跳过**。
            ``.reviewed.json`` 的处理分两种：``None`` 时跳过（与
            :func:`iter_samples` 同一条纪律：不在这里重选）；**显式列进
            过滤名单时照读**——那份名单的挑选权已经交给了调用方
            （生产路径是 ``cmd_build`` 用
            :func:`~trajectory_pipeline.executor.archive.select_archives` 解析的，
            复核档优先）。两条口径分叉过一次：重生成写复核档、build 读原档，
            于是「跑完重生成」在 P2 上一个字节都没变。
        era_filter: 同 :func:`build_from_archive`。
        include_legacy: 同 :func:`build_from_archive`——**旧面默认不重渲染**
            （owner 裁定 2026-11-10）。本参数只管「渲不渲染」；
            **迁移**（把交付目录里已存在的旧面文件挪进 legacy）照旧做。
        prune_stale: **按本轮名单清点交付目录**（H-33）：交付目录里
            **本轮没产出**的旧产物移进 ``quarantine/samples/``（**不是删除**，
            可搬回／可从 P1 重渲染）。
            ⚠️ **默认关**：``archive_filter`` 收窄时「本轮名单」只是子集，
            拿它清点会把**别的批次**的样本当残留移走⇒ 只有**整批重建**
            （名单 = 全部存档）才该开。
        refined_dir: **精炼旁挂目录**（方案 25）。``None`` = 不做精炼
            （默认，行为与今天逐字一致）；给了就按**存档名**逐份读旁挂，
            读不到 = 那份没精炼过 ⇒ 那份保留完整原文。
        mode: **渲染模式**（H-41 阶段 2）：同 :func:`build_from_archive`。

    Returns:
        整批 :class:`BuildReport`。**单份 P1 切不出样本不打断整批**——
        那种坏档已在门禁 :func:`check_archive` 里被报成 FATAL，builder
        这边只把坏档**记进 :attr:`BuildReport.archives` 的 skipped**，
        后续存档继续。
    """
    from trajectory_pipeline.assembler.schema import P1ShapeError

    if source_root is None:
        # 与 :func:`samples_dir` 的根路径**同一份字面量**（不重算一遍
        # ``parents[n]``——两处各算一次就会漂，而漂了不报错）。
        src = Path(__file__).resolve().parents[1] / "output" / DEFAULT_SAMPLES_PARENT
    else:
        src = Path(source_root)

    out_dir = samples_dir(target_root or source_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    # 分池（方案 23 R3-3）：先把**已存在**的旧面样本挪出交付目录——
    # 「并池是写入时的动作，不是读取时的推导」。放在构建之前，
    # 这样 ``overwrite=False`` 的存在性检查看的是它真正该在的目录。
    migration = pool.migrate_samples(out_dir)

    allowed = set(archive_filter) if archive_filter is not None else None

    per_archive: list[ArchiveBuildResult] = []
    total_samples = 0
    total_written = 0
    total_skipped = 0
    total_pre_action = 0
    total_post_hoc = 0
    total_era_skipped = 0
    total_excluded_units = 0
    total_legacy_skipped = 0
    #: **判分不可信的存档数**（2026-11-11，H-31）。它们**不出样本**，
    #: 但必须**报出来**——静默少产出会被读成「这批素材差」。
    total_judgement_untrusted = 0
    total_user_prompt_missing = 0
    #: **语义渲染的记账**（H-41 阶段 2）：真走了语义渲染的观察条数 与
    #: **回退了完整保留原文**的条数。⚠️ 分两笔——回退后的产物与 full 模式
    #: 逐字一致，混在一起就看不出「语义渲染到底跑没跑通」。
    total_semantic_observations = 0
    total_semantic_fallbacks = 0
    total_window_observations = 0
    total_window_cut = 0

    for path in sorted(src.glob("*.json")):
        if "__" not in path.stem:
            continue
        if allowed is None:
            # 没给名单才自己挑：复核档由调用方（``select_archives``）决定。
            if path.name.endswith(".reviewed.json"):
                continue
        elif path.name not in allowed:
            continue
        try:
            res = build_from_archive(
                path,
                root=target_root or source_root,
                overwrite=overwrite,
                era_filter=era_filter,
                include_legacy=include_legacy,
                refined_dir=refined_dir,
                mode=mode,
            )
        except P1ShapeError as exc:
            # 坏档：算 0 切出 0 写出、全部 skipped，让 :class:`BuildReport`
            # 仍能汇总，但坏档信息不丢。
            per_archive.append(
                ArchiveBuildResult(
                    archive=path.name,
                    sample_count=0,
                    written=0,
                    skipped=(f"<bad-archive>: {exc}",),
                    degraded=0,
                    negatives=0,
                )
            )
            total_skipped += 1
            continue
        per_archive.append(res)
        total_samples += res.sample_count
        total_written += res.written
        total_skipped += len(res.skipped)
        total_pre_action += res.pre_action
        total_post_hoc += res.post_hoc
        total_era_skipped += res.era_skipped
        total_excluded_units += res.excluded_units
        total_legacy_skipped += res.legacy_skipped
        total_judgement_untrusted += int(res.judgement_untrusted)
        total_user_prompt_missing += res.user_prompt_missing
        total_semantic_observations += res.semantic_observations
        total_semantic_fallbacks += res.semantic_fallbacks
        total_window_observations += res.window_observations
        total_window_cut += res.window_cut

    # ── 按本轮名单清点交付目录（H-33）────────────────────────────────
    # ⚠️ **默认不开**（``prune_stale``）：只有**整批重建**（``--overwrite``
    # 跑全量）才开——点渲（``--p1`` 几份）时名单只是子集，**别拿子集当全体**
    # 去清点交付目录。
    #
    # ⚠️ **在池账之前清**——``record_pool`` 的 ``delivery`` 计数要反映
    # **清点后**的交付目录（隔离区的东西不在交付集里）。
    sweep: pool.StaleSweep | None = None
    if prune_stale:
        # ⚠️ **源目录不存在 ⇒ 不清点**：那是**路径指错了**，不是「本轮一条都没有」。
        # 两者必须分得开——源目录不在时名单必然是空 ⇒ 清点会把**整个交付集**
        # 搬进隔离区（把整目录搬开来「回应」一个不存在的目录 = 毁数据，不是清理）。
        if not src.is_dir():
            sweep = pool.StaleSweep(
                kind="samples",
                reason=f"P1 源目录不存在（{src}）⇒ 路径指错，不清点",
            )
        else:
            # 本轮该产出的 id（从切条结果拿——**真 id**，不是猜的）
            roster = {sid for res in per_archive for sid in res.produced_ids}
            # ⚠️ **「本轮没点名的存档」的产物保守保留**：
            # ``archive_filter`` 收窄时，未点名的存档**这轮没被构建**，
            # 它的产物**不是**陈旧残留（可能是**别的批次**的交付物）。
            # ⇒ 它们的 id 按存档名推出来，一并留在名单里
            # （:func:`_sample_id_of_archive`——``.reviewed`` 与原档同 id）。
            # ⚠️ 这样比「名单是子集就整批不清点」**细一层**：仍能清掉
            # 「存档已经从盘上删了、产物还留着」的那些真残留。
            if archive_filter is not None:
                named = set(archive_filter)
                for path in src.glob("*.json"):
                    if "__" not in path.stem or path.name in named:
                        continue
                    roster.add(_sample_id_of_archive(path.name))
            sweep = pool.quarantine_offroster_samples(
                out_dir,
                roster=roster,
                skip_names=migration.unclassified,
            )

    # 池账（面 + 计数 + 时间）：分母从 131 掉到 65 不是质量变好（R-5）
    pool.record_pool(
        out_dir,
        moved=migration.moved,
        unclassified=migration.unclassified,
        legacy_skipped=total_legacy_skipped,
        quarantined=sweep.moved if sweep is not None else (),
    )

    return BuildReport(
        archives=tuple(per_archive),
        total_samples=total_samples,
        total_written=total_written,
        total_skipped=total_skipped,
        sample_dir=str(out_dir),
        total_pre_action=total_pre_action,
        total_post_hoc=total_post_hoc,
        total_era_skipped=total_era_skipped,
        total_excluded_units=total_excluded_units,
        total_legacy_skipped=total_legacy_skipped,
        total_judgement_untrusted=total_judgement_untrusted,
        total_user_prompt_missing=total_user_prompt_missing,
        total_semantic_observations=total_semantic_observations,
        total_semantic_fallbacks=total_semantic_fallbacks,
        total_window_observations=total_window_observations,
        total_window_cut=total_window_cut,
        sweep=sweep,
    )


# ── 缺件负样本线（fail-closed 第三类信号）──────────────────────────


@dataclass(frozen=True, slots=True)
class FailClosedBuildResult:
    """一份 P1 存档的**缺件负样本线**产出账。

    ⚠️ **与 :class:`ArchiveBuildResult` 分开**：那份是「主池」的账。
    混在一份报表里 ⇒ 读的人以为「这批样本里有 N 条是判不了的」，
    而真相是「这 N 条是**故意造出来**的」⇒ **假事实进训练集**。
    """

    archive: str
    sample_count: int = 0
    written: int = 0
    skipped: tuple[str, ...] = ()
    #: 缺件方式 → 写出的条数（三种方式各多少）。
    cut_counts: Mapping[str, int] = field(default_factory=dict)


def build_failclosed_from_archive(
    archive_path: str | Path,
    *,
    root: str | Path | None = None,
    overwrite: bool = False,
    refined_dir: str | Path | None = None,
    mode: str = observation_view.DEFAULT_VIEW_MODE,
    cut_modes: Sequence[str] = failclosed.CUT_MODES,
) -> FailClosedBuildResult:
    """把一份 P1 存档切成**缺件负样本**并落盘。

    ⚠️ **落点与主池分开**（:func:`failclosed_dir`）：这条线里的样本是
    **故意阉割过的观察**，混进主池就是往训练集里塞假事实。

    Args:
        archive_path: P1 存档路径。
        root: 产物根；``None`` 时取包根下的 ``output/pipeline/``。
        overwrite: 已存在时是否覆盖。**默认 False**（同主池的纪律）。
        refined_dir: **精炼旁挂目录**（方案 25 / H-41 阶段 2）。给了就按
            存档名读旁挂 ⇒ 缺件样本的观察与主池**同一套渲染口径**
            （否则两批语料不可比）。
        mode: **渲染模式**：``window``（默认）/ ``full`` / ``semantic``。
        cut_modes: 造哪几种缺件（默认三种全造）。

    Returns:
        :class:`FailClosedBuildResult`。
    """
    p = Path(archive_path)
    refined = refine_sidecar.load_index(refined_dir, p.name)
    split = _split_one(p)
    samples = list(split.samples)

    out_dir = failclosed_dir(root)
    out_dir.mkdir(parents=True, exist_ok=True)

    written = 0
    skipped: list[str] = []
    cut_counts: dict[str, int] = {}
    for s in samples:
        try:
            payload = _sample_to_json(s, refined=refined, mode=mode)
        except (TypeError, ValueError) as exc:
            skipped.append(f"{s.sample_id} (序列化失败：{type(exc).__name__}: {exc})")
            continue
        observations = (payload.get("six") or {}).get("observations") or []
        cut_index = failclosed.pick_cut_index(observations)
        if cut_index < 0:
            # ⚠️ **没有可缺件的观察**（全是空的）⇒ 这条样本造不出来。
            # 记进 skipped，**不静默丢**——「造了 0 条」与「造了但没写盘」
            # 在报表上长得一模一样。
            skipped.append(f"{s.sample_id} (没有可缺件的观察)")
            continue
        for cut_mode in cut_modes:
            line = failclosed.build_line_payload(
                payload, cut_mode=cut_mode, cut_index=cut_index,
            )
            sample_id = str(line.get("sample_id") or "")
            target = out_dir / f"{sample_id}.json"
            tmp = out_dir / f"{sample_id}.json.tmp"
            if not overwrite and target.exists():
                skipped.append(sample_id)
                continue
            try:
                blob = json.dumps(line, ensure_ascii=False, allow_nan=False)
                tmp.write_text(blob, encoding="utf-8")
                os.replace(tmp, target)
            except (TypeError, ValueError, OSError) as exc:
                skipped.append(
                    f"{sample_id} (写盘失败：{type(exc).__name__}: {exc})"
                )
                continue
            written += 1
            cut_counts[cut_mode] = cut_counts.get(cut_mode, 0) + 1
    return FailClosedBuildResult(
        archive=p.name,
        sample_count=len(samples),
        written=written,
        skipped=tuple(skipped),
        cut_counts=dict(cut_counts),
    )


def build_failclosed_all(
    source_root: str | Path | None = None,
    *,
    target_root: str | Path | None = None,
    overwrite: bool = False,
    archive_filter: Sequence[str] | None = None,
    refined_dir: str | Path | None = None,
    mode: str = observation_view.DEFAULT_VIEW_MODE,
    cut_modes: Sequence[str] = failclosed.CUT_MODES,
) -> tuple[FailClosedBuildResult, ...]:
    """整批造**缺件负样本**。

    ⚠️ **不写池账**（``pool.record_pool``）：那条账记的是**交付面**的
    计数，而缺件线**不是交付面**（它不进主池）⇒ 写进去会污染
    ``pool_meta.json`` 里「交付集还剩多少」这个分母。
    """
    from trajectory_pipeline.assembler.schema import P1ShapeError

    if source_root is None:
        src = Path(__file__).resolve().parents[1] / "output" / DEFAULT_SAMPLES_PARENT
    else:
        src = Path(source_root)

    allowed = set(archive_filter) if archive_filter is not None else None
    out: list[FailClosedBuildResult] = []
    for path in sorted(src.glob("*.json")):
        if "__" not in path.stem:
            continue
        if allowed is None:
            if path.name.endswith(".reviewed.json"):
                continue
        elif path.name not in allowed:
            continue
        try:
            out.append(
                build_failclosed_from_archive(
                    path,
                    root=target_root or source_root,
                    overwrite=overwrite,
                    refined_dir=refined_dir,
                    mode=mode,
                    cut_modes=cut_modes,
                )
            )
        except P1ShapeError as exc:
            out.append(
                FailClosedBuildResult(
                    archive=path.name,
                    skipped=(f"<bad-archive>: {exc}",),
                )
            )
    return tuple(out)


# ── 调试 / 校验 ──────────────────────────────────────────────────


def load_sample(path: str | Path) -> dict[str, Any]:
    """读一条 P2 JSON。不做语义校验——落盘形状由 :class:`Sample` 自身的
    序列化方法保证，校验留给契约测试。
    """
    return json.loads(Path(path).read_text(encoding="utf-8"))


__all__ = [
    "DEFAULT_SAMPLES_DIRNAME",
    "DEFAULT_FAILCLOSED_DIRNAME",
    "ERA_ALL",
    "samples_dir",
    "failclosed_dir",
    "ArchiveBuildResult",
    "BuildReport",
    "RenderCounts",
    "FailClosedBuildResult",
    "NEGATIVE_SAMPLE_BRANCHES",
    "build_from_archive",
    "build_all",
    "build_failclosed_from_archive",
    "build_failclosed_all",
    "load_sample",
]
