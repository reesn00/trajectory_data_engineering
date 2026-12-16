"""Scoring and delivery checks independent of command-line parsing."""
from __future__ import annotations

import collections
import pathlib
import sys
from collections.abc import Mapping
from typing import Any, Callable

from trajectory_pipeline.assembler.schema import run_id_of, split_archive
from trajectory_pipeline.evaluation.scorers.code_scorer import D2Verdict, score_d2
from trajectory_pipeline.evaluation.scorers.d3_scorer import score_d3
from trajectory_pipeline.evaluation.scorers.d4_scorer import score_d4
from trajectory_pipeline.evaluation.scorers.d5_scorer import score_d5
from trajectory_pipeline.evaluation.scorers.d6_scorer import score_d6
from trajectory_pipeline.evaluation.scorers.d9_scorer import score_d9
from trajectory_pipeline.executor.archive import DEFAULT_ROOT, scan_credentials, select_archives
from trajectory_pipeline.judgement_causes import (
    CAUSE_DATA,
    CAUSE_LLM,
    CAUSE_NO_CLIENT,
)
from trajectory_pipeline.llm.client import LLMClient

# 默认维度。D-2 的语义裁判由调用方提供，缺少客户端时保留不可判定原因。
SCORERS: dict[str, Callable[[Any], Any]] = {
    "d2": score_d2,
    "d4": score_d4,
    "d5": score_d5,
    "d6": score_d6,
}

LLM_DIMS: frozenset[str] = frozenset({"d2", "d3", "d9"})

# 可选维度独立注册，启用时不修改默认维度集合。
LLM_SCORERS: dict[str, Callable[[Any], Any]] = {
    "d3": score_d3,
    "d9": score_d9,
}


def _call_scorer(fn: Callable[..., Any], dim: str, unit: Any,
                 llm_client: LLMClient | None) -> Any:
    """按维度决定要不要把 ``llm_client`` 传给评分器。

    **只在真有客户端时才传 kwarg**：d4/d5/d6 的签名没有它，无脑传会
    TypeError；而 ``llm_client=None`` 传进去与不传等价（评分器签名里本来
    就是 ``= None``），但会在「谁需要 LLM」上多一份要同步的表——
    :data:`LLM_DIMS` 已是唯一真源，这里只做投影。
    """
    if llm_client is not None and dim in LLM_DIMS:
        return fn(unit, llm_client=llm_client)
    return fn(unit)


DEFAULT_ROOT_PATH = pathlib.Path(__file__).resolve().parents[1] / DEFAULT_ROOT

#: **批次判据，两级**：
#:
#: 1. **权威** —— ``Sample.schema_version``（P1 写入时记录的
#:    :data:`~trajectory_pipeline.executor.orchestrator.SCHEMA_VERSION`）。
#:    认得出来就直接按版本分档，不做任何推断。
#: 2. **代理** —— 存档压根没有 ``schema_version`` 键（现存 38 份全在这），
#:    退回 ``degraded_from`` 含不含 :data:`LEGACY_MARKER`。该码由
#:    ``split_archive`` 写，与 ``executor.integrity`` 的
#:    ``run_config_missing`` 同源，两张表由
#:    ``tests/unit/test_integrity.py::TestDegradedMarkersMatchSplit``
#:    双向盯着。
#:
#: ⚠️ **代理切出来的那一轴是「字段齐不齐」，不是「数据多老」**
#: （2026-10-10 实测 38 份存档）。38 份**全都没有** ``schema_version``；
#: 其中 16 份缺 ``run_config``，而那 16 份的 74 个 ``outcome`` 一个都
#: 没有 ``site_url`` / ``play_page_url`` **键**，另 22 份的 131 个**全都
#: 有**——相关性 100%。于是 D-6 的「100% vs 60%」完全由缺件决定，
#: 跟新旧无关；那 60% 里剩下的不可判定 cause 是「片名在正文里检索不到」
#: （``d6_scorer._check_title``），与「跑在字段补齐之前」是两种病。
#: 存档里 ``provenance`` 全空、无 ``run_id``，**没有任何独立于字段存在性
#: 的时间锚**——「那 22 份是后来跑的」唯一证据就是它们字段多，循环论证。
#:
#: 所以分档名**按判据起，不按年代起**（见 :data:`BATCH_UNVERSIONED`），
#: 「为什么不可判定」交给 :func:`_marker_stats`——那张表是
#: ``split_archive`` 当场算出的事实。
#:
#: **不回填历史存档**：没有依据断定一份没版本号的存档是哪一批，
#: 而猜错的代价是一个静默错误的批次归属。
LEGACY_MARKER = "run_config"

#: 分档名。**描述判据，不描述年代。**
#:
#: 「旧批次 / 当前批次」这种叫法在现存数据上是**凭空断言**：144 条被叫
#: 「当前批次」，而它们的存档同样没有 ``schema_version``，与另外 77 条
#: 出自同一次采集。事实上的「当前批次」一条都没有。
#:
#: 分档是附加视图，不是剔除——各档都进总分母，
#: 见 :func:`evaluate` 里的说明。
BATCH_UNVERSIONED = "未标版本"
BATCH_UNVERSIONED_MISSING = f"未标版本·缺 {LEGACY_MARKER}"


def _picked(root: pathlib.Path, limit: int | None) -> list[pathlib.Path]:
    """挑存档——走 :func:`select_archives`，**优先取 ``.reviewed.json``**。

    这不是可有可无：人工回填的正样本只存在于复核档里（``branch=None``
    + ``source=human``），只读原档等于把 W1 的正样本当成没有——
    而 D-5 的决策正确性判的正是这一批。
    """
    sel = select_archives(root)
    files = [p for p, _reviewed in sel]
    return files[:limit] if limit else files


def _agg() -> collections.Counter:
    return collections.Counter()


#: 缺判归因 → 人话（H-36）。**报表上要能一眼看出「是后端坏了」还是
#: 「是素材缺件」**——这两件事的处置方向相反，混成一个数就等于把
#: 后端故障读成数据质量。
_CAUSE_LABELS: dict[str, str] = {
    CAUSE_DATA: "数据判不出",
    CAUSE_LLM: "LLM 没答",
    CAUSE_NO_CLIENT: "没配 LLM",
}


def _cause_label(cause: str) -> str:
    """归因码 → 人话；认不出的**原样印出**（不猜它属于哪一类）。"""
    return _CAUSE_LABELS.get(str(cause or ""), str(cause or ""))


def _batch_of(sample: Any) -> str:
    """这条样本落在哪一档。

    **权威判据是 ``schema_version``**——P1 写入时记的格式版本，认得出来
    就按它分，不做任何推断。认不出来（现存 38 份历史存档全如此）才退回
    :data:`LEGACY_MARKER` 那个**缺件代理**。

    ⚠️ 无版本号的档名**不写「旧批次/当前批次」**：这两档在现存数据上
    出自同一次采集，写成年代就是在替没有依据的数据断言新旧。理由见
    :data:`BATCH_UNVERSIONED` 的注释。
    """
    version = str(getattr(sample, "schema_version", "") or "")
    if version:
        return f"v{version}"
    degraded = getattr(sample, "degraded_from", ()) or ()
    return (BATCH_UNVERSIONED_MISSING if LEGACY_MARKER in degraded
            else BATCH_UNVERSIONED)


def _has_unversioned(rows: list[dict[str, Any]]) -> bool:
    """本批**有没有样本的档位是代理出来的**。

    ⚠️ **不能靠 :func:`_batch_basis` 的返回值判断**——那是个给人读的
    字符串，混合档返回「混合…」不含「无版本号」，于是
    ``basis.startswith("无版本号")`` 为假、代理警告消失，而那批样本
    仍在用缺件代理分档。**恰恰是新存档落盘的那一刻（混合档）警告自动
    没了**，正是最该警告的状态变成最安静的状态。判据直接从 ``rows`` 取：
    只要有一条 ``schema_version`` 为空就是。
    """
    return any(not str(r.get("schema_version") or "") for r in rows)


def _batch_basis(rows: list[dict[str, Any]]) -> str:
    """这一批的分档**依据**是什么——必须与分档结果一起报出去。

    两种依据的可信度差一个量级：``schema_version`` 是写入时记的事实，
    ``run_config`` 缺失是事后推断。分栏只印数字不印依据，读的人会把
    推断当成事实——而下一批数据里那个推断就可能不成立了。

    混合档的措辞**必须带上「哪一半是推断的」**：只写「混合」等于把两半
    平权，读的人会以为整张分栏都升级成事实判据了。
    """
    versions = {str(r.get("schema_version") or "") for r in rows}
    if len(versions) > 1:
        return ("混合（有版本号的按 schema_version 分；"
                "无版本号的那部分按缺件代理分档）")
    only = next(iter(versions)) if versions else ""
    if only:
        return f"schema_version={only}"
    return f"无版本号，按 degraded_from 含 {LEGACY_MARKER!r} 推测"


def _units_of(sample: Any) -> list[tuple[str, Any, Any, str]]:
    """把一条 per-Run 样本展开成**评估单元**。

    为什么必须展开（H-1）
    -------------------
    ``split_archive`` 对一份存档返回 **0 或 1 条 Sample**（一条轨迹 = 一个
    Run），而 D-2/D-4/D-5/D-6 判的是**站点级证据**。对整条轨迹打分时，
    一个 run 里「A 站失败、B 站成功」只会留下**末条 outcome** 的结论：
    失败站点在评分侧直接消失，scout 的 min 也从「最差站点」退化成
    「最差 run」。

    返回 ``[(unit_id, unit, outcome, kind), ...]``：

    - 有 ``site_views()`` 且非空 ⇒ 逐站点视图（``kind="site"``）；
    - 否则 ⇒ 回退整条样本（``kind="sample"``）。回退不是兜底猜——
      老形状 / 测试替身**确实没有**站点明细，此时整条样本就是唯一的
      评分单元，与 per-Run 之前逐字一致。
    """
    views_of = getattr(sample, "site_views", None)
    if callable(views_of):
        views = tuple(views_of())
        if views:
            return [
                (
                    str(getattr(v, "sample_id", "") or ""),
                    v,
                    getattr(v, "outcome", None),
                    "site",
                )
                for v in views
            ]
    return [(
        str(getattr(sample, "sample_id", "") or ""),
        sample,
        getattr(sample, "outcome", None),
        "sample",
    )]


def evaluate(root: pathlib.Path, dims: list[str], *, limit: int | None = None,
             per_sample: bool = False, undetermined_only: bool = False,
             include_llm_judge: bool = False, splitter: Callable = split_archive,
             llm_client: LLMClient | None = None,
             cached_d2: Mapping[str, D2Verdict] | None = None,
             ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """跑一遍，返回 ``(汇总, 逐条记录)``。

    ⚠️ **``root`` 只读一层**。:func:`~trajectory_pipeline.executor.archive.
    select_archives` 用的是 ``root.glob``，**不递归**——而产物按批次装在
    ``output/pipeline/<批次名>/`` 子目录里（``all98_agent_20261123/``、
    ``t003_batch_20261127/``、``single_20261130*/``…）。所以直接喂
    ``output/pipeline`` 得到的是**根目录那批老档**的读数，各批次一个都不进
    分母；``summary["archives"]`` 会老实报出份数（实测根目录 280 份、
    批次子目录里还有 931 份），但没人会对那个数起疑。要评某个批次就把
    ``root`` 指到那个目录。
    跨批次混算尤其危险：2026-11-23 的出口三轴记账前后的档，D-5 的
    ``cause`` 结构完全不同（实测见 ``d5_scorer`` 的子因表）。

    ⚠️ **分档不改变总分母**。``dimensions[dim]`` 仍是两档加在一起的全量——
    把旧批次从分母里拿掉就叫「剔除难看的」，那正是
    「不记批次元数据就会读成『质量变好了』」的另一种做法，而且更难发现：
    剔除后报表上每个数字都好看，没人知道曾经少算了什么。
    分档是**把差异显示出来**，不是把它藏起来。

    Args:
        include_llm_judge: 把 :data:`LLM_SCORERS`（D-3 / D-9）合并进 dispatch
            ——只有显式 ``--include-llm-judge`` 时为 True。D-3 仍受
            「没有黄金集对照」限制：出分条件不只是有客户端，见
            ``LLM_SCORERS``。
        llm_client: 裁判后端（:func:`judge_client_from_env` 的产物）。
            ``None`` = 没配 / 被 ``--no-llm`` 关掉：D-2 / D-3 / D-9 全部走
            fail-closed 的 ``undetermined`` 分支——那是「没有后端」这个事实，
            不是「判不了」；说清是哪一种由调用方（``main``）负责。
            **库函数不读环境变量**：客户端由调用方注入，测试才能确定复现。
    """
    #: LLM judge 仅在 ``--include-llm-judge`` 时并入 dispatch。默认 false 与
    #: :data:`SCORERS` 独立——见 ``test_没有把SCORERS改坏`` 契约。
    dispatch: dict[str, Callable[[Any], Any]] = (
        {**SCORERS, **LLM_SCORERS} if include_llm_judge else SCORERS
    )
    tally: dict[str, collections.Counter] = {d: _agg() for d in dims}
    #: **缺判归因分栏**（H-36）：``不可判定`` 这一个数回答不了「为什么」。
    #: 「素材缺件」要补数据，「裁判后端没答」要修后端——处置方向相反，
    #: 混成一个数就等于把后端故障读成数据质量（2026-11-11：578 次后端
    #: 失败与 478 次缺字段同桶）。
    cause_tally: dict[str, collections.Counter] = {
        d: collections.Counter() for d in dims
    }
    #: **D-5 缺判子因分栏**：``cause=data`` 一栏里同时装着「重跑 build
    #: 能治」「只能重采」「改聚合口径能治」三堆处置方向相反的 None。
    #: 只有带 ``subcause`` 字段的评分器（今天只有 D-5）会往里计数。
    subcause_tally: dict[str, collections.Counter] = {
        d: collections.Counter() for d in dims
    }
    #: **核不了的节点组合**（跨维度累计；今天只有 D-5 会填）。
    node_tally: collections.Counter = collections.Counter()
    #: ``批次 → 维度 → 计分``。只用于报表分栏，不参与总分。
    #: 键是动态的（有版本号的批次叫 ``v2``，没版本号的才退回两档），
    #: 所以这里不预置。
    by_batch: dict[str, dict[str, collections.Counter]] = {}
    batch_n: collections.Counter = collections.Counter()
    vetoes: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []

    files = _picked(root, limit)
    n_samples = 0
    n_units = 0
    units_by_batch: collections.Counter = collections.Counter()
    for path in files:
        try:
            samples = list(splitter(path))
        except Exception as exc:                       # 单份存档坏掉不拖垮整批
            name = "<redacted>" if scan_credentials(path.name) else path.name
            print(f"  [skip] {name} 切样本失败：{type(exc).__name__}", file=sys.stderr)
            continue
        for sample in samples:
            n_samples += 1
            batch = _batch_of(sample)
            batch_n[batch] += 1
            by_batch.setdefault(batch, {d: _agg() for d in dims})
            units = _units_of(sample)
            units_by_batch[batch] += len(units)
            for unit_id, unit, outcome, unit_kind in units:
                n_units += 1
                row: dict[str, Any] = {"archive": path.name,
                                       # **评分单元的 id**：站点视图是
                                       # ``<task>__<run>__site-N``，无站点明细时
                                       # 就是样本自己的 id。一条 run 有多个站点时
                                       # 这里会出现多行——这正是 H-1 要显示的。
                                       "sample_id": unit_id,
                                       "unit_kind": unit_kind,
                                       "site_index": (
                                           int(getattr(unit, "index"))
                                           if unit_kind == "site" else None),
                                       "batch": batch,
                                       "schema_version": str(
                                           getattr(sample, "schema_version", "") or ""),
                                       "degraded_from": list(
                                           getattr(sample, "degraded_from", ()) or ()),
                                       # ⚠️ 这一项**必须单独带出来**：
                                       # ``degraded_from`` 只记存档级缺件
                                       # （run_config / user_prompt / 正文），
                                       # 而 D-6 不可判定的主因在这里——
                                       # 老存档的 outcome 压根没有
                                       # ``site_url`` / ``play_page_url`` **键**。
                                       # 实测 16 份存档的 74 个 outcome 全无此键，
                                       # 就是它们把 D-6 顶成 100% 不可判定。
                                       # 缺键与空值在 P2 里同形，只有这里分得开。
                                       "p1_missing_fields": list(
                                           getattr(outcome, "p1_missing_fields",
                                                   ()) or ()),
                                       # ⚠️ **配对键必须自带**（M-56）：judge 的逐行
                                       # 读数要跟黄金集的 ``golden_id`` 配对，而
                                       # ``golden_id`` 的第三段是 **url 的 md5**
                                       # （``golden/builder.py::_url_hash``）⇒
                                       # **没有 url 就配不上**。
                                       # 现在每行是**站点单元**，url 取该单元自己的
                                       # outcome（不再取末条 outcome 的 URL）。
                                       "url": str(getattr(outcome, "url", "") or ""),
                                       "task_id": str(getattr(sample, "task_id", "") or ""),
                                       "run_id": run_id_of(path.name)}
                for dim in dims:
                    # ⚠️ 打分对象是**展开后的单元**（SiteView 或整样本），
                    # 不是整条 Sample——见 :func:`_units_of`。
                    if dim == "d2" and cached_d2 and unit_id in cached_d2:
                        verdict = cached_d2[unit_id]
                    else:
                        verdict = _call_scorer(dispatch[dim], dim, unit, llm_client)
                    row[dim] = verdict.to_json()
                    key = str(verdict.score)
                    tally[dim][key] += 1
                    by_batch[batch][dim][key] += 1
                    # ⚠️ **缺判才归因**——判出来了就没有「为什么没判」。
                    # D-4/D-6 的 verdict 没有 ``cause`` 字段 ⇒ 空串 ⇒ 归
                    # 「数据侧」（事实缺失）。D-5 自 2026-11-30 起带
                    # ``cause`` 与 ``subcause``（见 ``d5_scorer`` 的
                    # :data:`SUBCAUSES`），它不再落进这个兜底。
                    if verdict.score is None:
                        cause = str(getattr(verdict, "cause", "") or "")
                        cause_tally[dim][cause or CAUSE_DATA] += 1
                        sub = str(getattr(verdict, "subcause", "") or "")
                        if sub:
                            subcause_tally[dim][sub] += 1
                        nodes = tuple(
                            getattr(verdict, "unverified_nodes", ()) or ()
                        )
                        if nodes:
                            #: ⑥ 的内部拆分：核不了的是**决策树缺口**
                            #: （``_NODE_BRANCH`` ⇒ 补树就能治）还是
                            #: **证据/正文缺件**（要补采集）。两者在
                            #: verdict 层长得一样，处置却分家。
                            node_tally["+".join(sorted(nodes))] += 1
                    if getattr(verdict, "is_veto", False):
                        raw_branch = getattr(outcome, "branch", None)
                        vetoes.append({
                            "dimension": f"D-{dim[1:]}",   # 写死 d5 就等于假定
                            # 「一票否决只可能出在这一维」。今天成立，但下一维
                            # 拿到否决权时会被静默漏掉——清单里看不见的东西没人补。
                            "archive": path.name,
                            "sample_id": unit_id,
                            # ⚠️ question/branch 挂在 **outcome** 上，不在 sample 上——
                            # 挂在 sample 上取到的一律是空串，而一票否决清单里
                            # 「有理由但看不到判的是哪道题」等于没报。
                            # 站点视图下取**该站点自己的** outcome。
                            #
                            # ⚠️ branch=None 是**「这条判成功」**（成功样本的
                            # branch 恒为 None），与「字段没填」不是一回事——
                            # 渲染成空串就把两者合并了，清单里会读到「分支是空的」。
                            "question": str(getattr(outcome, "question", "") or ""),
                            "branch": ("(成功)" if raw_branch is None
                                       else str(raw_branch)),
                            "url": str(getattr(outcome, "url", "") or ""),
                            "reasons": list(verdict.reasons),
                        })
                rows.append(row)

    summary = {
        "archives": len(files),
        # ``samples`` = **Run 数**（一条轨迹一个）；``units`` = **评分单元数**
        # （有站点明细时 = 站点数）。两者分开记：把 units 当 samples 会
        # 把「一个 run 访问了 3 个站点」读成「3 条轨迹」。
        "samples": n_samples,
        "units": n_units,
        "dimensions": {},
        # ⚠️ ``basis`` 与 ``batches`` 一起构成「批次口径」的完整说明。
        # 只给数字不给依据，读的人无从判断这个分档是按什么切的，
        # 而依据从「推断」变成「事实」的那天，报表上没有任何东西会提醒他。
        "batch_split": {"basis": _batch_basis(rows),
                        # ⚠️ ``proxied`` 与 ``basis`` 一起构成完整说明，
                        # 且它**不能从 basis 的字符串推出来**——混合档的
                        # basis 是「混合…」，不提示哪一半在用推断。见
                        # :func:`_has_unversioned`。
                        "proxied": _has_unversioned(rows),
                        "counts": dict(batch_n)},
        "batches": {},
        "vetoes": vetoes,
        # ⑥ 的内部拆分：键是「核不了的节点名，按字典序用 + 连接」，值是条数。
        # 空 dict = 没有「子项核不了」型缺判（即 D-5 的 None 全来自守卫里的缺件）。
        "unverifiable_node_combos": dict(node_tally),
    }
    for dim in dims:
        c = tally[dim]
        scored = {k: v for k, v in c.items() if k != "None"}
        summary["dimensions"][dim] = {
            "dimension": f"D-{dim[1:]}",
            "scored": sum(scored.values()),
            "undetermined": c.get("None", 0),
            "distribution": {k: scored[k] for k in sorted(scored)},
            # ⚠️ **H-36：不可判定的成因分栏**——「数据判不出」与「LLM
            # 没答」分开。⚠️ **不在** ``scored + undetermined`` 的和里
            # （它是 undetermined 的**再分**，不是第三档）。
            "undetermined_by_cause": dict(cause_tally[dim]),
            # ⚠️ **子因不是第三档**：它是 ``undetermined_by_cause`` 里
            # ``data`` 那一栏的再分（把「补字段 / 重采 / 改口径」拆开），
            # 不进任何求和。今天只有 D-5 产出非空值。
            "undetermined_by_subcause": dict(subcause_tally[dim]),
        }
    for batch, tallies in by_batch.items():
        summary["batches"][batch] = {
            "samples": batch_n[batch],
            # 该档的评分单元数。与 ``samples`` 不同时（有站点明细），
            # 下面各维的出分分母是 **units**，不是 samples。
            "units": units_by_batch[batch],
            "dimensions": {
                dim: {
                    "dimension": f"D-{dim[1:]}",
                    "scored": sum(v for k, v in c.items() if k != "None"),
                    "undetermined": c.get("None", 0),
                    "distribution": {k: c[k] for k in sorted(c) if k != "None"},
                }
                for dim, c in tallies.items()
            },
        }
    return summary, rows


def check_p3(root: pathlib.Path, limit: int | None = None) -> dict[str, Any]:
    """Check the files consumed by training, including incomplete view sets."""
    from trajectory_pipeline.assembler.builder import samples_dir
    from trajectory_pipeline.outcomerules import minimum_output_urls, urls_in_text
    from trajectory_pipeline.projection import projection_problems, tool_declaration_problems
    from trajectory_pipeline.storage import VIEW_NAMES, views_dir
    from trajectory_pipeline.storage.read_p3 import read_views

    ids = {path.stem for path in samples_dir(root).glob("*.json")}
    for name in VIEW_NAMES:
        ids.update(
            path.stem.removesuffix(f"_{name}")
            for path in views_dir(root).glob(f"*_{name}.json")
        )
    rows = []
    for sid in sorted(ids)[:limit]:
        payloads = read_views(sid, root=root)
        row = {"sample_id": sid, "delivery_status": None, "problems": []}
        if payloads is None:
            row["problems"].append("P3 视图缺失或无法读取")
        else:
            plain, openai, meta = (payloads[key] for key in ("messages", "openai", "meta"))
            if (not isinstance(plain, list) or not isinstance(openai, dict)
                    or not isinstance(meta, dict) or not isinstance(openai.get("messages"), list)
                    or not isinstance(openai.get("tools"), list)):
                row["problems"].append("P3 视图结构无效")
            else:
                try:
                    row["problems"].extend(projection_problems(plain, openai["messages"]))
                    row["problems"].extend(
                        tool_declaration_problems(openai["tools"], openai["messages"])
                    )
                except (AttributeError, KeyError, TypeError, ValueError):
                    row["problems"].append("P3 消息或工具声明结构无效")
                if meta.get("sample_id") != sid:
                    row["problems"].append("P3 元数据 sample_id 与文件名不一致")
                gate = meta.get("delivery_gate")
                if isinstance(gate, dict):
                    row["delivery_status"] = gate.get("status")
                provenance = meta.get("provenance")
                minimum = minimum_output_urls(
                    provenance.get("output_contract") if isinstance(provenance, dict) else None
                )
                if row["delivery_status"] == "passed" and minimum:
                    last = openai["messages"][-1] if openai["messages"] else None
                    answer = (
                        str(last.get("content") or "")
                        if isinstance(last, dict) and last.get("role") == "assistant"
                        and not last.get("tool_calls") else ""
                    )
                    if len(urls_in_text(answer)) < minimum:
                        row["problems"].append(f"P3 收尾未交付合同要求的 {minimum} 个网址")
                count = meta.get("unpaired_observation_count")
                if count:
                    row["problems"].append(f"P2 有 {count} 条未配对观察")
        rows.append(row)
    return {
        "checked": len(rows),
        "invalid": sum(bool(row["problems"]) for row in rows),
        "delivery": dict(collections.Counter(row["delivery_status"] or "unknown" for row in rows)),
        "rubric_dimensions_evaluated": [],
        "samples": rows,
    }


MARKER_FIELDS = (("outcome", "p1_missing_fields"),
                 ("archive", "degraded_from"))


def marker_stats(rows: list[dict[str, Any]],
                  dims: list[str]) -> dict[str, dict[str, Any]]:
    """每种缺件标记命中多少条样本，以及这些样本在各维度上的出分。

    这张表回答的是「哪些不可判定是采集缺件造成的」——分档回答不了，
    它只切一刀，而缺件有好几种且互相独立。
    """
    stats: dict[str, dict[str, Any]] = {}
    for r in rows:
        for scope, field in MARKER_FIELDS:
            for marker in r.get(field) or ():
                slot = stats.setdefault(
                    f"{scope}.{marker}",
                    {"samples": 0, "scored": {d: 0 for d in dims}})
                slot["samples"] += 1
                for d in dims:
                    if r[d]["kind"] == "scored":
                        slot["scored"][d] += 1
    return stats
