"""软维度金标的**填表盘**（方案 16 · d2 / d4 / d5 / d6 的 `ungraded` 清空）。

它补的是哪一段
--------------
回路的两半都建完了（读数、抽样、分诊、闸门），但**条款级读数只覆盖 D-10**：
v8 快照 1133 条里 **844 条 `ungraded`**，T-2 / T-3 测不成，抽样 S2 / S3 两层
总体为 0 —— 因为黄金集的 `dimension_scores` **一条都没填**。

填它要两个东西：一条**只改分数、不碰标签**的写入路径（
:mod:`...golden.dim_scores` + `annotate --dimensions-only`），和一张**人真的
填得下去的表**。本模块是后者。

为什么不能直接发个 CSV 让人自己找证据
------------------------------------
判 D-2（观察-动作一致性）/ D-4（播放组件验证）/ D-5（记录-排除决策）/
D-6（记录字段完整性）都要看**现场**：页面上有什么、走了哪几步、结论依据哪一句。
工作表里只给「分数 + 一句理由」，人就判不了——这不是人不肯判，是**表里没有
可判的东西**（C-06 踩过同一坑，补了两轮才把 `scene` 栏塞进来）。

所以每一格带四样只读上下文：

- ``anchors``：rubric 文档里该维 1–5 档的**原文**（现读文档，不手抄）；
- ``scene``：P1 存档的现场摘要（标题 / 每步动作与观察 / 正文预览）；
- ``pred_*``：当前评分器打了多少、理由原话、分支结论（**这是要判的对象，
  不是答案**——照抄 pred 等于把尺子交给被量的人）；
- ``existing``：这张卡上**已有**的金标（内容键预填，L-19 的教训：换一版重出
  表不能让人把同一格再填一遍）；
- ``record``：这条样本**记了什么**（站点 URL / 播放页 URL / 单元 URL）与
  **P1 存档在哪**（``archive`` 路径 + 在不在）。D-6 要核「记录字段完整性」，
  而片名与验证证据原文只在存档里（P2 不复制，见打分器的理由），
  少了这一栏人就得自己拼路径。

三条口径（写出来免得后人读错）
------------------------------
1. **只出「有样本」的行**：``status != scored`` 的行没有观察，人无从判分 ⇒
   不进表，但**计数单列**（``no_sample``）。把它混成「没人填」会让覆盖率
   永远上不去，而真相是那一条压根没有可看的东西。
2. **``null`` 是结论**：人判「这一条这一维判不了」就写 ``null``；**留空**才是
   「还没看」。两者进快照都是 `ungraded`，但覆盖率分得开。
3. **表是派生物**：重跑只重写本文件，**不写** `annotations.jsonl`
   （写入走 ``annotate --dimensions-only``，一个写入口）。
"""

from __future__ import annotations

import json
import os
import pathlib
from typing import Any, Iterable, Mapping, Sequence

from trajectory_pipeline.evaluation.calibration.provenance import DIM_FACES, FACE_CODE
from trajectory_pipeline.evaluation.calibration.worklist import WorklistError
from trajectory_pipeline.evaluation.golden.builder import PIPELINE_ROOT, _load_jsonl
from trajectory_pipeline.evaluation.golden.alignment import SOFT_DIM_NAMES
from trajectory_pipeline.evaluation.scorers.rubric_version import clause_of, rubric_tier_text

#: 要填的维度 = **代码面**打分的软维度（D-2 / D-4 / D-5 / D-6）。
#: 从 :data:`~.provenance.DIM_FACES` 投影，**不手抄**：面表改了这里跟着改，
#: 抄一份就会在「新增一个代码维度」时漏掉它。
GOLD_DIMS: tuple[str, ...] = tuple(
    dim for dim, face in sorted(DIM_FACES.items()) if face == FACE_CODE
)

GOLD_WORKSHEET_FILE = "gold_worksheet.jsonl"

#: **可填的维度** = 样本级软维度（白名单）∩ 面表已登记。
#:
#: ⚠️ **默认只出代码面那几维**（:data:`GOLD_DIMS`）——那是「评估器自己打的
#: 分」所在的面；**D-3 / D-9 是 LLM 裁判面**，它们的金标要**人**另填（T-2
#: 的 judge 侧就是这两维）⇒ 用 ``--dimensions d3,d9`` 单独出那张表。
#:
#: 白名单从 ``alignment.SOFT_DIM_NAMES`` 派生 ⇒ **D-7 / D-8（批次级）与
#: D-10（硬分类 ⇒ 金标是分支名不是分数）一律拒收**，填表路径当场炸，
#: 而不是「填了白填」。
FILLABLE_DIMS: tuple[str, ...] = tuple(
    dim for dim in sorted(SOFT_DIM_NAMES) if dim in DIM_FACES
)


def parse_dims(raw: str | None) -> tuple[str, ...]:
    """把 ``--dimensions`` 的字符串解析成要出表的维度列表。**fail-closed。**

    - 缺省（空）⇒ :data:`GOLD_DIMS`（代码面那几维，**保持旧行为**）；
    - 维度没登记在面表 ⇒ 抛（认不出的维度不猜）；
    - 维度不在**样本级软维度白名单** ⇒ 抛（D-7 / D-8 是批次级、
      D-10 是硬分类 ⇒ 填了也是白填）；
    - 重复的维度去掉，**顺序保留**（出表逐行确定）。
    """
    text = str(raw or "").strip()
    if not text:
        return GOLD_DIMS
    out: list[str] = []
    for piece in text.split(","):
        dim = piece.strip()
        if not dim:
            continue
        if dim not in DIM_FACES:
            raise WorklistError(
                f"维度 {dim!r} 没登记在 DIM_FACES 里，不能出金标表"
                "（**D-7 / D-8 是批次级维度**——rubric v1.1 把它们移到 B-1 / B-2 / B-4"
                "⇒ 本来就不出逐行分数）"
            )
        if dim not in SOFT_DIM_NAMES:
            raise WorklistError(
                f"维度 {dim!r} 不是**样本级软维度**（白名单 {sorted(SOFT_DIM_NAMES)}）"
                "⇒ d7 / d8 是批次级（rubric v1.1）、d10 是硬分类（金标是分支名，"
                "不是分数）⇒ 都不能填"
            )
        if dim not in out:
            out.append(dim)
    if not out:
        raise WorklistError("--dimensions 给了空值（逗号分隔，例：d3,d9）")
    return tuple(out)


def anchors_of(dimension: str) -> dict[str, str]:
    """rubric 文档里该维的评分锚原文（读不到就返回空 dict，不编）。"""
    out: dict[str, str] = {}
    for tier in (5, 4, 3, 2, 1):
        try:
            out[str(tier)] = rubric_tier_text(dimension, tier)
        except (KeyError, ValueError):
            continue
    return out


def _ann_index(annotations: Iterable[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    return {
        str(r.get("golden_id") or ""): r
        for r in annotations
        if int(r.get("round", 1)) == 1
    }


def _record_of(row: Mapping[str, Any], pipeline_root: pathlib.Path | str) -> dict[str, Any]:
    """这条样本记了什么 + 它的 P1 存档在哪。

    存档名与 :func:`...perception.evidence.locate_sample` 同一条口径
    （``{task_id}__{run_id}.json``）——**同一条规则抄两份就会漂**，
    所以这里只拼路径、不重新解析存档内容。路径尽可能给成相对仓库根的，
    方便直接粘进编辑器打开。
    """
    task_id = str(row.get("task_id") or "")
    run_id = str(row.get("run_id") or "")
    code = row.get("code") if isinstance(row.get("code"), Mapping) else {}
    path = pathlib.Path(pipeline_root) / f"{task_id}__{run_id}.json"
    try:
        shown = pathlib.Path(os.path.relpath(path))
        if str(shown).startswith(".."):
            shown = path
    except ValueError:  # 跨盘符，relpath 会抛
        shown = path
    return {
        "task_id": task_id,
        "run_id": run_id,
        "unit_url": str(row.get("url") or ""),
        "site_url": str(row.get("site_url") or ""),
        "play_page_url": str(row.get("play_page_url") or ""),
        "reached_play_page": bool(code.get("reached_play_page")),
        "fallback_used": bool(code.get("fallback_used")),
        "pred_source": str(code.get("source") or ""),
        "archive": str(shown),
        "archive_exists": path.exists(),
    }


def build_gold_worksheet(
    rows: Sequence[Mapping[str, Any]],
    *,
    dims: Sequence[str] = GOLD_DIMS,
    annotations: Iterable[Mapping[str, Any]] = (),
    scenes: Mapping[str, Mapping[str, Any]] | None = None,
    split: str = "",
    pipeline_root: pathlib.Path | str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """冻结行 → 一张**一维一行**的填表盘。返回 ``(行, 统计)``。

    行按 ``(golden_id, dimension)`` 排序（确定性：同一输入两次出表逐行相同）。
    """
    dims = list(dims)
    for dim in dims:
        if dim not in DIM_FACES:
            raise WorklistError(f"维度 {dim!r} 没登记在 DIM_FACES 里，不能出金标表")
    ann = _ann_index(annotations)
    scenes = scenes or {}
    root = pathlib.Path(pipeline_root) if pipeline_root else PIPELINE_ROOT
    anchor_cache = {dim: anchors_of(dim) for dim in dims}

    sheet: list[dict[str, Any]] = []
    no_sample: dict[str, int] = {dim: 0 for dim in dims}
    skipped_other_split = 0
    for row in rows:
        if row.get("source_kind") == "p2_sample":
            continue
        row_split = str(row.get("__split__") or "")
        if split and row_split != split:
            skipped_other_split += 1
            continue
        if str(row.get("status") or "") != "scored":
            # 没有样本 = 没有可看的东西。**不进表**，但要报数。
            for dim in dims:
                no_sample[dim] += 1
            continue
        gid = str(row.get("golden_id") or "")
        pred_dims = row.get("dimension_scores")
        pred_dims = pred_dims if isinstance(pred_dims, Mapping) else {}
        golden = row.get("golden")
        golden = golden if isinstance(golden, Mapping) else {}
        gold_dims = golden.get("dimension_scores")
        gold_dims = gold_dims if isinstance(gold_dims, Mapping) else {}
        detail = row.get("scores_detail")
        reasons_by_dim: dict[str, list[str]] = {}
        if isinstance(detail, Sequence) and not isinstance(detail, str):
            for item in detail:
                if not isinstance(item, Mapping):
                    continue
                d = str(item.get("dimension") or "")
                rs = item.get("reasons")
                if d and isinstance(rs, Sequence) and not isinstance(rs, str):
                    reasons_by_dim[d] = [str(r) for r in rs]
        scene = dict(scenes.get(gid) or {"found": False, "status": "not_read", "note": "没读现场"})
        record = _record_of(row, root)
        for dim in dims:
            golden_row = ann.get(gid) or {}
            existing_dims = golden_row.get("dimension_scores")
            existing_dims = existing_dims if isinstance(existing_dims, Mapping) else {}
            if dim in existing_dims:
                existing_score = existing_dims[dim]
                state = "filled" if existing_score is not None else "judged_na"
            elif dim in gold_dims:
                # 冻结行里的金标（不经 annotations 的历史路径）——同样算「已有」。
                existing_score = gold_dims[dim]
                state = "filled" if existing_score is not None else "judged_na"
            else:
                existing_score = None
                state = "to_fill"
            sheet.append(
                {
                    "golden_id": gid,
                    "split": row_split,
                    "dimension": dim,
                    "rubric_ref": clause_of(dim),
                    # —— 只读上下文 ——
                    "anchors": anchor_cache[dim],
                    "scene": scene,
                    "record": record,
                    "gold_label": str(golden.get("label") or ""),
                    "pred_value": pred_dims.get(dim),
                    "pred_status": str(row.get("status") or ""),
                    "pred_reasons": reasons_by_dim.get(dim, []),
                    "pred_branch": str((row.get("code") or {}).get("branch") or "")
                    if isinstance(row.get("code"), Mapping)
                    else "",
                    "pred_evidence": str((row.get("code") or {}).get("evidence") or "")
                    if isinstance(row.get("code"), Mapping)
                    else "",
                    "existing": {
                        "score": existing_score,
                        "reviewed_by": str(golden_row.get("dimension_reviewed_by") or ""),
                        "note": str(golden_row.get("dimension_note") or ""),
                    },
                    "state": state,
                    # —— 人填的三格 ——
                    "gold_score": existing_score if existing_score is not None else "",
                    "gold_note": str(golden_row.get("dimension_note") or ""),
                    "reviewed_by": str(golden_row.get("dimension_reviewed_by") or ""),
                    "reviewed_at": "",
                }
            )
    sheet.sort(key=lambda r: (str(r["golden_id"]), str(r["dimension"])))
    stats = summarize(sheet)
    stats["no_sample"] = no_sample
    stats["skipped_other_split"] = skipped_other_split
    return sheet, stats


def summarize(sheet: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """表的状态计数：``to_fill`` / ``filled`` / ``judged_na``（按维度分开）。

    另给 ``by_reviewer``：**已判格**（``filled`` + ``judged_na``）按署名人分桶。
    用途是**提交前最后一眼**——「这 364 格是人核过的还是 AI 判的」光看
    计数看不出来：全是 AI 名 ⇒ 人没核过就提交了。

    ⚠️ **按表里实际有的维度分桶**（2026-10-30），不写死 :data:`GOLD_DIMS`：
    写死的话，出 ``--dimensions d3,d9`` 的表会印出「D-2 待填 0 · D-4 待填 0 …」
    而**表里其实有 92 行 D-3/D-9** ⇒ **报表说「待填 0」，实际一条没填**
    ——读数骗人比没有读数更坏。
    """
    dims: list[str] = []
    for row in sheet:
        dim = str(row.get("dimension") or "")
        if dim and dim not in dims:
            dims.append(dim)
    if not dims:
        dims = list(GOLD_DIMS)
    per_dim = {dim: {"to_fill": 0, "filled": 0, "judged_na": 0} for dim in dims}
    by_reviewer: dict[str, int] = {}
    for row in sheet:
        dim = str(row.get("dimension") or "")
        state = str(row.get("state") or "")
        if dim in per_dim and state in per_dim[dim]:
            per_dim[dim][state] += 1
        if state in ("filled", "judged_na"):
            who = str(row.get("reviewed_by") or "").strip() or "(未署名)"
            by_reviewer[who] = by_reviewer.get(who, 0) + 1
    totals = {"to_fill": 0, "filled": 0, "judged_na": 0}
    for counts in per_dim.values():
        for key in totals:
            totals[key] += counts[key]
    return {
        "rows": len(sheet),
        "per_dim": per_dim,
        "totals": totals,
        "by_reviewer": by_reviewer,
    }


def load_annotations(golden_root: pathlib.Path | str) -> list[dict[str, Any]]:
    return _load_jsonl(pathlib.Path(golden_root) / "annotations.jsonl")


__all__ = [
    "FILLABLE_DIMS",
    "GOLD_DIMS",
    "GOLD_WORKSHEET_FILE",
    "anchors_of",
    "build_gold_worksheet",
    "parse_dims",
    "summarize",
]
