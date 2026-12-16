"""golden_ls.reflow: LS 上的人工裁定 → **回流进金标**（方案 22 §9 R5）。

为什么回流是**单独一步**，不与上传混做
--------------------------------------
上传是「把金标搬上 LS」（只读金标，写 LS）；回流是「把人在 LS 上的裁定搬回
金标」（读 LS，写金标）。两者方向相反、后果不同 ⇒ **不合成一条命令**。

两类裁定，两条路
----------------
============================  ==========================================
``confirm``（标签不变）      人在 LS 上确认了金标（``agree``，或
                             ``disagree`` 但给的分支与金标**等价**）
                             ⇒ **只补观测面与观测时刻**（方案 20 §R2），
                             标签 / 署名 / 理由**一个字不动** ⇒ 走
                             ``freeze --refresh-surface``（**不换尺子**）
``relabel``（标签要改）      人在 LS 上说「代码判错了，该是 X」，而 X 与
                             金标**不等价** ⇒ 金标要改 ⇒ 走
                             ``freeze --refresh-label``（**换尺子 ⇒ 新基线**，
                             ``gate`` 退 2 是对的）
============================  ==========================================

⚠️ **两套署名分列（裁定④）**：LS 侧复核人（``annotator``）与金标侧署名
（``reviewed_by``）**不合并**。确认型**不改**金标侧署名——标签没变，
「谁当初定了这个标签」还是那个人；本次复核人的身份留在 LS 侧记录与本模块
生成的工作表里。改判型才需要**新署一个名**（那就是他重新定了标签）。

三栏必须由人填
--------------
LS 表单里**没有**观测面控件 ⇒ 面与时刻**推不出来** ⇒ 工作表把三栏留空：

- ``access_surface`` —— 在**哪张面**上看到的（方案 20 §R2 的词表）；
- ``observed_at`` —— **什么时候**看到的（面与时刻是一对）；
- ``reviewed_by``（**仅改判型**）—— 金标侧署名，必须是**人**的署名。

⚠️ 缺一栏 ⇒ **退 2**，**不按默认面补**（``unrecorded`` / ``human-browser``
都不许猜）——这是 ``builder annotate`` 的既有纪律（方案 20 §R2 O-d），
本模块只是把它前移到「人填工作表」这一步。

不回流什么
----------
* **holdout** —— 裁定③让 holdout 也上传、也被人看，但**裁定不许进金标**
  （它要保持「没被人看过」的封存状态）；
* **regression** —— C-17「回归集里的行不得改动」；
* ⚠️⚠️ **轨迹级还有一层「兜底」**（owner 2026-11-01「泄露做兜底」）：
  **整条轨迹**只要沾着 holdout / regression 的站点 ⇒ **整条不进金标**
  （哪怕**头部站点**在调参池）——「头部在调参池」**不够**：其余站点里的
  封存事实会跟着**轨迹级标签**一起进调参池 ⇒ 封存面作废。判据见
  :func:`evaluation.golden.rows.non_reflow_splits`；
* **判不了的裁定**（``unverifiable``）—— 那是「这里读不出结论」，不是结论；
* **没复核的行** —— 「没复核」与「复核了但没结论」是两件事。

⚠️ **一律显式记原因**，不静默丢弃：被跳过的行要能回答「为什么它没进金标」。
"""

from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

from trajectory_pipeline.evaluation.access_surface import (
    ACCESS_SURFACES,
    check_surface,
    is_declared,
)
from trajectory_pipeline.evaluation.golden import rows as rows_mod
from trajectory_pipeline.evaluation.golden.signatures import HUMAN_SIGNATURES
from trajectory_pipeline.evaluation.golden.splits import (
    SPLIT_CALIBRATION,
    SPLIT_HOLDOUT,
    SPLIT_REGRESSION,
)
from trajectory_pipeline.evaluation.golden_ls.label_config import NOT_APPLICABLE
from trajectory_pipeline.evaluation.golden_ls.verdicts import UNKNOWN

#: 工作表里的两类可回流裁定。
KIND_CONFIRM = "confirm"
KIND_RELABEL = "relabel"

#: 跳过一类裁定的原因（**显式记，不静默丢弃**）。
SKIP_NOT_REVIEWED = "not_reviewed"
SKIP_UNVERIFIABLE = "unverifiable"
SKIP_NO_BRANCH = "no_branch"
SKIP_BRANCH_NA = "branch_not_applicable"
#: **封存面不回流**（裁定③）。
#: ⚠️ **两个触发点**（同一原因码，不同判据）：
#: - **站点级**（:func:`classify`）：这一行**自己**的档是 holdout；
#: - **轨迹级**（:func:`build_worksheet` / :func:`validate` 的兜底）：**整条
#:   轨迹**沾着 holdout 站点（:func:`evaluation.golden.rows.non_reflow_splits`）
#:   ⇒ 哪怕**头部站点**在调参池也不放行——「头部在调参池」**不够**，其余
#:   站点里的封存事实会跟着轨迹级标签一起进调参池 ⇒ **封存面作废**。
SKIP_HOLDOUT = "holdout_not_reflowed"
#: **回归面不回流**（C-17「回归集里的行不得改动」）。
#: ⚠️ 触发点同 :data:`SKIP_HOLDOUT`（站点级「自己这一行」/ 轨迹级「整条沾着」）。
SKIP_REGRESSION = "regression_not_reflowed"
SKIP_LABEL_DRIFT = "label_drift"
SKIP_NO_GOLD = "no_gold_row"
SKIP_NO_ANNOTATION = "no_annotation_row"
#: **定不出档**（头部站点认不出 ⇒ 跨档轨迹算不出它属于哪一档）。
#: ⚠️ **fail-closed**：解不出来 ⇒ **不放行**。
#: ⚠️⚠️ **不是**「没有档 ⇒ 放行」——「解不出来」不等于「没有限制」⇒ 猜不得。
#: ⚠️ **实测（v16 · 50 条轨迹）**：**9 条**定不出档 ⇒ 其中 **5 条**的档集是
#: 「纯 calibration」⇒ 挡掉它们**不涉及封存面**，只是**少收了 5 条干净数据**
#: ⇒ 「补数据」补的就是这 5 条。
#: ⚠️ **9 条不是同一类**（逐条核过）：**6 条是负样本池行**
#: （`source_kind: "negative_pool"` ⇒ **从来就不是轨迹** · 没有 P1 存档）·
#: **3 条是头部站点配不到**（那个访问点没进冻结集）⇒ 拆开见台账 Q-26。
#: ⚠️ **封存面泄漏由「兜底」挡在另一边**（owner 2026-11-01「泄露做兜底」）：
#: ② 放行的 13 条里 **11 条含 holdout 站点** ⇒ 兜底把它们挡掉 ⇒ **兜底后
#: 只剩 2 条**（见 `rows.non_reflow_splits` 与台账 Q-26）。
SKIP_NO_SPLIT = "split_unresolved"

#: LS 表单上三个裁决值（与 label_config 同源）。
VERDICT_AGREE = "agree"
VERDICT_DISAGREE = "disagree"
VERDICT_UNVERIFIABLE = "unverifiable"


class ReflowError(RuntimeError):
    """回流用法/状态错误 ⇒ **退 2**（不猜、不静默回落）。"""


def _equiv(left: str, right: str) -> bool:
    """两个标签是否语义等价（等价类真源在 ``golden/alignment.py``）。

    ⚠️ 用等价类而不是字面相等：``blocked`` 与 ``login_wall_or_blocked``
    判一致（对齐方案 §4.3）——字面比会把「其实一样」误判成「改判」，
    而误判成改判的后果是**白改一次金标 + 白耗一个版本号**。
    """
    from trajectory_pipeline.evaluation.golden.alignment import is_equivalent

    try:
        return bool(is_equivalent(left, right))
    except KeyError:
        # 标签不在等价类注册表里 ⇒ 不可判定 ⇒ 按「不等价」处理（改判），
        # 但**不猜**：apply 阶段会因标签不在宇宙里退 2。
        return False


def classify(
    record: Mapping[str, Any],
    *,
    gold_label: str,
    split: str,
    annotation_label: str,
) -> tuple[str, str]:
    """一条 LS 裁定 → ``(kind, reason)``。

    ``kind`` 取值：:data:`KIND_CONFIRM` / :data:`KIND_RELABEL` / ``"skip"``。
    ``reason`` 在 ``skip`` 时是跳过原因，在可回流时是一句话说明。
    """
    if split == SPLIT_HOLDOUT:
        return "skip", SKIP_HOLDOUT
    verdict = str(record.get("verdict") or "")
    if not verdict or verdict == UNKNOWN:
        return "skip", SKIP_NOT_REVIEWED
    if verdict == VERDICT_UNVERIFIABLE:
        return "skip", SKIP_UNVERIFIABLE
    if annotation_label != gold_label:
        # 标注里的 label 与冻结档不一致 ⇒ 「这条的金标现在是什么」本身
        # 有歧义 ⇒ 交回人，不猜。
        return "skip", SKIP_LABEL_DRIFT
    if verdict == VERDICT_AGREE:
        return KIND_CONFIRM, "人确认了金标（agree）"
    if verdict != VERDICT_DISAGREE:
        return "skip", SKIP_NOT_REVIEWED
    branch = str(record.get("human_branch") or "")
    if not branch or branch == UNKNOWN:
        return "skip", SKIP_NO_BRANCH
    if branch == NOT_APPLICABLE:
        return "skip", SKIP_BRANCH_NA
    if _equiv(branch, gold_label):
        return KIND_CONFIRM, f"人给的分支 {branch} 与金标 {gold_label} 等价"
    return KIND_RELABEL, f"人给的分支 {branch} 与金标 {gold_label} 不等价"


def _gold_label_of(row: Mapping[str, Any]) -> str:
    golden = row.get("golden")
    if isinstance(golden, Mapping):
        return str(golden.get("label") or "")
    if isinstance(golden, str):
        return golden
    return ""


def _code_label_of(row: Mapping[str, Any]) -> str:
    """代码判的标签（**轨迹级 = 裁定② 的末条结论**）。

    轨迹级行**还没有人核标签**时，「现在是什么」= 代码的轨迹级结论
    ——人判「agree」就是确认它，判「disagree」就是改它。
    """
    from trajectory_pipeline.evaluation.golden.builder import SUCCESS_LABEL

    code = row.get("code")
    if isinstance(code, Mapping):
        return str(code.get("branch") or SUCCESS_LABEL)
    return ""


def _current_label_of(gold_row: Mapping[str, Any]) -> str:
    """这一行**现在**的金标标签。

    站点行取 ``golden.label``；轨迹级行还没人核过时取代码的末条结论
    （与 :func:`build_worksheet` 的分类口径**同一处**）。
    """
    label = _gold_label_of(gold_row)
    if not label and rows_mod.is_trajectory_row(gold_row):
        label = _code_label_of(gold_row)
    return label


def _label_text_of(label: str) -> str:
    """标签 → 人读文字（真源 ``branches.BRANCH_LABELS``，不抄第二份）。"""
    from trajectory_pipeline.executor.branches import branch_label_of

    return str(branch_label_of(label or None))


def build_worksheet(
    records: Sequence[Mapping[str, Any]],
    *,
    gold_rows: Mapping[str, Mapping[str, Any]],
    ann_rows: Mapping[str, Mapping[str, Any]],
    source_version: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """LS 裁定 → **回流工作表**（每行一条待回流裁定）。

    工作表里**有三栏留空**（必须由人填）：``access_surface`` /
    ``observed_at``，改判型再加 ``reviewed_by``。预填的其余字段是
    **原标注原样带出**（标签 / 署名 / 时刻 / 理由 / 软维度分）——回流是
    「整行模式」的一行，原样带出才不会在写回时把别的字段清空。

    轨迹级（裁定④）那一路的两个差别
    ------------------------------
    1. **档闸按「头部站点」定档 + 封存面兜底**（owner 2026-11-01 裁的 ② ·
       台账 Q-26，并追加「泄露做兜底」）：轨迹跨档（实测 28/50 条三档全跨）⇒
       按 :func:`evaluation.golden.rows.headline_split` 取**末条结论所在的那个
       站**的档（**不再取严**）；头部站点定不出档 ⇒ **fail-closed 跳过**
       （:data:`SKIP_NO_SPLIT`）。
       ⚠️⚠️ **兜底**：**整条**沾着封存面 / 回归面的站点 ⇒ **不进金标**
       （:func:`evaluation.golden.rows.non_reflow_splits`）——「头部站点在
       调参池」**不够**：其余站点里的封存事实会跟着轨迹级标签一起进调参池
       ⇒ 封存面作废（裁定③ · C-17）。
       ⚠️ **显式跳过并记原因**（`SKIP_HOLDOUT` / `SKIP_REGRESSION`），不是静默丢弃。
       ⚠️⚠️ **读数（v16 实测 · 走产品代码路径）**：② 无兜底放行 **13** ⇒
       **加兜底后只剩 2**（被挡的 11 条：2 条只沾 holdout · 9 条两样都沾）⇒
       **比取严的 7 条还少**（取严能放行的那 5 条是「头部站点认不出」的残缺
       轨迹 ⇒ **挡它们的是 ② 的 fail-closed，不是兜底**）⇒ 数字已摆到台账
       Q-26 ⇒ **要改口径就改档闸那两处**。
    2. **可以「新建」**：轨迹级标注**大部分还不存在**（人核的单元刚从
       站点级换成轨迹级）⇒ 人判的第一条**没有原标注可改** ⇒ 这一行
       是**新建**（``creates_gold: true``），且**必须由人署名**
       （「谁定了这个标签」是人的事实）。

    Returns:
        ``(工作表行, 读数)``。读数里 ``skipped`` 逐条记原因。
    """
    rows: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    counts = {KIND_CONFIRM: 0, KIND_RELABEL: 0}
    creates = 0

    for record in records:
        gid = str(record.get("golden_id") or "")
        gold_row = gold_rows.get(gid)
        if gold_row is None:
            skipped.append({"golden_id": gid, "reason": SKIP_NO_GOLD})
            continue
        is_trajectory = rows_mod.is_trajectory_row(gold_row)
        if is_trajectory:
            # ⚠️ **档闸按「头部站点」定档**（owner 2026-11-01 裁的 ②）⇒
            # 跨档轨迹按**末条结论所在的那个站**的档算（**不再取严**）。
            # ⚠️ **两个数不是宽严关系**：取严 7 条 vs ② 13 条，**交集只有 2 条**
            # ⇒ ② 是**换了一批数据**；且 ② 放行的 13 条里 **11 条含 holdout
            # 站点** ⇒ 详见 `rows.headline_split` 的 docstring。
            gate = rows_mod.headline_split(gold_row)
            if not gate:
                # ⚠️ **fail-closed**：定不出档 ⇒ **不放行**（**不是**「没有档 ⇒
                # 放行」）——解不出来的那 9 条里，**5 条是纯 calibration**
                # （不涉封存面）⇒ 挡掉只是少收 5 条干净数据，不是漏放。
                skipped.append({"golden_id": gid, "reason": SKIP_NO_SPLIT})
                continue
            # ⚠️⚠️ **兜底（owner 2026-11-01「泄露做兜底」）**：**整条**沾着
            # 封存面 / 回归面 ⇒ **不进金标**——「头部站点在调参池」**不够**：
            # 其余站点里的封存事实会跟着轨迹级标签一起进调参池 ⇒ 封存面作废。
            # ⚠️ 头部站点自己落在封存面 / 回归面的那些，**被这一条一并覆盖**
            # ⇒ **不要**再单独加一道（两处都改就会漂）。
            sealed = rows_mod.non_reflow_splits(gold_row)
            if SPLIT_HOLDOUT in sealed:
                skipped.append({"golden_id": gid, "reason": SKIP_HOLDOUT})
                continue
            if SPLIT_REGRESSION in sealed:
                skipped.append({"golden_id": gid, "reason": SKIP_REGRESSION})
                continue
        ann = ann_rows.get(gid)
        is_create = ann is None and is_trajectory
        if ann is None and not is_create:
            skipped.append({"golden_id": gid, "reason": SKIP_NO_ANNOTATION})
            continue
        gold_label = _gold_label_of(gold_row)
        if not gold_label and is_trajectory:
            # 还没有轨迹级人核标签 ⇒ 「现在是什么」= 代码的轨迹级结论。
            gold_label = _code_label_of(gold_row)
        if is_trajectory:
            split = SPLIT_CALIBRATION
        else:
            split = str(gold_row.get("__split__") or record.get("split") or "")
        annotation_label = (
            str(ann.get("label") or "") if ann else gold_label
        )
        kind, reason = classify(
            record,
            gold_label=gold_label,
            split=split,
            annotation_label=annotation_label,
        )
        if kind == "skip":
            skipped.append({"golden_id": gid, "reason": reason})
            continue
        counts[kind] = counts.get(kind, 0) + 1
        golden_map = gold_row.get("golden")
        golden_map = golden_map if isinstance(golden_map, Mapping) else {}
        # ⚠️ **改判型的目标标签就是人给的分支**（H-3 #1）：回流写进
        # ``annotations.jsonl`` 的是**这一次人判的结论**，不是旧金标。
        # 以前所有 kind 都写旧金标 ⇒ apply 把旧 label 写回去 ⇒
        # ``freeze --refresh-label`` 发现 ``changed_rows==0`` 退 2
        # ⇒ **改判永远落不了地**。
        if kind == KIND_RELABEL:
            target_label = str(record.get("human_branch") or "")
            target_text = _label_text_of(target_label)
        else:
            target_label = gold_label
            target_text = str(golden_map.get("label_label") or "")
        row: dict[str, Any] = {
            "kind": kind,
            "golden_id": gid,
            "split": split,
            # ⚠️ 本轮要不要提交。默认要；人把某行标成 ``submit: false`` ⇒
            # 这一轮**不回流**（它的三栏还没齐——比如采集时刻要另外取）。
            # 跳过的行**留在工作表里**，不删 ⇒ 下轮接着办。
            "submit": True,
            "round": int((ann or {}).get("round", 1)),
            "label": target_label,
            "label_label": target_text,
            # 署名 / 时刻 / 理由：确认型**原样带出**（标签没变，署名就不该变）；
            # 改判型留空，由人填——「谁重新定了这个标签」是人的事实。
            "reviewed_by": (
                ""
                if (kind == KIND_RELABEL or is_create)
                else str((ann or {}).get("reviewed_by") or "")
            ),
            # ⚠️ **时刻与署名是同一次人判的两半**（H-3 #3）：改判型换了
            # 署名，就不能再带**旧**时刻——新署名配旧时间等于伪造时点。
            # 空着由 ``builder annotate`` 在写回时打上「写入时刻」。
            "reviewed_at": (
                ""
                if kind == KIND_RELABEL
                else str((ann or {}).get("reviewed_at") or "")
            ),
            "note": str((ann or {}).get("note") or ""),
            # ⚠️ 两栏必须由人填（推不出来）
            "access_surface": "",
            "observed_at": "",
            # 软维度分原样带出（不覆盖人填的分数）
            "dimension_scores": (ann or {}).get("dimension_scores"),
            "interval_days": (ann or {}).get("interval_days"),
            # 留痕（**不进 annotations.jsonl**，cmd_annotate 不取这两栏）
            "ls_annotator": str(record.get("annotator") or ""),
            "ls_verdict": str(record.get("verdict") or ""),
            "ls_human_branch": str(record.get("human_branch") or ""),
            "ls_reason": str(record.get("reason") or ""),
            "ls_annotated_at": str(record.get("annotated_at") or ""),
            "reflow_reviewed_at": str(record.get("annotated_at") or ""),
            # ⚠️ **来源绑定**（H-3 #6）：工作表是哪一版、按**当时的哪条金标**
            # 裁出来的。apply 时拿它核「冻结档在出表之后有没有变」——
            # 变了 ⇒ 工作表已过期，重出，不拿旧判断改新金标。
            "source_version": source_version,
            "source_label": gold_label,
            "why": reason,
        }
        if is_create:
            # ⚠️ **新建的轨迹级标注**：这一条以前没有标签 ⇒ 「谁定了它」
            # 就是这次判的人 ⇒ 署名必须由人填（见 validate）。
            row["creates_gold"] = True
            counts["create"] = counts.get("create", 0) + 1
        if kind == KIND_RELABEL:
            # 改标签要**显式确认**（不是「有差异就改」）
            row["confirm_label_change"] = False
        rows.append(row)

    summary = {
        "total_records": len(records),
        "confirm": counts.get(KIND_CONFIRM, 0),
        "relabel": counts.get(KIND_RELABEL, 0),
        "create": counts.get("create", 0),
        "skipped": len(skipped),
        "skipped_detail": skipped,
    }
    return rows, summary


def validate(
    rows: Sequence[Mapping[str, Any]],
    *,
    gold_rows: Mapping[str, Mapping[str, Any]],
    ann_rows: Mapping[str, Mapping[str, Any]] | None = None,
    expected_version: int | None = None,
) -> list[str]:
    """工作表 → **错误清单**（空清单 = 可写）。

    fail-closed 的五条：
    1. ``access_surface`` 必须是**声明过的合法面**（缺 ⇒ 退 2，不按默认面补）；
    2. ``observed_at`` 必须是 ISO-8601（面与时刻是一对）；
    3. 改判型的 ``reviewed_by`` 必须是**人**的署名（∈ ``HUMAN_SIGNATURES``）——
       否则这条「人核行」会静默退化成「机器写的」；
    4. 改判型必须 ``confirm_label_change`` 为真（改金标要显式点头）；
    5. **软维度分不许被清空**：工作表里这一栏是 ``None`` 而原标注有分数 ⇒
       退 2（整行模式的「整行」：不带它就等于把它清掉——清掉不报错，只是
       那一行的 d2/d4/d5/d6 悄悄没了）。

    另加两条硬约束：标签必须在标签宇宙内、**holdout 与回归集不回流**
    （C-17：回归集内容一经冻结不得改动）。

    ⚠️⚠️ **轨迹级还有一道「兜底」**（owner 2026-11-01「泄露做兜底」）：
    **整条轨迹**沾着 holdout / regression 的站点 ⇒ **报错**，不是放行
    ——哪怕**头部站点**在调参池（「头部在调参池」**不够**：其余站点里的封存
    事实会跟着轨迹级标签一起进调参池 ⇒ 封存面作废）。判据见
    :func:`evaluation.golden.rows.non_reflow_splits`；与 :func:`build_worksheet`
    那侧**同一道闸**。

    H-3 新增的三条（工作表**绑定来源与结论**）：

    6. **工作表不许过期**：行里记的 ``source_label``（出表时的金标）必须
       仍等于冻结档现在的标签——出表之后金标变了 ⇒ 重出，不拿旧判断改
       新金标；
    7. **来源版本**（``expected_version`` 给了才查）：``source_version``
       必须等于本次 ``--version``；缺这一栏（旧格式/手写）也报错；
    8. **改判行的 label 必须是人给的分支**（``ls_human_branch``）——回流
       写进 ``annotations.jsonl`` 的是 ``label``；它若还是旧金标，改判
       就永远落不了地（H-3 #1/#2）。确认型的 label 则必须仍等于金标。
    """
    errors: list[str] = []
    from trajectory_pipeline.executor.branches import BRANCH_LABELS

    from trajectory_pipeline.evaluation.golden.builder import SUCCESS_LABEL

    universe = set(BRANCH_LABELS) | {SUCCESS_LABEL}
    for row in rows:
        if not row.get("submit", True):
            continue  # 本轮不提交的行**不校验**（它的三栏还没齐）
        gid = str(row.get("golden_id") or "")
        kind = str(row.get("kind") or "")
        gold_row = gold_rows.get(gid)
        if gold_row is not None and rows_mod.is_trajectory_row(gold_row):
            # ⚠️ **档闸按「头部站点」定档**（owner 2026-11-01 裁的 ②）。
            split = rows_mod.headline_split(gold_row)
        else:
            split = str((gold_row or {}).get("__split__") or row.get("split") or "")
        if not split and gold_row is not None and rows_mod.is_trajectory_row(gold_row):
            # ⚠️ **fail-closed**：定不出档 ⇒ **报错**，不是放行。
            errors.append(f"{gid}：定不出档（头部站点认不出）——不许回流")
            continue
        if gold_row is not None and rows_mod.is_trajectory_row(gold_row):
            # ⚠️⚠️ **兜底（owner 2026-11-01「泄露做兜底」）**：整条沾着封存面 /
            # 回归面 ⇒ **报错**，不是放行（与工作表那侧同一道闸）。
            sealed = rows_mod.non_reflow_splits(gold_row)
            if SPLIT_HOLDOUT in sealed:
                errors.append(
                    f"{gid}：轨迹里沾着 holdout 站点的裁定——封存面不进金标"
                    "（兜底：裁定③只上传，不回流）"
                )
                continue
            if SPLIT_REGRESSION in sealed:
                errors.append(
                    f"{gid}：轨迹里沾着回归集的站点——回归集不得改动（C-17）"
                    "——要改就先把那一行挪出回归集"
                )
                continue
        if split == SPLIT_HOLDOUT:
            errors.append(f"{gid}：holdout 的裁定不进金标（裁定③只上传，不回流）")
            continue
        if split == SPLIT_REGRESSION:
            errors.append(
                f"{gid}：回归集里的行不得改动（C-17）——要改就先把这一行挪出回归集"
            )
            continue
        surface = str(row.get("access_surface") or "").strip()
        if not is_declared(surface):
            errors.append(
                f"{gid}：access_surface 空或认不出——在哪张面上看到的必须由人填"
                f"（合法值：{sorted(ACCESS_SURFACES)}）"
            )
        else:
            try:
                check_surface(surface)
            except ValueError as exc:
                errors.append(f"{gid}：{exc}")
        observed = str(row.get("observed_at") or "").strip()
        if not observed:
            errors.append(f"{gid}：observed_at 空——面与时刻是一对（站点会漂移）")
        else:
            from datetime import datetime

            try:
                datetime.fromisoformat(observed)
            except ValueError:
                errors.append(f"{gid}：observed_at={observed!r} 不是 ISO-8601 时刻")
        label = str(row.get("label") or "")
        if label not in universe:
            errors.append(f"{gid}：label={label!r} 不在标签宇宙里")
        # ⚠️ **H-3：工作表必须绑定来源与结论**。出表之后冻结档变了 ⇒
        # 这一行的判断建立在旧金标上 ⇒ 重出，不拿过期的判断改新金标。
        current_label = _current_label_of(gold_row) if gold_row is not None else ""
        source_label = row.get("source_label")
        if source_label is not None and gold_row is not None:
            if str(source_label) != current_label:
                errors.append(
                    f"{gid}：工作表按金标 {source_label!r} 裁出，但冻结档现在是 "
                    f"{current_label!r}——工作表已过期，重新跑 `reflow worksheet`"
                )
        if expected_version is not None:
            raw_version = row.get("source_version")
            if raw_version is None:
                errors.append(
                    f"{gid}：工作表没有来源版本（旧格式/手写）——重新跑 "
                    "`reflow worksheet` 生成"
                )
            elif int(raw_version) != int(expected_version):
                errors.append(
                    f"{gid}：工作表来自 v{raw_version}，与本次 --version "
                    f"{expected_version} 不一致"
                )
        if kind == KIND_RELABEL:
            human = str(row.get("ls_human_branch") or "")
            if not human:
                errors.append(
                    f"{gid}：改判行缺人给的分支（ls_human_branch）——"
                    "没法核对 label 是不是人判的那一个"
                )
            elif label != human:
                errors.append(
                    f"{gid}：改判行的 label={label!r} 与人给的分支 {human!r} "
                    "不一致——回流写的是 label，**必须把它改成人的分支**"
                )
            elif source_label is not None and _equiv(label, str(source_label)):
                errors.append(
                    f"{gid}：改判行的 label={label!r} 与金标 {source_label!r} 等价"
                    "——不需要改判（等价分支走确认型）"
                )
        elif kind == KIND_CONFIRM and current_label and label != current_label:
            errors.append(
                f"{gid}：确认型的 label={label!r} 与金标 {current_label!r} 不一致"
                "——确认型不换标签；要改标签请把 kind 改成 relabel"
            )
        if ann_rows is not None:
            original = ann_rows.get(gid) or {}
            old_dims = original.get("dimension_scores")
            new_dims = row.get("dimension_scores")
            if isinstance(old_dims, Mapping) and old_dims and not new_dims:
                errors.append(
                    f"{gid}：软维度分这一栏空着——原标注有 {dict(old_dims)}，"
                    "整行模式不带它就等于把它清掉（清掉不报错，只是分数悄悄没了）"
                )
        if kind == KIND_RELABEL or row.get("creates_gold"):
            signer = str(row.get("reviewed_by") or "").strip()
            if not signer:
                what = "改判" if kind == KIND_RELABEL else "新建的轨迹级标注"
                errors.append(f"{gid}：{what}要署金标侧的名字（reviewed_by 不能空）")
            elif signer not in HUMAN_SIGNATURES:
                errors.append(
                    f"{gid}：reviewed_by={signer!r} 不在人的署名集合里"
                    f"（{sorted(HUMAN_SIGNATURES)}）——否则这条会从「人核」"
                    "静默退化成「机器写的」"
                )
        if kind == KIND_RELABEL:
            if not row.get("confirm_label_change"):
                errors.append(
                    f"{gid}：改判需要显式确认（confirm_label_change=true）"
                    "——金标不可回改，只能开新版本 + 人裁"
                )
    return errors


def dump_jsonl(rows: Sequence[Mapping[str, Any]]) -> str:
    """工作表 → JSONL 文本（**一行一条**）。"""
    return "".join(
        json.dumps(dict(r), ensure_ascii=False) + "\n" for r in rows
    )


def write_annotations(
    rows: Sequence[Mapping[str, Any]],
    *,
    golden_root: str,
) -> dict[str, Any]:
    """工作表 → **写进 annotations.jsonl**（走 ``builder annotate`` 整行模式）。

    ⚠️ **不另写一套合并逻辑**：``builder annotate`` 是标注合并的唯一真源
    （它顺带校验面与时刻、标签宇宙、id 迁移映射表）⇒ 本模块只负责把
    「人填好的工作表」变成它的输入格式，再调它。

    Args:
        rows: 已通过 :func:`validate` 的工作表行。
        golden_root: 黄金集真源根。

    Returns:
        ``{"accepted": N, "annotation_file": "..."}``。
    """
    import pathlib
    import tempfile

    from trajectory_pipeline.evaluation.golden import builder

    rows = [r for r in rows if r.get("submit", True)]
    if not rows:
        raise ReflowError("工作表里没有一行是 submit=true（没有要写的）")
    # ⚠️ **逐行 force**（H-3 #4）：只有改判行需要绕过 ``annotate`` 的
    # 「同键 label 不一致」保护——它就是来改 label 的。以前用**批级**
    # ``--force`` ⇒ 一行改判替整批打开这个口子，确认行里的标签漂移
    # 会被静默覆盖。``force`` 只进临时输入，不落 ``annotations.jsonl``
    # （``cmd_annotate`` 只取白名单字段）。
    payload_rows = [
        ({**dict(r), "force": True} if str(r.get("kind")) == KIND_RELABEL else dict(r))
        for r in rows
    ]
    payload = dump_jsonl(payload_rows)
    with tempfile.NamedTemporaryFile(
        "wb", suffix=".jsonl", delete=False, dir=str(pathlib.Path(golden_root))
    ) as handle:
        handle.write(payload.encode("utf-8"))
        temp_path = pathlib.Path(handle.name)
    try:
        options = builder.BuildOptions(
            golden_root=str(golden_root),
            input=str(temp_path),
            force=False,
            dimensions_only=False,
        )
        try:
            builder.run_annotate(options)
        except builder.GoldenError as exc:
            # ``annotate`` 的拒绝（同键 label 不一致、面认不出…）是**状态错误**
            # ⇒ 统一成 ``ReflowError``（CLI 退 2），不回一个看不懂的 1。
            raise ReflowError(f"写回 annotations.jsonl 被拒绝：{exc}") from exc
    finally:
        temp_path.unlink(missing_ok=True)
    ann_path = pathlib.Path(golden_root) / builder.ANNOTATIONS_FILE
    return {"accepted": len(rows), "annotation_file": str(ann_path)}


def submitted(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """本轮**要提交**的行（``submit`` 不为假的）。

    ⚠️ 被标成 ``submit: false`` 的行**留在工作表里**（不删）——它们的
    三栏还没齐（面与时刻推不出来），下轮接着办。删掉等于把「还没办」
    写成「不办了」。
    """
    return [dict(r) for r in rows if r.get("submit", True)]


__all__ = [
    "KIND_CONFIRM",
    "KIND_RELABEL",
    "ReflowError",
    "SKIP_BRANCH_NA",
    "SKIP_HOLDOUT",
    "SKIP_LABEL_DRIFT",
    "SKIP_NO_ANNOTATION",
    "SKIP_NO_BRANCH",
    "SKIP_NO_GOLD",
    "SKIP_NO_SPLIT",
    "SKIP_NOT_REVIEWED",
    "SKIP_REGRESSION",
    "SKIP_UNVERIFIABLE",
    "build_worksheet",
    "classify",
    "dump_jsonl",
    "validate",
    "write_annotations",
]
