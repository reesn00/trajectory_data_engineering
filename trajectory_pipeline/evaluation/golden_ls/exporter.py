"""golden_ls.exporter: 冻结黄金行 → LS ``task.data``（方案 22 §3.2）。

九个区块（站点级）/ 十个区块（轨迹级）
-------------------------------------
顺序 = 人读的顺序（结论在前，现场在后，长正文最后）::

    ① version_block    版本 / 冻结时刻 / 口径版本 / **金标署名** / 变更标记
    ② site_block       URL / 播放页 / task / run / golden_id / 所属档
    ③ gold_block       金标标签 + 备注
    ④ code_block       代码分支 + 证据原文
    ⑤ scores_block     维度分数
    ⑥ scene_block      现场读数（页面标题 / 每步观察 / 正文预览）
    ⑦ rubric_block     尺子（条款原文 / 分支表 / 前置事实 / 口径代）
    ⑧ trajectory_block T 视图（per-Run 完整任务视图）
    ⑨ persona_block    persona 维度
    ⑩ sft_block        **P3 训练视图**（SFT 训练真正吃的 openai + meta）

⚠️ **⑧ 与 ⑩ 不是一回事**：⑧ 读 ``task_views/``（T 视图，P1 的另一份渲染，
给复核）；⑩ 读 ``views/``（P3 视图，P2 的另一份渲染，给训练）。per-Run 下
两边今天逐条一致，但来源不同、消费方不同 ⇒ 改一边不会自动改另一边。

三条硬纪律（都在下面落地，不是口号）
------------------------------------
1. **读不到就说读不到。** 现场定位不到时写「⚠ 没读到现场（**不是**「页面里没有
   控件」）」+ 定位说明 + 存档里现有的候选——**空读数会被读成「页面里没有
   video 标签」**（``calibration/evidence.py`` 模块 docstring 的原话）。
2. **缺字段与没测是两回事。** 维度分数有三种状态：**字段不存在**（v1–v6 的
   冻结档没有顶层维度分数）/ **本行为空**（没测）/ **本行弃权**（``null``）。
   三者在快照里长得几乎一样，正是 M-29 要修的病——这里分开写。
3. **分支文本取行内的。** ④ 里的标签文本取 ``code.branch_label``（**判读当时
   的文本**）；⑦ 的分支表是**现行**的 22 类封闭集，只作选标签时的参照。
   拿现行表解释历史判定 = 拿新尺子量旧活（``executor/branches.py`` 的 M-44
   注释明说历史行不回填）。

本模块**只读本地文件、不联网**（现场来自 P1 存档、轨迹来自 T 视图）。
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from trajectory_pipeline.evaluation.calibration import evidence
from trajectory_pipeline.evaluation.golden.signatures import classify_signature
from trajectory_pipeline.evaluation.golden_ls import diff as diff_mod
from trajectory_pipeline.evaluation.golden_ls.label_config import (
    BLOCK_CONTROLS,
    TRAJECTORY_BLOCK_CONTROLS,
)
from trajectory_pipeline.evaluation.ls_bridge.exporter import (
    ExportPlan,
    build_task,
    render_messages_text,
    render_meta_text,
    render_openai_text,
)
from trajectory_pipeline.evaluation.ls_bridge.scan import ScanHit, scan_for_credentials
from trajectory_pipeline.evaluation.ls_bridge.settings import CredentialScanSettings
from trajectory_pipeline.storage.read_p3 import read_views
from trajectory_pipeline.storage.task_views import read_task_view, task_views_dir

log = logging.getLogger(__name__)

#: ⑤ 维度分数块的三种状态（**别混**：M-29 的病就是它们长得一样）。
SCORES_ABSENT = "absent"      # 字段不存在（v1–v6）
SCORES_EMPTY = "empty"        # 字段存在但为空（没测）
SCORES_NULL = "null"          # 字段存在且为 null（弃权）
SCORES_FILLED = "filled"      # 有内容

#: 条款号：卡自己的条款（D-10 判「结论与 ground truth 一致」）+ 分支语义的两条。
DEFAULT_CLAUSES: tuple[str, ...] = ("D-10", "D-4", "D-5")

#: 机器署名的金标要**显眼**——v14 里只有 82/294 行是人署的名（方案 22 §1.3）。
#:
#: ⚠️ 分类**不手写规则**：``golden.signatures.classify_signature`` 是唯一
#: 出处（``human`` = 署名在 ``HUMAN_SIGNATURES`` 里；其余非空 = 自动化）。
#: 在这里另写一套「看起来像」的子串匹配，会把 ``ai-assisted-*``、
#: ``agent-*`` 判成人核过的——那正是最贵的错。
def _now_iso() -> str:
    # LS 原样展示该字符串；用 UTC 会和标注员本地时间差一个时区。
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _local_time_text(value: Any) -> str:
    """带时区的 ISO 时间 → 本机时区 ISO 8601；无时区/解析不了原样返回。"""
    text = "" if value is None else str(value)
    if not text:
        return ""
    try:
        moment = datetime.fromisoformat(text)
    except ValueError:
        return text
    if moment.tzinfo is None:
        return text
    return moment.astimezone().isoformat(timespec="seconds")


def _line(label: str, value: Any, *, width: int = 14) -> str:
    text = "" if value is None else str(value)
    return f"{label.ljust(width)}{text}" if text else f"{label.ljust(width)}（无）"


#: 维度分数的两处展示（⑤ 块与 ③ 金标块）共用这一套渲染。
#:
#: ⚠️ **维度名称现读 rubric**（``clauses`` = 本次导出已解析好的条款原文，
#: 与 ⑦ 尺子同源）——**不在这里写第二份 ``{"d5": "…"}`` 标签表**：
#: 抄一份必然漂，而漂了不报错（页面上会一直印旧名字）。
#: 名称读不到时说「名称没读到」，**不拿维度号顶替**——LS 上整行只有
#: ``d5`` 正是要修的毛病。


def _dimension_label(dim: str, clauses: Mapping[str, str] | None) -> str:
    """``d5`` → ``d5 记录/排除决策正确性（D-5）``。

    未登记维度 → ``d11（rubric 未登记这一维）``；条款号登记了但名称读不到
    → ``d11（D-11 的名称没读到）``。两种都**显式写出来**，不静默降级成
    一个裸缩写。
    """
    from trajectory_pipeline.evaluation.scorers.rubric_version import (
        DIM_CLAUSES,
        clause_title,
    )

    clause = DIM_CLAUSES.get(str(dim))
    if clause is None:
        return f"{dim}（rubric 未登记这一维）"
    title = clause_title(clauses.get(clause, "")) if clauses else ""
    if not title:
        return f"{dim}（{clause} 的名称没读到）"
    return f"{dim} {title}（{clause}）"


def _score_text(value: Any) -> str:
    """分数的显示值。``null`` 是**人判「这一维判不了」**，不是没填。"""
    return "null（判不了）" if value is None else str(value)


def _render_dim_scores(
    scores: Mapping[str, Any], clauses: Mapping[str, str] | None
) -> list[str]:
    """``{dim: 分}`` → 逐维一行（**键按数据原序**，不重排——重排会让
    「这一版与上一版差在哪」读不出来）。"""
    return [
        f"  {_dimension_label(str(dim), clauses)} = {_score_text(value)}"
        for dim, value in scores.items()
    ]


def _render_scores_detail(
    detail: Sequence[Any], clauses: Mapping[str, str] | None
) -> list[str]:
    """``scores_detail`` → 逐维分数 + 判读理由。

    形态不认识（不是 ``[{dimension,…}]`` 列表）时**退回原样 JSON**，
    不猜结构、不丢内容。
    """
    if not isinstance(detail, (list, tuple)) or not all(
        isinstance(item, Mapping) for item in detail
    ):
        return [json.dumps(detail, ensure_ascii=False, indent=2)]
    lines: list[str] = []
    for item in detail:
        dim = str(item.get("dimension") or "")
        head = (
            f"  {_dimension_label(dim, clauses)}"
            f" score={_score_text(item.get('score'))}"
        )
        if item.get("is_veto"):
            head += " [veto 一票否决]"
        lines.append(head)
        reasons = item.get("reasons")
        if isinstance(reasons, (list, tuple)):
            lines.extend(f"      - {reason}" for reason in reasons)
        elif reasons:
            # 字符串也照印（**不逐字符迭代**——那样会把一句理由拆成一行一个字）。
            lines.append(f"      - {reasons}")
    return lines


def _is_machine_signature(signature: str) -> bool:
    """金标署名是不是**机器/自动化**写的（人核 ⇒ ``False``）。"""
    from trajectory_pipeline.evaluation.golden.signatures import (
        KIND_HUMAN,
        classify_signature,
    )

    return classify_signature(signature) != KIND_HUMAN


# --------------------------------------------------------------------------
# 各区块渲染
# --------------------------------------------------------------------------


def render_version_block(
    row: Mapping[str, Any],
    *,
    version_meta: Mapping[str, Any],
    marker: str,
) -> str:
    """① 版本与署名。**金标署名摆在最前**——它是「这条要不要多看两眼」的开关。"""
    golden = row.get("golden") if isinstance(row.get("golden"), Mapping) else {}
    signature = str(golden.get("reviewed_by") or "")
    machine = _is_machine_signature(signature)
    marker_text = {
        diff_mod.MARK_NEW: "new（上一版没有这一行）",
        diff_mod.MARK_CHANGED: "changed（内容相对上一版变了 ⇒ 要重新看）",
        diff_mod.MARK_ID_MIGRATED: "id_migrated（键变了，内容没变）",
        diff_mod.MARK_UNCHANGED: "unchanged（内容与上一版一致）",
    }.get(marker, marker or "（无对照版本）")

    lines = [
        _line("冻结版本", f"v{version_meta.get('version', '?')}"),
        _line("冻结时刻", _local_time_text(version_meta.get("frozen_at"))),
        _line("标签口径版本", version_meta.get("label_schema_version") or ""),
        _line("rubric 版本", version_meta.get("rubric_version") or ""),
        _line("评估器版本", version_meta.get("evaluator_version") or ""),
        _line("金标署名", signature),
        _line("金标署名时刻", _local_time_text(golden.get("reviewed_at"))),
        _line("变更标记", marker_text),
    ]
    if machine:
        lines.insert(
            5,
            f"⚠ **这条金标不是人署的名**（署名 = {signature or '（空）'}，"
            "自动化写的）——判读时请格外当心，"
            "裁定「不一致」时优先考虑「金标本身错了」。",
        )
    return "\n".join(lines)


def render_site_block(row: Mapping[str, Any]) -> str:
    """② 站点与来源。"""
    legacy = str(row.get("golden_id_legacy") or "")
    return "\n".join([
        _line("URL", row.get("url") or ""),
        _line("站点 URL", row.get("site_url") or ""),
        _line("播放页 URL", row.get("play_page_url") or ""),
        _line("任务", row.get("task_id") or ""),
        _line("Run", row.get("run_id") or ""),
        _line("golden_id", row.get("golden_id") or ""),
        _line("旧 golden_id", legacy),
        _line("来源类型", row.get("source_kind") or ""),
        _line("样本状态", row.get("status") or ""),
        _line("所属档", row.get("__split__") or ""),
    ])


def render_gold_block(
    row: Mapping[str, Any], *, clauses: Mapping[str, str] | None = None
) -> str:
    """③ 金标（人工真值）。"""
    golden = row.get("golden") if isinstance(row.get("golden"), Mapping) else {}
    label = str(golden.get("label") or "")
    label_text = str(golden.get("label_label") or "")
    head = f"{label}（{label_text}）" if label_text else label
    lines = [_line("金标标签", head)]
    note = str(golden.get("note") or "")
    if note:
        lines.append(_line("金标备注", note))
    gold_scores = golden.get("dimension_scores")
    if gold_scores and isinstance(gold_scores, Mapping):
        lines.append("金标维度分:")
        lines.extend(_render_dim_scores(gold_scores, clauses))
    elif gold_scores:
        lines.append(_line("金标维度分", json.dumps(gold_scores, ensure_ascii=False)))
    return "\n".join(lines)


def render_code_block(row: Mapping[str, Any]) -> str:
    """④ 代码判定与证据。**标签文本取行内的**（判读当时的文本）。"""
    code = row.get("code") if isinstance(row.get("code"), Mapping) else {}
    branch = code.get("branch")
    branch_text = "成功（branch=null ⇒ 记成功）" if branch is None else str(branch)
    label_text = str(code.get("branch_label") or "")
    head = f"{branch_text}（{label_text}）" if label_text else branch_text
    return "\n".join([
        _line("代码分支", head),
        _line("判断点", code.get("question") or ""),
        _line("判定来源", code.get("source") or ""),
        _line("到达播放页", code.get("reached_play_page")),
        _line("用了兜底", code.get("fallback_used")),
        _line("证据原文", ""),
        str(code.get("evidence") or "（无证据原文）"),
    ])


def render_scores_block(
    row: Mapping[str, Any],
    *,
    version: Any = None,
    clauses: Mapping[str, str] | None = None,
) -> str:
    """⑤ 维度分数。**三种「没有」分开写**（M-29 的病）。

    ⚠️ 每维都印**名称**（现读 ``clauses`` 里的 rubric 条款头），不印裸
    ``d2``/``d5``：标注员认的是「记录/排除决策正确性」，不是编号。
    """
    top = row.get("dimension_scores", None)
    detail = row.get("scores_detail", None)
    if "dimension_scores" not in row and "scores_detail" not in row:
        return (
            f"⚠ **该版本（v{version}）的冻结档没有顶层维度分数字段**"
            "（顶层维度分数自 v7 起才有）——不是「没测」，是**没这字段**。"
        )
    lines: list[str] = []
    if top is None:
        lines.append("顶层维度分数: **null（本行弃权）**")
    elif not top:
        lines.append("顶层维度分数: **空（本行没测）**")
    elif isinstance(top, Mapping):
        lines.append("顶层维度分数（分数 1–5；null = 人判这一维判不了）:")
        lines.extend(_render_dim_scores(top, clauses))
    else:
        lines.append("顶层维度分数:")
        lines.append(json.dumps(top, ensure_ascii=False, indent=2))
    if detail is None:
        lines.append("scores_detail: **null（弃权）**")
    elif not detail:
        lines.append("scores_detail: **空（本行没测）**")
    else:
        lines.append("scores_detail（逐维分数与判读理由）:")
        lines.extend(_render_scores_detail(detail, clauses))
    return "\n".join(lines)


def render_scene_block(scene: Mapping[str, Any]) -> str:
    """⑥ 现场读数。**读不到就说读不到**（见模块 docstring 第 1 条）。"""
    lines: list[str] = []
    status = str(scene.get("status") or "")
    found = bool(scene.get("found"))
    if found:
        lines.append(_line("现场状态", f"{status}（读到了）"))
    else:
        lines.append(
            _line("现场状态", f"{status or 'not_found'}"),
        )
        lines.append(
            "⚠ **没读到现场**——这**不是**「页面里没有播放控件」。"
            "定位说明与候选见下面；判不了就在裁决里选「判不了」。"
        )
    lines.append(_line("定位说明", scene.get("note") or ""))
    unit = str(scene.get("unit") or "")
    if unit:
        lines.append(_line("决策单元", unit))
    degraded = list(scene.get("degraded") or [])
    if degraded:
        lines.append(_line("存档降级标记", "/".join(degraded)))
    title = str(scene.get("title") or "")
    if title:
        lines.append(_line("页面标题", title))
    steps = list(scene.get("steps") or [])
    if steps:
        lines.append("")
        lines.append(f"── 每步观察（{len(steps)} 步）──")
        lines.extend(f"  {s}" for s in steps)
    else:
        lines.append("")
        lines.append("  （这一步没有观察读数）")
    candidates = list(scene.get("candidates") or [])
    if candidates:
        lines.append("")
        lines.append("── 存档里现有的单元与 url（判断是「没访问过」还是「url 对不上」）──")
        lines.extend(f"  {c}" for c in candidates)
    body = str(scene.get("body") or "")
    body_from = str(scene.get("body_from") or "")
    if body:
        lines.append("")
        lines.append(f"── 正文预览（来自 {body_from or '未标注来源步'}）──")
        lines.append(body)
    else:
        lines.append("")
        lines.append("── 正文预览 ──")
        lines.append("  （没读到正文）")
    return "\n".join(lines)


def render_rubric_block(
    *,
    clauses: Mapping[str, str],
    branches: Mapping[str, str],
    preconditions: Mapping[str, str],
    era_note: str,
    wanted: Sequence[str] = DEFAULT_CLAUSES,
) -> str:
    """⑦ 尺子：条款原文 + 分支表 + 前置事实 + 口径代。**全部现读渲染**。"""
    lines: list[str] = ["── 条款原文（rubric 现行版本）──"]
    for cid in wanted:
        text = clauses.get(cid, "")
        if not text:
            lines.append(f"⚠ 条款 {cid} 原文不可用（rubric 文档里没有这一条）")
            lines.append("")
            continue
        lines.append(text)
        lines.append("")
    lines.append("── 分支表（22 类封闭集 · **现行**口径）──")
    lines.append("⚠ 本行实际用的标签文本在 ④ 里（**判读当时的文本**）——")
    lines.append("   现行表只作「该给哪个分支」的参照清单，别拿它改写 ④ 的口径。")
    for branch, label in branches.items():
        lines.append(f"  {branch} = {label}")
    if preconditions:
        lines.append("")
        lines.append("── 分支前置事实（贴标签的前提；前提不成立 ⇒ 降 unresolved）──")
        for branch, text in preconditions.items():
            lines.append(f"  [{branch}] {text}")
    if era_note:
        lines.append("")
        lines.append("── 分支口径代 ──")
        lines.append(era_note)
    return "\n".join(lines)


def render_trajectory_block(trajectory: Mapping[str, Any] | None, *, tid: str) -> str:
    """⑧ T 视图（per-Run 完整任务视图）。**读不到就说读不到**。"""
    if trajectory is None:
        return (
            f"⚠ **没读到 T 视图**（{tid}.json 不存在或解析失败）——"
            "**不是**「这个任务什么都没做」。"
        )
    lines = [
        "── messages 视图 ──",
        render_messages_text(trajectory.get("messages")),
        "",
        "── openai 视图（function-calling）──",
        render_openai_text(trajectory.get("openai"), meta=trajectory.get("meta")),
        "",
        "── meta 视图 ──",
        render_meta_text(trajectory.get("meta")),
    ]
    return "\n".join(lines)


def render_tools_text(tools: Any) -> str:
    """P3 ``openai.tools`` 的工具声明 → 人读文本。

    训练框架就是按这份声明校验 ``tool_calls`` 的 —— 标注员要核的是
    **模型声明了什么工具**，所以名字 / 描述 / parameters 都原样铺开，
    不做摘要（摘要是第二份口径，漂了不报错）。
    """
    if not isinstance(tools, list):
        return "(tools 声明缺失或形态异常)"
    lines: list[str] = []
    for index, tool in enumerate(tools, 1):
        if not isinstance(tool, Mapping):
            continue
        function = tool.get("function")
        spec = function if isinstance(function, Mapping) else tool
        name = str(spec.get("name") or "?")
        description = str(spec.get("description") or "")
        lines.append(f"{index}. {name}")
        if description:
            lines.append(f"   {description}")
        parameters = spec.get("parameters")
        if parameters is not None:
            lines.append(
                "   parameters: "
                + json.dumps(parameters, ensure_ascii=False)
            )
    return "\n".join(lines) if lines else "(工具声明为空)"


def render_sft_block(sample: Mapping[str, Any] | None, *, tid: str) -> str:
    """⑩ P3 视图。带有编排器搜索过程的任务回放须与原生训练记录区分展示。

    ⚠️ **这是 ⑧ 之外的第二份视图，不是它的副本**：⑧ 读 T 视图（P1 的另一份
    渲染，给复核）；这里读 P3（P2 的另一份渲染，给训练）。per-Run 下两边
    今天内容一致，但**来源不同**——把这里改成调 ``read_trajectory`` 就等于
    让训练侧的证据重新变成「复核视图的影子」，改 T 不会报错，但训练侧
    看到的东西会悄悄跟着变。
    """
    if sample is None:
        return (
            f"⚠ **没读到 SFT 训练样本**（交付池 "
            f"`views/{tid}_{{messages,openai,meta}}.json` 至少缺一份）——"
            "**不是**「这条轨迹没有训练数据」。旧面样本按 O-3 归档在 "
            "`legacy/<surface>/views/`，**不在交付训练集里**；要确认训练侧"
            "拿到的是什么，先看交付池 `views/` 里有没有这份。"
        )

    openai = sample.get("openai")
    openai_map = openai if isinstance(openai, Mapping) else {}
    messages = openai_map.get("messages")
    tools = openai_map.get("tools")
    meta = sample.get("meta")
    plain = sample.get("messages")
    declared = str(openai_map.get("sample_id") or "")
    replay = isinstance(meta, Mapping) and "search_projection" in meta

    lines = [
        ("── P3 任务回放（训练样本见 native/training.jsonl）──" if replay else
         "── 来源・P3 训练视图（原样渲染，不重排；这就是 SFT 训练吃的那份）──"),
        f"sample_id: {tid}",
        f"文件: views/{tid}_openai.json · views/{tid}_meta.json · "
        f"views/{tid}_messages.json",
        (
            f"openai.messages: {len(messages) if isinstance(messages, list) else '?'} 条"
            f" ｜ openai.tools: {len(tools) if isinstance(tools, list) else '?'} 个"
            f" ｜ messages.json: {len(plain) if isinstance(plain, list) else '?'} 条"
            "（纯文本保底形态）"
        ),
    ]
    if declared and declared != tid:
        lines.append(
            f"⚠ openai.sample_id={declared} 与轨迹 id 不一致 —— "
            "**这份不是本轨迹的训练样本**，别按它判"
        )
    lines.extend([
        "",
        "── openai.messages（任务回放）──" if replay else "── openai.messages（function-calling 训练形态）──",
        render_openai_text(openai, meta=meta),
        "",
        "── openai.tools（工具声明）──",
        render_tools_text(tools),
        "",
        "── meta.json（训练代码不看它；血缘 / 批次筛选 / 复核看它）──",
        render_meta_text(meta),
    ])
    return "\n".join(lines)


def render_persona_block(row: Mapping[str, Any]) -> str:
    """⑨ persona 维度（切片轴）。"""
    persona = row.get("persona") if isinstance(row.get("persona"), Mapping) else {}
    if not persona:
        return "（本行没有 persona）"
    return "\n".join(
        _line(str(key), value) for key, value in persona.items()
    )


# --------------------------------------------------------------------------
# 组装
# --------------------------------------------------------------------------


def build_golden_task_data(
    row: Mapping[str, Any],
    *,
    version_meta: Mapping[str, Any],
    clauses: Mapping[str, str],
    marker: str = "",
    scene: Mapping[str, Any] | None = None,
    trajectory: Mapping[str, Any] | None = None,
    branches: Mapping[str, str] | None = None,
    preconditions: Mapping[str, str] | None = None,
    era_note: str = "",
    generated_at: str = "",
) -> dict[str, Any]:
    """一行冻结行 → ``task.data``（**纯函数**，不联网）。

    ``scene`` / ``trajectory`` 由调用方取好传进来——取数要碰文件系统，
    组装这一步不碰。
    """
    if branches is None:
        from trajectory_pipeline.executor.branches import BRANCH_LABELS

        branches = BRANCH_LABELS
    if preconditions is None:
        from trajectory_pipeline.executor.branches import BRANCH_PRECONDITION

        preconditions = BRANCH_PRECONDITION

    golden_id = str(row.get("golden_id") or "")
    version = version_meta.get("version", "")
    data: dict[str, Any] = {
        # 键：判重与回填都靠它
        "sample_id": golden_id,
        "golden_id": golden_id,
        "split": str(row.get("__split__") or ""),
        "task_id": str(row.get("task_id") or ""),
        "run_id": str(row.get("run_id") or ""),
        "version_label": f"v{version}",
        # 九个展示块（键名与 label_config 的控件名逐字一致）
        "version_block": render_version_block(row, version_meta=version_meta, marker=marker),
        "site_block": render_site_block(row),
        "gold_block": render_gold_block(row, clauses=clauses),
        "code_block": render_code_block(row),
        "scores_block": render_scores_block(row, version=version, clauses=clauses),
        "scene_block": render_scene_block(scene or {}),
        "rubric_block": render_rubric_block(
            clauses=clauses,
            branches=branches,
            preconditions=preconditions,
            era_note=era_note,
        ),
        "trajectory_block": render_trajectory_block(
            trajectory, tid=f"{row.get('task_id')}__{row.get('run_id')}"
        ),
        "persona_block": render_persona_block(row),
        # 时间戳（批次边界核对用）
        "generated_at": generated_at,
        "uploaded_at": _now_iso(),
    }
    # 契约：九个块一个都不能少（键名与控件名逐字一致）
    missing = [c for c in BLOCK_CONTROLS if c not in data]
    if missing:  # pragma: no cover - 结构性错误，跑一次就该炸
        raise ValueError(f"task.data 缺展示块: {missing}")
    return data


def read_scene(
    row: Mapping[str, Any],
    *,
    p2_root: str | Path | None = None,
    preview_chars: int = evidence.DEFAULT_PREVIEW_CHARS,
) -> dict[str, Any]:
    """冻结行 → 现场摘要（**只读**；读不到时 ``found=False`` 且带说明）。"""
    digest = evidence.row_digest(row, p2_root=p2_root, preview_chars=preview_chars)
    return evidence.scene_summary(digest)


def read_trajectory(
    row: Mapping[str, Any],
    *,
    task_views_root: str | Path | None = None,
) -> dict[str, Any] | None:
    """冻结行 → T 视图。**读不到返回 ``None``**（fail-closed，不返回半份）。"""
    tid = f"{row.get('task_id')}__{row.get('run_id')}"
    return read_task_view(tid, root=task_views_root)


def read_sft_sample(
    row: Mapping[str, Any],
    *,
    p2_root: str | Path | None = None,
) -> dict[str, Any] | None:
    """冻结行 → P3 三视图（SFT 训练样本）。

    **读的是交付池** ``<p2_root>/views/<tid>_{messages,openai,meta}.json``，
    复用 :func:`storage.read_p3.read_views` 的 fail-closed 口径：三份里任一
    缺失/坏档 ⇒ ``None``（不返回半份）。旧面样本在
    ``legacy/<surface>/views/``，**这里不读**——它们按 O-3 不进交付训练集，
    读进来会让「训练集里有什么」随代码版本漂移。
    """
    tid = f"{row.get('task_id')}__{row.get('run_id')}"
    return read_views(tid, root=p2_root)


def generated_at_of(
    row: Mapping[str, Any],
    *,
    task_views_root: str | Path | None = None,
) -> str:
    """T 视图落盘时刻（T 视图没有 ⇒ 空串，不拿上传时刻顶替）。"""
    tid = f"{row.get('task_id')}__{row.get('run_id')}"
    try:
        path = task_views_dir(task_views_root) / f"{tid}.json"
        mtime = path.stat().st_mtime
    except OSError:
        return ""
    return datetime.fromtimestamp(mtime, tz=timezone.utc).astimezone().isoformat(
        timespec="seconds"
    )


@dataclass
class GoldenExportResult:
    """一次导出的**全部读数**：LS 任务计划 + **逐行读数**。

    为什么要把逐行读数一起带出来：现场可得率 / T 视图可得率这些数，
    只有在**导出那一次**读现场时才算得出来。事后另跑一遍读数，等于把
    「切存档」这件重活做两遍，还多一次两边读数漂移的机会。
    """

    #: 推给 LS 的任务（``plan.tasks``）+ 拒推/跳过清单。
    plan: ExportPlan = field(default_factory=ExportPlan)
    #: 逐行读数：``golden_id`` / ``split`` / ``marker`` / ``scene_found`` /
    #: ``trajectory_found`` / ``signature`` / ``rejected``。
    rows: list[dict[str, Any]] = field(default_factory=list)

    @property
    def count(self) -> int:
        return self.plan.count

    def summary(self) -> str:
        return self.plan.summary()


def export_golden_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    version_meta: Mapping[str, Any],
    clauses: Mapping[str, str],
    markers: Mapping[str, str] | None = None,
    only_changed: bool = False,
    p2_root: str | Path | None = None,
    task_views_root: str | Path | None = None,
    scan_settings: CredentialScanSettings | None = None,
) -> GoldenExportResult:
    """一批冻结行 → :class:`GoldenExportResult`（**不联网**）。

    凭据扫描覆盖 **task.data 全文**（不是只扫 P3 三视图）——现场正文预览与
    条款原文也在扫描范围内。命中即 **fail-closed 拒推**（记 ``rejected``）。
    """
    scan = scan_settings if scan_settings is not None else CredentialScanSettings()
    marker_map = markers or {}
    result = GoldenExportResult()

    for row in diff_mod.filter_changed(rows, marker_map, only_changed=only_changed):
        gid = str(row.get("golden_id") or "")
        marker = marker_map.get(gid, "")
        scene = read_scene(row, p2_root=p2_root)
        trajectory = read_trajectory(row, task_views_root=task_views_root)
        data = build_golden_task_data(
            row,
            version_meta=version_meta,
            clauses=clauses,
            marker=marker,
            scene=scene,
            trajectory=trajectory,
            era_note=era_note_for(row),
            generated_at=generated_at_of(row, task_views_root=task_views_root),
        )
        hits: list[ScanHit] = scan_for_credentials(
            data, view="task_data", settings=scan
        )
        golden = row.get("golden") if isinstance(row.get("golden"), Mapping) else {}
        signature = str(golden.get("reviewed_by") or "")
        stat: dict[str, Any] = {
            "golden_id": gid,
            "split": str(row.get("__split__") or ""),
            "marker": marker,
            "scene_found": bool(scene.get("found")),
            "scene_status": str(scene.get("status") or ""),
            "trajectory_found": trajectory is not None,
            "signature": signature,
            "signature_kind": classify_signature(signature),
            "rejected": bool(hits),
        }
        result.rows.append(stat)
        if hits:
            result.plan.rejected.append((gid, hits))
            continue
        result.plan.tasks.append(build_task(data))
    return result


def era_note_for(row: Mapping[str, Any]) -> str:
    """本行的分支口径代说明。

    ⚠️ **代是按金标署名时刻定位的**，不是按采集时刻——P1 存档**不带时间戳**
    （``executor/branch_eras.py`` 的 ``M_TIME_CAVEAT``），采集那一刻的代
    **不可知**（mtime 是代理不是事实）。这一句必须跟着口径代一起给评审看。
    """
    from trajectory_pipeline.executor.branch_eras import (
        BRANCH_ERAS,
        M_TIME_CAVEAT,
        era_for_date,
    )

    golden = row.get("golden") if isinstance(row.get("golden"), Mapping) else {}
    reviewed_at = str(golden.get("reviewed_at") or "")
    day = reviewed_at[:10] if reviewed_at else ""
    era_id = era_for_date(day) if day else BRANCH_ERAS[0].era_id
    era = next((e for e in BRANCH_ERAS if e.era_id == era_id), None)
    summary = era.summary if era else ""
    since = era.since if era else ""
    return (
        f"口径代 {era_id}（自 {since} 起）：{summary}\n"
        f"⚠ 代按**金标署名时刻**（{day or '未知'}）定位；"
        f"采集侧分支判定的时刻不可知——{M_TIME_CAVEAT}"
    )


# --------------------------------------------------------------------------
# 轨迹级导出（方案 23 · 裁定 ④：一个标注单元 = 一条轨迹）
# --------------------------------------------------------------------------
#
# 站点级那一路（:func:`export_golden_rows`）推的是「一条站点行 = 一个 LS 任务」。
# 裁定 ④ 之后**人核的单元是一条轨迹** ⇒ LS 任务也按轨迹推。
#
# 九个块**一个不少**（:data:`BLOCK_CONTROLS` 是契约）——但 ②③④⑤⑥ 的内容
# 换成轨迹口径：② 摆**整条轨迹**的站点清单，③ 摆**轨迹级**金标（人核的那一笔），
# ④ 摆**裁定 ② 的末条结论** + 逐站点结论，⑥ 摆**整条轨迹**的步流（不切片）。
#
# ⚠️ **站点级明细仍然摆在块里**：人核整条轨迹时要知道「它经过了这几个站、
# 每个站判成什么」——只给末条结论，人就只能凭末条判整条。

#: 轨迹行里站点明细的键。
_TRAJ_SITES_KEY = "site_outcomes"


def _traj_sites(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    """轨迹行里的站点明细（**原样**，不摊平）。"""
    return [
        dict(s)
        for s in (row.get(_TRAJ_SITES_KEY) or ())
        if isinstance(s, Mapping)
    ]


def _branch_text(code: Mapping[str, Any] | None) -> str:
    """分支的人话（``None`` = 成功）。"""
    if not code:
        return "（无）"
    branch = code.get("branch")
    if branch is None:
        return "成功（branch=null ⇒ 记成功）"
    label = str(code.get("branch_label") or "")
    return f"{branch}（{label}）" if label else str(branch)


def _gold_text(golden: Mapping[str, Any] | None) -> str:
    """金标的人话。"""
    if not golden:
        return "（人核这一格是空的 ⇒ **待人核**）"
    label = str(golden.get("label") or "")
    label_text = str(golden.get("label_label") or "")
    if not label:
        return "（人核这一格是空的 ⇒ **待人核**）"
    return f"{label}（{label_text}）" if label_text else label


def _traj_split_text(row: Mapping[str, Any]) -> str:
    """这条轨迹的**档位分布**（人话）。

    ⚠️ **一条轨迹没有单一档位**（实测 28/50 条三档全跨）⇒ 这里给的是
    「各档几条」，**不是**「它属于哪一档」——后者由
    :func:`evaluation.golden.rows.headline_split` 按**头部站点口径**给
    （owner 2026-11-01 裁的 ②；取严口径 `strict_split` 只作**对照**）。
    """
    splits = row.get("splits")
    if not isinstance(splits, Mapping) or not splits:
        counter: dict[str, int] = {}
        for site in _traj_sites(row):
            split = str(site.get("split") or "")
            if split:
                counter[split] = counter.get(split, 0) + 1
        splits = counter
    if not splits:
        return ""
    return "　".join(f"{k}×{v}" for k, v in sorted(splits.items()))


def _site_lines(row: Mapping[str, Any]) -> list[str]:
    """逐站点的一行清单（url / 代码结论 / 人核 / 所属档）。"""
    lines: list[str] = []
    for i, site in enumerate(_traj_sites(row), 1):
        code = site.get("code") if isinstance(site.get("code"), Mapping) else {}
        golden = site.get("golden") if isinstance(site.get("golden"), Mapping) else {}
        lines.append(
            f"  访问点 {i}：{site.get('url') or '（无 url）'}"
        )
        lines.append(
            f"      代码判定 {_branch_text(code)}　"
            f"人核 {_gold_text(golden)}　"
            f"档 {site.get('split') or '（未冻结）'}"
        )
        note = str(golden.get("note") or "")
        if note:
            lines.append(f"      人核备注：{note}")
    return lines


def render_trajectory_site_block(row: Mapping[str, Any]) -> str:
    """② 轨迹与来源（**站点级那一块的轨迹口径版**）。

    与 :func:`render_site_block` 的差别：这里**没有单个 url**——一条轨迹经过
    几个站，每个站一行。**档也是逐站的**（实测 33/50 条轨迹的站点跨着三档）。
    """
    splits = row.get("splits")
    split_text = _traj_split_text(row)
    lines = [
        _line("任务", row.get("task_id") or ""),
        _line("Run", row.get("run_id") or ""),
        _line("trajectory_id", row.get("trajectory_id") or row.get("golden_id") or ""),
        _line("来源类型", row.get("source_kind") or ""),
        _line("样本状态", row.get("status") or ""),
        _line("所属档", split_text or "（未冻结）"),
        _line("采集面", row.get("access_surface") or ""),
        "",
        "── 这条轨迹经过的站点（逐站一行）──",
    ]
    sites = _site_lines(row)
    lines.extend(sites or ["  （没有站点明细）"])
    return "\n".join(lines)


def render_trajectory_gold_block(row: Mapping[str, Any]) -> str:
    """③ 轨迹级金标（人核整条轨迹的那一笔）+ 逐站金标。"""
    golden = row.get("golden") if isinstance(row.get("golden"), Mapping) else {}
    lines = [
        "── 轨迹级金标（**这一格是人核整条轨迹的结论**）──",
        _line("金标标签", _gold_text(golden)),
    ]
    note = str(golden.get("note") or "")
    if note:
        lines.append(_line("金标备注", note))
    if golden:
        lines.append(_line("金标署名", golden.get("reviewed_by") or ""))
        lines.append(_line("金标时刻", _local_time_text(golden.get("reviewed_at"))))
    else:
        lines.append(
            "⚠ **这一格还没有人核过**——请判这条轨迹最后落到哪，"
            "然后在下面的裁决里给结论。"
        )
    lines.append("")
    lines.append("── 逐站金标（历史判断，**不是**这条轨迹的结论）──")
    for i, site in enumerate(_traj_sites(row), 1):
        sg = site.get("golden") if isinstance(site.get("golden"), Mapping) else {}
        lines.append(f"  访问点 {i}：{_gold_text(sg)}")
    return "\n".join(lines)


def render_trajectory_code_block(row: Mapping[str, Any]) -> str:
    """④ 轨迹级代码判定（**裁定 ②：末条结论**）+ 逐站结论。

    ⚠️ **末条结论的取法写在这里**：owner 裁定 ② = 任务级结论看最后一个结论。
    ``code_reason`` 记着它为什么是末条——不写，人会以为这是随便挑的一条。
    """
    code = row.get("code") if isinstance(row.get("code"), Mapping) else {}
    lines = [
        "── 轨迹级结论（代码判定；owner 裁定 ② = 看**最后一个**结论）──",
        _line("代码分支", _branch_text(code)),
        _line("判断点", code.get("question") or ""),
        _line("判定来源", code.get("source") or ""),
        _line("到达播放页", code.get("reached_play_page")),
        _line("用了兜底", code.get("fallback_used")),
        _line("取末条的理由", row.get("code_reason") or ""),
        _line("证据原文", ""),
        str(code.get("evidence") or "（无证据原文）"),
        "",
        "── 逐站结论（这条轨迹经过的每个站各判了什么）──",
    ]
    for i, site in enumerate(_traj_sites(row), 1):
        sc = site.get("code") if isinstance(site.get("code"), Mapping) else {}
        lines.append(f"  访问点 {i}：{_branch_text(sc)}")
    return "\n".join(lines)


def render_trajectory_scores_block(
    row: Mapping[str, Any], *, clauses: Mapping[str, str] | None = None
) -> str:
    """⑤ 维度分数（轨迹级 + 逐站）。**三种「没有」分开写**（M-29 的病）。

    每维都印**名称**（现读 rubric 条款头），不印裸 ``d2``/``d5``。
    """
    top = row.get("dimension_scores", None)
    detail = row.get("scores_detail", None)
    lines: list[str] = []
    if "dimension_scores" not in row and "scores_detail" not in row:
        lines.append(
            "⚠ **该冻结档的轨迹行没有维度分数字段**——不是「没测」，是**没这字段**。"
        )
    else:
        if top is None:
            lines.append("轨迹级维度分数: **null（弃权）**")
        elif not top:
            lines.append("轨迹级维度分数: **空（没测）**")
        elif isinstance(top, Mapping):
            lines.append("轨迹级维度分数（分数 1–5；null = 人判这一维判不了）:")
            lines.extend(_render_dim_scores(top, clauses))
        else:
            lines.append("轨迹级维度分数:")
            lines.append(json.dumps(top, ensure_ascii=False, indent=2))
        if detail is None:
            lines.append("scores_detail: **null（弃权）**")
        elif not detail:
            lines.append("scores_detail: **空（没测）**")
        else:
            lines.append("scores_detail（逐维分数与判读理由）:")
            lines.extend(_render_scores_detail(detail, clauses))
    lines.append("")
    lines.append("── 逐站维度分数（站点级）──")
    for i, site in enumerate(_traj_sites(row), 1):
        ss = site.get("dimension_scores")
        if not ss:
            lines.append(f"  访问点 {i}：（空 / 没测）")
        elif isinstance(ss, Mapping):
            lines.append(f"  访问点 {i}：")
            lines.extend(f"    {ln.strip()}" for ln in _render_dim_scores(ss, clauses))
        else:
            lines.append(f"  访问点 {i}：{json.dumps(ss, ensure_ascii=False)}")
    return "\n".join(lines)


def render_trajectory_scene_block(scene: Mapping[str, Any]) -> str:
    """⑥ 整条轨迹的现场读数（**不切片**）。"""
    lines: list[str] = []
    status = str(scene.get("status") or "")
    found = bool(scene.get("found"))
    if found:
        lines.append(_line("现场状态", f"{status}（读到了 · 整条轨迹）"))
    else:
        lines.append(_line("现场状态", f"{status or 'not_found'}"))
        lines.append(
            "⚠ **没读到现场**——这**不是**「页面里没有播放控件」。"
            "定位说明与候选见下面；判不了就在裁决里选「判不了」。"
        )
    lines.append(_line("定位说明", scene.get("note") or ""))
    degraded = list(scene.get("degraded") or [])
    if degraded:
        lines.append(_line("存档降级标记", "/".join(degraded)))
    title = str(scene.get("title") or "")
    if title:
        lines.append(_line("页面标题", title))
    steps = list(scene.get("steps") or [])
    if steps:
        lines.append("")
        lines.append(f"── 每步观察（整条轨迹 {len(steps)} 步）──")
        lines.extend(f"  {s}" for s in steps)
    else:
        lines.append("")
        lines.append("  （这条轨迹没有观察读数）")
    candidates = list(scene.get("candidates") or [])
    if candidates:
        lines.append("")
        lines.append("── 存档里现有的访问点与 url ──")
        lines.extend(f"  {c}" for c in candidates)
    body = str(scene.get("body") or "")
    body_from = str(scene.get("body_from") or "")
    if body:
        lines.append("")
        lines.append(f"── 正文预览（来自 {body_from or '未标注来源步'}）──")
        lines.append(body)
    else:
        lines.append("")
        lines.append("── 正文预览 ──")
        lines.append("  （没读到正文）")
    return "\n".join(lines)


def build_trajectory_task_data(
    row: Mapping[str, Any],
    *,
    version_meta: Mapping[str, Any],
    clauses: Mapping[str, str],
    marker: str = "",
    scene: Mapping[str, Any] | None = None,
    trajectory: Mapping[str, Any] | None = None,
    sft: Mapping[str, Any] | None = None,
    branches: Mapping[str, str] | None = None,
    preconditions: Mapping[str, str] | None = None,
    era_note: str = "",
    generated_at: str = "",
) -> dict[str, Any]:
    """一条**轨迹行** → ``task.data``（十个块，**纯函数**，不联网）。

    与 :func:`build_golden_task_data` 的差别：②③④⑤⑥ 换成轨迹口径，并多
    一个 ⑩ SFT 训练数据（:data:`TRAJECTORY_BLOCK_CONTROLS` —— 站点级九块、
    轨迹级十块；契约测试盯住两处）。

    ``trajectory``（T 视图）与 ``sft``（P3 训练视图）**是两个入参**：
    由调用方分别去 ``task_views/`` 与 ``views/`` 取，组装这一步不碰文件系统。
    """
    if branches is None:
        from trajectory_pipeline.executor.branches import BRANCH_LABELS

        branches = BRANCH_LABELS
    if preconditions is None:
        from trajectory_pipeline.executor.branches import BRANCH_PRECONDITION

        preconditions = BRANCH_PRECONDITION

    golden_id = str(row.get("golden_id") or "")
    version = version_meta.get("version", "")
    splits = row.get("splits")
    data: dict[str, Any] = {
        "sample_id": golden_id,
        "golden_id": golden_id,
        # ⚠️ **轨迹行没有单一档位**（实测 28/50 条三档全跨）⇒ 页眉这一栏
        # 摆的是「各档几条」，**不是**「它属于哪一档」。机器要判档位用
        # ``splits``（dict）或 :func:`evaluation.golden.rows.headline_split`
        # （**头部站点口径** · owner 2026-11-01 裁的 ②）。
        "split": _traj_split_text(row),
        "splits": dict(splits) if isinstance(splits, Mapping) else {},
        "task_id": str(row.get("task_id") or ""),
        "run_id": str(row.get("run_id") or ""),
        "version_label": f"v{version}",
        "version_block": render_version_block(row, version_meta=version_meta, marker=marker),
        "site_block": render_trajectory_site_block(row),
        "gold_block": render_trajectory_gold_block(row),
        "code_block": render_trajectory_code_block(row),
        "scores_block": render_trajectory_scores_block(row, clauses=clauses),
        "scene_block": render_trajectory_scene_block(scene or {}),
        "rubric_block": render_rubric_block(
            clauses=clauses,
            branches=branches,
            preconditions=preconditions,
            era_note=era_note,
        ),
        "trajectory_block": render_trajectory_block(
            trajectory, tid=f"{row.get('task_id')}__{row.get('run_id')}"
        ),
        "persona_block": render_persona_block(row),
        "sft_block": render_sft_block(
            sft, tid=f"{row.get('task_id')}__{row.get('run_id')}"
        ),
        "generated_at": generated_at,
        "uploaded_at": _now_iso(),
    }
    missing = [c for c in TRAJECTORY_BLOCK_CONTROLS if c not in data]
    if missing:  # pragma: no cover - 结构性错误，跑一次就该炸
        raise ValueError(f"task.data 缺展示块: {missing}")
    return data


def read_trajectory_scene(
    row: Mapping[str, Any],
    *,
    p2_root: str | Path | None = None,
    preview_chars: int = evidence.DEFAULT_PREVIEW_CHARS,
) -> dict[str, Any]:
    """轨迹行 → 整条轨迹的现场摘要（**只读**）。"""
    digest = evidence.trajectory_digest(
        row, p2_root=p2_root, preview_chars=preview_chars
    )
    return evidence.scene_summary(digest)


def export_trajectory_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    version_meta: Mapping[str, Any],
    clauses: Mapping[str, str],
    markers: Mapping[str, str] | None = None,
    only_changed: bool = False,
    p2_root: str | Path | None = None,
    task_views_root: str | Path | None = None,
    scan_settings: CredentialScanSettings | None = None,
) -> GoldenExportResult:
    """一批**轨迹行** → :class:`GoldenExportResult`（**不联网**）。

    凭据扫描覆盖 **task.data 全文**——现场正文预览也在范围内。命中即
    **fail-closed 拒推**（记 ``rejected``）。
    """
    scan = scan_settings if scan_settings is not None else CredentialScanSettings()
    marker_map = markers or {}
    result = GoldenExportResult()

    for row in diff_mod.filter_changed(rows, marker_map, only_changed=only_changed):
        gid = str(row.get("golden_id") or "")
        marker = marker_map.get(gid, "")
        scene = read_trajectory_scene(row, p2_root=p2_root)
        trajectory = read_trajectory(row, task_views_root=task_views_root)
        sft = read_sft_sample(row, p2_root=p2_root)
        data = build_trajectory_task_data(
            row,
            version_meta=version_meta,
            clauses=clauses,
            marker=marker,
            scene=scene,
            trajectory=trajectory,
            sft=sft,
            era_note=era_note_for(row),
            generated_at=generated_at_of(row, task_views_root=task_views_root),
        )
        hits: list[ScanHit] = scan_for_credentials(
            data, view="task_data", settings=scan
        )
        golden = row.get("golden") if isinstance(row.get("golden"), Mapping) else {}
        signature = str(golden.get("reviewed_by") or "")
        stat: dict[str, Any] = {
            "golden_id": gid,
            "split": _traj_split_text(row),
            "marker": marker,
            "scene_found": bool(scene.get("found")),
            "scene_status": str(scene.get("status") or ""),
            "trajectory_found": trajectory is not None,
            "sft_found": sft is not None,
            "signature": signature,
            "signature_kind": classify_signature(signature),
            "rejected": bool(hits),
        }
        result.rows.append(stat)
        if hits:
            result.plan.rejected.append((gid, hits))
            continue
        result.plan.tasks.append(build_task(data))
    return result


__all__ = [
    "DEFAULT_CLAUSES",
    "SCORES_ABSENT",
    "SCORES_EMPTY",
    "SCORES_FILLED",
    "SCORES_NULL",
    "GoldenExportResult",
    "build_golden_task_data",
    "build_trajectory_task_data",
    "era_note_for",
    "export_golden_rows",
    "export_trajectory_rows",
    "generated_at_of",
    "read_scene",
    "read_sft_sample",
    "read_trajectory",
    "read_trajectory_scene",
    "render_code_block",
    "render_gold_block",
    "render_persona_block",
    "render_rubric_block",
    "render_scene_block",
    "render_site_block",
    "render_scores_block",
    "render_sft_block",
    "render_tools_text",
    "render_trajectory_block",
    "render_trajectory_code_block",
    "render_trajectory_gold_block",
    "render_trajectory_scene_block",
    "render_trajectory_site_block",
    "render_version_block",
]
