"""ls_bridge.exporter: scout 候选 → LS task/prediction。

重写自 ``archive/v1/label_studio/task_exporter.py``（1050 行, C3 视图契约）,
v2 数据契约换成 **scout 三件套 + P3 视图**:

    scout_dir/positive_candidates.jsonl ─┐
    scout_dir/negative_candidates.jsonl ─┴→ ScoutRecord
                    ↓ storage.read_p3.read_views(sample_id)   fail-closed
              {messages, openai, meta} 三视图
                    ↓ build_task_data / build_scorecard
              task.data + scorecard.v2 prediction
                    ↓ scan（R11 凭据, fail-closed）
              ExportPlan → push_batch → LS

与 v1 的关键差异:

* **不发 ``inner_id``** —— v1 实测 LS 1.23 对字符串 inner_id 不去重
  （批量导入时该字段被静默忽略）, 台账才是唯一去重, 索性不发。
* **无 tier / min_score 过滤** —— 上传侧不二次审判, bucket 即口径。
  默认三态全传（positive + negative + quarantine）: quarantine 是
  "评分器缺判"而非"数据劣质", 上传后由人工裁决（决策 2026-10-15:
  放宽 quarantine 口径, 缺判数据进 LS 供人工分析）。
* prediction 的 ``task`` 字段在 build 时填 ``sample_id`` 占位,
  :func:`push_batch` 推送时替换成 LS 数字 id（``import/predictions``
  只认数字 id, 而 ``/import`` 返回体不带 id）。
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

from trajectory_pipeline.evaluation.ls_bridge.scan import (
    ScanHit,
    scan_views,
)
from trajectory_pipeline.evaluation.ls_bridge.scorecard import (
    CONFIDENCE_TO_SCORE,
    DIMENSION_LABELS,
    build_scorecard,
    derive_overall,
    render_risk_hints,
    render_scorecard_text,
)
from trajectory_pipeline.evaluation.ls_bridge.settings import LSSettings
from trajectory_pipeline.evaluation.scout.types import (
    AggregationLogEntry,
    ScoutRecord,
    TrajectoryRecord,
)
from trajectory_pipeline.judgement_causes import llm_unanswered as _llm_unanswered
from trajectory_pipeline.projection import (
    SEARCH_VIEW,
    projection_problems,
    restore_search_session,
    retrieval_plain,
    session_steps,
    tool_declaration_problems,
)
from trajectory_pipeline.storage.read_p3 import read_views
from trajectory_pipeline.storage.read_training import training_rows
from trajectory_pipeline.storage.task_views import read_task_view, task_views_dir

log = logging.getLogger(__name__)

#: bucket → scout 产物文件名。三态全部可传 —— quarantine 样本的评分卡
#: 会带 missing 维度提示, 标注页由人工裁决"合格 / 劣质 / 无法判定"。
BUCKET_FILES: dict[str, str] = {
    "positive": "positive_candidates.jsonl",
    "negative": "negative_candidates.jsonl",
    "quarantine": "quarantine.jsonl",
}

#: label_config 里真实存在的控件名。``risk_hints`` 是 predictions 预标注
#: 的唯一落点 —— from_name 对不上时 LS 静默丢弃整条预测
#: (201 {"created": 0}), 由契约测试盯住。
RISK_HINTS_CONTROL = "risk_hints"
TASK_ANCHOR_CONTROL = "task_anchor"

#: 凭据扫描覆盖的**原始视图**（渲染前的数据）。
#:
#: ⚠️ **这是扫描「源」的键名，不是 ``task.data`` 的键名**——
#: 两者历史上同名（``task.data`` 里确实存过 ``*_view_raw``），
#: 现在 ``task.data`` **不再存原始副本**（LS 端只展示渲染后的文本，
#: 存副本会让每条 task 的载荷与页面 DOM 翻倍）。
#:
#: **扫描必须读源**：若改成读 ``task.data``，字段一去掉，
#: 扫描就静默扫不到任何东西——不报错、不崩，凭据直接被推上 LS。
#: 见 :func:`scan_views` 的注释。
_SCAN_VIEW_KEYS = ("messages_view_raw", "openai_view_raw", "meta_view_raw")


def _scan_source(views: Mapping[str, Any]) -> dict[str, Any]:
    """原始视图 → **扫描用的载荷映射**（键名沿用 :data:`_SCAN_VIEW_KEYS`）。

    这是凭据扫描**唯一**的数据来源：取的是渲染前的原始视图，
    与「``task.data`` 里存了什么」**解耦**——LS 端落库形态变了，
    扫描覆盖面不变。
    """
    return {
        "messages_view_raw": views.get("messages"),
        "openai_view_raw": views.get("openai"),
        "meta_view_raw": views.get("meta"),
    }


def _dimension_text(dim: str) -> str:
    """``d5`` → ``d5 记录/排除决策正确性``。

    名称取 :data:`scorecard.DIMENSION_LABELS`（与评分卡、风险提示同一份）——
    **标注页上只印 ``d5`` 认不出是哪一维**，那是要修的毛病，不是简写。
    未登记的维度原样印编号（**不猜名称**）。
    """
    label = DIMENSION_LABELS.get(str(dim), "")
    return f"{dim} {label}" if label else str(dim)


def llm_unanswered(record: Mapping[str, Any]) -> bool:
    """这条记录是不是「**裁判后端没答**」造成的缺判（H-36）。

    ⚠️ **实现在 :mod:`trajectory_pipeline.judgement_causes`**（顶层，
    跨层地基）：归因词表与判定函数由**评分器产出、scout 汇总、
    ls_bridge 闸门三处共用**——这里只是**转出一层**给包内调用点用
    （免得每处都写全路径），逻辑不在这里改。
    """
    return _llm_unanswered(record)


# ---------------------------------------------------------------------------
# scout 产物读取
# ---------------------------------------------------------------------------


def read_scout_records(
    scout_dir: Path, buckets: Iterable[str] = ("positive", "negative")
) -> list[tuple[str, ScoutRecord]]:
    """读 scout 三件套里的指定 bucket, 返回 ``(bucket, record)`` 列表。

    坏行跳过并计数（记 log）—— scout 产物是上游落盘的 JSONL, 单行损坏
    不该让整批上传失败。
    """
    out: list[tuple[str, ScoutRecord]] = []
    for bucket in buckets:
        filename = BUCKET_FILES.get(bucket)
        if filename is None:
            raise ValueError(f"未知 bucket: {bucket!r} (可选: {sorted(BUCKET_FILES)})")
        path = Path(scout_dir) / filename
        if not path.is_file():
            log.warning("read_scout_records: %s 不存在, 跳过该 bucket", path)
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
            except (json.JSONDecodeError, ValueError):
                log.warning("read_scout_records: %s 有坏行, 已跳过", path)
                continue
            if isinstance(raw, dict) and raw.get("sample_id"):
                out.append((bucket, raw))  # type: ignore[arg-type]
    return out


# ---------------------------------------------------------------------------
# trajectory 主路径:读聚合产物(D14.5) → per-Run 导出
# ---------------------------------------------------------------------------


def _derive_trajectory_bucket(record: TrajectoryRecord) -> str:
    """``TrajectoryRecord`` → bucket 标签(``positive``/``negative``/``quarantine``)。

    派生顺序(决策 D14.5):

    1. ``status`` 不是 ``scored`` → ``quarantine``(``undetermined`` /
       ``not_run`` 都进 quarantine;**桶由 status 一票决定**,不走 score 派生——
       score 派生只看四维到齐/低分/veto,而 not_run 时 score 字段可能仍
       有数,但那不是「判了」而是「没跑通」)
    2. 否则 :func:`derive_overall`(veto 先于低分先于缺判)→
       ``negative`` / ``positive``;都不是(极端 case)→ ``quarantine``。
    """
    status = str(record.get("status", ""))
    if status != "scored":
        return "quarantine"
    overall = derive_overall(record)  # type: ignore[arg-type]
    kind = overall.get("kind")
    if kind == "negative":
        return "negative"
    if kind == "positive":
        return "positive"
    return "quarantine"


def _render_aggregation_log(entries: list[AggregationLogEntry]) -> str:
    """聚合 log → 多行文本(给 ``audit_text`` 复用)。"""
    if not entries:
        return "(无聚合留痕)"
    lines: list[str] = []
    for entry in entries:
        unit = entry.get("unit", "-")
        action = entry.get("action", "?")
        reason = entry.get("reason", "")
        lines.append(f"[{unit}] {action}: {reason}")
    return "\n".join(lines)


def _render_trajectory_audit_text(
    record: TrajectoryRecord, bucket: str
) -> str:
    """per-Run 任务机器立场 + 聚合留痕(标注员一眼看到最差 unit 是谁)。

    与 :func:`render_audit_text` 的差异:多了「参与 unit」+「聚合留痕」两段,
    任务级桶不直接来自单 unit,而是来自最差 unit —— 这两段是给标注员的
    解释链。
    """
    lines: list[str] = []
    if bucket == "negative":
        lines.append("机器判定(任务级): 劣质(任一 unit 低分/veto), 请重点复核。")
    elif bucket == "quarantine":
        lines.append("机器判定(任务级): 无法判定(存在缺判维度), 请人工裁决 合格/劣质/无法判定。")
    else:
        lines.append("机器判定(任务级): 合格(无负向信号)。")

    tags = record.get("tags") or []
    if tags:
        lines.append("机器标签(并集): " + ", ".join(tags))

    units = record.get("unit_outcomes") or []
    if units:
        lines.append(f"参与 unit: {', '.join(units)}")

    log_entries = record.get("aggregation_log") or []
    if log_entries:
        lines.append("── 聚合留痕 ──")
        for entry in log_entries:
            unit = entry.get("unit", "-")
            action = entry.get("action", "?")
            reason = entry.get("reason", "")
            lines.append(f"  [{unit}] {action}: {reason}")

    for score in record.get("scores") or []:
        if score.get("is_veto"):
            reasons = "; ".join(score.get("reasons") or [])
            lines.append(f"{_dimension_text(score['dimension'])}: VETO — {reasons}")
        elif score.get("score") is not None and score["score"] <= 2:
            reasons = "; ".join(score.get("reasons") or [])
            lines.append(f"{_dimension_text(score['dimension'])}: 低分 — {reasons}")
        elif score.get("score") is None:
            reasons = "; ".join(score.get("reasons") or [])
            lines.append(f"{_dimension_text(score['dimension'])}: 缺判 — {reasons or '无理由记录'}")
    return "\n".join(lines)


def read_trajectory_records(
    scout_dir: Path,
) -> list[tuple[str, TrajectoryRecord]]:
    """读 ``trajectory_candidates.jsonl``(D14.5 聚合产物)→ ``(bucket, record)`` 列表。

    bucket 派生见 :func:`_derive_trajectory_bucket`——**不读 raw bucket 文件名**,
    trajectory_candidates.jsonl 是单一文件不分桶(聚合期已经消解)。

    坏行 / 缺主键行跳过并计数(同 :func:`read_scout_records` 的容错纪律)。
    """
    # 延迟 import:scout.aggregate 顶层 import ls_bridge.exporter,反向 import
    # 会触发循环。TRAJECTORY_BUCKET_FILE 是常量,函数级 import 走 sys.modules
    # 缓存,不会重复加载。
    from trajectory_pipeline.evaluation.scout.aggregate import TRAJECTORY_BUCKET_FILE

    path = Path(scout_dir) / TRAJECTORY_BUCKET_FILE
    if not path.is_file():
        log.warning("read_trajectory_records: %s 不存在, 跳过", path)
        return []
    out: list[tuple[str, TrajectoryRecord]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            raw = json.loads(line)
        except (json.JSONDecodeError, ValueError):
            log.warning("read_trajectory_records: %s 有坏行, 已跳过", path)
            continue
        if not isinstance(raw, dict) or not raw.get("trajectory_id"):
            continue
        bucket = _derive_trajectory_bucket(raw)  # type: ignore[arg-type]
        out.append((bucket, raw))  # type: ignore[arg-type]
    return out


# ---------------------------------------------------------------------------
# 渲染: P3 视图 → 标注页可读文本
# ---------------------------------------------------------------------------


def render_messages_text(messages: Any) -> str:
    """messages 视图（纯数组 ``{role, content}``）→ 逐轮文本。"""
    if not isinstance(messages, list):
        return "(messages 视图缺失或形态异常)"
    lines: list[str] = []
    for index, message in enumerate(messages, 1):
        if not isinstance(message, dict):
            continue
        role = str(message.get("role", "?"))
        content = message.get("content") or ""
        lines.append(f"── [{index}] {role} ──\n{content}")
    return "\n".join(lines) if lines else "(空轨迹)"


def _local_iso(moment: datetime) -> str:
    """aware 时间 → 本机时区 ISO 8601（带偏移）。

    ⚠️ LS 页面原样展示这两个时间字符串，不是可被浏览器换算的时间控件：
    用 UTC 会和标注员本地时间差一个时区（UTC+8 下差 8 小时）。
    """
    return moment.astimezone().isoformat(timespec="seconds")


def _read_generated_at(tid: str, root: str | Path | None) -> str:
    """T 视图落盘 mtime → 本地时区 ISO 8601（带偏移）。

    找不到 T 视图（fail-closed 不会走到这里）或 mtime 不可读 → 返空串。
    与 ``uploaded_at`` 配套,标注员在 LS 上看到「这条数据是什么时候跑出来的、
    什么时候推过来的」两个时间点,核对批次边界用。
    """
    try:
        path = task_views_dir(root) / f"{tid}.json"
        mtime = path.stat().st_mtime
    except OSError:
        return ""
    return _local_iso(datetime.fromtimestamp(mtime, tz=timezone.utc))


def _now_iso() -> str:
    """当前本地时间 ISO 8601（带时区偏移），秒级精度。"""
    return _local_iso(datetime.now(tz=timezone.utc))


def _render_openai_tools(tools: Any, used_names: set[str]) -> list[str]:
    """openai 视图的 ``tools`` 段 → 可读的工具备选清单。

    只排版**视图里已经声明的**工具, 不在这里补抄或发明工具——声明本身由
    轨迹合成流程（:mod:`assembler.views` / :mod:`assembler.task_view`）
    从 :mod:`trajectory_pipeline.toolcatalog` 投影产出, 本函数只负责让
    标注员在 LS 页面里看得见它。

    每条给三样标注员核对调用合法性时需要的信息:
    - 工具名与参数槽（``必填`` / ``可选``）;
    - 行为说明（模型是被这段说明引导的）;
    - ``[已调用]`` / ``[未调用]``——按本轨迹的 ``tool_calls`` 反查,
      一眼分清「声明了但没用」与「真的用过」。
    """
    if not isinstance(tools, list) or not tools:
        return []
    lines = [f"── tools（工具备选声明，共 {len(tools)} 条）──"]
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        function = tool.get("function") or {}
        name = str(function.get("name") or "?")
        description = str(function.get("description") or "").strip()
        parameters = function.get("parameters") or {}
        properties = parameters.get("properties") or {}
        required = set(parameters.get("required") or ())
        if isinstance(properties, dict) and properties:
            slots = ", ".join(
                f"{param}: {meta.get('type', 'string') if isinstance(meta, dict) else 'string'}"
                f"（{'必填' if param in required else '可选'}）"
                for param, meta in properties.items()
            )
        else:
            slots = "无参数"
        status = "已调用" if name in used_names else "未调用"
        line = f"• {name}({slots}) [{status}]"
        if description:
            line += f" — {description}"
        lines.append(line)
        if isinstance(properties, dict):
            for param, meta in properties.items():
                desc = meta.get("description") if isinstance(meta, dict) else None
                if desc:
                    lines.append(f"    · {param}: {desc}")
    return lines


def render_openai_text(openai: Any, *, meta: Any = None) -> str:
    """openai 视图（function-calling 形态）→ 逐轮文本。

    **先列 ``tools`` 备选声明, 再列逐轮消息**——训练视图是
    ``{messages, tools}`` 一体, 只渲染 messages 会让标注页看不到模型
    可选的动作空间（历史缺陷: LS 的「OpenAI 视图」只有对话, 没有工具）。

    tool_call 的 ``arguments`` 可能是任意 JSON 串, 原样缩进展示 —— 标注员
    需要核对的就是参数本身。

    兼容两种视图形态:
    - **dict** ``{sample_id, messages, tools}`` —— 生产 P3 实存形态
      （:func:`assembler.views.build_views` 写盘形态）。
      ⚠️ **2026-10-19 增量六十一发现**:本函数历史上只接受 ``list``,
      与 P3 实际写盘形态脱节,生产推到 LS 后 ``openai_text`` 全是占位文案
      ``"(openai 视图缺失或形态异常)"``。本次补兼容并加契约测试盯住。
    - **list** —— 旧测试 fixture 形态（保留兼容; 没有 tools 段可渲染）。

    Args:
        openai: dict（含 messages / tools 键）或 list[message]。
        meta: 任务视图的来源映射，用于标注编排器实际执行的操作。
    """
    # 解包:dict 形态 → 取出 messages list 与 tools 段
    tools: Any = None
    if isinstance(openai, dict) and openai.get("previous_sessions"):
        segments = [*openai["previous_sessions"], {k: openai[k] for k in ("tools", "messages")}]
        return "\n\n".join(f"══ 独立会话 {i} ══\n{render_openai_text(session, meta=meta)}"
                           for i, session in enumerate(segments, 1))
    if isinstance(openai, dict):
        tools = openai.get("tools")
        openai = openai.get("messages")
    if not isinstance(openai, list):
        return "(openai 视图缺失或形态异常)"
    sources = meta.get("search_projection") if isinstance(meta, Mapping) else None
    orchestrator_calls = {
        cid for source in (sources or {}).values() for cid, call in source["calls"].items()
        if call["actor"] == "orchestrator"
    }
    # 本轨迹真实调用过的工具名——给 tools 段标注 [已调用] / [未调用]。
    used_names: set[str] = set()
    for message in openai:
        if not isinstance(message, dict):
            continue
        for call in message.get("tool_calls") or []:
            if isinstance(call, dict):
                function = call.get("function") or {}
                used_names.add(str(function.get("name") or ""))
    lines: list[str] = _render_openai_tools(tools, used_names)
    for message in openai:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role", "?"))
        if message.get("content"):
            lines.append(f"── {role} ──\n{message['content']}")
        for call in message.get("tool_calls") or []:
            if not isinstance(call, dict):
                continue
            function = call.get("function") or {}
            actor = "编排器" if str(call.get("id")) in orchestrator_calls else role
            lines.append(
                f"── {actor} → tool_call ──\n{function.get('name', '?')}"
                f"({function.get('arguments', '')})"
            )
    return "\n".join(lines) if lines else "(空)"


def render_meta_text(meta: Any) -> str:
    """meta 视图 → ``key: value`` 行。复杂值 JSON 序列化。"""
    if not isinstance(meta, dict):
        return "(meta 视图缺失或形态异常)"
    lines: list[str] = []
    for key in sorted(meta):
        value = meta[key]
        if isinstance(value, (dict, list)):
            value = json.dumps(value, ensure_ascii=False)
        lines.append(f"{key}: {value}")
    return "\n".join(lines) if lines else "(空 meta)"


def render_audit_text(record: ScoutRecord, bucket: str = "positive") -> str:
    """劣质/缺判标记: tags + 各维 veto / 低分 / 缺判理由。

    三态各自的开场行让标注员第一眼知道机器立场:
    * negative —— 失败维度与理由, 重点复核
    * quarantine —— 缺判维度与原因, 人工裁决"合格/劣质/无法判定"
    * positive —— 无负向信号
    """
    lines: list[str] = []
    if bucket == "negative":
        lines.append("机器判定: 劣质(存在低分/veto 维度), 请重点复核。")
    elif bucket == "quarantine":
        lines.append("机器判定: 无法判定(存在缺判维度), 请人工裁决 合格/劣质/无法判定。")
    else:
        lines.append("机器判定: 合格(无负向信号)。")
    tags = record.get("tags") or []
    if tags:
        lines.append("机器标签: " + ", ".join(tags))
    for score in record.get("scores") or []:
        if score.get("is_veto"):
            reasons = "; ".join(score.get("reasons") or [])
            lines.append(f"{_dimension_text(score['dimension'])}: VETO — {reasons}")
        elif score.get("score") is not None and score["score"] <= 2:
            reasons = "; ".join(score.get("reasons") or [])
            lines.append(f"{_dimension_text(score['dimension'])}: 低分 — {reasons}")
        elif score.get("score") is None:
            reasons = "; ".join(score.get("reasons") or [])
            lines.append(f"{_dimension_text(score['dimension'])}: 缺判 — {reasons or '无理由记录'}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# task / prediction 构建
# ---------------------------------------------------------------------------


def build_task_data(
    record: ScoutRecord,
    bucket: str,
    views: Mapping[str, Any],
    *,
    generated_at: str = "",
    uploaded_at: str = "",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """ScoutRecord + P3 视图 → ``(task.data, scorecard)``。

    ``data`` 放**标注页要展示的东西**：轨迹只留 ``openai_text``
    （P3 function-calling 训练视图，含 tools 备选声明与结构化 tool_calls
    —— 是 messages 段的**超集**），加判定元数据与时间戳。
    **不放原始视图副本**（``*_view_raw``）—— 本地 P3/T 视图是真源，
    LS 端存一份原始 JSON 会让每条 task 的载荷与页面 DOM 翻倍。
    凭据扫描读**源**（见 :func:`_scan_source`），与落库形态解耦。

    **不放 inner_id** —— LS 1.23 对字符串 inner_id 不去重,
    台账才是唯一防线。

    ``generated_at`` / ``uploaded_at``（2026-10-19 增量六十一补）—— 两个
    时间点都给标注员,核对批次边界用:前者是 P3 视图落盘时间(数据生成),
    后者是当前 push 触发瞬间(导入 LS)。``generated_at`` 缺时返空串,
    不回退到 ``uploaded_at`` —— fail-closed 暴露问题,不混。
    """
    scorecard = build_scorecard(record, classify_kind=bucket)
    tags = record.get("tags") or []
    data = {
        "sample_id": record["sample_id"],
        "task_id": record["task_id"],
        "run_id": record.get("run_id", ""),
        "status": bucket,
        "tags": list(tags),
        "tags_text": ", ".join(tags) if tags else "无",
        "audit_text": render_audit_text(record, bucket),
        "scorecard_text": render_scorecard_text(scorecard),
        "risk_hints_text": render_risk_hints(scorecard),
        # 轨迹只展示 openai 视图（超集，含 tools）—— 见 export_trajectory_one 的注释
        "openai_text": render_openai_text(views.get("openai"), meta=views.get("meta")),
        "meta_text": render_meta_text(views.get("meta")),
        # ``messages_view`` 控件的占位值（恒空）—— 控件名须留，理由同 export_trajectory_one
        "messages_view_text": "",
        "generated_at": generated_at,
        "uploaded_at": uploaded_at,
    }
    return data, scorecard


def build_task(data: dict[str, Any]) -> dict[str, Any]:
    """task.data → LS import payload。刻意不带 ``inner_id``（见模块 docstring）。"""
    return {"data": data}


def build_prediction(
    data: dict[str, Any], scorecard: dict[str, Any] | None
) -> dict[str, Any] | None:
    """scorecard.v2 → ML 预标注 —— **只填风险提示, 绝不填 overall_decision**。

    ⚠️ ``result`` 必须是 ``[{from_name, to_name, type, value}]`` region 列表,
    且 ``from_name`` 必须是 label_config 里**真实存在**的控件名。违反时
    LS 一声不吭: ``POST .../import/predictions`` 照样回 ``201 {"created": 0}``。
    ``task`` 在这里是 ``sample_id`` 占位, :func:`push_batch` 推送前替换成
    LS 数字 id。
    """
    if scorecard is None or not scorecard.get("enabled"):
        return None
    overall = scorecard.get("overall") or {}
    return {
        "task": data["sample_id"],
        "result": [
            {
                "from_name": RISK_HINTS_CONTROL,
                "to_name": TASK_ANCHOR_CONTROL,
                "type": "textarea",
                "value": {"text": render_risk_hints(scorecard).splitlines()},
            }
        ],
        "model_version": f"scorecard/{scorecard.get('schema_version', 'scorecard.v2')}",
        "score": CONFIDENCE_TO_SCORE.get(str(overall.get("confidence")), 0.5),
    }


# ---------------------------------------------------------------------------
# 批量导出
# ---------------------------------------------------------------------------


class ProjectionMismatch(RuntimeError):
    """T 视图的 ``messages`` 与 ``openai.messages`` 讲的不是同一个故事。

    O-5 / 方案 23 R5-2：两段都发，且**必须一致**——同一动作序列 / 同一
    观察内容 / 同一收尾，差异只允许形态。渲染侧已在落盘前拦一道
    （``task_view.build_task_view``）；导出侧再拦一道，是因为 T 视图可能
    来自旧批次或人手改动，而「LS 上看到的」与「训练侧喂的」分叉时报表
    上看不出异常。

    **不并入「T 视图缺失」**：两者处置都是跳过，但根因不同（缺件 vs
    内容分叉），跳过原因必须能分开读。
    """


@dataclass
class ExportPlan:
    """一次批量推送的计划 + 逐条结果。不含任何凭据。"""

    tasks: list[dict[str, Any]] = field(default_factory=list)
    predictions: list[dict[str, Any]] = field(default_factory=list)
    skipped: list[tuple[str, str]] = field(default_factory=list)  # (sample_id, reason)
    rejected: list[tuple[str, list[ScanHit]]] = field(default_factory=list)

    @property
    def count(self) -> int:
        return len(self.tasks)

    def summary(self) -> str:
        return (
            f"待推送 {len(self.tasks)} 条 / 预标注 {len(self.predictions)} 条 / "
            f"跳过 {len(self.skipped)} 条 / 拒推 {len(self.rejected)} 条"
        )


def export_one(
    record: ScoutRecord,
    bucket: str,
    *,
    views_root: str | Path | None = None,
    scorecard_enabled: bool = True,
    scan_settings: Any = None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, list[ScanHit]]:
    """单条 ScoutRecord → ``(task, prediction, scan_hits)``。

    视图缺失返回 ``(None, None, [])`` 的情况由调用方
    :func:`export_batch` 记 skipped —— 本函数只管"视图在手上"之后的链路,
    分工与 v1 ``export_one`` 一致（扫描命中返回 ``(None, None, hits)``,
    由调用方决定 fail-closed 记录方式）。
    """
    from trajectory_pipeline.evaluation.ls_bridge.settings import CredentialScanSettings

    sample_id = str(record.get("sample_id") or "")
    views = read_views(sample_id, root=views_root)
    if views is None:
        return None, None, []

    # generated_at: P3 视图文件 mtime（任一视图即可,三视图一起落的）。
    # 缺 P3 视图时 read_views 已 fail-closed,走不到这里 —— 兜底空串。
    generated_at = ""
    try:
        from trajectory_pipeline.storage import views_dir
        p3_path = views_dir(views_root) / f"{sample_id}_openai.json"
        generated_at = _local_iso(
            datetime.fromtimestamp(p3_path.stat().st_mtime, tz=timezone.utc)
        )
    except OSError:
        pass

    data, scorecard = build_task_data(
        record, bucket, views,
        generated_at=generated_at,
        uploaded_at=_now_iso(),
    )
    if not scorecard_enabled:
        scorecard = {**scorecard, "enabled": False}

    scan = scan_settings if scan_settings is not None else CredentialScanSettings()
    # ⚠️ 扫描**读源**（原始视图），不读 task.data —— 见 _scan_source 的注释
    hits = scan_views(_scan_source(views), _SCAN_VIEW_KEYS, scan)
    if hits:
        return None, None, hits

    return build_task(data), build_prediction(data, scorecard), []


class _TrainingIndex:
    def __init__(self):
        self.rows = None

    def samples(self, folder, tid, meta):
        if self.rows is None:
            rows = {}
            try:
                for node, sample in training_rows(folder):
                    ctx = node["meta"]["execution"]
                    rows.setdefault(ctx["task_trajectory_id"], []).append(
                        (node["trajectory_id"], ctx["task_id"], ctx["run_id"], sample)
                    )
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise ProjectionMismatch(f"native/training.jsonl 校验失败: {exc}") from exc
            self.rows = rows
        selected = self.rows.get(tid)
        if not selected or any(
            uid not in meta["nodes"] or task != meta["task_id"] or run != meta["run_id"]
            for uid, task, run, _ in selected
        ):
            raise ProjectionMismatch(f"{tid} 缺少匹配的 native/training.jsonl 样本")
        return [sample for _, _, _, sample in selected]


def export_trajectory_one(
    record: TrajectoryRecord,
    bucket: str,
    *,
    task_views_root: str | Path | None = None,
    training_index: _TrainingIndex | None = None,
    scorecard_enabled: bool = True,
    scan_settings: Any = None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, list[ScanHit]]:
    """单条 :class:`TrajectoryRecord` → ``(task, prediction, scan_hits)``。

    读 **T 视图**(:func:`read_task_view`)拿 messages/openai/meta,不是
    P3 单 unit 视图。T 视图缺失返回 ``(None, None, [])`` —— 主路径
    fail-closed,「T 没落」时整条不推半份(决策 D14.3)。

    两段投影不一致时抛 :class:`ProjectionMismatch`(方案 23 R5-2 / O-5)——
    不返回 ``None``:缺件与内容分叉的根因不同,跳过原因必须能分开读。
    调用方 :func:`export_batch` 捕获后记 skipped。

    评分卡构造走 :func:`build_scorecard`:把 ``trajectory_id`` 当
    ``sample_id`` 喂进去,其他字段一一对得上 —— 不重写一份。

    ``data`` 里多出两个 per-Run 专用字段:
    * ``unit_outcomes`` —— 各 unit sample_id,给标注员跳查
    * ``aggregation_log_text`` —— min/veto/缺 unit 决策留痕,人工复查
      聚合口径
    """
    from trajectory_pipeline.evaluation.ls_bridge.settings import CredentialScanSettings

    tid = str(record["trajectory_id"])
    views = read_task_view(tid, root=task_views_root)
    if views is None:
        return None, None, []

    # R5-2 / O-5：两段投影必须一致。不一致即失败——不推半份，也不猜
    # 哪一段是「对的」。形状与 render_openai_text 同款兼容：dict 取
    # messages，list 视为消息数组；两边都不是数组就按空段比，由
    # projection_problems 报「动作数不一致」。
    plain = views.get("messages")
    openai = views.get("openai")
    openai_messages = (
        openai.get("messages") if isinstance(openai, Mapping) else openai
    )
    expanded = views.get("schema_version") == SEARCH_VIEW
    retrieval = expanded or views.get("schema_version") == "task-view.v3"
    problems = projection_problems(
        plain if isinstance(plain, list) else [],
        openai_messages if isinstance(openai_messages, list) else [],
        native_ids=retrieval,
    )
    if retrieval:
        try:
            meta = views["meta"]
            previous = openai.get("previous_sessions", [])
            if [s["session_id"] for s in previous] != meta["retrieval"]["sessions"][:-1]:
                problems.append("前序会话次序不一致")
            uid = meta["retrieval"]["sessions"][-1]
            sources = meta["search_projection"] if expanded else {}
            if expanded:
                if set(sources) != set(meta["retrieval"]["sessions"]) or retrieval_plain(openai_messages) != plain:
                    raise ValueError("Search replay differs from task view")
            final = dict(session_id=uid, inputs=meta["inputs"], tools=openai["tools"],
                         messages=openai_messages, status=sources[uid]["status"] if expanded else "completed")
            for session in [*previous, final]:
                blocked = set()
                if expanded:
                    source = sources[session["session_id"]]
                    session = restore_search_session(session, source)
                    blocked = set(source["blocked"])
                if session["status"] == "completed" or session["session_id"] == uid:
                    session_steps(session["messages"], session["tools"], session["inputs"], blocked=blocked)
            if openai_messages[-1]["content"] != meta["retrieval"]["answer"]:
                problems.append("整轮答复与归档不一致")
        except (TypeError, KeyError, ValueError, IndexError, AttributeError) as exc:
            raise ProjectionMismatch("原生对话校验失败") from exc
    # 旧档可能没有 tools 段；有则按声明核对真实调用（Q-A1）。
    tools = openai.get("tools") if isinstance(openai, Mapping) else None
    if isinstance(tools, list):
        problems += tool_declaration_problems(
            tools,
            openai_messages if isinstance(openai_messages, list) else [],
        )
    if problems:
        raise ProjectionMismatch("；".join(problems[:5]))

    # 构造 ScoutRecord-shape 喂 build_scorecard:trajectory_id 当 sample_id。
    pseudo_scout: ScoutRecord = {
        "sample_id": tid,
        "task_id": str(record["task_id"]),
        "run_id": str(record["run_id"]),
        "status": record["status"],  # type: ignore[typeddict-item]
        "scores": record["scores"],
        "tags": record["tags"],  # type: ignore[typeddict-item]
        "evidence_supplement": record.get("evidence_supplement") or {},
    }
    scorecard = build_scorecard(pseudo_scout, classify_kind=bucket)
    if not scorecard_enabled:
        scorecard = {**scorecard, "enabled": False}

    samples = []
    if retrieval or views.get("schema_version") == "task-view.v2":
        folder = task_views_dir(task_views_root).parent / "native"
        samples = (training_index or _TrainingIndex()).samples(folder, tid, views["meta"])
        openai_text = "\n\n".join(
            json.dumps(sample, ensure_ascii=False, indent=2, allow_nan=False)
            for sample in samples
        )
    else:
        openai_text = render_openai_text(openai, meta=views.get("meta"))

    tags = list(record.get("tags") or [])
    data: dict[str, Any] = {
        "sample_id": tid,
        "task_id": pseudo_scout["task_id"],
        "run_id": pseudo_scout["run_id"],
        "status": bucket,
        "tags": tags,
        "tags_text": ", ".join(tags) if tags else "无",
        "audit_text": _render_trajectory_audit_text(record, bucket),
        "scorecard_text": ("仅评估入选站点，整轮结论见审计记录。\n" if retrieval else "")
                          + render_scorecard_text(scorecard),
        "risk_hints_text": render_risk_hints(scorecard),
        "openai_text": openai_text,
        "meta_text": render_meta_text(views.get("meta")),
        # ``messages_view`` 控件的**占位值**（恒为空串）。
        # ⚠️ 控件名必须留着：LS 端已有人工标注（task 91）里存着
        # ``from_name=messages_view`` 的 region —— 删控件会让那条 region
        # 成孤儿（服务端不校验 from_name ⇒ 不报错，但可能在下次编辑
        # 提交时被丢掉）。控件在、值为空 ⇒ region 不孤儿，
        # 而标注员的修正稿仍留在 annotation 里。
        "messages_view_text": "",
        # per-Run 专用字段(标注员跳查 + 复查聚合口径)
        "unit_outcomes": list(record.get("unit_outcomes") or []),
        "aggregation_log_text": _render_aggregation_log(
            list(record.get("aggregation_log") or [])
        ),
        # 时间戳(2026-10-19 增量六十一补):T 视图落盘时间 = 数据生成;
        # 推 LS 瞬间 = 上传。两者都从产物时间派生,不是 LLM 编。
        "generated_at": _read_generated_at(tid, task_views_root),
        "uploaded_at": _now_iso(),
    }

    scan = scan_settings if scan_settings is not None else CredentialScanSettings()
    # ⚠️ 扫描**读源**（原始视图），不读 task.data —— 见 _scan_source 的注释
    hits = scan_views(_scan_source(views), _SCAN_VIEW_KEYS, scan)
    if samples:
        hits.extend(scan_views({"openai_view_raw": samples}, ("openai_view_raw",), scan))
    if hits:
        return None, None, hits

    return build_task(data), build_prediction(data, scorecard), []


def export_batch(
    scout_dir: Path,
    *,
    settings: LSSettings | None = None,
    buckets: Iterable[str] | None = None,
    views_root: str | Path | None = None,
    task_views_root: str | Path | None = None,
    limit: int | None = None,
    legacy_unit_trajectory: bool = False,
) -> ExportPlan:
    """scout 目录 → 逐条导出 → 凭据扫描 → 汇总成 :class:`ExportPlan`。

    路径(决策 D14.5):

    * **trajectory 主路径** (``legacy_unit_trajectory=False``, 默认):
      读 ``trajectory_candidates.jsonl``(per-Run 聚合产物)→ 读 T 视图
      → 上传。LS 标注员看完整任务,不是单 unit。
    * **per-unit 旧路径** (``legacy_unit_trajectory=True``, 过渡期):
      读 scout 三件套 + P3 视图,行为与 Phase 3 之前一致。**默认不开启**,
      显式传旗标才走 —— 见 :func:`_export_batch_legacy_unit`。

    过滤只有两道(两路径共用):视图缺失 / 两段投影不一致(skip, fail-closed
    不推半份数据)→ 凭据扫描(reject, fail-closed 留痕)。v1 的 tier / min_score /
    skip_task_ids 过滤不迁移 —— scout 已分流, 上传侧不再二次审判。
    """
    settings = settings or LSSettings()
    plan = ExportPlan()

    if legacy_unit_trajectory:
        return _export_batch_legacy_unit(
            scout_dir, settings=settings, buckets=("positive", "negative") if buckets is None else buckets,
            views_root=views_root, limit=limit,
        )

    # ── trajectory 主路径 ──
    records = read_trajectory_records(Path(scout_dir))
    if buckets is not None:
        selected = frozenset(buckets)
        records = [(bucket, row) for bucket, row in records if bucket in selected]
    if limit is not None:
        records = records[: max(0, int(limit))]

    training_index = _TrainingIndex()
    for bucket, record in records:
        tid = str(record.get("trajectory_id", ""))
        # ⚠️ **H-36：归因「LLM 没答」的缺判不进上传计划**——
        # 那不是素材缺判，是裁判后端没答。推上去只会往人工队列里塞一批
        # 看上去「素材差」的假缺判（2026-11-11：578 条）。
        if llm_unanswered(record):
            plan.skipped.append(
                (tid, "裁判后端没答 ⇒ 本批判分不可信，不进人工队列"),
            )
            log.warning(
                "export_batch(trajectory): %s 因裁判后端没答被跳过", tid,
            )
            continue
        try:
            task, prediction, hits = export_trajectory_one(
                record,
                bucket,
                task_views_root=task_views_root,
                training_index=training_index,
                scorecard_enabled=settings.scorecard.enabled,
                scan_settings=settings.credential_scan,
            )
        except ProjectionMismatch as exc:
            plan.skipped.append((tid, f"两段投影不一致: {exc}"))
            log.error(
                "export_batch(trajectory): %s 两段投影不一致, 跳过 (%s)", tid, exc
            )
            continue
        if task is None and hits:
            plan.rejected.append((tid, hits))
            log.error(
                "export_batch(trajectory): %s 命中凭据扫描, 拒推 (%s)",
                tid,
                "; ".join(h.describe() for h in hits),
            )
            continue
        if task is None:
            plan.skipped.append((tid, "T 视图缺失或不可读"))
            continue
        plan.tasks.append(task)
        if prediction is not None:
            plan.predictions.append(prediction)
    return plan


def _export_batch_legacy_unit(
    scout_dir: Path,
    *,
    settings: LSSettings,
    buckets: Iterable[str],
    views_root: str | Path | None,
    limit: int | None,
) -> ExportPlan:
    """per-unit 旧路径(``--legacy-unit-trajectory`` 旗标)。

    行为与 Phase 3 之前一致:读 scout 三件套 + P3 视图,逐 unit 上传。
    过渡期(3 周)结束后移除。打印 deprecation banner,提醒上游
    ``ls_bridge.cli._cmd_upload``。
    """
    log.warning(
        "DEPRECATED: --legacy-unit-trajectory 走 per-unit P3 路径, "
        "该旗标计划 3 周后移除(决策 D14.5)"
    )
    plan = ExportPlan()
    records = read_scout_records(Path(scout_dir), buckets)
    if limit is not None:
        records = records[: max(0, int(limit))]

    for bucket, record in records:
        sample_id = str(record.get("sample_id", ""))
        # ⚠️ H-36：同 trajectory 主路径——「后端没答」的缺判不进人工队列。
        if llm_unanswered(record):
            plan.skipped.append(
                (sample_id, "裁判后端没答 ⇒ 本批判分不可信，不进人工队列"),
            )
            continue
        task, prediction, hits = export_one(
            record,
            bucket,
            views_root=views_root,
            scorecard_enabled=settings.scorecard.enabled,
            scan_settings=settings.credential_scan,
        )
        if task is None and hits:
            plan.rejected.append((sample_id, hits))
            log.error(
                "_export_batch_legacy_unit: %s 命中凭据扫描, 拒推 (%s)",
                sample_id,
                "; ".join(h.describe() for h in hits),
            )
            continue
        if task is None:
            plan.skipped.append((sample_id, "P3 视图缺失或不可读"))
            continue
        plan.tasks.append(task)
        if prediction is not None:
            plan.predictions.append(prediction)
    return plan


# ---------------------------------------------------------------------------
# 推送
# ---------------------------------------------------------------------------


def push_batch(
    plan: ExportPlan,
    *,
    settings: LSSettings,
    project_id: int,
    client: Any | None = None,
    index: Any | None = None,
    on_progress: Any | None = None,
) -> dict[str, Any]:
    """按 ``upload.batch_size`` 分批推送。``plan`` 为空时直接返回。

    Args:
        index: :class:`~trajectory_pipeline.evaluation.ls_bridge.push_index.PushIndex`,
            记录 ``sample_id → LS task id``。**不传就退化成不判重**（推重复）,
            所以生产路径必须传。

    去重说明: LS 1.23 **既不认字符串 inner_id、也不按 inner_id 去重**,
    所以判重只能靠本地台账。推完一批回头捞 LS 刚建的那批 id 存进台账 ——
    同一份数据同时供判重和预标注使用。
    """
    from trajectory_pipeline.evaluation.ls_bridge.client import build_client
    from trajectory_pipeline.evaluation.ls_bridge.push_index import PushIndex

    if not plan.tasks:
        return {
            "tasks_pushed": 0,
            "predictions_pushed": 0,
            "batches": 0,
            "skipped_duplicate": 0,
        }

    if client is None:
        client = build_client(settings)
    if index is None:
        index = PushIndex.load(PushIndex.default_path(project_id))

    size = max(1, settings.upload.batch_size)
    tasks_pushed = 0
    predictions_pushed = 0
    batches = 0
    skipped_duplicate = 0
    # predictions 按 sample_id 对齐到 task 批次 —— LS 要求 task 已存在。
    pred_by_sample = {p["task"]: p for p in plan.predictions}

    # 判重: 台账里有的一律不再推。LS 侧那份被删干净时台账会过期,
    # 但**宁可不推也不推重复** —— 重复样本会污染标注统计。
    fresh: list[dict[str, Any]] = []
    for task in plan.tasks:
        sample_id = str((task.get("data") or {}).get("sample_id") or "")
        if sample_id and index.has(sample_id):
            skipped_duplicate += 1
            continue
        fresh.append(task)
    if skipped_duplicate:
        log.info(
            "push_batch: %d 条已推过, 本次跳过 (LS 端不按 sample_id 去重)",
            skipped_duplicate,
        )

    for start in range(0, len(fresh), size):
        batch = fresh[start : start + size]
        tasks_pushed += client.import_tasks(project_id, batch)

        # 解析这批刚建出来的 LS task id。import 的返回体只有计数不带 id。
        pairs: list[tuple[str, int]] = []
        try:
            recent = client.list_recent_tasks(project_id, limit=len(batch))
        except Exception as exc:  # noqa: BLE001 - 预标注不该拖垮 task 推送
            log.warning("push_batch: 取不回刚推送的 task id, 预标注将跳过: %s", exc)
            recent = []
        id_by_sample = {
            str((item.get("data") or {}).get("sample_id") or ""): item.get("id")
            for item in recent
        }
        for task in batch:
            sample_id = str((task.get("data") or {}).get("sample_id") or "")
            ls_task_id = id_by_sample.get(sample_id)
            if isinstance(ls_task_id, int):
                pairs.append((sample_id, ls_task_id))
        if pairs:
            index.record_many(
                pairs,
                task_refs={
                    str((t.get("data") or {}).get("sample_id") or ""): str(
                        (t.get("data") or {}).get("task_id") or ""
                    )
                    for t in batch
                },
            )

        preds = []
        for sample_id, ls_task_id in pairs:
            pred = pred_by_sample.get(sample_id)
            if pred is not None:
                preds.append({**pred, "task": ls_task_id})
        if preds:
            predictions_pushed += client.import_predictions(project_id, preds)
        batches += 1
        if on_progress:
            on_progress(min(start + size, len(fresh)), len(fresh))

    return {
        "tasks_pushed": tasks_pushed,
        "predictions_pushed": predictions_pushed,
        "batches": batches,
        "skipped_duplicate": skipped_duplicate,
    }


__all__ = [
    "BUCKET_FILES",
    "RISK_HINTS_CONTROL",
    "TASK_ANCHOR_CONTROL",
    "ExportPlan",
    "ProjectionMismatch",
    "read_scout_records",
    "read_trajectory_records",
    "render_messages_text",
    "render_openai_text",
    "render_meta_text",
    "render_audit_text",
    "build_task_data",
    "build_task",
    "build_prediction",
    "export_one",
    "export_trajectory_one",
    "export_batch",
    "push_batch",
]
