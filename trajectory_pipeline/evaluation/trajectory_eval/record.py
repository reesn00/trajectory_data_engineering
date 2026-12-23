"""输入契约：`TrajectoryRecord` —— 一条外部（OpenAI 格式）模型轨迹。

设计方案：``docs/设计方案/14-模型轨迹评估数据契约与双轨映射.md`` §1.1 / §1.2。

读这份数据的三条纪律
--------------------
1. **缺失不等于空值。** 缺 ``task_id`` 与 ``task_id=""`` 在「能不能配上金标」
   上同效，但在报告上必须分得开——前者是「这份轨迹没带身份」，后者是
   「带了空身份」。所以校验结果里逐条记 :class:`Finding`，不把缺失折成
   默认值后假装一切都好。
2. **结构错误是 ``invalid``，缺观察不是。** 消息配对不上 ⇒ 整条轨迹不可评
   （``fatal``）；某一步没有观察 ⇒ 那一步的评分项按 G-9 记「未核」，
   继续评。把后者也判成 ``invalid``，等于把采集缺件读成轨迹缺陷。
3. **不猜。** 未知 ``driver`` 直接判 ``fatal``：工具面由 ``driver`` 一站式
   折算（``toolcatalog.surface_of_driver``），认不出的写法会让动作面
   整体错位，而错位的报表与正常报表长得一样。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from trajectory_pipeline import toolcatalog

#: 当前契约版本。不匹配 ⇒ ``invalid``（不做隐式升级）。
SCHEMA_VERSION = 1

#: 允许的消息角色。
ROLES: tuple[str, ...] = ("system", "user", "assistant", "tool")


@dataclass(frozen=True, slots=True)
class Finding:
    """一条校验结论。

    ``fatal=True`` 表示**整条轨迹不可评**（落 ``invalid``）；``False`` 表示
    「这一条事实缺席，相关评分项会落 ``untestable`` / ``scored_unverified``」。
    """

    code: str
    detail: str = ""
    fatal: bool = True

    def to_json(self) -> dict[str, Any]:
        return {"code": self.code, "detail": self.detail, "fatal": self.fatal}


@dataclass(frozen=True, slots=True)
class ValidationResult:
    """一条轨迹的结构校验结果。"""

    findings: tuple[Finding, ...] = ()

    @property
    def fatal(self) -> tuple[Finding, ...]:
        return tuple(f for f in self.findings if f.fatal)

    @property
    def warnings(self) -> tuple[Finding, ...]:
        return tuple(f for f in self.findings if not f.fatal)

    @property
    def ok(self) -> bool:
        return not self.fatal

    def codes(self) -> tuple[str, ...]:
        return tuple(f.code for f in self.findings)

    def to_json(self) -> dict[str, Any]:
        return {
            "findings": [f.to_json() for f in self.findings],
            "fatal": bool(self.fatal),
        }


@dataclass(frozen=True, slots=True)
class TrajectoryRecord:
    """一条轨迹 = 一个任务的一次模型运行（一个 run）。"""

    schema_version: int = SCHEMA_VERSION
    trajectory_id: str = ""
    task_id: str = ""
    title: str = ""
    created_at: str = ""
    driver: str = ""
    tool_surface: str = ""
    messages: tuple[Mapping[str, Any], ...] = ()
    tools: tuple[Mapping[str, Any], ...] = ()
    meta: Mapping[str, Any] = field(default_factory=dict)
    # 解析阶段丢掉的东西必须留证：静默过滤会让分母变小而看不出来。
    parse_findings: tuple[Finding, ...] = ()
    # 交付文本只用于评分。to_json 保留执行原件，避免合成说明冒充当时的模型输入。
    training_sample: Mapping[str, Any] | None = None

    # ── 派生 ──────────────────────────────────────────────────────

    def resolve_surface(self) -> tuple[str, tuple[Finding, ...]]:
        """折算工具面。**冲突或认不出就报 fatal，不回落默认面。**

        记录里可能同时给 ``driver`` 与 ``tool_surface``：两者都在时必须
        一致——不一致的存档在报告上与正常存档同形，但动作面整体错位。
        """
        driver = str(self.driver or "").strip()
        declared = str(self.tool_surface or "").strip()
        findings: list[Finding] = []
        derived = ""
        if driver:
            try:
                derived = toolcatalog.surface_of_driver(driver)
            except ValueError as exc:
                findings.append(Finding("driver_unknown", str(exc)))
        if not driver and not declared:
            findings.append(Finding(
                "driver_surface_absent", "driver 与 tool_surface 都为空"))
            return "", tuple(findings)
        if driver and declared and derived and declared != derived:
            findings.append(Finding(
                "driver_surface_conflict",
                f"driver={driver!r} 折算到 {derived!r}，"
                f"但 tool_surface 写的是 {declared!r}",
            ))
            return "", tuple(findings)
        return (declared or derived), tuple(findings)

    @property
    def surface(self) -> str:
        """工具面（冲突/认不出时为空串，见 :meth:`resolve_surface`）。"""
        return self.resolve_surface()[0]

    def declared_tool_names(self) -> tuple[str, ...]:
        """``tools[]`` 里声明过的工具名。"""
        return tuple(n for n in (_tool_name(t) for t in self.tools) if n)

    def to_json(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "trajectory_id": self.trajectory_id,
            "task_id": self.task_id,
            "title": self.title,
            "created_at": self.created_at,
            "driver": self.driver,
            "tool_surface": self.tool_surface,
            "messages": [dict(m) for m in self.messages],
            "tools": [dict(t) for t in self.tools],
            "meta": dict(self.meta),
        }


def _tool_name(tool: Any) -> str:
    """OpenAI function 声明的名字（两种常见形状都读）。"""
    if not isinstance(tool, Mapping):
        return ""
    fn = tool.get("function")
    if isinstance(fn, Mapping):
        return str(fn.get("name") or "").strip()
    return str(tool.get("name") or "").strip()


def _as_mappings(raw: Any) -> tuple[Mapping[str, Any], ...]:
    if not isinstance(raw, (list, tuple)):
        return ()
    return tuple(m for m in raw if isinstance(m, Mapping))


def _drop_findings(raw: Any, *, field_name: str) -> tuple[Finding, ...]:
    """非对象元素被过滤时留一条 fatal 证据（不许静默丢消息/工具声明）。"""
    if not isinstance(raw, (list, tuple)):
        return ()
    dropped = [
        index for index, item in enumerate(raw)
        if not isinstance(item, Mapping)
    ]
    if not dropped:
        return ()
    return (Finding(
        f"{field_name}_not_mapping",
        f"{field_name}[{dropped[0]}] 起有 {len(dropped)} 个元素不是对象"
        f"（下标 {dropped}）——已跳过，但这条轨迹不能按完整数据评分",
    ),)


def parse_record(raw: Mapping[str, Any] | None) -> TrajectoryRecord:
    """外部 JSON → :class:`TrajectoryRecord`。**不抛**，缺字段按空值保留。

    非对象元素会被过滤（下游按 Mapping 读），但**必须**在
    ``parse_findings`` 留证：静默丢元素会让消息序列「看起来合法」。
    """
    raw = raw if isinstance(raw, Mapping) else {}
    version = raw.get("schema_version", SCHEMA_VERSION)
    try:
        version_int = int(version)
    except (TypeError, ValueError):
        version_int = -1
    meta = raw.get("meta")
    return TrajectoryRecord(
        schema_version=version_int,
        trajectory_id=str(raw.get("trajectory_id") or ""),
        task_id=str(raw.get("task_id") or ""),
        title=str(raw.get("title") or ""),
        created_at=str(raw.get("created_at") or ""),
        driver=str(raw.get("driver") or ""),
        tool_surface=str(raw.get("tool_surface") or ""),
        messages=_as_mappings(raw.get("messages")),
        tools=_as_mappings(raw.get("tools")),
        meta=dict(meta) if isinstance(meta, Mapping) else {},
        parse_findings=(
            _drop_findings(raw.get("messages"), field_name="message")
            + _drop_findings(raw.get("tools"), field_name="tool")
        ),
    )


def validate_record(record: TrajectoryRecord) -> ValidationResult:
    """结构校验。``fatal`` 的判据见设计方案 §1.1 / §1.2。"""
    findings: list[Finding] = list(record.parse_findings)

    if record.schema_version != SCHEMA_VERSION:
        findings.append(Finding(
            "schema_version_unsupported",
            f"schema_version={record.schema_version!r}，当前契约是 "
            f"{SCHEMA_VERSION}——不做隐式升级",
        ))
    if not record.trajectory_id.strip():
        findings.append(Finding("trajectory_id_absent", "trajectory_id 为空"))
    if not record.task_id.strip():
        # 非致命：轨迹本身可评，只是配不上金标（相关项落 untestable）。
        findings.append(Finding(
            "task_id_absent", "task_id 为空——金标不可匹配", fatal=False))
    if not record.title.strip():
        findings.append(Finding(
            "title_absent", "title 为空——D-6 片名项不可核", fatal=False))
    if not record.created_at.strip():
        findings.append(Finding(
            "created_at_absent", "created_at 为空——漂移归因不可用", fatal=False))

    _surface, surface_findings = record.resolve_surface()
    findings.extend(surface_findings)

    declared = set(record.declared_tool_names())
    findings.extend(_message_findings(record.messages, declared))
    return ValidationResult(tuple(findings))


def _role_of(message: Mapping[str, Any]) -> str:
    return str(message.get("role") or "")


def _content_of(message: Mapping[str, Any]) -> str:
    return str(message.get("content") or "")


def _tool_calls_of(message: Mapping[str, Any]) -> list[Any]:
    calls = message.get("tool_calls") or []
    return list(calls) if isinstance(calls, (list, tuple)) else []


def _message_findings(
    messages: Sequence[Mapping[str, Any]], declared: set[str]
) -> list[Finding]:
    """§1.2 的消息子契约。"""
    findings: list[Finding] = []

    def add(code: str, detail: str, *, fatal: bool = True) -> None:
        findings.append(Finding(code, detail, fatal))

    for i, message in enumerate(messages):
        role = _role_of(message)
        if role not in ROLES:
            add("message_role_unknown", f"messages[{i}].role={role!r}")

    system_idx = [i for i, m in enumerate(messages) if _role_of(m) == "system"]
    user_idx = [i for i, m in enumerate(messages) if _role_of(m) == "user"]
    if len(system_idx) != 1:
        add("system_message_count",
            f"system 消息 {len(system_idx)} 条——必须恰好 1 条")
    elif system_idx[0] != 0:
        add("system_message_not_first", f"system 在 messages[{system_idx[0]}]")
    if len(user_idx) != 1:
        add("user_message_count", f"user 消息 {len(user_idx)} 条——必须恰好 1 条")
    elif system_idx and user_idx[0] < system_idx[0]:
        add("user_message_before_system", f"user 在 messages[{user_idx[0]}]")

    assistant_idx = [i for i, m in enumerate(messages) if _role_of(m) == "assistant"]
    final_idx = assistant_idx[-1] if assistant_idx else None

    issued: dict[str, int] = {}
    answered: set[str] = set()
    for i, message in enumerate(messages):
        role = _role_of(message)
        if role == "assistant":
            calls = _tool_calls_of(message)
            if not calls:
                if i != final_idx:
                    # 既无动作也无内容的一轮：不算结构错误，只记告警。
                    if not _content_of(message).strip():
                        add("assistant_empty_turn",
                            f"messages[{i}] 既无 tool_calls 也无 content",
                            fatal=False)
                continue
            if len(calls) > 1:
                add("multiple_tool_calls",
                    f"messages[{i}] 有 {len(calls)} 个 tool_call——最多 1 个")
            for j, call in enumerate(calls):
                where = f"messages[{i}].tool_calls[{j}]"
                if not isinstance(call, Mapping):
                    add("tool_call_not_object", f"{where} 不是对象")
                    continue
                cid = str(call.get("id") or "").strip()
                if not cid:
                    add("tool_call_id_absent", f"{where} 没有 id")
                elif cid in issued:
                    add("duplicate_tool_call_id",
                        f"{where} 的 id {cid!r} 与 messages[{issued[cid]}] 重复")
                if str(call.get("type") or "") != "function":
                    add("tool_call_type",
                        f"{where}.type={call.get('type')!r}——必须是 'function'")
                fn = call.get("function")
                fn = fn if isinstance(fn, Mapping) else {}
                name = str(fn.get("name") or "").strip()
                if not name:
                    add("tool_name_absent", f"{where}.function.name 为空")
                elif name not in declared:
                    # ``tools`` 为空同样落这一条：契约是「在 tools 声明中」，
                    # 空声明不等于「什么都算声明过」。
                    add("tool_undeclared",
                        f"{where} 调用了未声明的工具 {name!r}"
                        f"（tools 声明了 {len(declared)} 个）")
                if not _arguments_ok(fn.get("arguments")):
                    add("arguments_not_object",
                        f"{where}.function.arguments 不能解析为 JSON 对象")
                if cid:
                    issued[cid] = i
        elif role == "tool":
            rid = str(message.get("tool_call_id") or "").strip()
            if not rid:
                add("tool_receipt_id_absent", f"messages[{i}] 没有 tool_call_id")
            elif rid not in issued:
                add("orphan_tool_receipt",
                    f"messages[{i}] 的 tool_call_id {rid!r} 配不到前序 tool_call")
            elif rid in answered:
                add("duplicate_tool_receipt",
                    f"messages[{i}] 重复回执 {rid!r}")
            else:
                answered.add(rid)

    if final_idx is None:
        add("final_answer_absent", "没有任何 assistant 消息——终局不可评")
    else:
        final = messages[final_idx]
        if _tool_calls_of(final):
            add("final_assistant_has_tool_calls",
                f"末条 assistant（messages[{final_idx}]）仍带 tool_calls")
        elif not _content_of(final).strip():
            # 非致命：只影响依赖终局的维度。
            add("final_answer_empty",
                f"末条 assistant（messages[{final_idx}]）content 为空",
                fatal=False)

    for cid, idx in issued.items():
        if cid not in answered:
            # 非致命：这一步没有回执 = 没有观察，按 G-9 记「未核」。
            add("tool_call_without_receipt",
                f"messages[{idx}] 的 tool_call {cid!r} 没有回执"
                "（这一步没有观察，相关项按 G-9 未核）",
                fatal=False)
    return findings


def _arguments_ok(raw: Any) -> bool:
    if isinstance(raw, Mapping):
        return True
    if not isinstance(raw, str):
        return False
    try:
        return isinstance(json.loads(raw), dict)
    except (json.JSONDecodeError, TypeError):
        return False


__all__ = [
    "Finding",
    "ROLES",
    "SCHEMA_VERSION",
    "TrajectoryRecord",
    "ValidationResult",
    "parse_record",
    "validate_record",
]
