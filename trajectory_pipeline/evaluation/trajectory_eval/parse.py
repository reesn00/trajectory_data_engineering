"""反向解析器：OpenAI 消息轨迹 → ``SiteUnit`` 评分单元。

设计方案：``docs/设计方案/14-模型轨迹评估数据契约与双轨映射.md`` §1.2 / §1.3。

两件**不同**的事
----------------
1. **消息 → 动作/观察**：``assistant.tool_calls`` 是动作，紧随的
   ``role="tool"`` 回执是观察。回执正文是**渲染出来的文本**
   （:func:`trajectory_pipeline.assembler.views.render_observation` 的产物），
   所以读它要过 :func:`parse_observation_text`——那是渲染器的**逆**。
2. **动作流 → 站点单元**：``goto`` 到新 host 才切站；同 host 内的
   click / fill / press 不切。切分不确定时记 ``site_boundary_ambiguous``，
   不硬切（硬切会把两个站点的事实混进一个分母）。

逆解析是**有损**的，必须如实报
------------------------------
渲染文本没有专门的段边界标记，正文里出现「可交互元素：」这样的行会被当成
下一段（概率很低但存在）。所以：

- 只按**渲染顺序**允许后面的段关闭前面的段（乱序的行不会被误判为段头）；
- 解析不出来的元素 / 链接行记进 ``reverse_parse_gaps``；
- 根本不存在于文本里的段（老格式 / 手写轨迹）不补假值，只记 gap。

``空观察``（``（本步没有取到页面内容）``）返回 ``{}``——下游用真值判「这一步
有没有观察」，返回一个空壳字典会让「没采到」与「页面真的空」同形。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence
from urllib.parse import urlsplit

from trajectory_pipeline.common.elements import element_name
from trajectory_pipeline.perception.base import Q
from trajectory_pipeline.perception.replay import observation_of
from trajectory_pipeline.perception.rule_perceptor import (
    RulePerceptor,
    is_play_control,
)
from trajectory_pipeline.executor.branches import (
    decision_branch,
    precondition_failed,
    terminal_shape_branch,
)

#: 渲染器在「没有观察」时输出的那一句（``views.render_observation``）。
MISSING_OBSERVATION_TEXT = "（本步没有取到页面内容）"

#: 站点切分用的搜索引擎主机（后缀匹配）。
#:
#: ⚠️ 这是一张**模块内明写**的表，不从别处派生：它只服务「搜索页 → 内容站」
#: 这一条切分规则，换了表就是换了切分口径，改动应当在本文件的 git 历史里
#: 看得见。匹配不上只是**不切**（按同站处理），不阻断解析。
SEARCH_HOSTS: tuple[str, ...] = (
    "baidu.com",
    "bing.com",
    "google.com",
    "so.com",
    "sogou.com",
    "sm.cn",
    "duckduckgo.com",
    "yandex.com",
)

#: ``unresolved``——证据不足时的**过程级出口**（不是负样本）。
BRANCH_UNRESOLVED = "unresolved"

#: 渲染段的**顺序**（只允许后面的段关闭前面的段）。
_SECTION_ORDER: tuple[str, ...] = (
    "title",
    "url",
    "read",
    "body",
    "elements",
    "links",
    "counts",
    "action_error",
    "action_error_cut",
    "degraded",
    "refined",
    "truncated",
)
_ORDER_INDEX = {name: i for i, name in enumerate(_SECTION_ORDER)}

#: 单行段（值在同一行里）。
_SINGLE_LINE = frozenset({
    "title", "url", "read", "counts",
    "action_error", "action_error_cut", "degraded", "refined", "truncated",
})

_READ_BY_LABEL = {"正文": "snapshot", "可交互元素": "interactive", "链接": "links"}

_TITLE_RE = re.compile(r"^标题：(?P<v>.*)$")
_URL_RE = re.compile(r"^网址：(?P<v>.*)$")
_READ_RE = re.compile(r"^\[读取: (?P<v>正文|可交互元素|链接)\]$")
_BODY_RE = re.compile(r"^正文：$")
_ELEMENTS_RE = re.compile(r"^可交互元素：$")
_LINKS_RE = re.compile(r"^链接：$")
_COUNTS_RE = re.compile(r"^video 标签 (?P<video>\d+) 个，iframe (?P<iframe>\d+) 个$")
_ACTION_ERROR_RE = re.compile(r"^\[本步动作无效: (?P<v>.*)\]$")
_ACTION_ERROR_CUT_RE = re.compile(r"^\[动作错误已截断: .*\]$")
_DEGRADED_RE = re.compile(r"^\[采集降级: (?P<v>.*)\]$")
_REFINED_RE = re.compile(r"^\[内容已精简: 保留 (?P<lines>\d+) 行\]$")
_TRUNCATED_RE = re.compile(r"^\[内容不完整: (?P<v>.*)\]$")

_ARIA_ELEMENT_RE = re.compile(r"^\s*-\s+\[(?P<role>[^\]]*)\]\s?(?P<name>.*)$")
_HTML_ELEMENT_RE = re.compile(r"^\s*-\s+<(?P<tag>[^>]*)>\s?(?P<label>.*)$")
_LINK_RE = re.compile(r"^\s*-\s+(?P<text>.*?)\s*→\s*(?P<href>.*)$")

_URL_IN_TEXT_RE = re.compile(r"https?://[^\s<>\"'）)】\]]+")


def _header_kind(line: str) -> str:
    """这一行是不是段头；是则返回段名。"""
    if _TITLE_RE.match(line):
        return "title"
    if _URL_RE.match(line):
        return "url"
    if _READ_RE.match(line):
        return "read"
    if _BODY_RE.match(line):
        return "body"
    if _ELEMENTS_RE.match(line):
        return "elements"
    if _LINKS_RE.match(line):
        return "links"
    if _COUNTS_RE.match(line):
        return "counts"
    if _ACTION_ERROR_RE.match(line):
        return "action_error"
    if _ACTION_ERROR_CUT_RE.match(line):
        return "action_error_cut"
    if _DEGRADED_RE.match(line):
        return "degraded"
    if _REFINED_RE.match(line):
        return "refined"
    if _TRUNCATED_RE.match(line):
        return "truncated"
    return ""


def _can_close(current: str, kind: str) -> bool:
    if not current:
        return True
    return _ORDER_INDEX[kind] > _ORDER_INDEX[current]


def _trimmed(lines: Sequence[str]) -> list[str]:
    out = list(lines)
    while out and not out[-1].strip():
        out.pop()
    return out


def parse_observation_text(text: str) -> dict[str, Any]:
    """渲染观察文本 → 训练态观察字典（``render_observation`` 的逆）。

    返回 ``{}`` 表示**这一步没有观察**（缺观察 / 渲染器明确说没取到）。
    其余情况一律返回完整键集——缺的段写空值，并在
    ``reverse_parse_gaps`` 里逐条记下「文本里没有这一段」。
    """
    text = str(text or "")
    if not text.strip() or text.strip() == MISSING_OBSERVATION_TEXT:
        return {}

    sections: dict[str, list[str]] = {}
    current = ""
    for line in text.splitlines():
        kind = _header_kind(line)
        if kind and _can_close(current, kind):
            current = kind
            sections.setdefault(kind, []).append(line)
            continue
        if current:
            sections[current].append(line)

    gaps: list[str] = []

    def one(kind: str) -> str:
        lines = sections.get(kind) or []
        if not lines:
            gaps.append(kind)
            return ""
        return lines[0].strip() if lines else ""

    title = ""
    match = _TITLE_RE.match(one("title")) if "title" in sections else None
    if match:
        title = match.group("v").strip()

    url = ""
    match = _URL_RE.match(one("url")) if "url" in sections else None
    if match:
        url = match.group("v").strip()

    read = ""
    match = _READ_RE.match(one("read")) if "read" in sections else None
    if match:
        read = _READ_BY_LABEL[match.group("v")]

    body = ""
    if "body" in sections:
        body_lines = _trimmed(sections["body"])
        body_lines = body_lines[1:] if body_lines else []  # 去掉「正文：」自己
        if body_lines and body_lines[0].strip() == "（空）" and len(body_lines) == 1:
            body_lines = []
        body = "\n".join(body_lines)
    else:
        gaps.append("body")

    elements: list[dict[str, str]] = []
    if "elements" in sections:
        elem_lines = _trimmed(sections["elements"])[1:]
        if elem_lines and elem_lines[0].strip() == "（空）" and len(elem_lines) == 1:
            elem_lines = []
        for line in elem_lines:
            element = _parse_element(line)
            if element is None:
                if line.strip():
                    gaps.append(f"element_line:{line.strip()[:40]}")
                continue
            elements.append(element)
    else:
        gaps.append("elements")

    links: list[dict[str, str]] = []
    if "links" in sections:
        link_lines = _trimmed(sections["links"])[1:]
        if link_lines and link_lines[0].strip() == "（空）" and len(link_lines) == 1:
            link_lines = []
        for line in link_lines:
            match = _LINK_RE.match(line)
            if not match:
                if line.strip():
                    gaps.append(f"link_line:{line.strip()[:40]}")
                continue
            links.append({
                "text": match.group("text").strip(),
                "href": match.group("href").strip(),
            })
    else:
        gaps.append("links")

    video = 0
    iframe = 0
    if "counts" in sections:
        match = _COUNTS_RE.match(_trimmed(sections["counts"])[0])
        if match:
            video = int(match.group("video"))
            iframe = int(match.group("iframe"))
    else:
        gaps.append("counts")

    action_error = ""
    if "action_error" in sections:
        match = _ACTION_ERROR_RE.match(_trimmed(sections["action_error"])[0])
        if match:
            action_error = match.group("v").strip()

    degraded: list[str] = []
    if "degraded" in sections:
        match = _DEGRADED_RE.match(_trimmed(sections["degraded"])[0])
        if match:
            degraded = [
                part.strip() for part in match.group("v").split("、")
                if part.strip()
            ]

    refined = False
    refined_lines = 0
    if "refined" in sections:
        match = _REFINED_RE.match(_trimmed(sections["refined"])[0])
        if match:
            refined = True
            refined_lines = int(match.group("lines"))

    truncated = {"source": False, "view": False}
    if "truncated" in sections:
        match = _TRUNCATED_RE.match(_trimmed(sections["truncated"])[0])
        if match:
            value = match.group("v")
            truncated = {
                "source": "上游截断" in value,
                "view": "本次裁剪" in value,
            }
            if not truncated["source"] and not truncated["view"]:
                # 认不出的截断描述：保守判「不完整」，不静默当完整。
                truncated["source"] = True

    return {
        "page_title": title,
        "url": url,
        "body_text": body,
        "interactive_elements": elements,
        "links": links,
        "video_tag_count": video,
        "iframe_count": iframe,
        "read": read,
        "action_error": action_error,
        "degraded": degraded,
        "body_refined": refined,
        "body_refined_lines": refined_lines,
        "truncated": truncated,
        "reverse_parse_gaps": gaps,
    }


def _parse_element(line: str) -> dict[str, str] | None:
    match = _ARIA_ELEMENT_RE.match(line)
    if match:
        return {"role": match.group("role").strip(),
                "name": match.group("name").strip()}
    match = _HTML_ELEMENT_RE.match(line)
    if match:
        return {"tag": match.group("tag").strip(),
                "label": match.group("label").strip()}
    return None


# ── 消息 → 步骤 ───────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class Step:
    """一个「动作 + 它的观察」。``observation_text`` 为空 = 没有回执。"""

    index: int
    tool: str
    arguments: Mapping[str, Any]
    tool_call_id: str
    observation_text: str = ""

    @property
    def observation(self) -> Mapping[str, Any]:
        return parse_observation_text(self.observation_text)


def _parse_arguments(raw: Any) -> Mapping[str, Any]:
    import json

    if isinstance(raw, Mapping):
        return dict(raw)
    if not isinstance(raw, str) or not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return {}
    return dict(parsed) if isinstance(parsed, Mapping) else {}


def _tool_calls(message: Mapping[str, Any]) -> list[Any]:
    calls = message.get("tool_calls") or []
    return list(calls) if isinstance(calls, (list, tuple)) else []


def steps_of(messages: Sequence[Mapping[str, Any]]) -> tuple[Step, ...]:
    """把消息流配成步骤序列（``tool_call`` ↔ ``tool`` 回执按 id 配对）。"""
    steps: list[Step] = []
    pending: dict[str, tuple[str, Mapping[str, Any]]] = {}
    for message in messages:
        role = str(message.get("role") or "")
        if role == "assistant":
            for call in _tool_calls(message):
                if not isinstance(call, Mapping):
                    continue
                call_id = str(call.get("id") or "")
                fn = call.get("function")
                fn = fn if isinstance(fn, Mapping) else {}
                pending[call_id] = (
                    str(fn.get("name") or ""),
                    _parse_arguments(fn.get("arguments")),
                )
        elif role == "tool":
            call_id = str(message.get("tool_call_id") or "")
            if call_id not in pending:
                continue
            tool, arguments = pending.pop(call_id)
            steps.append(Step(
                index=len(steps),
                tool=tool,
                arguments=arguments,
                tool_call_id=call_id,
                observation_text=str(message.get("content") or ""),
            ))
    # 没有回执的调用：仍然是一个动作，观察为空（G-9：未核，不是没发生）。
    for call_id, (tool, arguments) in pending.items():
        steps.append(Step(
            index=len(steps), tool=tool, arguments=arguments,
            tool_call_id=call_id, observation_text="",
        ))
    return tuple(steps)


# ── 站点单元 ──────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class ParsedAction:
    """一个动作（训练侧形状，与 ``assembler.schema.ActionView`` 对齐）。"""

    step_index: int
    tool: str
    arguments: Mapping[str, Any] = field(default_factory=dict)
    tool_call_id: str = ""
    origin: str = "model"

    def to_json(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "tool": self.tool,
            "arguments": dict(self.arguments),
            "tool_call_id": self.tool_call_id,
            "origin": self.origin,
        }


@dataclass(frozen=True, slots=True)
class ClaimedOutcome:
    """模型最终答复里的**主张**——只作对照，**不作分支来源**。"""

    answer_text: str = ""
    claimed_urls: tuple[str, ...] = ()
    claimed_branch: str | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "answer_text": self.answer_text,
            "claimed_urls": list(self.claimed_urls),
            "claimed_branch": self.claimed_branch,
        }


@dataclass(frozen=True, slots=True)
class SiteUnit:
    """站点级评分单元。"""

    unit_id: str
    site_index: int
    site_url: str = ""
    landed_url: str = ""
    play_page_url: str = ""
    step_start: int = 0
    step_end: int = 0
    actions: tuple[ParsedAction, ...] = ()
    observations: tuple[Mapping[str, Any], ...] = ()
    claimed_outcome: ClaimedOutcome = ClaimedOutcome()
    trajectory_branch: str | None = None
    branch_evidence: str = ""
    branch_source: str = ""
    verification: Any = None
    notes: tuple[str, ...] = ()

    def to_json(self) -> dict[str, Any]:
        return {
            "unit_id": self.unit_id,
            "site_index": self.site_index,
            "site_url": self.site_url,
            "landed_url": self.landed_url,
            "play_page_url": self.play_page_url,
            "step_start": self.step_start,
            "step_end": self.step_end,
            "actions": [a.to_json() for a in self.actions],
            "observations": [dict(o) for o in self.observations],
            "claimed_outcome": self.claimed_outcome.to_json(),
            "trajectory_branch": self.trajectory_branch,
            "branch_evidence": self.branch_evidence,
            "branch_source": self.branch_source,
            "verification": self.verification,
            "notes": list(self.notes),
        }


def host_of(url: str) -> str:
    """URL 的主机名（小写）；解析不了返回空串。"""
    try:
        return (urlsplit(str(url or "")).hostname or "").lower()
    except ValueError:
        return ""


def is_search_host(host: str) -> bool:
    host = (host or "").lower()
    return any(host == h or host.endswith("." + h) for h in SEARCH_HOSTS)


def claimed_outcome_of(messages: Sequence[Mapping[str, Any]]) -> ClaimedOutcome:
    """最终答复（末条无 ``tool_calls`` 的 assistant）→ 主张。"""
    for message in reversed(messages):
        if str(message.get("role") or "") != "assistant":
            continue
        if _tool_calls(message):
            continue
        text = str(message.get("content") or "").strip()
        return ClaimedOutcome(
            answer_text=text,
            claimed_urls=tuple(dict.fromkeys(_URL_IN_TEXT_RE.findall(text))),
            claimed_branch=None,
        )
    return ClaimedOutcome()


def _has_media(observation: Mapping[str, Any]) -> bool:
    return bool(int(observation.get("video_tag_count") or 0)) or bool(
        int(observation.get("iframe_count") or 0))


def _has_play_control(observation: Mapping[str, Any]) -> bool:
    for element in observation.get("interactive_elements") or ():
        if not isinstance(element, Mapping):
            continue
        if is_play_control(element_name(element)):
            return True
    return False


def _play_page_url(observations: Sequence[Mapping[str, Any]]) -> str:
    for observation in observations:
        if _has_media(observation) or _has_play_control(observation):
            return str(observation.get("url") or "")
    return ""


def _decided_branch(
    decision: Any,
    *,
    obs: Any,
    pre_obs: Any,
    source: str,
) -> tuple[str | None, str, str]:
    """一条感知层 ``Decision`` → 分支，**带记账降级**。

    与生产 :meth:`~trajectory_pipeline.executor.branches.RunLedger.record_from`
    同一条纪律：``decision_branch`` 只负责映射，前置事实由
    ``precondition_failed`` 核；不成立就降 ``unresolved``，不硬贴负标签。
    """
    branch = decision_branch(decision)
    if not branch:
        # ``answer=True``：成功不是失败分支（生产同口径）。
        return None, str(decision.evidence or ""), source
    if branch == BRANCH_UNRESOLVED:
        return BRANCH_UNRESOLVED, str(decision.evidence or ""), source
    reason = precondition_failed(branch, obs, pre_obs, decision)
    if reason:
        return (
            BRANCH_UNRESOLVED,
            f"{decision.evidence}\n[记账降级] 本该记 {branch}，但{reason}——"
            f"该分支的前置事实不成立，不贴这条负标签",
            source,
        )
    return branch, str(decision.evidence or ""), source


def _play_click_index(
    actions: Sequence["ParsedAction"], decision: Any,
) -> int | None:
    """③ 找到的播放控件 → 轨迹里点击它的那一步。

    先按 ``ref`` 精确对（③ 的 payload 与生产链同源），再按控件文案
    ``is_play_control`` 对——camofox 面的 click 参数可能没有 ref。
    """
    ref = str((getattr(decision, "payload", None) or {}).get("ref") or "")
    if ref:
        for index, action in enumerate(actions):
            if action.tool != "click":
                continue
            if str((action.arguments or {}).get("ref") or "") == ref:
                return index
    for index, action in enumerate(actions):
        if action.tool != "click":
            continue
        if is_play_control(element_name(action.arguments or {})):
            return index
    return None


def _derive_branch(
    observations: Sequence[Mapping[str, Any]],
    landed_url: str,
    actions: Sequence["ParsedAction"] = (),
    *,
    step_observations: Sequence[Mapping[str, Any] | None] = (),
    perceptor: Any = None,
) -> tuple[str | None, str, str]:
    """轨迹证据 → 分支名。**证据不足落 ``unresolved``，不猜成功。**

    判读链与生产链同序（设计方案 §5 #1）：

    1. **终局形态**（确定性规则）：错误页 / 内容损坏 / 访问被挡；
    2. ② ``IS_REACHABLE``——只有答 False 才落分支；答 None 只记一句，
       继续往下（评测侧的能力边界不该把后面能判的题一起废掉）；
    3. ③ ``FIND_PLAY_CONTROL`` → False 落 ``no_play_control``（带前置事实核）；
    4. ④ ``PLAYER_OK``——找到并点击了播放控件时，对**点击后**的观察判定：
       True = 成功（分支为 ``None``）、False 落负分支（带前置事实核）、
       None = ``player_unverified``（到了播放页但判不了）。

    ``perceptor`` 缺省走 :class:`RulePerceptor`（确定性，能力边界如实
    fail-closed）；``llm_client`` 在链上时由调用方注入
    :class:`~trajectory_pipeline.perception.llm_perceptor.LLMPerceptor`。
    """
    for observation in reversed(list(observations)):
        parsed = observation_of(observation)
        branch, evidence = terminal_shape_branch(
            parsed, site_url=parsed.url or landed_url)
        if branch:
            return branch, evidence, "terminal_shape"

    if not observations:
        return (
            BRANCH_UNRESOLVED,
            "该站点没有任何观察 ⇒ 落 unresolved（fail-closed，不猜成功）",
            "",
        )

    judge = perceptor if perceptor is not None else RulePerceptor()
    last = observation_of(observations[-1])

    reach = judge.decide(Q.IS_REACHABLE, last)
    if reach.answer is False:
        return _decided_branch(
            reach, obs=last, pre_obs=None, source="IS_REACHABLE")
    skipped: list[str] = []
    if reach.answer is None and str(reach.evidence or "").strip():
        skipped.append(f"② 判不出（{reach.evidence}）")

    find = judge.decide(Q.FIND_PLAY_CONTROL, last)
    if find.answer is False:
        return _decided_branch(
            find, obs=last, pre_obs=None, source="FIND_PLAY_CONTROL")
    if find.answer is None:
        skipped.append(f"③ 判不出（{find.evidence}）")
        return (
            BRANCH_UNRESOLVED,
            "；".join(skipped + ["没有可判的分支证据 ⇒ 落 unresolved"]),
            "",
        )

    click_index = _play_click_index(actions, find)
    if click_index is None:
        return (
            BRANCH_UNRESOLVED,
            "；".join(skipped + [
                "页面有播放控件，但轨迹没有点击它——④ 没有对象，"
                "不把「没点」写成「看不了」",
            ]),
            "FIND_PLAY_CONTROL",
        )

    # ⚠️ 必须读**按步对齐**的观察，不能用过滤后的 observations 下标：
    # 前面某一步没有回执时，过滤后的下标会整体前移一格（错的还很像对的）。
    aligned_obs = step_observations or observations
    if click_index >= len(aligned_obs):
        return (
            BRANCH_UNRESOLVED,
            "；".join(skipped + ["点击播放控件后没有观察——④ 没有对象"]),
            "",
        )
    post_raw = aligned_obs[click_index]
    if not post_raw:
        return (
            BRANCH_UNRESOLVED,
            "；".join(skipped + ["点击播放控件后没有观察——④ 没有对象"]),
            "",
        )
    post = observation_of(post_raw)
    pre_raw = aligned_obs[click_index - 1] if click_index else None
    pre = observation_of(pre_raw) if pre_raw else last

    player = judge.decide(Q.PLAYER_OK, post)
    if player.answer is True:
        return None, str(player.evidence or ""), "PLAYER_OK"
    if player.answer is None:
        return (
            "player_unverified",
            "；".join(skipped + [
                "点击后到了播放页，但播放组件能不能用判不出来"
                "（页面证据不足，不是负样本）",
            ]),
            "PLAYER_OK",
        )
    return _decided_branch(
        player, obs=post, pre_obs=pre, source="PLAYER_OK")


def sites_of(
    messages: Sequence[Mapping[str, Any]], *,
    trajectory_id: str = "",
    perceptor: Any = None,
) -> tuple[SiteUnit, ...]:
    """消息流 → 站点级评分单元。

    切分点（设计 §1.3）：

    - ``goto`` 到**新 host**；
    - 从**搜索引擎页**跳到内容站（``goto`` 或点搜索结果都算）。

    同 host 的 goto / click / fill / press 留在同一单元里。
    **搜索引擎页本身不是评分单元**（``site_url`` 必须是非搜索引擎 URL）——
    搜索阶段的动作留在轨迹级（D-2 读全量动作），不摊进站点分母。

    ``perceptor`` 传给分支判读链（:func:`_derive_branch`）：缺省用确定性
    规则版，注入 LLM 版时 ②③④ 会真的向模型提问。
    """
    steps = steps_of(messages)
    if not steps:
        return ()
    claimed = claimed_outcome_of(messages)

    groups: list[list[Step]] = []
    notes_by_group: dict[int, list[str]] = {}
    current: list[Step] = []
    current_host = ""
    current_is_search = False

    def open_group(step: Step, host: str, is_search: bool, note: str = "") -> None:
        nonlocal current, current_host, current_is_search
        current = [step]
        current_host = host
        current_is_search = is_search
        notes = notes_by_group.setdefault(len(groups), [])
        if note:
            notes.append(note)

    for step in steps:
        observation = step.observation
        obs_url = str(observation.get("url") or "")
        obs_host = host_of(obs_url)
        if step.tool == "goto":
            url = str(step.arguments.get("url") or "")
            host = host_of(url)
            if not current:
                open_group(step, host, is_search_host(host))
                continue
            if host and current_host and host != current_host:
                groups.append(current)
                open_group(step, host, is_search_host(host))
                continue
            current.append(step)
            continue
        if not current:
            open_group(
                step, obs_host, is_search_host(obs_host),
                note="第一个动作不是 goto——站点起点按首份观察的地址推断",
            )
            continue
        if (
            current_is_search
            and obs_host
            and not is_search_host(obs_host)
        ):
            # 从搜索页点进内容站：切分，内容站从这里开始。
            groups.append(current)
            open_group(step, obs_host, False)
            continue
        current.append(step)
    if current:
        groups.append(current)

    units: list[SiteUnit] = []
    for raw_index, group in enumerate(groups):
        observations = tuple(
            step.observation for step in group if step.observation
        )
        gotos = [s for s in group if s.tool == "goto"]
        site_url = str(gotos[0].arguments.get("url") or "") if gotos else ""
        landed_url = ""
        for observation in observations:
            url = str(observation.get("url") or "")
            if url:
                landed_url = url
                break
        if not site_url:
            site_url = landed_url
        if site_url and is_search_host(host_of(site_url)):
            # 搜索页不进站点分母（设计 §1.3）。
            continue
        notes = list(notes_by_group.get(raw_index, []))
        if not site_url:
            notes.append("site_url_absent")
        if not gotos:
            notes.append("站点起点按首跳观察推断（没有 goto 的候选地址）")
        actions = tuple(
            ParsedAction(
                step_index=step.index,
                tool=step.tool,
                arguments=step.arguments,
                tool_call_id=step.tool_call_id,
            )
            for step in group
        )
        branch, evidence, source = _derive_branch(
            observations, landed_url, actions,
            step_observations=tuple(step.observation for step in group),
            perceptor=perceptor,
        )
        units.append(SiteUnit(
            unit_id=f"{trajectory_id}__site-{len(units) + 1}",
            site_index=len(units) + 1,
            site_url=site_url,
            landed_url=landed_url,
            play_page_url=_play_page_url(observations),
            step_start=group[0].index,
            step_end=group[-1].index + 1,
            actions=actions,
            observations=observations,
            claimed_outcome=claimed,
            trajectory_branch=branch,
            branch_evidence=evidence,
            branch_source=source,
            notes=tuple(notes),
        ))
    return tuple(units)


__all__ = [
    "BRANCH_UNRESOLVED",
    "ClaimedOutcome",
    "MISSING_OBSERVATION_TEXT",
    "ParsedAction",
    "SEARCH_HOSTS",
    "SiteUnit",
    "Step",
    "claimed_outcome_of",
    "host_of",
    "is_search_host",
    "parse_observation_text",
    "sites_of",
    "steps_of",
]
