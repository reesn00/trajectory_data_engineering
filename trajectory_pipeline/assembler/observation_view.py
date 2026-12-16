"""训练态观察渲染：LLM 去噪结果、运行时窗口投影或完整原文。

P1 是取证态原文。训练视图有三种合法形态：

- ``semantic``（**默认**）：按精炼旁挂中 LLM 的选择逐字重建，只允许删除
  噪声、重复和冗余；旁挂缺失 / 对不上时**整条回退 ``full``**；
- ``window``：按 **agent 运行时回执的窗口**投影——模型当时看到什么，训练
  就喂什么（正文前 4000 字、元素前 50 条、链接前 20 条；读原语各按自己的
  窗口）。窗口数字的真源在
  :mod:`trajectory_pipeline.common.field_limits`，与
  ``agent_loop._render_observation`` 取的是同一组数；
- ``full``：原样保留 P1 正文、元素和链接，不做规则裁剪。

语义优化不可用时整条回退 ``full``，不得回退规则裁剪。``full`` 与
``semantic`` 永不产生 ``truncated.view=True``；``window`` 档**裁了就是裁了**
——窗口切掉任何一块都置真（下游闸门与 D-3 / D-9 / D-10 靠它判「实体可能
落在被裁的那一段」）。``truncated.source`` 只透传上游采集是否截断。

⚠️ **``window`` 档不用 ``keep``**：它不挑内容，只按窗口切——「下一步动作的
目标」在不在窗口里是**运行时事实**，训练侧不替模型预筛（``semantic`` 档
用 ``keep`` 把目标无条件补回，那是它的口径，不是本档的）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from trajectory_pipeline.assembler.schema import BODY_KEY, LEGACY_BODY_KEY
from trajectory_pipeline.common import body_lines, field_limits, refine_sidecar, view_candidates
from trajectory_pipeline.common.body_lines import (
    NAV_LINE_WORDS,
    NOISE_LINE_RE,
    TASK_KEYWORD_RE,
)
from trajectory_pipeline.common.elements import (
    ELEMENT_VOCAB_HTML_TAG,
    element_keys,
    element_name,
    element_role,
    vocabulary_of_archive_elements,
)

VIEW_MODE_FULL = "full"
VIEW_MODE_SEMANTIC = "semantic"
VIEW_MODE_WINDOW = "window"

#: **默认渲染档**（2026-12-07 起 `semantic`，精简优先）。
#:
#: 为什么要有这个常量：默认档原先散在 16 处默认参数里（本模块 2 处、
#: ``builder`` 6 处、``task_view`` 7 处、``executor.cli`` 1 处），
#: 换一次档要改十几处，漏一处就「命令默认 semantic、直接调 API 仍是
#: window」——两套口径各自都合法，只是说的不是同一件事。
#: ⇒ 默认值一律引用这里，**只改这一行就能换档**。
DEFAULT_VIEW_MODE = VIEW_MODE_SEMANTIC


def window_caps(read: str) -> tuple[int, int, int]:
    """读标记 → ``(正文, 元素, 链接)`` 三个窗口宽度。

    与 ``agent_loop._render_observation`` **逐字同款**：普通回执是
    4000 / 50 / 20，读原语各按自己的窗口（``snapshot`` 6000 字、
    ``interactive`` 200 条、``links`` 200 条）。读步只渲染被读的那一块
    （:func:`view_candidates.read_blocks`），所以另外两个数取哪个都不影响
    产物——这里仍按读标记逐块给，免得读的人去猜。

    数字的真源在 :mod:`trajectory_pipeline.common.field_limits`：本模块
    **不 import executor**（契约），两边取同一组数是「训推一致」的唯一保证。
    """
    r = str(read or "")
    return (
        field_limits.AGENT_READ_BODY_CHARS if r == "snapshot"
        else field_limits.AGENT_BODY_WINDOW,
        field_limits.AGENT_READ_ELEMENT_LIMIT if r == "interactive"
        else field_limits.AGENT_ELEMENT_WINDOW,
        field_limits.AGENT_READ_LINK_LIMIT if r == "links"
        else field_limits.AGENT_LINK_WINDOW,
    )


@dataclass(frozen=True, slots=True)
class ViewLimits:
    """保留既有字段形状；新视图不再记录本层硬裁剪。"""

    body_chars: int | None = None
    elements: int | None = None
    links: int | None = None
    body_lines_dropped: int | None = None
    elements_dropped: int | None = None
    links_dropped: int | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "body_chars": self.body_chars,
            "elements": self.elements,
            "links": self.links,
            "body_lines_dropped": self.body_lines_dropped,
            "elements_dropped": self.elements_dropped,
            "links_dropped": self.links_dropped,
            "cropped": bool(self.body_chars or self.elements or self.links),
        }


def _pick_body(obs: Mapping[str, Any]) -> tuple[str, str]:
    body = obs.get(BODY_KEY)
    if isinstance(body, str) and body:
        return body, BODY_KEY
    legacy = obs.get(LEGACY_BODY_KEY)
    if isinstance(legacy, str) and legacy:
        return legacy, "body_preview_only"
    return "", "missing"


@dataclass(frozen=True, slots=True)
class _RefinedEntry:
    kept: tuple[str, ...] = ()
    elements: tuple[tuple[str, str], ...] = ()
    links: tuple[tuple[str, str], ...] = ()
    source: str = ""
    protocol: str = ""


def _pairs_of(items: Any, k1: str, k2: str) -> tuple[tuple[str, str], ...]:
    out: list[tuple[str, str]] = []
    for item in items or ():
        if not isinstance(item, Mapping):
            continue
        second = str(item.get(k2) or "")
        if not second:
            continue
        out.append((str(item.get(k1) or ""), second))
    return tuple(out)


def _refined_entry(
    refined: Mapping[str, Any] | None,
    key: str,
) -> _RefinedEntry | None:
    if not refined or not key:
        return None
    value = refined.get(key)
    if isinstance(value, Mapping):
        return _RefinedEntry(
            kept=tuple(str(x) for x in (value.get("kept") or ())),
            elements=_pairs_of(value.get("elements"), "role", "name"),
            links=_pairs_of(value.get("links"), "text", "href"),
            source=str(value.get("source") or ""),
            protocol=str(value.get("protocol") or ""),
        )
    if isinstance(value, (list, tuple)):
        return _RefinedEntry(kept=tuple(str(x) for x in value), source="llm")
    return None


def _rebuild_semantic_body(
    raw_body: str,
    picked: Sequence[str],
    *,
    keep: Sequence[str],
) -> tuple[str, int, int] | None:
    """按 LLM 选择逐字重建正文；任何不匹配都返回 None。"""
    positions: dict[str, int] = {}
    for i, raw in enumerate((raw_body or "").splitlines()):
        if raw.strip() and raw not in positions:
            positions[raw] = i
    ordered: list[str] = []
    seen: set[str] = set()
    for line in picked:
        line = str(line)
        if not line.strip() or line in seen:
            continue
        if line not in positions:
            return None
        seen.add(line)
        ordered.append(line)
    candidates = body_lines.candidate_lines_with_noise(raw_body)
    if not ordered:
        if candidates:
            return None
        return "", 0, 0
    for line, _noise in candidates:
        if line in seen:
            continue
        if any(target and target in line for target in keep):
            seen.add(line)
            ordered.append(line)
    ordered.sort(key=lambda line: positions[line])
    return "\n".join(ordered), len(ordered), max(len(candidates) - len(ordered), 0)


def _semantic_elements(
    cands: Sequence[view_candidates.ElementCandidate],
    *,
    total: int,
    keep: Sequence[str],
    picked: Sequence[tuple[str, str]],
) -> tuple[list[Mapping[str, Any]], int] | None:
    known = {(c.role, c.name) for c in cands}
    wanted = {(str(r), str(n)) for r, n in picked}
    if wanted and not wanted <= known:
        return None
    wanted |= {
        (c.role, c.name) for c in cands
        if view_candidates.element_matches_keep(c.name, keep)
    }
    selected: list[Mapping[str, Any]] = []
    emitted: set[tuple[str, str]] = set()
    for cand in cands:
        key = (cand.role, cand.name)
        if key in wanted and key not in emitted:
            selected.append(cand.element)
            emitted.add(key)
    return selected, max(total - len(selected), 0)


def _semantic_links(
    cands: Sequence[view_candidates.LinkCandidate],
    *,
    total: int,
    keep: Sequence[str],
    picked: Sequence[tuple[str, str]],
) -> tuple[list[Mapping[str, Any]], int] | None:
    known = {(c.text, c.href) for c in cands}
    wanted = {(str(t), str(h)) for t, h in picked}
    if wanted and not wanted <= known:
        return None
    wanted |= {
        (c.text, c.href) for c in cands
        if view_candidates.link_matches_keep(c.href, keep)
    }
    selected: list[Mapping[str, Any]] = []
    emitted: set[tuple[str, str]] = set()
    for cand in cands:
        key = (cand.text, cand.href)
        if key in wanted and key not in emitted:
            selected.append(cand.link)
            emitted.add(key)
    return selected, max(total - len(selected), 0)


def _empty_view(mode: str = VIEW_MODE_FULL) -> dict[str, Any]:
    return {
        "url": "", "page_title": "", "body_text": "",
        "body_source": "missing", "body_chars": 0,
        "body_refined": False, "body_refined_lines": 0,
        "body_refined_dropped": 0,
        "elements_refined": False, "elements_refined_count": 0,
        "links_refined": False, "links_refined_count": 0,
        "view_mode": mode,
        "semantic_fallback": False,
        "truncated": {"source": False, "view": False},
        "degraded": ["observation_missing"],
        "interactive_elements": [], "links": [],
        "video_tag_count": 0, "iframe_count": 0,
        "action_error": "",
        "read": "",
        "limits": ViewLimits().to_json(),
    }


@dataclass(frozen=True, slots=True)
class _SemanticParts:
    body: str = ""
    body_lines: int = 0
    body_dropped: int = 0
    body_refined: bool = False
    elements: tuple[Mapping[str, Any], ...] = ()
    elements_dropped: int = 0
    links: tuple[Mapping[str, Any], ...] = ()
    links_dropped: int = 0


def _render_semantic(
    *,
    raw_body: str,
    has_body: bool,
    has_elements: bool,
    has_links: bool,
    elem_cands: Sequence[view_candidates.ElementCandidate],
    link_cands: Sequence[view_candidates.LinkCandidate],
    elements_total: int,
    links_total: int,
    entry: _RefinedEntry | None,
    keep: Sequence[str],
) -> _SemanticParts | None:
    if entry is None or entry.source != "llm":
        return None
    if entry.protocol != refine_sidecar.ENTRY_PROTOCOL:
        return None

    body = ""
    body_lines = 0
    body_dropped = 0
    body_refined = False
    if has_body:
        rebuilt = _rebuild_semantic_body(
            raw_body, entry.kept, keep=keep,
        )
        if rebuilt is None:
            return None
        body, body_lines, body_dropped = rebuilt
        body_refined = bool(body_lines)

    picked_elements: tuple[Mapping[str, Any], ...] = ()
    elements_dropped = 0
    if has_elements:
        got = _semantic_elements(
            elem_cands, total=elements_total, keep=keep, picked=entry.elements,
        )
        if got is None:
            return None
        picked_elements, elements_dropped = got

    picked_links: tuple[Mapping[str, Any], ...] = ()
    links_dropped = 0
    if has_links:
        got = _semantic_links(
            link_cands, total=links_total, keep=keep, picked=entry.links,
        )
        if got is None:
            return None
        picked_links, links_dropped = got

    return _SemanticParts(
        body=body,
        body_lines=body_lines,
        body_dropped=body_dropped,
        body_refined=body_refined,
        elements=picked_elements,
        elements_dropped=elements_dropped,
        links=picked_links,
        links_dropped=links_dropped,
    )


def render(
    obs: Mapping[str, Any] | None,
    *,
    focus: Sequence[str] = (),
    keep: Sequence[str] = (),
    action_error: str = "",
    refined: Mapping[str, Any] | None = None,
    mode: str = DEFAULT_VIEW_MODE,
) -> dict[str, Any]:
    """渲染一条训练态观察；默认 ``semantic``，语义失败回退完整原文。

    ``semantic`` 档按 ``refined`` 里模型选出的行逐字重建（旁挂缺失 /
    对不上 ⇒ 走 ``full``）；``window`` 档按运行时回执的窗口切
    （:func:`window_caps`），不挑内容、不用 ``keep`` / ``refined``，
    切掉任何一块都置 ``truncated.view``。
    """
    if mode not in (VIEW_MODE_FULL, VIEW_MODE_SEMANTIC, VIEW_MODE_WINDOW):
        raise ValueError(f"认不出的渲染模式 {mode!r}")
    if not obs:
        out = _empty_view(mode)
        out["action_error"] = str(action_error or "")
        return out

    read = str(obs.get("read") or "")
    has_body, has_elements, has_links = view_candidates.read_blocks(read)
    raw_body, body_source = _pick_body(obs)
    elements_all = list(obs.get("interactive_elements") or ())
    links_all = list(obs.get("links") or ())
    elements = elements_all if has_elements else []
    links = links_all if has_links else []
    vocabulary = vocabulary_of_archive_elements(elements_all)
    kind_key, text_key = element_keys(vocabulary)

    body_refined = False
    body_refined_lines = 0
    body_refined_dropped = 0
    elements_refined = False
    elements_refined_count = 0
    links_refined = False
    links_refined_count = 0
    semantic_fallback = False
    semantic: _SemanticParts | None = None

    if mode == VIEW_MODE_SEMANTIC:
        elem_cands = view_candidates.element_candidates(
            elements,
            vocabulary=vocabulary,
            filter_noise=False,
            deduplicate=False,
            drop_short=False,
        )
        link_cands = view_candidates.link_candidates(
            links, filter_noise=False, deduplicate=False,
        )
        entry = _refined_entry(
            refined,
            refine_sidecar.selection_key(
                raw_body,
                elements=[(c.role, c.name) for c in elem_cands],
                links=[(c.text, c.href) for c in link_cands],
            ),
        )
        semantic = _render_semantic(
            raw_body=raw_body,
            has_body=has_body,
            has_elements=has_elements,
            has_links=has_links,
            elem_cands=elem_cands,
            link_cands=link_cands,
            elements_total=len(elements),
            links_total=len(links),
            entry=entry,
            keep=keep,
        )
        semantic_fallback = semantic is None

    #: ``window`` 档**真的切掉了东西**吗（正文 / 元素 / 链接任一块）。
    #: 置真时 ``truncated.view`` 如实报账——下游靠它判「实体可能落在被裁的
    #: 那一段」，不置真就是把窗口当成整页。
    window_cut = False
    if mode == VIEW_MODE_WINDOW:
        body_cap, elem_cap, link_cap = window_caps(read)
        body = raw_body[:body_cap] if has_body else ""
        selected_elements = elements[:elem_cap]
        selected_links = links[:link_cap]
        cut_body = has_body and len(raw_body) > body_cap
        cut_elements = has_elements and len(elements) > elem_cap
        cut_links = has_links and len(links) > link_cap
        window_cut = cut_body or cut_elements or cut_links
        limits = ViewLimits(
            body_chars=body_cap if cut_body else None,
            elements=elem_cap if cut_elements else None,
            links=link_cap if cut_links else None,
            elements_dropped=(len(elements) - len(selected_elements)) or None,
            links_dropped=(len(links) - len(selected_links)) or None,
        )
        view_mode = VIEW_MODE_WINDOW
    elif semantic is not None:
        body = semantic.body
        body_refined = semantic.body_refined
        body_refined_lines = semantic.body_lines
        body_refined_dropped = semantic.body_dropped
        selected_elements = list(semantic.elements)
        elements_refined = True
        elements_refined_count = len(selected_elements)
        selected_links = list(semantic.links)
        links_refined = True
        links_refined_count = len(selected_links)
        limits = ViewLimits(
            elements_dropped=semantic.elements_dropped or None,
            links_dropped=semantic.links_dropped or None,
        )
        view_mode = VIEW_MODE_SEMANTIC
    else:
        body = raw_body if has_body else ""
        selected_elements = elements
        selected_links = links
        limits = ViewLimits()
        view_mode = VIEW_MODE_FULL

    return {
        "url": str(obs.get("url") or ""),
        "page_title": str(obs.get("page_title") or ""),
        "body_text": body,
        "body_source": body_source,
        "body_chars": len(body),
        "body_refined": body_refined,
        "body_refined_lines": body_refined_lines,
        "body_refined_dropped": body_refined_dropped,
        "elements_refined": elements_refined,
        "elements_refined_count": elements_refined_count,
        "links_refined": links_refined,
        "links_refined_count": links_refined_count,
        "view_mode": view_mode,
        "semantic_fallback": semantic_fallback,
        "truncated": {
            "source": bool(obs.get("truncated")),
            "view": window_cut,
        },
        "degraded": list(obs.get("degraded") or ()),
        "interactive_elements": [
            {kind_key: element_role(e), text_key: element_name(e)}
            for e in selected_elements
        ],
        "links": [
            {"text": str(l.get("text") or ""), "href": str(l.get("href") or "")}
            for l in selected_links
        ],
        "video_tag_count": int(obs.get("video_tag_count") or 0),
        "iframe_count": int(obs.get("iframe_count") or 0),
        "action_error": str(action_error or ""),
        "read": read,
        "limits": limits.to_json(),
    }


def element_line(element: Any, vocabulary: str | None = None) -> str:
    if vocabulary is None:
        vocabulary = vocabulary_of_archive_elements([element])
    head = (
        f"<{element_role(element)}>"
        if vocabulary == ELEMENT_VOCAB_HTML_TAG
        else f"[{element_role(element)}]"
    )
    return f"  - {head} {element_name(element)}".rstrip()


def render_all(
    observations: Sequence[Mapping[str, Any]],
    *,
    focuses: Sequence[Sequence[str]] | None = None,
    keeps: Sequence[Sequence[str]] | None = None,
    action_errors: Sequence[str] | None = None,
    refined: Mapping[str, Any] | None = None,
    mode: str = DEFAULT_VIEW_MODE,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for i, obs in enumerate(observations):
        out.append(render(
            obs,
            focus=focuses[i] if focuses and i < len(focuses) else (),
            keep=keeps[i] if keeps and i < len(keeps) else (),
            action_error=(action_errors[i]
                          if action_errors and i < len(action_errors) else ""),
            refined=refined,
            mode=mode,
        ))
    return out


__all__ = [
    "DEFAULT_VIEW_MODE",
    "NAV_LINE_WORDS",
    "NOISE_LINE_RE",
    "TASK_KEYWORD_RE",
    "VIEW_MODE_FULL",
    "VIEW_MODE_SEMANTIC",
    "VIEW_MODE_WINDOW",
    "ViewLimits",
    "element_line",
    "render",
    "render_all",
    "window_caps",
]
