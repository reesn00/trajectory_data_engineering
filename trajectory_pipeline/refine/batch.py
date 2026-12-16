"""Plan and execute sidecar generation using an injected client."""
from __future__ import annotations

import json
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

from trajectory_pipeline.common import refine_sidecar
from . import reader as refine_reader, refiner as refine_refiner
from .prompt import REFINE_PROMPT_VERSION


@dataclass(frozen=True)
class RefineReport:
    calls_used: int
    attempts_used: int
    written: int
    skipped: int
    discarded: int
    retried: int
    chunk_fallbacks: int
    budget_hit: bool
    tally: Counter
    attempted: int
    failed_attempted: int
    fail_reasons: Counter

    @property
    def all_failed(self) -> bool:
        return self.attempted > 0 and self.failed_attempted == self.attempted


@dataclass
class RefinePlan:
    archives: list[tuple[Path, dict[str, Any], list[Any]]]
    estimated_calls: int
    semantic: bool


def plan_refine(files: Iterable[Path], *, semantic: bool,
                emit: Callable[[str], None] = print) -> RefinePlan:
    plans: list[tuple[Path, dict[str, Any], list[Any]]] = []
    would_call = 0
    for path in files:
        try:
            archive = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            emit(f"[skip] {path.name}: 读档失败 {type(exc).__name__}: {exc}")
            continue
        if not isinstance(archive, dict):
            emit(f"[skip] {path.name}: 不是 JSON 对象")
            continue
        specs = refine_reader.iter_observations(archive, semantic=semantic)
        plans.append((path, archive, specs))
        # ⚠️ **按候选集键去重**——真跑的时候同一份**候选集**只发一次请求
        # （候选集一样 ⇒ 精炼结果一样）。计划阶段**必须按同一口径**算：
        # 之前这里逐条算，而打印的字写着「正文键去重后逐份算的」——
        # 实测 35 vs 实际 24，**多报 45%**。而这个数是运营方用来估
        # `--max-calls` 的（估大了 ⇒ 预算不够 ⇒ 一半档案被丢弃）。
        #
        # ⚠️ 去重范围是**每份档案内部**：真跑时旁挂也是**每份一份**
        # （同一份候选集出现在两份档案里 ⇒ 两边各发一次，各存一条）。
        #
        # ⚠️ **键是候选集哈希，不只是正文哈希**（H-41 阶段 3）：三段协议
        # 选的是正文 + 元素 + 链接 ⇒ 同一份正文在不同步上的元素 / 链接
        # 集合可以不同 ⇒ 那是**两份候选集** ⇒ 各发一次（实测 +8.9%）。
        would_call += sum(job[3] for job in _jobs(specs, semantic, ()))
    return RefinePlan(plans, would_call, semantic)


def _jobs(specs, semantic, focus):
    seen = set()
    for spec in specs:
        body, candidate, limit, elements, links = _refine_inputs(spec, semantic=semantic)
        key = refine_sidecar.selection_key(body, elements=elements, links=links)
        if key in seen:
            continue
        seen.add(key)
        options = dict(semantic=semantic, elements=elements, links=links)
        calls = 0
        if refine_refiner.needs_refine(candidate, limit, **options):
            calls = refine_refiner.estimate_calls(candidate, limit, **options)
            options.update(url=str(spec.observation.get("url") or ""),
                           title=str(spec.observation.get("page_title") or ""))
        options.update(focus=focus, keep=spec.keep, limit=limit)
        yield key, body, candidate, calls, options


def reusable_entries(plan: RefinePlan, entries: dict) -> tuple[dict, int]:
    """Require the complete candidate set for one fingerprint-checked archive."""
    [(_, _, specs)] = plan.archives
    costs = {key: calls for key, _, _, calls, _ in _jobs(specs, plan.semantic, ())}
    if costs.keys() != entries.keys() or any(e["selection_key"] != k for k, e in entries.items()):
        raise ValueError("Candidate selection changed")
    cached = {k: e for k, e in entries.items()
              if e["source"] in ("llm", "not_needed") and not e["chunks_failed"]}
    return cached, sum(v for k, v in costs.items() if k not in cached)


def _dispatch(client, candidate, options):
    if getattr(getattr(client, "breaker", None), "open", False):
        return refine_refiner.RefineOutcome("failed", error="circuit:open")
    return refine_refiner.refine_body(client, candidate, **options)


def _results(jobs, clients, remaining, on_complete):
    """Reserve the whole archive before parallel dispatch. Keep CLI partial-budget semantics."""
    jobs = list(jobs)
    if len(clients) == 1 or (remaining is not None and sum(j[3] for j in jobs) > remaining):
        for key, body, candidate, calls, options in jobs:
            if remaining is not None and calls > remaining:
                yield None
                return
            outcome = _dispatch(clients[0], candidate, options)
            if remaining is not None:
                remaining -= calls
            if on_complete:
                on_complete(calls)
            yield key, body, calls, outcome
        return

    # Each in-flight request owns its client's mutable usage and error counters.
    # Submit the next group only when a slot is free. Persist in source order.
    results = [None] * len(jobs)
    queue = iter(enumerate(jobs))
    pending = {}
    with ThreadPoolExecutor(max_workers=len(clients)) as pool:
        def submit(client):
            item = next(queue, None)
            if item is None:
                return
            index, (key, body, candidate, calls, options) = item
            future = pool.submit(_dispatch, client, candidate, options)
            pending[future] = (index, client, key, body, calls)

        for client in clients:
            submit(client)
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            available = []
            for future in done:
                index, client, key, body, calls = pending.pop(future)
                results[index] = key, body, calls, future.result()
                if on_complete:
                    on_complete(calls)
                available.append(client)
            for client in available:
                submit(client)
    yield from results


def execute_refine(plan: RefinePlan, *, client: Any, out_dir: Path,
                   max_calls: int = 0, progress: Any = None,
                   cached_entries: dict | None = None,
                   extra_clients: tuple[Any, ...] = (),
                   on_complete: Callable[[int], None] | None = None,
                   emit: Callable[[str], None] = print) -> RefineReport:
    if cached_entries and len(plan.archives) != 1:
        raise ValueError("Reuse is archive-local")
    clients = (client, *extra_clients)
    if len({id(c) for c in clients}) != len(clients):
        raise ValueError("Each worker requires a distinct client")
    plans, semantic = plan.archives, plan.semantic
    calls_used = 0
    #: **真正打出去的 HTTP 请求数**（含客户端内部重试）。与 ``calls_used``
    #: 的差 = 失败后重发的次数——那部分时间是真花掉的，不报出来就等于
    #: 「批次只发了 N 个请求」的错觉（实测：一条 620.9s 的调用是
    #: 「600s 超时 + 重发成功」，而精炼层的 ``retried`` 是 0）。
    attempts_used = 0
    written = 0
    skipped = 0
    discarded = 0
    retried = 0
    #: **有分段失败的条目数**（安全回退：失败段整段保留，压缩率会降）。
    #: 单独计数并印出来——「精炼成功但少压了几段」与「全段成功」在
    #: 报表上不能长得一样。
    chunk_fallbacks = 0
    budget_hit = False
    tally: Counter = Counter()
    #: **发过请求**的条目数（区分「压根没跑」与「跑了但没成」——H-39）。
    attempted = 0
    #: 发过请求**且失败**的条目数。
    failed_attempted = 0
    #: 失败原因的**类别**分布（`http:401` / `circuit` / `budget` / 模型质量）。
    fail_reasons: Counter = Counter()

    for path, archive, specs in plans:
        title = str(archive.get("title") or "")
        focus = (title,) if title else ()
        entries: dict[str, dict[str, Any]] = {}
        local: Counter = Counter()
        if progress is not None:
            # 后续客户端事件自动带上这个档案名（见 ``_RefineProgress.event``）。
            progress.archive = path.name
            progress.event({"event": "archive_start", "entries": len(specs)})
        remaining = max_calls - calls_used if max_calls else None
        jobs = list(_jobs(specs, semantic, focus))
        entries.update(cached_entries or {})
        pending = (job for job in jobs if job[0] not in entries)
        for item in _results(pending, clients, remaining, on_complete):
            if item is None:
                budget_hit = True
                break
            key, key_body, estimated, outcome = item
            if estimated:
                if outcome.call:
                    calls_used += int(outcome.call.get("chunks") or 1)
                    attempts_used += int(outcome.call.get("attempts") or 0)
                    attempted += 1
                if outcome.source == "failed":
                    failed_attempted += 1
                    fail_reasons[_refine_reason_head(outcome.error)] += 1
            local[outcome.source] += 1
            if outcome.chunks_failed:
                chunk_fallbacks += 1
            entries[key] = {
                "selection_key": key,
                # ⚠️ **正文哈希只是留痕**（不是索引键）：同一份正文可以
                # 有多条记录（元素 / 链接集合不同 ⇒ 候选集不同 ⇒ 键不同）。
                "body_key": refine_sidecar.body_key(key_body),
                "source": outcome.source,
                "kept": list(outcome.lines),
                # ⚠️ **元素 / 链接也是模型选的**（H-41 阶段 2）：语义模式
                # 下它们**没有条数上限**，那条 10 / 4 的硬顶就是截断。
                "elements": [
                    {"role": r, "name": n} for r, n in outcome.elements
                ],
                "links": [
                    {"text": t, "href": h} for t, h in outcome.links
                ],
                "dropped": outcome.dropped,
                "candidates": outcome.candidates,
                # ⚠️ **两笔账**（H-41）：「一共有多少候选」与「实际给了
                # 模型多少」是两个事实——混算成 ``dropped`` 就分不出
                # 「模型不想要」与「我们自己没给它看」。
                "candidates_shown": outcome.candidates_shown,
                "error": outcome.error,
                "call": dict(outcome.call),
                # 分段精炼统计（输入侧切分）：分段数 / 失败段数。
                # 失败段按安全回退**整段保留**，所以「有些段失败」不等于
                # 「这条没精炼」——两者要在旁挂里分得开。
                "chunks_total": outcome.chunks_total,
                "chunks_failed": outcome.chunks_failed,
                # ⚠️ **逐条记协议版本**：渲染层靠它分「这条是三段协议
                # 产出的」与「这条只选了正文」。老协议只有正文 ⇒ 语义
                # 渲染不能用它选元素 ⇒ 整条回退全文。
                # 「正文用模型的、元素用规则的」那种混口径观察）。
                "protocol": (
                    refine_sidecar.ENTRY_PROTOCOL
                    if semantic
                    else refine_sidecar.ENTRY_PROTOCOL_LEGACY
                ),
            }
        if budget_hit:
            # ⚠️ **这一份的条目一条都不落盘**（`continue` 掉了）——
            # 所以**不能**把它们算进最终计数：报表说「成功 55」而盘上
            # 只有 47 条，就是这条纪律被破了（「静默少一半是本仓库最贵
            # 的那类 bug」）。单算一份，报出来。
            emit(f"[预算用尽] {path.name} 之后不再精炼"
                  f"（--max-calls {max_calls}）："
                  f"已算的 {sum(local.values())} 条**不落盘**，训练观察保留全文")
            skipped += 1
            discarded += sum(local.values())
            if progress is not None:
                progress.event({
                    "event": "archive_done",
                    "written": False,
                    "budget_hit": True,
                    "entries": sum(local.values()),
                })
            continue
        entries = {job[0]: entries[job[0]] for job in jobs}
        tally.update(local)
        retried += sum(
            1 for e in entries.values()
            if (e.get("call") or {}).get("retried")
        )
        payload = refine_sidecar.make_payload(
            path.name, entries, prompt_version=REFINE_PROMPT_VERSION,
        )
        refine_sidecar.write_sidecar(
            refine_sidecar.sidecar_path(out_dir, path.name), payload,
        )
        written += 1
        if progress is not None:
            progress.event({
                "event": "archive_done",
                "written": True,
                "entries": len(entries),
                # 有分段失败的条目数（安全回退，压缩率会降）。
                "chunks_failed": sum(
                    1 for e in entries.values() if e.get("chunks_failed")
                ),
            })

    return RefineReport(
        calls_used=calls_used,
        attempts_used=attempts_used,
        written=written,
        skipped=skipped,
        discarded=discarded,
        retried=retried,
        chunk_fallbacks=chunk_fallbacks,
        budget_hit=budget_hit,
        tally=tally,
        attempted=attempted,
        failed_attempted=failed_attempted,
        fail_reasons=fail_reasons,
    )


def _refine_reason_head(error: str) -> str:
    """精炼失败的**原因类别**（不是全文）。

    ⚠️ **只取前缀**：模型质量类的错误文本里可能带页面正文片段，
    全文打出来既吵又漏页面内容。

    ⚠️ ``http`` 保留状态码（``http:401`` 与 ``http:404`` 的处置方向
    完全不同：一个是凭据过期，一个是模型名写错）。
    """
    text = str(error or "").strip()
    if not text:
        return "未记录原因"
    prefix, _, rest = text.partition(":")
    prefix = prefix.strip().lower()
    if prefix == "http":
        code = "".join(ch for ch in rest if ch.isdigit())[:3]
        return f"http:{code}" if code else "http"
    if prefix in ("transport", "circuit", "budget", "shape"):
        return prefix
    return "模型质量"


def _refine_limit(spec: Any, *, semantic: bool = False) -> int | None:
    """训练视图没有字数上限；保留参数形状供既有调用方透传。"""
    return None


def _refine_inputs(
    spec: Any,
    *,
    semantic: bool,
) -> tuple[str, str, int | None, list[tuple[str, str]], list[tuple[str, str]]]:
    """这条观察的精炼输入。

    Returns:
        ``(键正文, 候选正文, 上限, 元素候选, 链接候选)``。

    ⚠️ **两份正文不是同一个东西**（H-41 阶段 2）：

    - **键正文** = 完整正文（``spec.body``）——旁挂按它**加候选集**算键
      （:func:`trajectory_pipeline.common.refine_sidecar.selection_key`），
      渲染层也按**同一份**算（两边必须一致，否则「按 A 的候选集去查
      B 的精炼」⇒ 白跑一趟）。
    - **候选正文** = 只在「这次真的渲染正文」时才是完整正文——读步
      （``interactive`` / ``links``）**不渲染正文** ⇒ 不摆正文候选给
      模型。模型选了**不渲染**的东西 ⇒ 渲染层逐字核对不过 ⇒ 整条回退
      ⇒ 白花一次调用，还多一条「模型不听话」的假账。

    ⚠️ **元素 / 链接候选与渲染层同一份**
    （:mod:`trajectory_pipeline.common.view_candidates`）——两份实现漂了
    不报错，只是「模型报的第 7 号」与「渲染层找的第 7 号」不是同一个
    东西 ⇒ 训练样本里出现「模型选了 A、渲染层放进 B」。
    ⇒ 这份候选集**同时是索引键的一部分** ⇒ 两边必须**逐字一致**。

    ⚠️ **语义模式才摆元素 / 链接**；legacy 模式的精炼只管正文。
    """
    from trajectory_pipeline.common import view_candidates
    from trajectory_pipeline.common.elements import vocabulary_of_archive_elements

    obs = spec.observation or {}
    has_body, has_elements, has_links = view_candidates.read_blocks(
        obs.get("read")
    )
    full_body = str(spec.body or "")
    cand_body = full_body if has_body else ""
    elements: list[tuple[str, str]] = []
    links: list[tuple[str, str]] = []
    if semantic:
        raw_elements = list(obs.get("interactive_elements") or ())
        raw_links = list(obs.get("links") or ())
        if has_elements:
            elements = [
                (c.role, c.name)
                for c in view_candidates.element_candidates(
                    raw_elements,
                    vocabulary=vocabulary_of_archive_elements(raw_elements),
                    filter_noise=False,
                    deduplicate=False,
                    drop_short=False,
                )
            ]
        if has_links:
            links = [
                (c.text, c.href)
                for c in view_candidates.link_candidates(
                    raw_links, filter_noise=False, deduplicate=False,
                )
            ]
    return (
        full_body,
        cand_body,
        _refine_limit(spec, semantic=semantic),
        elements,
        links,
    )
