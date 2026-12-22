"""Batch execution with injected session, model and archive dependencies."""
from __future__ import annotations

from contextlib import AsyncExitStack, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .agent_loop import AgentBudget
from .archive import CredentialLeak, P1Archive
from .browser.page_driver import DriverSessionError
from .orchestrator import RunRecord
from .plan import LoadedPlan, PlannedTask
from .task_events import TaskEvents


@dataclass(frozen=True)
class BatchTask:
    task_id: str
    title: str
    user_prompt: str
    provenance: Mapping[str, Any]
    search_query: str | None = None
    persona_id: str | None = None
    run_id: str | None = None
    trajectory_id: str | None = None


def agent_budget(steps: int | None) -> AgentBudget:
    if steps is None:
        return AgentBudget()
    if steps <= 0:
        raise ValueError(
            f"--max-steps 必须是正数，收到 {steps!r}。0 或负数会产出"
            "「一步都没走、看起来正常的空批」"
        )
    return AgentBudget(max_steps=steps, max_llm_calls=max(1, int(steps * 1.5)))


def select_tasks(plan: LoadedPlan, limit: int | None) -> tuple[PlannedTask, ...]:
    return plan.tasks[:limit] if limit else plan.tasks


def validate_tasks(tasks: Sequence[PlannedTask], discovery_path: str) -> bool:
    """Validate before opening sessions. Return whether agent mode is mandatory."""
    scoped = any(t.retrieval_mode != "single_title" for t in tasks)
    if scoped and discovery_path != "direct":
        raise ValueError("聚合和未知片名任务需要 agent 执行器及 direct 发现路径")
    missing = [t.task_id for t in tasks
               if t.retrieval_mode == "single_title" and not (t.title or "").strip()]
    if missing:
        raise ValueError(f"计划里有 {len(missing)} 条没有片名：{', '.join(missing)}。"
                         "片名是判断点 ① 的唯一判据来源，拿 task_id 顶替会产出"
                         "自洽而全错的负样本，且不报错。重跑 gen 生成计划。")
    return scoped


def planned_task(task: PlannedTask, contract: Mapping[str, Any]) -> BatchTask:
    return BatchTask(task.task_id, task.title or "", task.prompt_text,
                     {"output_contract": dict(contract), **task.provenance},
                     task.search_query, task.persona_id)


@dataclass
class BatchResult:
    records: list[RunRecord] = field(default_factory=list)
    failed: list[tuple[str, str]] = field(default_factory=list)
    archives: list[Path] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return bool(self.records) and not self.failed and all(
            getattr(r, "judgement_trustworthy", True) for r in self.records
        )


def _describe_failure(exc: BaseException) -> str:
    """把异常压成**一行人话**——给人看的那一列。

    **只描述，不吞**：调用方决定是记账（这一条跳过、其余继续）还是中止
    （整批停）。仅供旧入口显示，禁止将异常原文写入台账。
    """
    text = str(exc).strip()
    head = text.splitlines()[0] if text else ""
    name = type(exc).__name__
    line = f"{name}: {head}" if head else name
    return line[:240]


def _note_close_failures(
    driver: Any,
    failed: list[tuple[str, str]],
    *,
    key: str,
    label: str,
    rec: RunRecord | None = None,
    emit: Callable[[str], None] = print,
) -> None:
    """**会话收尾的失败必须上报**（2026-11-11，all80 事故 P0-2 · 缺口 B）。

    关不掉的页**仍然占着上游 tab 配额**（实测配额 = 100，跨 session 全局）
    ⇒ 下一批从更低的余量起步 ⇒ 进失败清单（⇒ **退出码非 0**）
    + 进该条的 ``warnings``（⇒ 存档里看得见）。

    ⚠️ **成功与失败两条路都要调**（缺口 B）：原来这个检查只在
    「run 正常收口」之后做 ⇒ 而**恰恰是 run 失败的时候**（执行层炸了）
    最可能有关页失败 ⇒ 那一路直接 ``continue`` 跳过 ⇒ 关页失败
    **不进失败清单** ⇒ 下一批从更低的余量起步且**无痕**。

    ⚠️ **调用时机**：必须在**会话已经收尾之后**调——``close_failures``
    是 ``session.close()`` 跑完才有的读数（关页失败在那一刻才被记下）。
    ⇒ 调用点必须在驱动上下文**退出之后**。

    ⚠️ **``rec`` 给了才写 warnings**：失败的那条**不落盘**（没有存档可写），
    只进失败清单 + 日志。
    """
    close_failures = tuple(getattr(driver, "close_failures", ()) or ())
    if not close_failures:
        return
    detail = "；".join(close_failures[:3])
    if rec is not None:
        rec.warnings.append(
            f"会话收尾失败：{len(close_failures)} 张页没关掉"
            f"（仍占上游 tab 配额）: {detail}"
        )
    failed.append((key, f"会话收尾失败 {len(close_failures)} 张页"))
    emit(f"[FAIL] {label}：会话收尾失败"
          f"（{len(close_failures)} 张页没关掉，仍占上游配额）")


def _mark_judgement_untrusted(rec: RunRecord, breaker) -> bool:
    """熔断打开 ⇒ 这条 run 的**判分不可信**（2026-11-11，H-31）。

    ⚠️ **判分不可信 ≠ 没跑成**：这条 run 跑完了、动作流与观察都在，
    但**判断点全程 fail-closed** ⇒ 它记下的分支**不是站点的性质**，
    是「判不出来」。⇒ 它**不许进负样本池、不许进训练集**，
    但**证据本身要留着**（人工复核要看的就是它）。

    返回是否标记了（没熔断 ⇒ 不标记）。
    """
    if not getattr(breaker, "open", False):
        return False
    rec.judgement_trustworthy = False
    rec.warnings.append(
        f"{breaker.reason()}——**本条判分不可信**（判断点全程 fail-closed，"
        f"分支不是站点的性质）⇒ **不进负样本池、不进训练集**"
    )
    return True



async def execute_batch(
    tasks: Sequence[BatchTask], *, batch_id: str, archive: P1Archive,
    open_driver: Callable, make_orchestrator: Callable, breaker: Any,
    on_written: Callable[[RunRecord, Path, str], None] | None = None,
    emit: Callable[[str], None] = print,
) -> BatchResult:
    """Keep per-task failures isolated. Only the writer decides pool membership."""
    result = BatchResult()
    for n, task in enumerate(tasks, 1):
        manual = task.persona_id is None
        key = f"{task.task_id} {task.title}" if manual else task.task_id
        label = (f"[{task.task_id}] {task.title}" if manual
                 else f"[{n}/{len(tasks)}] {task.task_id}")
        rec = None
        async with AsyncExitStack() as stack:
            try:
                driver = await stack.enter_async_context(open_driver())
            except ValueError:
                raise
            except Exception as exc:
                result.failed.append((key, _describe_failure(exc)))
                emit(f"[FAIL] {label}：浏览器没起来（{_describe_failure(exc)}）——本条跳过，继续下一条")
                continue
            orch = make_orchestrator(driver, task.title)
            emit(label if manual else f"{label} | {task.persona_id} | {task.title}")
            kwargs = dict(user_prompt=task.user_prompt, provenance=dict(task.provenance))
            if task.search_query is not None:
                kwargs["search_query"] = task.search_query
            try:
                events = (TaskEvents(archive.root, batch_id=batch_id, task_id=task.task_id,
                                     run_id=task.run_id, trajectory_id=task.trajectory_id)
                          if task.trajectory_id else None)
                capture = (events.capture(task.user_prompt, task.title, dict(task.provenance))
                           if events else nullcontext())
                with capture:
                    rec = await orch.run(task.task_id, task.title, **kwargs)
                if events:
                    rec.event_manifest = events.finish(rec.to_json())
            except Exception as exc:
                rec = None
                result.failed.append((key, _describe_failure(exc)))
                why = "执行层故障" if isinstance(exc, DriverSessionError) else "这一条没跑成"
                emit(f"[FAIL] {label}：{why}（{_describe_failure(exc)}）——这一条没跑成、不落盘，继续下一条")
        _note_close_failures(driver, result.failed, key=key, label=label, rec=rec, emit=emit)
        if rec is None:
            continue
        _mark_judgement_untrusted(rec, breaker)
        result.records.append(rec)
        try:
            if task.run_id is not None:
                if rec.run_id not in ("", task.run_id) or rec.batch_id not in ("", batch_id):
                    raise ValueError("采集记录身份冲突")
                rec.run_id, rec.batch_id = task.run_id, batch_id
                path = archive.write(rec, task_id=task.task_id, batch_id=batch_id,
                                     run_id=task.run_id)
            else:
                path = archive.write(rec, task_id=task.task_id, batch_id=batch_id)
        except CredentialLeak:
            if manual:
                raise  # preserve manual CLI failure semantics
            result.failed.append((key, "CredentialLeak: 内容命中凭据特征，已拒绝写盘"))
            emit(f"[FAIL] {label}：内容命中凭据特征，已拒绝写盘（这一条不落盘）——继续下一条")
            continue
        result.archives.append(path)
        if on_written:
            on_written(rec, path, task.task_id)
    return result
