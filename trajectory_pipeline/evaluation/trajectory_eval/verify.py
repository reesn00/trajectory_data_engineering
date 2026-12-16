"""轨道 B：现场核验编排——**只访问轨迹里记过的站点 URL，不重跑模型动作**。

设计方案：``docs/设计方案/14-模型轨迹评估数据契约与双轨映射.md`` §4。

四个边界
--------
1. **不重走搜索链**。请求的只有 ``SiteUnit.site_url``（候选站点地址）；
   轨迹里记录的播放页 URL **不请求**——它可能过期、可能带签名/凭据，
   而现场自己的播放页地址由现场链路重新走一遍得到（§4.3）。
2. **凭据红线 fail-closed**。URL 命中凭据特征或敏感 query 时
   **不访问、不落盘、不打分**，并且**不把 URL 写进任何结果字段**——
   落盘的理由串里也不能有它，否则红线就从后门破了。
3. **可比性先行**。验证驱动与轨迹 ``driver`` 不一致 ⇒
   ``comparable=False``，B 项一律 ``untestable``、只报 drift（§4.4）。
4. **B 坏不拖 A**。会话失效 / 超时 / 预算耗尽都只把**本站**记成
   ``unavailable``；A 轨的报表不受影响，整批评估不中断。

预算与缓存
----------
- ``budget_sec`` 是**一条轨迹**的现场核验总时长（默认 300s）；
- ``per_site_timeout_sec`` 是单站上限；
- ``max_sites`` 是单条轨迹最多核验几个站点（按站点顺序取前 N 个）；
- 缓存按 ``(host, path)`` 归一后**只缓存成功结果**——超时/驱动故障是
  「这一次没成」，缓存下来会让后面的轨迹永远看不到真实结果。
"""

from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Mapping, Protocol, Sequence
from urllib.parse import parse_qsl, urlsplit

from trajectory_pipeline.executor.archive import scan_credentials
from trajectory_pipeline.executor.branches import RunLedger, SiteOutcome
from trajectory_pipeline.executor.steps.search import Candidate
from trajectory_pipeline.executor.steps.visit import visit_site
from trajectory_pipeline.perception.base import Observation, Perceptor
from trajectory_pipeline.evaluation.trajectory_eval import parse as parsemod
from trajectory_pipeline.evaluation.trajectory_eval import report as rpt

#: 现场核验状态（与 :mod:`report` 同名常量，**不另起一套**）。
VERIFY_OK = rpt.VERIFY_OK
VERIFY_UNAVAILABLE = rpt.VERIFY_UNAVAILABLE
VERIFY_NOT_COMPARABLE = rpt.VERIFY_NOT_COMPARABLE

#: URL query 里一旦出现这些键就**不访问**。它们不是「可能的凭据」，
#: 而是**会话凭据的常见键名**——URL 进了日志/报表就等于把会话交出去。
SENSITIVE_QUERY_KEYS: frozenset[str] = frozenset({
    "cookie",
    "authorization",
    "auth",
    "access_token",
    "id_token",
    "refresh_token",
    "password",
    "passwd",
    "pwd",
    "session",
    "sessionid",
    "jsessionid",
})


class VerificationUnavailable(RuntimeError):
    """执行层不可用（驱动没起、会话失效、驱动名认不出）。"""


class PageDriverLike(Protocol):
    """只用到 ``visit_site`` 依赖的那几个方法，便于注入测试替身。"""

    async def observe(self, *, max_chars: int | None = None) -> Observation: ...
    async def goto(self, url: str) -> Any: ...
    async def click(self, **kwargs: Any) -> Any: ...
    async def new_tab(self, url: str) -> str: ...
    async def close_tab(self, tab_id: str) -> Any: ...


@dataclass(frozen=True, slots=True)
class VerificationConfig:
    """现场核验的预算与驱动选择。"""

    #: 验证驱动名；空 = 跟随轨迹的 ``driver``（可比性最高）。
    driver: str = ""
    max_sites: int = 5
    budget_sec: float = 300.0
    per_site_timeout_sec: float = 60.0
    max_chars: int = 20_000


@dataclass(frozen=True, slots=True)
class SiteVerification:
    """一个站点的现场核验结果（**内部产物**，不进报表的 JSON）。"""

    unit_id: str
    status: str
    driver: str = ""
    comparable: bool = False
    reason: str = ""
    #: 实际请求的 URL。**凭据命中时为空**（红线：URL 不落盘）。
    requested_url: str = ""
    outcome: SiteOutcome | None = None
    site_obs: Observation | None = None
    player_obs: Observation | None = None
    cached: bool = False
    elapsed_sec: float = 0.0
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        return self.status == VERIFY_OK

    @property
    def verified_branch(self) -> str | None:
        """现场分支；``None`` = 成功（与 :class:`SiteOutcome` 同义）。"""
        return self.outcome.branch if self.outcome is not None else None


# ── 红线与可比性 ──────────────────────────────────────────────────


def credential_reason(url: str) -> str:
    """URL 是不是踩了凭据红线。空串 = 干净。

    ⚠️ 返回串里**不含 URL 本身**：这个理由会进报表，而「因为带凭据所以
    不访问」的条目把 URL 抄进去，等于亲手把凭据写进产物。
    """
    text = str(url or "")
    if not text:
        return ""
    if scan_credentials(text):
        return "URL 命中凭据特征——按红线不访问、不落盘、不打分"
    try:
        query = urlsplit(text).query
    except ValueError:
        return "URL 无法解析——按不可用处理"
    for key, _value in parse_qsl(query, keep_blank_values=True):
        if key.strip().lower() in SENSITIVE_QUERY_KEYS:
            return (
                f"URL 的 query 里带会话凭据键 {key.strip().lower()!r}"
                "——按红线不访问、不落盘、不打分"
            )
    return ""


def normalize_key(url: str) -> tuple[str, str]:
    """缓存键：``(host, path)``（丢 query / fragment / 末尾斜杠）。"""
    try:
        parts = urlsplit(str(url or ""))
    except ValueError:
        return "", ""
    return (
        (parts.hostname or "").lower(),
        (parts.path or "").rstrip("/"),
    )


def resolve_driver_kind(record: Any, config: VerificationConfig) -> str:
    """验证驱动名：``config.driver`` 显式优先，否则跟随轨迹。"""
    return (config.driver or str(getattr(record, "driver", "") or "")).strip()


def is_comparable(record: Any, driver_kind: str) -> bool:
    """验证驱动与轨迹驱动是否一致（§4.4 第一行）。"""
    trajectory = str(getattr(record, "driver", "") or "").strip()
    return bool(driver_kind) and trajectory == driver_kind


# ── 单站核验 ──────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class _Attempt:
    outcome: SiteOutcome | None
    site_obs: Observation | None
    player_obs: Observation | None
    notes: tuple[str, ...]


async def _attempt(
    driver: PageDriverLike,
    perceptor: Perceptor,
    url: str,
    *,
    title: str,
    task_id: str,
    max_chars: int,
) -> _Attempt:
    """跑一遍 ``visit_site`` 并把它落下的结论收回来。

    ⚠️ ``allow_site_search=False``：**不重走搜索链**（设计 §0 不变量 1）。
    首页型候选在这里会走「找控件 → 无控件」的标准链，而不是站内搜索——
    那是核验口径的一部分，不是遗漏。
    """
    ledger = RunLedger(task_id=task_id)
    candidate = Candidate(url=url, text=title, rank=1)
    result = await visit_site(
        driver,  # type: ignore[arg-type]
        perceptor,
        ledger,
        candidate,
        max_chars=max_chars,
        allow_site_search=False,
        title=title,
    )
    outcome = ledger.outcomes[-1] if ledger.outcomes else None
    # ``visit_site`` 的 notes 是排错现场（导航失败原因 / 挑战页标记），
    # 只留**前若干条**：它们是给人看的，不是判据。
    notes = tuple((result.notes or ())[:8])
    return _Attempt(
        outcome=outcome,
        site_obs=result.site_obs,
        player_obs=result.player_obs,
        notes=notes,
    )


# ── 编排 ──────────────────────────────────────────────────────────


class SiteVerifier:
    """按预算与缓存逐个站点跑现场核验。**驱动与会话由调用方持有**。"""

    def __init__(
        self,
        driver: PageDriverLike,
        perceptor: Perceptor | None = None,
        *,
        config: VerificationConfig | None = None,
        clock: Any = None,
        cache: dict[tuple[str, str], SiteVerification] | None = None,
    ) -> None:
        self._driver = driver
        self._perceptor = perceptor
        self._config = config or VerificationConfig()
        self._clock = clock or time.monotonic
        #: 只缓存成功结果。跨轨迹共享时由调用方传入同一个 dict——
        #: 同一站点在一批里核一次就够，且**失败不缓存**（见模块头）。
        self._cache: dict[tuple[str, str], SiteVerification] = (
            {} if cache is None else cache
        )

    async def verify(
        self,
        units: Sequence[parsemod.SiteUnit],
        *,
        record: Any,
        perceptor: Perceptor | None = None,
    ) -> dict[str, SiteVerification]:
        """一条轨迹的全部站点 → ``unit_id -> SiteVerification``。

        每个站点都会有一条结果（**不静默丢弃**）：没核验的也写清
        ``unavailable`` 与原因。

        ``perceptor`` 按轨迹覆盖：LLM 感知器要注入目标片名
        （:func:`~trajectory_pipeline.perception.factory.build_perceptor`），
        而片名是每条轨迹各自的。
        """
        judge = perceptor or self._perceptor
        if judge is None:
            raise VerificationUnavailable("现场核验没有感知器——无法判定页面")
        config = self._config
        driver_kind = resolve_driver_kind(record, config)
        comparable = is_comparable(record, driver_kind)
        deadline = self._clock() + max(0.0, config.budget_sec)
        out: dict[str, SiteVerification] = {}

        for index, unit in enumerate(units):
            if index >= max(0, config.max_sites):
                out[unit.unit_id] = SiteVerification(
                    unit_id=unit.unit_id,
                    status=VERIFY_UNAVAILABLE,
                    driver=driver_kind,
                    comparable=False,
                    reason=(
                        f"超出单条轨迹的核验上限（max_sites={config.max_sites}）"
                        "——没核验不等于站点有问题"
                    ),
                )
                continue
            out[unit.unit_id] = await self._verify_one(
                unit,
                record=record,
                judge=judge,
                driver_kind=driver_kind,
                comparable=comparable,
                deadline=deadline,
            )
        return out

    async def _verify_one(
        self,
        unit: parsemod.SiteUnit,
        *,
        record: Any,
        judge: Perceptor,
        driver_kind: str,
        comparable: bool,
        deadline: float,
    ) -> SiteVerification:
        config = self._config
        url = unit.site_url

        reason = credential_reason(url)
        if reason:
            return SiteVerification(
                unit_id=unit.unit_id,
                status=VERIFY_UNAVAILABLE,
                driver=driver_kind,
                comparable=False,
                reason=reason,
                # 红线：**URL 不落任何字段**。
            )
        if not url:
            return SiteVerification(
                unit_id=unit.unit_id,
                status=VERIFY_UNAVAILABLE,
                driver=driver_kind,
                comparable=False,
                reason="轨迹里这个站点没有候选 URL——没有可请求的地址",
            )

        key = normalize_key(url)
        cached = self._cache.get(key)
        if cached is not None:
            return SiteVerification(
                unit_id=unit.unit_id,
                status=cached.status,
                driver=cached.driver,
                comparable=cached.comparable,
                reason=cached.reason,
                requested_url=cached.requested_url,
                outcome=cached.outcome,
                site_obs=cached.site_obs,
                player_obs=cached.player_obs,
                cached=True,
                notes=cached.notes,
            )

        remaining = deadline - self._clock()
        if remaining <= 0:
            return SiteVerification(
                unit_id=unit.unit_id,
                status=VERIFY_UNAVAILABLE,
                driver=driver_kind,
                comparable=False,
                reason=(
                    f"现场核验预算耗尽（budget_sec={config.budget_sec}）"
                    "——没核验不等于站点有问题"
                ),
                requested_url=url,
            )

        timeout = min(config.per_site_timeout_sec, remaining)
        started = self._clock()
        try:
            attempt = await asyncio.wait_for(
                _attempt(
                    self._driver,
                    judge,
                    url,
                    title=str(getattr(record, "title", "") or ""),
                    task_id=str(getattr(record, "task_id", "") or ""),
                    max_chars=config.max_chars,
                ),
                timeout=timeout,
            )
        except asyncio.TimeoutError:
            return SiteVerification(
                unit_id=unit.unit_id,
                status=VERIFY_UNAVAILABLE,
                driver=driver_kind,
                comparable=False,
                reason=f"现场核验超时（{timeout:.0f}s）——站点可能只是慢",
                requested_url=url,
                elapsed_sec=self._clock() - started,
            )
        except VerificationUnavailable as exc:
            return SiteVerification(
                unit_id=unit.unit_id,
                status=VERIFY_UNAVAILABLE,
                driver=driver_kind,
                comparable=False,
                reason=f"现场核验执行层不可用：{exc}",
                requested_url=url,
                elapsed_sec=self._clock() - started,
            )
        except Exception as exc:  # noqa: BLE001 - 单站失败不中断整批
            return SiteVerification(
                unit_id=unit.unit_id,
                status=VERIFY_UNAVAILABLE,
                driver=driver_kind,
                comparable=False,
                reason=f"现场核验失败：{type(exc).__name__}",
                requested_url=url,
                elapsed_sec=self._clock() - started,
            )

        elapsed = self._clock() - started
        notes = list(attempt.notes)
        if unit.play_page_url:
            if credential_reason(unit.play_page_url):
                # 红线：连**理由**里都不带这个 URL。
                notes.append(
                    "轨迹里的播放页 URL 命中凭据——不请求，改从站点 URL 复核")
            else:
                notes.append(
                    "不请求轨迹里的播放页 URL（可能过期），播放页由现场链路重走")
        if attempt.outcome is None:
            return SiteVerification(
                unit_id=unit.unit_id,
                status=VERIFY_UNAVAILABLE,
                driver=driver_kind,
                comparable=False,
                reason="现场链路没有落下任何分支结论（被跳过或中途失败）",
                requested_url=url,
                site_obs=attempt.site_obs,
                player_obs=attempt.player_obs,
                elapsed_sec=elapsed,
                notes=tuple(notes),
            )

        verification = SiteVerification(
            unit_id=unit.unit_id,
            status=VERIFY_OK if comparable else VERIFY_NOT_COMPARABLE,
            driver=driver_kind,
            comparable=comparable,
            reason="" if comparable else (
                f"验证驱动 {driver_kind!r} 与轨迹驱动 "
                f"{str(getattr(record, 'driver', '') or '')!r} 不一致"
                "——B 项不判，只报 drift"
            ),
            requested_url=url,
            outcome=attempt.outcome,
            site_obs=attempt.site_obs,
            player_obs=attempt.player_obs,
            elapsed_sec=elapsed,
            notes=tuple(notes),
        )
        if verification.ok:
            self._cache[key] = verification
        return verification


# ── 默认驱动装配 ──────────────────────────────────────────────────


@asynccontextmanager
async def default_driver(kind: str) -> AsyncIterator[PageDriverLike]:
    """按 ``kind`` 起一条会话并包成驱动。**整批复用一条会话**。

    与 ``executor.cli`` 的探针工具同粒度（一条命令一条会话）：现场核验
    是**批处理**，每站 launch 一次的代价不可接受。

    Raises:
        VerificationUnavailable: 驱动名不在支持集里，或缺必要的环境配置。
    """
    from trajectory_pipeline.executor.browser.driver_factory import (
        SUPPORTED_KINDS,
        make_driver,
    )

    kind = str(kind or "").strip()
    if kind not in SUPPORTED_KINDS:
        raise VerificationUnavailable(
            f"未知的执行层实现 {kind!r}；可选：{', '.join(SUPPORTED_KINDS)}"
        )
    if kind == "obscura":
        from trajectory_pipeline.executor.browser.mcp_client import McpClient

        try:
            client = McpClient.from_env()
        except Exception as exc:  # noqa: BLE001 - 配置缺失统一折算
            raise VerificationUnavailable(
                f"obscura 会话起不来：{type(exc).__name__}") from exc
        async with client:
            yield make_driver(client, kind="obscura")
        return

    from trajectory_pipeline.executor.browser.camofox_session import CamofoxSession

    try:
        session = await CamofoxSession.launch()
    except Exception as exc:  # noqa: BLE001 - 服务没起等配置缺失
        raise VerificationUnavailable(
            f"camofox 会话起不来：{type(exc).__name__}") from exc
    try:
        yield make_driver(kind="camofox", camofox_session=session)
    finally:
        await session.close()


async def verify_units(
    units: Sequence[parsemod.SiteUnit],
    *,
    record: Any,
    driver: PageDriverLike,
    perceptor: Perceptor,
    config: VerificationConfig | None = None,
) -> dict[str, SiteVerification]:
    """一次性编排（无跨轨迹缓存）——给测试与单条调用用。"""
    return await SiteVerifier(driver, perceptor, config=config).verify(
        units, record=record)


__all__ = [
    "SENSITIVE_QUERY_KEYS",
    "SiteVerification",
    "SiteVerifier",
    "VERIFY_NOT_COMPARABLE",
    "VERIFY_OK",
    "VERIFY_UNAVAILABLE",
    "VerificationConfig",
    "VerificationUnavailable",
    "credential_reason",
    "default_driver",
    "is_comparable",
    "normalize_key",
    "resolve_driver_kind",
    "verify_units",
]
