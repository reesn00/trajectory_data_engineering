"""六态状态机——**评分项级别**的状态与判定优先级。

设计方案：``docs/设计方案/14-模型轨迹评估数据契约与双轨映射.md`` §3。

为什么不复用 ``kind``
--------------------
现有评分器的 ``kind`` 是**单条评分器内部**的口径（``scored`` /
``scored_unverified`` / ``undetermined`` / ``not_evaluated``），它回答
「这次判读出了什么」。报表要回答的是另一个问题：**这个评分项在本条轨迹
上到底成立不成立**——「没有对象」与「后端挂了」是两件事，前者不该被
读成失败，后者不该被读成缺数据。

六态就是把这个区分写死：

- :data:`SCORED` —— 有对象、证据充分，正常出分；
- :data:`SCORED_UNVERIFIED` —— 有对象、证据不可核但无矛盾，按 G-9 出保守分；
- :data:`UNDETERMINED` —— **能力故障**（LLM 不可用 / 输出不可解析）；
- :data:`UNTESTABLE` —— **没有对象**（无分母、无金标、无必需元数据）；
- :data:`ARBITRATION` —— G-6，落不了档，交人工；
- :data:`INVALID` —— 轨迹或评分项结构不可评。

四条硬约束
----------
1. **只有前两态允许有 ``score``**。``undetermined`` / ``untestable`` /
   ``arbitration`` / ``invalid`` 带分数，就是把「判不出」读成「有分」；
2. ``scored_unverified`` 只允许 **4 / 5** 档——它是「未核」的保守分，
   不是「核过之后给个低分」；低分必须来自 ``scored``；
3. 不落分的项**必须写清原因**（空理由的 ``untestable`` 与「忘了填」同形）；
4. 轨迹级状态**独立于**六态，由 :func:`trajectory_status` 聚合。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Sequence

# ── 六态 ──────────────────────────────────────────────────────────

SCORED = "scored"
SCORED_UNVERIFIED = "scored_unverified"
UNDETERMINED = "undetermined"
UNTESTABLE = "untestable"
ARBITRATION = "arbitration"
INVALID = "invalid"

#: 六态全集的**固定顺序**（报表按它排序；换序会让历史对比错位）。
STATES: tuple[str, ...] = (
    SCORED,
    SCORED_UNVERIFIED,
    UNDETERMINED,
    UNTESTABLE,
    ARBITRATION,
    INVALID,
)

#: 允许带分数的状态。
SCORE_STATES: frozenset[str] = frozenset({SCORED, SCORED_UNVERIFIED})

#: 不允许带分数的状态。
NULL_SCORE_STATES: frozenset[str] = frozenset(STATES) - SCORE_STATES

#: 分数范围（rubric 五档）。
MIN_SCORE = 1
MAX_SCORE = 5

#: ``scored_unverified`` 允许的**保守档**。
UNVERIFIED_SCORES: frozenset[int] = frozenset({4, 5})


# ── 轨迹级状态 ────────────────────────────────────────────────────

STATUS_SCORED = "scored"
STATUS_PARTIAL = "partial"
STATUS_FAILED = "failed"
STATUS_ARBITRATION = "arbitration"
STATUS_INVALID = "invalid"

#: 轨迹级状态全集。
TRAJECTORY_STATUSES: tuple[str, ...] = (
    STATUS_SCORED,
    STATUS_PARTIAL,
    STATUS_FAILED,
    STATUS_ARBITRATION,
    STATUS_INVALID,
)

#: **一票否决维度**（rubric G-1）：只有这两维的 ``scored`` 1 档才把整条
#: 轨迹判成 ``failed``。``scored_unverified`` 的 4/5 档不触发。
VETO_DIMENSIONS: tuple[str, ...] = ("D-5", "D-10")


# ── 判定优先级 ────────────────────────────────────────────────────


def decide_state(
    *,
    fatal: bool = False,
    arbitration: bool = False,
    testable: bool = True,
    backend_ok: bool = True,
    unverified: bool = False,
) -> str:
    """按设计方案 §3.2 的**固定优先级**给出状态，命中即停。

    顺序是「结构 → 仲裁 → 有没有对象 → 后端在不在 → 证据可不可核」。
    顺序一变，语义就变：先判 ``backend_ok`` 会把「没有金标」读成
    「LLM 挂了」，先判 ``testable`` 会把「轨迹结构坏了」读成「缺数据」。

    Args:
        fatal: 轨迹（或该评分项）有 ``fatal`` 级结构错误。
        arbitration: 触发 G-6 的仲裁条件。
        testable: 有对象、有分母、有金标、必需元数据齐备。
        backend_ok: 评测后端可用且输出可解析。
        unverified: 证据不可核但无矛盾（G-9）。
    """
    if fatal:
        return INVALID
    if arbitration:
        return ARBITRATION
    if not testable:
        return UNTESTABLE
    if not backend_ok:
        return UNDETERMINED
    if unverified:
        return SCORED_UNVERIFIED
    return SCORED


# ── 评分项结果 ────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class ItemState:
    """一个评分项的六态结果。

    :attr:`dimension` 是维度名（``D-4`` …），用于一票否决与报表排序——
    六态本身**不绑定**维度，同一个状态在每一维上的含义相同。
    """

    dimension: str
    state: str
    score: int | None = None
    reasons: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.state not in STATES:
            raise ValueError(f"认不出的六态 {self.state!r}——已知：{list(STATES)}")
        if self.state in NULL_SCORE_STATES:
            if self.score is not None:
                raise ValueError(
                    f"{self.dimension} 落 {self.state!r} 时不允许有分数（得到 "
                    f"{self.score!r}）——「判不出」不等于「得了分」"
                )
            if not self.reasons:
                raise ValueError(
                    f"{self.dimension} 落 {self.state!r} 时必须写清原因"
                    "（空理由与「忘了填」同形）"
                )
            return
        if not isinstance(self.score, int) or isinstance(self.score, bool):
            raise ValueError(f"{self.dimension} 落 {self.state!r} 时必须有整数分数")
        if not MIN_SCORE <= self.score <= MAX_SCORE:
            raise ValueError(
                f"{self.dimension} 的分数 {self.score} 不在 "
                f"{MIN_SCORE}–{MAX_SCORE} 之间"
            )
        if self.state == SCORED_UNVERIFIED and self.score not in UNVERIFIED_SCORES:
            raise ValueError(
                f"{self.dimension} 落 scored_unverified 只允许 "
                f"{sorted(UNVERIFIED_SCORES)} 档（得到 {self.score}）——"
                "低分必须来自核过的 scored，不能借「未核」给低分"
            )

    @property
    def scorable(self) -> bool:
        """这一项有没有出分。"""
        return self.state in SCORE_STATES

    @property
    def is_veto(self) -> bool:
        """这一项是否触发 rubric G-1 的一票否决。"""
        return (
            self.dimension in VETO_DIMENSIONS
            and self.state == SCORED
            and self.score == 1
        )

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "dimension": self.dimension,
            "state": self.state,
            "score": self.score,
            "reasons": list(self.reasons),
        }
        return out


def item_of_verdict(dimension: str, verdict: Any) -> ItemState:
    """现有评分器的 verdict → :class:`ItemState`。

    ``kind`` 的映射是**唯一一处**（见设计方案 §3.1）：

    =========================  ==========================
    verdict.kind               六态
    =========================  ==========================
    ``scored``                 :data:`SCORED`
    ``scored_unverified``      :data:`SCORED_UNVERIFIED`
    ``undetermined``           :data:`UNDETERMINED`
    ``not_evaluated``          :data:`UNTESTABLE`（没有对象）
    其他                        :data:`UNDETERMINED`（不猜）
    =========================  ==========================

    ⚠️ ``scored_unverified`` 带 **<4** 的分数时**不照抄**：允许分数是
    4/5，越界说明评分器违约 ⇒ 落 ``undetermined`` 并把违约写进理由。
    照抄会让「未核的 3 分」进报表，而报表读者无从知道它不该存在。
    """
    kind = str(getattr(verdict, "kind", "") or "")
    score = getattr(verdict, "score", None)
    reasons = tuple(str(r) for r in (getattr(verdict, "reasons", ()) or ()))
    if kind == SCORED:
        if not isinstance(score, int) or isinstance(score, bool):
            return ItemState(dimension, UNDETERMINED, None, reasons + (
                "评分器落 scored 但没给整数分数——判不出，不猜",))
        return ItemState(dimension, SCORED, score, reasons)
    if kind == SCORED_UNVERIFIED:
        if score not in UNVERIFIED_SCORES:
            return ItemState(dimension, UNDETERMINED, None, reasons + (
                f"评分器落 scored_unverified 但分数是 {score!r}——"
                "该态只允许 4/5 档，越界不照抄",))
        return ItemState(dimension, SCORED_UNVERIFIED, score, reasons)
    if kind == UNDETERMINED:
        return ItemState(dimension, UNDETERMINED, None, reasons or (
            "评分器落 undetermined 且未写原因",))
    if kind == "not_evaluated":
        return ItemState(dimension, UNTESTABLE, None, reasons or (
            "评分器落 not_evaluated——本维没有可评对象",))
    return ItemState(dimension, UNDETERMINED, None, reasons + (
        f"认不出的 verdict kind {kind!r}——不猜，落 undetermined",))


# ── 轨迹级聚合 ────────────────────────────────────────────────────


def trajectory_status(
    items: Iterable[ItemState],
    *,
    required: Sequence[str] = (),
    fatal: bool = False,
) -> str:
    """把一条轨迹的评分项聚合成轨迹级状态（设计方案 §3.4）。

    ⚠️ **``untestable`` / ``undetermined`` 不是通过**：只要还有必需项没出分，
    轨迹就是 ``partial``，不是 ``scored``。

    Args:
        items: 本条轨迹**全部**评分项（含逐站点项）。
        required: 必需维度名。空 = 要求所有出现的项都出分。
        fatal: 轨迹是否有 ``fatal`` 级结构错误。
    """
    rows = list(items)
    if fatal:
        return STATUS_INVALID
    if any(r.state == ARBITRATION for r in rows):
        return STATUS_ARBITRATION
    if any(r.is_veto for r in rows):
        return STATUS_FAILED
    if required:
        scored_dims = {r.dimension for r in rows if r.scorable}
        if all(dim in scored_dims for dim in required):
            return STATUS_SCORED
        return STATUS_PARTIAL
    if rows and all(r.scorable for r in rows):
        return STATUS_SCORED
    return STATUS_PARTIAL


__all__ = [
    "ARBITRATION",
    "INVALID",
    "ItemState",
    "MAX_SCORE",
    "MIN_SCORE",
    "NULL_SCORE_STATES",
    "SCORED",
    "SCORED_UNVERIFIED",
    "SCORE_STATES",
    "STATES",
    "STATUS_ARBITRATION",
    "STATUS_FAILED",
    "STATUS_INVALID",
    "STATUS_PARTIAL",
    "STATUS_SCORED",
    "TRAJECTORY_STATUSES",
    "UNDETERMINED",
    "UNTESTABLE",
    "UNVERIFIED_SCORES",
    "VETO_DIMENSIONS",
    "decide_state",
    "item_of_verdict",
    "trajectory_status",
]
