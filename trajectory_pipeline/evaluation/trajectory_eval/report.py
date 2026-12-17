"""输出契约：`EvalReport` 与 ``release_decision``。

设计方案：``docs/设计方案/14-模型轨迹评估数据契约与双轨映射.md`` §1.4 / §4。

四条输出约束（缺一条报表就不能用来做决定）
------------------------------------------
1. **每个输入轨迹恰好一条**——不允许静默丢弃。不可评的轨迹也要有一条
   ``status="invalid"`` 的记录，否则「跑了 50 条、报表 47 条」没人看得见；
2. **每个评分项必须有 ``state``**——六态由 :class:`~.states.ItemState` 保证；
3. **双轨并列**：``track_a``（rubric）与 ``track_b``（现场核验）各占一块，
   **不合并、不平均、不互相覆盖**；
4. **``release_decision`` 与分数分列**——分数回答「做得多好」，放行回答
   「能不能发」，两者合成一个总分就再也分不开了。

``untestable`` / ``undetermined`` **都不算通过**：只要还有轨迹停在
``partial``，放行结论就是 ``insufficient``（证据不足），不是 ``go``。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from trajectory_pipeline.evaluation.trajectory_eval.states import (
    ItemState,
    SCORE_STATES,
    STATUS_ARBITRATION,
    STATUS_FAILED,
    STATUS_INVALID,
    STATUS_SCORED,
    TRAJECTORY_STATUSES,
)

#: 报表契约版本。
SCHEMA_VERSION = 1

#: 放行结论三态。**``insufficient`` 不是 ``go``**：测不成不等于通过。
DECISION_GO = "go"
DECISION_PAUSE = "pause"
DECISION_INSUFFICIENT = "insufficient"

DECISIONS: tuple[str, ...] = (DECISION_GO, DECISION_PAUSE, DECISION_INSUFFICIENT)

#: 现场核验状态（轨道 B）。未运行即 ``unavailable``。
VERIFY_OK = "ok"
VERIFY_UNAVAILABLE = "unavailable"
VERIFY_NOT_COMPARABLE = "not_comparable"

#: 漂移分类（设计方案 §4.5）。
DRIFT_SAME = "same"
DRIFT_DRIFT = "drift"
DRIFT_CONFLICT = "conflict"
DRIFT_NOT_COMPARABLE = "not_comparable"
DRIFT_UNAVAILABLE = "unavailable"

DRIFTS: tuple[str, ...] = (
    DRIFT_SAME, DRIFT_DRIFT, DRIFT_CONFLICT,
    DRIFT_NOT_COMPARABLE, DRIFT_UNAVAILABLE,
)


def fingerprint(payload: Any) -> str:
    """输入的稳定指纹（``sha256``，键序无关）。"""
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class SiteTrackB:
    """一个站点的**轨道 B**（现场核验）结果。

    未运行现场核验时全部为 ``unavailable`` + ``untestable``——**不拿轨道 A
    的结果顶替**，也不给默认分。
    """

    verification_status: str = VERIFY_UNAVAILABLE
    verified_branch: str | None = None
    drift: str = DRIFT_UNAVAILABLE
    items: Mapping[str, ItemState] = field(default_factory=dict)
    note: str = ""

    def __post_init__(self) -> None:
        if self.verification_status not in (
            VERIFY_OK, VERIFY_UNAVAILABLE, VERIFY_NOT_COMPARABLE):
            raise ValueError(
                f"认不出的核验状态 {self.verification_status!r}")
        if self.drift not in DRIFTS:
            raise ValueError(f"认不出的漂移分类 {self.drift!r}")

    def to_json(self) -> dict[str, Any]:
        return {
            "verification_status": self.verification_status,
            "verified_branch": self.verified_branch,
            "drift": self.drift,
            "items": {k: v.to_json() for k, v in self.items.items()},
            "note": self.note,
        }


def unavailable_track_b(reason: str = "现场核验未运行") -> SiteTrackB:
    """未运行现场核验时的轨道 B——每项 ``untestable``，理由写清。"""
    return SiteTrackB(
        verification_status=VERIFY_UNAVAILABLE,
        drift=DRIFT_UNAVAILABLE,
        items={
            dim: ItemState(dim, "untestable", None, (reason,))
            for dim in ("D-4", "D-5", "D-6", "D-10")
        },
        note=reason,
    )


@dataclass(frozen=True, slots=True)
class SiteReport:
    """一个站点的两轨结果。"""

    unit_id: str
    site_url: str
    play_page_url: str
    track_a: Mapping[str, ItemState] = field(default_factory=dict)
    track_b: SiteTrackB = field(default_factory=unavailable_track_b)
    trajectory_branch: str | None = None
    gold_state: str = ""
    gold_id: str = ""
    notes: tuple[str, ...] = ()

    def to_json(self) -> dict[str, Any]:
        return {
            "unit_id": self.unit_id,
            "site_url": self.site_url,
            "play_page_url": self.play_page_url,
            "trajectory_branch": self.trajectory_branch,
            "gold_state": self.gold_state,
            "gold_id": self.gold_id,
            "track_a": {k: v.to_json() for k, v in self.track_a.items()},
            "track_b": self.track_b.to_json(),
            "notes": list(self.notes),
        }


@dataclass(frozen=True, slots=True)
class TrajectoryReport:
    """一条轨迹的报表行。"""

    trajectory_id: str
    task_id: str
    status: str
    findings: tuple[Mapping[str, Any], ...] = ()
    fatal: bool = False
    run_asserts: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    sample_items: Mapping[str, ItemState] = field(default_factory=dict)
    sites: tuple[SiteReport, ...] = ()
    veto: bool = False
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.status not in TRAJECTORY_STATUSES:
            raise ValueError(f"认不出的轨迹状态 {self.status!r}")

    def items(self) -> tuple[ItemState, ...]:
        """本条轨迹的全部评分项（样本级 + 站点级轨道 A）。"""
        out = list(self.sample_items.values())
        for site in self.sites:
            out.extend(site.track_a.values())
        return tuple(out)

    def scored(self) -> tuple[ItemState, ...]:
        return tuple(i for i in self.items() if i.state in SCORE_STATES)

    def to_json(self) -> dict[str, Any]:
        return {
            "trajectory_id": self.trajectory_id,
            "task_id": self.task_id,
            "status": self.status,
            "validation": {
                "findings": [dict(f) for f in self.findings],
                "fatal": self.fatal,
            },
            "run_asserts": {k: dict(v) for k, v in self.run_asserts.items()},
            "sample_items": {k: v.to_json() for k, v in self.sample_items.items()},
            "sites": [s.to_json() for s in self.sites],
            "veto": self.veto,
            "notes": list(self.notes),
        }


@dataclass(frozen=True, slots=True)
class ReleaseDecision:
    """放行结论。**与分数分列**，不合成总分。"""

    decision: str
    reasons: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.decision not in DECISIONS:
            raise ValueError(f"认不出的放行结论 {self.decision!r}")
        if not self.reasons:
            raise ValueError("放行结论必须写清理由（空理由与「没判」同形）")

    def to_json(self) -> dict[str, Any]:
        return {"decision": self.decision, "reasons": list(self.reasons)}


@dataclass(frozen=True, slots=True)
class EvalReport:
    """整份报表。"""

    trajectories: tuple[TrajectoryReport, ...] = ()
    rubric_version: str = ""
    scorer_fingerprint: str = ""
    input_fingerprint: str = ""
    schema_version: int = SCHEMA_VERSION
    model_metrics: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.rubric_version:
            raise ValueError("报表必须带 rubric_version")
        if not self.scorer_fingerprint:
            raise ValueError("报表必须带 scorer_fingerprint")
        if not self.input_fingerprint:
            raise ValueError("报表必须带 input_fingerprint")
        seen = [t.trajectory_id for t in self.trajectories]
        if len(seen) != len(set(seen)):
            raise ValueError("trajectories[] 里出现重复 trajectory_id")

    @property
    def release(self) -> ReleaseDecision:
        return release_decision(self)

    def to_json(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "rubric_version": self.rubric_version,
            "scorer_fingerprint": self.scorer_fingerprint,
            "input_fingerprint": self.input_fingerprint,
            "trajectories": [t.to_json() for t in self.trajectories],
            "model_metrics": dict(self.model_metrics),
            "release_decision": self.release.to_json(),
        }


def release_decision(report: EvalReport) -> ReleaseDecision:
    """放行判定。

    顺序即优先级（命中即停，理由不叠加成一锅）：

    1. 任一轨迹 ``invalid`` / ``arbitration`` / ``failed`` 或带 ``veto`` → ``pause``；
    2. 任一轨迹的批次级断言 ``status == "不通过"`` → ``pause``；
    3. 还有轨迹不是 ``scored``（``partial`` 等）→ ``insufficient``；
    4. 否则 ``go``。

    ⚠️ ``insufficient`` **不是** ``go``：它表示「证据不足以放行」，
    与「判不通过」并列但不同义。
    """
    rows = list(report.trajectories)
    if not rows:
        return ReleaseDecision(DECISION_INSUFFICIENT, ("没有任何轨迹——无对象可放行",))

    native = report.model_metrics.get("native", {})
    blocking: list[str] = []
    if native.get("d10_calibration", {}).get("below_threshold"):
        blocking.append("D-10 人工校准一致率低于上岗线")
    if native.get("blocked"):
        blocking.append("Hermes 运行级断言不通过")
    for row in rows:
        if row.status in (STATUS_INVALID, STATUS_ARBITRATION, STATUS_FAILED):
            blocking.append(f"{row.trajectory_id}: 状态 {row.status}")
        elif row.veto:
            blocking.append(f"{row.trajectory_id}: 触发一票否决")
        for clause, reading in row.run_asserts.items():
            status = str(reading.get("status") or "")
            if status == "不通过":
                blocking.append(f"{row.trajectory_id}: 批次级断言 {clause} 不通过")
    if blocking:
        return ReleaseDecision(DECISION_PAUSE, tuple(blocking))

    unsettled: list[str] = []
    if native.get("incomplete"):
        unsettled.append("Hermes 缺少完整运行、有效目标站或金标对照，或含预览数据")
    for row in rows:
        if row.status != STATUS_SCORED:
            unsettled.append(f"{row.trajectory_id}: 状态 {row.status}")
            continue
        rest = [
            f"{item.dimension}={item.state}"
            for item in row.items() if item.state not in SCORE_STATES
        ]
        if rest:
            unsettled.append(
                f"{row.trajectory_id}: " + "、".join(rest) + " 未出分")
    if unsettled:
        return ReleaseDecision(
            DECISION_INSUFFICIENT,
            tuple(unsettled) + ("测不成 / 判不出都不算通过",),
        )
    return ReleaseDecision(
        DECISION_GO,
        (f"{len(rows)} 条轨迹全部 scored，且没有批次级断言不通过",),
    )


def report_status_of(items: Sequence[ItemState], *, fatal: bool) -> str:
    """辅助：把 ``states.trajectory_status`` 的入参统一成一份。

    放在这里而不是散在调用点：报表行与轨迹级状态必须用**同一个**聚合口径，
    否则「报表说 partial、放行说 scored」这种自相矛盾会在两份代码里各长一半。
    """
    from trajectory_pipeline.evaluation.trajectory_eval.states import (
        trajectory_status,
    )

    return trajectory_status(items, fatal=fatal)


__all__ = [
    "DECISION_GO",
    "DECISION_INSUFFICIENT",
    "DECISION_PAUSE",
    "DECISIONS",
    "DRIFTS",
    "DRIFT_CONFLICT",
    "DRIFT_DRIFT",
    "DRIFT_NOT_COMPARABLE",
    "DRIFT_SAME",
    "DRIFT_UNAVAILABLE",
    "EvalReport",
    "ReleaseDecision",
    "SCHEMA_VERSION",
    "SiteReport",
    "SiteTrackB",
    "TrajectoryReport",
    "VERIFY_NOT_COMPARABLE",
    "VERIFY_OK",
    "VERIFY_UNAVAILABLE",
    "fingerprint",
    "release_decision",
    "report_status_of",
    "unavailable_track_b",
]
