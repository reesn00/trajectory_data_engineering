"""模型轨迹评估（外部 OpenAI 格式轨迹 → 契约校验 → 双轨评分 → 六态报表）。

设计方案：``trajectory_pipeline/docs/设计方案/14-模型轨迹评估数据契约与双轨映射.md``。

模块边界
--------
``record``  输入契约 ``TrajectoryRecord`` 与消息配对校验；
``gold``    金标 schema、封闭集与唯一命中匹配；
``states``  六态状态机与轨迹级聚合；
``parse``   渲染观察的严格逆解析器 + ``SiteUnit`` 切分；
``verify``  轨道 B 的现场核验编排（预算 / 缓存 / 驱动选择 / 凭据红线）；
``report``  报表结构、指纹与 ``release_decision``；
``bridge``  接现有评分器（D-2/D-3/D-4/D-5/D-6/D-9/D-10）与 ``assert_run``。

两条不越界的纪律
----------------
1. **不重跑模型**：只读轨迹里已经记录的消息与 URL；
2. **两轨不合并**：轨道 A（rubric）与轨道 B（现场核验）并列落表，
   不取平均、不互相覆盖；未运行现场核验时 B 项一律 ``untestable``。
"""

from __future__ import annotations

from trajectory_pipeline.evaluation.trajectory_eval.bridge import (
    default_scorer_fingerprint,
    evaluate_trajectories,
    evaluate_trajectories_verified,
)
from trajectory_pipeline.evaluation.trajectory_eval.gold import (
    GOLD_AMBIGUOUS,
    GOLD_UNMATCHED,
    MATCHED,
    GoldMatch,
    GoldRow,
    GoldSet,
    match_gold,
    parse_gold,
)
from trajectory_pipeline.evaluation.trajectory_eval.parse import (
    ClaimedOutcome,
    SiteUnit,
    parse_observation_text,
    sites_of,
    steps_of,
)
from trajectory_pipeline.evaluation.trajectory_eval.record import (
    Finding,
    TrajectoryRecord,
    ValidationResult,
    parse_record,
    validate_record,
)
from trajectory_pipeline.evaluation.trajectory_eval.report import (
    EvalReport,
    ReleaseDecision,
    SiteReport,
    SiteTrackB,
    TrajectoryReport,
    fingerprint,
    release_decision,
    unavailable_track_b,
)
from trajectory_pipeline.evaluation.trajectory_eval.states import (
    ItemState,
    decide_state,
    item_of_verdict,
    trajectory_status,
)
from trajectory_pipeline.evaluation.trajectory_eval.verify import (
    SENSITIVE_QUERY_KEYS,
    SiteVerification,
    SiteVerifier,
    VerificationConfig,
    VerificationUnavailable,
    credential_reason,
    default_driver,
    is_comparable,
)

__all__ = [
    "GOLD_AMBIGUOUS",
    "GOLD_UNMATCHED",
    "ClaimedOutcome",
    "EvalReport",
    "Finding",
    "GoldMatch",
    "GoldRow",
    "GoldSet",
    "ItemState",
    "MATCHED",
    "ReleaseDecision",
    "SiteReport",
    "SiteTrackB",
    "SiteUnit",
    "SiteVerification",
    "SiteVerifier",
    "TrajectoryRecord",
    "TrajectoryReport",
    "ValidationResult",
    "VerificationConfig",
    "VerificationUnavailable",
    "SENSITIVE_QUERY_KEYS",
    "decide_state",
    "credential_reason",
    "default_driver",
    "default_scorer_fingerprint",
    "evaluate_trajectories",
    "evaluate_trajectories_verified",
    "fingerprint",
    "is_comparable",
    "item_of_verdict",
    "match_gold",
    "parse_gold",
    "parse_observation_text",
    "parse_record",
    "release_decision",
    "sites_of",
    "steps_of",
    "trajectory_status",
    "unavailable_track_b",
    "validate_record",
]
