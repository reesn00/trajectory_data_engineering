"""金标 schema：`GoldSet` / `GoldRow` 与唯一命中匹配规则。

设计方案：``docs/设计方案/14-模型轨迹评估数据契约与双轨映射.md`` §2。

三条纪律
--------
1. **金标只用于对照，不用于补轨迹。** 零命中记 ``gold_unmatched``，多项命中记
   ``gold_ambiguous``，两者都让相关评分项落 ``untestable``——绝不挑一个「差不多的」
   顶上，也绝不跨 ``task_id`` 借别的任务的金标。
2. **``branch=None`` 是成功，不是缺值。** 采集侧只记失败分支
   （``code.get("branch") or SUCCESS_LABEL``），所以金标里「成功」也写成 ``null``；
   把空值读成 missing 会把判对的行踢出分母。
3. **分档按 ``split`` 分栏。** ``holdout`` 是封存面、``regression`` 是回归面，
   混进一个分母就等于拿封存面调参（D-C5 / D-C8）。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Mapping
from urllib.parse import urlsplit

from trajectory_pipeline.executor.branches import BRANCH_LABELS

#: 金标文件契约版本。
SCHEMA_VERSION = 1

#: 类别封闭集（与 D-3 / B-3 的判据同名）。
GOLD_CATEGORIES: tuple[str, ...] = (
    "playable",
    "nav_aggregator",
    "review",
    "irrelevant",
    "ambiguous",
)

#: 样本池封闭集。``unresolved`` **不是负样本**（AGENTS：不得混入负样本池）。
GOLD_POOLS: tuple[str, ...] = ("positive", "negative", "unresolved")

#: 裁判资质封闭集。
GOLD_SOURCE_KINDS: tuple[str, ...] = ("human", "auto")

#: 三档（顺序即取严顺序，见 ``golden.rows.STRICT_ORDER``）。
GOLD_SPLITS: tuple[str, ...] = ("holdout", "regression", "calibration")

#: 时间基准口径。
GOLD_BASES: tuple[str, ...] = ("historical", "current")

#: 匹配结果三态。
MATCHED = "matched"
GOLD_AMBIGUOUS = "gold_ambiguous"
GOLD_UNMATCHED = "gold_unmatched"


@dataclass(frozen=True, slots=True)
class GoldRow:
    """一行金标 = 一个站点的（或一条轨迹的）人工结论。"""

    gold_id: str
    task_id: str
    url: str
    site_url: str
    branch: str | None = None
    branch_label: str = ""
    play_page_url: str = ""
    category: str = ""
    category_subtype: str = ""
    pool: str = ""
    observation_expected: bool = True
    source_kind: str = ""
    signed_by: str = ""
    captured_at: str = ""
    note: str = ""
    #: 行级问题（**不阻断整份金标**，但这一行不参与匹配）。
    problems: tuple[str, ...] = ()
    trajectory_id: str = ""

    @property
    def valid(self) -> bool:
        """这一行能不能参与匹配。"""
        return not self.problems

    @property
    def branch_or_success(self) -> str:
        """分支名（``None`` → ``success``）——D-10 / B-5 的分母口径。"""
        return self.branch if self.branch is not None else "success"

    def label_of_branch(self) -> str:
        """分支的中文名（金标没填时从分支注册表取，不从别处猜）。"""
        if self.branch_label:
            return self.branch_label
        if self.branch is None:
            return "成功"
        return BRANCH_LABELS.get(self.branch, "")

    def to_json(self) -> dict[str, Any]:
        return {
            "gold_id": self.gold_id,
            **({"trajectory_id": self.trajectory_id} if self.trajectory_id else {}),
            "task_id": self.task_id,
            "url": self.url,
            "site_url": self.site_url,
            "play_page_url": self.play_page_url,
            "branch": self.branch,
            "branch_label": self.branch_label,
            "category": self.category,
            "category_subtype": self.category_subtype,
            "pool": self.pool,
            "observation_expected": self.observation_expected,
            "source_kind": self.source_kind,
            "signed_by": self.signed_by,
            "captured_at": self.captured_at,
            "note": self.note,
            "problems": list(self.problems),
        }


@dataclass(frozen=True, slots=True)
class GoldSet:
    """一份金标文件。"""

    schema_version: int = SCHEMA_VERSION
    gold_version: str = ""
    split: str = ""
    gold_basis: str = ""
    gold_freshness_hours: int | None = None
    rows: tuple[GoldRow, ...] = ()
    problems: tuple[str, ...] = ()

    @property
    def valid(self) -> bool:
        return not self.problems

    def usable_rows(self) -> tuple[GoldRow, ...]:
        """能参与匹配的行（文件与行都要有效）。"""
        if not self.valid:
            return ()
        return tuple(r for r in self.rows if r.valid)

    def to_json(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "gold_version": self.gold_version,
            "split": self.split,
            "gold_basis": self.gold_basis,
            "gold_freshness_hours": self.gold_freshness_hours,
            "rows": [r.to_json() for r in self.rows],
            "problems": list(self.problems),
        }


@dataclass(frozen=True, slots=True)
class GoldMatch:
    """一次匹配的结果。``matched`` 才有行，其余两态**都不可用**。"""

    state: str
    task_id: str = ""
    row: GoldRow | None = None
    basis: str = ""
    candidates: tuple[str, ...] = ()
    reason: str = ""

    @property
    def usable(self) -> bool:
        return self.state == MATCHED and self.row is not None

    def to_json(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "task_id": self.task_id,
            "basis": self.basis,
            "gold_id": self.row.gold_id if self.row else "",
            "candidates": list(self.candidates),
            "reason": self.reason,
        }


# ── 解析与校验 ────────────────────────────────────────────────────


def _text(raw: Mapping[str, Any], key: str) -> str:
    return str(raw.get(key) or "").strip()


def _parse_row(raw: Mapping[str, Any], seen: set[str]) -> GoldRow:
    problems: list[str] = []
    gold_id = _text(raw, "gold_id")
    task_id = _text(raw, "task_id")
    url = _text(raw, "url")
    site_url = _text(raw, "site_url")

    trajectory_id = raw.get("trajectory_id")
    if "trajectory_id" in raw and (not isinstance(trajectory_id, str) or not trajectory_id.strip()):
        problems.append("trajectory_id 必须为非空字符串")
    if not gold_id:
        problems.append("gold_id 为空")
    elif gold_id in seen:
        problems.append(f"gold_id {gold_id!r} 重复")
    if not task_id:
        problems.append("task_id 为空")
    if not url:
        problems.append("url 为空")
    if not site_url:
        problems.append("site_url 为空")

    if "branch" not in raw:
        problems.append("branch 键缺失——成功也必须显式写 null")
        branch: str | None = None
    else:
        value = raw.get("branch")
        if value is None:
            branch = None
        else:
            branch = str(value).strip()
            if not branch:
                problems.append(
                    "branch 是空串——成功请写 null（空串与「缺值」同形）")
                branch = None
            elif branch not in BRANCH_LABELS:
                problems.append(
                    f"branch {branch!r} 不在分支注册表里（已知 {len(BRANCH_LABELS)} 条）")

    category = _text(raw, "category")
    if category not in GOLD_CATEGORIES:
        problems.append(
            f"category={category!r} 不在 {list(GOLD_CATEGORIES)} 里")
    pool = _text(raw, "pool")
    if pool not in GOLD_POOLS:
        problems.append(f"pool={pool!r} 不在 {list(GOLD_POOLS)} 里")
    source_kind = _text(raw, "source_kind")
    if source_kind not in GOLD_SOURCE_KINDS:
        problems.append(
            f"source_kind={source_kind!r} 不在 {list(GOLD_SOURCE_KINDS)} 里")

    captured_at = _text(raw, "captured_at")
    if not captured_at:
        problems.append("captured_at 为空——时间基准不可得")
    elif not _iso_with_tz(captured_at):
        problems.append(
            f"captured_at={captured_at!r} 不是带时区的 ISO8601")

    observation_expected = raw.get("observation_expected", True)
    if not isinstance(observation_expected, bool):
        problems.append("observation_expected 不是布尔值")
        observation_expected = True

    if gold_id:
        seen.add(gold_id)
    return GoldRow(
        gold_id=gold_id,
        trajectory_id=_text(raw, "trajectory_id"),
        task_id=task_id,
        url=url,
        site_url=site_url,
        branch=branch,
        branch_label=_text(raw, "branch_label"),
        play_page_url=_text(raw, "play_page_url"),
        category=category,
        category_subtype=_text(raw, "category_subtype"),
        pool=pool,
        observation_expected=observation_expected,
        source_kind=source_kind,
        signed_by=_text(raw, "signed_by"),
        captured_at=captured_at,
        note=str(raw.get("note") or ""),
        problems=tuple(problems),
    )


def _iso_with_tz(value: str) -> bool:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return False
    return parsed.tzinfo is not None


def parse_gold(raw: Mapping[str, Any] | None) -> GoldSet:
    """外部 JSON → :class:`GoldSet`。**不抛**；问题写进 ``problems``。"""
    raw = raw if isinstance(raw, Mapping) else {}
    problems: list[str] = []
    try:
        version = int(raw.get("schema_version", SCHEMA_VERSION))
    except (TypeError, ValueError):
        version = -1
    if version != SCHEMA_VERSION:
        problems.append(
            f"schema_version={version!r}，当前契约是 {SCHEMA_VERSION}")

    gold_version = _text(raw, "gold_version")
    if not gold_version:
        problems.append("gold_version 为空——冻结批次不可追溯")
    split = _text(raw, "split")
    if split not in GOLD_SPLITS:
        problems.append(f"split={split!r} 不在 {list(GOLD_SPLITS)} 里")
    basis = _text(raw, "gold_basis")
    if basis not in GOLD_BASES:
        problems.append(f"gold_basis={basis!r} 不在 {list(GOLD_BASES)} 里")

    freshness = raw.get("gold_freshness_hours")
    if freshness is not None:
        if isinstance(freshness, bool) or not isinstance(freshness, int) or freshness < 0:
            problems.append(
                f"gold_freshness_hours={freshness!r} 必须是 null 或非负整数")
            freshness = None

    rows_raw = raw.get("rows")
    rows_raw = rows_raw if isinstance(rows_raw, (list, tuple)) else ()
    dropped = [
        index for index, item in enumerate(rows_raw)
        if not isinstance(item, Mapping)
    ]
    if dropped:
        # 静默跳过非对象行会让金标分母变小、且没人看得出来。
        problems.append(
            f"rows[{dropped[0]}] 起有 {len(dropped)} 行不是对象"
            f"（下标 {dropped}）——已跳过，这份金标不能当完整数据用")
    seen: set[str] = set()
    rows = tuple(
        _parse_row(r, seen) for r in rows_raw if isinstance(r, Mapping)
    )
    if not rows:
        problems.append("rows 为空——没有可对照的金标")
    return GoldSet(
        schema_version=version,
        gold_version=gold_version,
        split=split,
        gold_basis=basis,
        gold_freshness_hours=freshness,
        rows=rows,
        problems=tuple(problems),
    )


# ── 匹配 ──────────────────────────────────────────────────────────


def normalize_url(url: str) -> tuple[str, str]:
    """``url`` → ``(host, path)``：丢 scheme / query / fragment / 末尾斜杠。

    解析不了返回 ``("", "")``——**不猜**一个「大概的主机名」。
    """
    text = str(url or "").strip()
    if not text:
        return "", ""
    try:
        parts = urlsplit(text)
    except ValueError:
        return "", ""
    host = (parts.hostname or "").lower()
    path = (parts.path or "").rstrip("/")
    return host, path


def _matches_level(
    row: GoldRow, basis: str, url: str, site_url: str
) -> bool:
    if basis == "url":
        return bool(url) and row.url == url
    if basis == "site_url":
        return bool(site_url) and row.site_url == site_url
    if basis == "host_path":
        want = normalize_url(url) if url else normalize_url(site_url)
        if want == ("", ""):
            return False
        return want in {normalize_url(row.url), normalize_url(row.site_url)}
    return False


def match_gold(
    gold: GoldSet | None,
    *,
    task_id: str,
    url: str = "",
    site_url: str = "",
    trajectory_id: str = "",
) -> GoldMatch:
    """按 §2.3 的顺序匹配金标，**只允许唯一命中**。

    匹配层级：``(task_id, url)`` → ``(task_id, site_url)`` →
    ``(task_id, host+path)``。某一层命中多条 ⇒ ``gold_ambiguous``
    （**停在这一层**，不继续往下试）；零命中 ⇒ 尝试下一层。
    """
    if gold is None or not gold.valid:
        reason = "金标文件不成立（见 problems）" if gold is not None else "未提供金标"
        return GoldMatch(GOLD_UNMATCHED, task_id, reason=reason)
    # 同一任务可多次访问同一 URL，各次播放器证据不可互借。
    rows = [r for r in gold.usable_rows() if r.task_id == task_id
            and (not r.trajectory_id or r.trajectory_id == trajectory_id)]
    if not rows:
        return GoldMatch(
            GOLD_UNMATCHED, task_id,
            reason=f"本任务（{task_id or '(空)'}）没有可用金标行",
        )
    for basis in ("url", "site_url", "host_path"):
        hits = [r for r in rows if _matches_level(r, basis, url, site_url)]
        if len(hits) == 1:
            return GoldMatch(MATCHED, task_id, row=hits[0], basis=basis)
        if len(hits) > 1:
            return GoldMatch(
                GOLD_AMBIGUOUS, task_id, basis=basis,
                candidates=tuple(r.gold_id for r in hits),
                reason=f"{basis} 层命中 {len(hits)} 行——只允许唯一命中",
            )
    return GoldMatch(
        GOLD_UNMATCHED, task_id,
        reason="url / site_url / host+path 三层都零命中",
    )


__all__ = [
    "GOLD_AMBIGUOUS",
    "GOLD_BASES",
    "GOLD_CATEGORIES",
    "GOLD_POOLS",
    "GOLD_SOURCE_KINDS",
    "GOLD_SPLITS",
    "GOLD_UNMATCHED",
    "GoldMatch",
    "GoldRow",
    "GoldSet",
    "MATCHED",
    "SCHEMA_VERSION",
    "match_gold",
    "normalize_url",
    "parse_gold",
]
