"""D-10 **因子 B（依据陈述）LLM 裁判的接线层**。

它补的是哪一段
--------------
rubric v1.3 把 D-10 拆成两个因子（见 ``scorers/在线视频场景rubric.md`` 的
D-10 卡与 ``scorers/rubric_version.py`` 的 ``D10_*`` 表）：

=====================================  =====================  ==============
因子                                   判据来源               本模块
=====================================  =====================  ==============
**A · 一致性**（结论 vs 人工预核验）    **代码断言**（等价类） 只读，不复算
**B · 依据陈述**（依据准不准）          **LLM 裁判**           **本模块接线**
=====================================  =====================  ==============

因子 A 由 :func:`~...golden.alignment.hard_agreement` 算出（三态），
``golden/builder.py::cmd_agreement`` / ``calibration/snapshot.py`` /
``calibration/d10_readout.py`` 已经在生产链上用它——**本模块不重算 A**，
只把 A 的**状态**喂给 :func:`~...scorers.d10_scorer.score_d10`。

为什么它此前是「零调用方」
--------------------------
``score_d10`` 只吃 :class:`~...D10Case`，要两样本模块负责凑齐的东西：

1. **因子 A 的三态**——来自冻结档的 ``golden.label`` × ``code.branch``；
2. **观察存档**——冻结行**不存** observation（它是测量档，不是取证档），
   必须按 ``(task_id, run_id, url)`` 反查回 P1 存档，再按该站点的
   步区间切片。

⚠️ **观察不是每条都读得到**：读不到时**不猜**。rubric v1.6 起分两类处理：

- 正常行（``source_kind != negative_pool``）读不到现场 ⇒
  ``score_d10`` 落 **4 档 + ``kind="scored_unverified"``**（依据未核；
  这是**缺省值**，不是「依据有瑕疵」）；
- ``negative_pool`` 行按设计没有 P1 存档 ⇒ 仍落 ``undetermined``，
  **不给**保守档（给了会系统性抬高均值）。

裁判不可用 / 输出不可解析 / 依据文本缺失仍落 ``undetermined``
（「裁判没判出来 ≠ 结论错了」）。

与上岗线的关系（**刻意不动**）
------------------------------
D-10 的上岗线（``d10_min_agreement``）读的是**因子 A 的一致率**，不是本模块
的 1–5 档。本模块产出的是**补充读数**（每行一个因子 B 档位 + 依据），
**不改冻结档、不改快照 schema、不改上岗线判定对象**——把因子 B 塞进一致率
会把两个问题（「结论对不对」与「依据说得好不好」）混成一个分母。

封存面纪律
----------
默认**只读调参池**（``HEADLINE_SPLIT``）。持有集（D-C5）与回归集（D-C8）
是封存面。编排入口仅处理调参池。

预演命令::

    python -m trajectory_pipeline.orchestration.cli run -c d10_judge --dry-run

输出（``workspace/calibration/v{N}/``）::

    d10_judge.jsonl        一行一个站点：score / kind / state / factor / reasons
    d10_judge.report.json  计数与「未判定的原因」分布
"""

from __future__ import annotations

import collections
import json
import pathlib
import sys
from typing import Any, Mapping, Sequence

from trajectory_pipeline.evaluation.calibration.d10_readout import (
    GOLDEN_ROOT,
    PIPELINE_ROOT,
    ReadoutError,
    latest_version,
    load_frozen_rows,
)
from trajectory_pipeline.evaluation.calibration.evidence import locate_sample
from trajectory_pipeline.evaluation.golden import rows as rows_mod
from trajectory_pipeline.evaluation.golden.alignment import hard_agreement
from trajectory_pipeline.evaluation.golden.splits import HEADLINE_SPLIT
from trajectory_pipeline.evaluation.judge_backend import judge_client_from_env
from trajectory_pipeline.evaluation.scorers.d10_scorer import (
    D10Case,
    KIND_SCORED,
    KIND_SCORED_UNVERIFIED,
    KIND_UNDETERMINED,
    score_d10,
)
from trajectory_pipeline.llm.client import LLMClient, LLMUnavailable

#: 逐行读数的文件名（落在 ``calibration/v{N}/`` 下）。
D10_JUDGE_FILE = "d10_judge.jsonl"

#: 汇总报告的文件名。
D10_JUDGE_REPORT = "d10_judge.report.json"


class D10JudgeError(RuntimeError):
    """接线层跑不起来（读不到冻结档 / 没配 LLM）——**退 2**，不是「判成 0 分」。"""


# ---------------------------------------------------------------------------
# 取行与取现场
# ---------------------------------------------------------------------------


def select_rows(
    rows: Sequence[Mapping[str, Any]], *, sealed: bool = False
) -> list[dict[str, Any]]:
    """冻结行 ⇒ **站点级、已标注**的行（默认只调参池）。

    判据与 ``calibration/snapshot.iter_site_rows`` / ``d10_readout`` 同口径：
    只有站点级行有 D-10 标的（人核的是站点，代码判的也是站点）。
    轨迹级行先经 :func:`~...golden.rows.expand_site_rows` 摊平——不摊平
    就一个站点都读不到。

    ``sealed=False`` 且行集带档 ⇒ 只留 ``HEADLINE_SPLIT``；行集没有档
    （未冻结）⇒ 不筛，与 ``cmd_agreement`` 的退化口径一致。

    ⚠️ **档可能只记在行级 ``__split__`` 上**（v17/v18 的站点明细条目
    **不带** ``split``）：不把它回填到站点视图，``has_split`` 会恒为假
    ⇒ 封存面（holdout / regression）会被静默读进来。回填只补空值，
    站点自带的档（老形状）优先。
    """
    site: list[dict[str, Any]] = []
    for row in rows:
        row_split = str(row.get("__split__") or "")
        for view in rows_mod.site_rows(row):
            if not view.get("golden"):
                continue
            if row_split and not str(view.get("split") or ""):
                view = {**view, "split": row_split}
            site.append(view)
    has_split = any(str(s.get("split") or "") for s in site)
    if has_split and not sealed:
        site = [
            s for s in site
            if str(s.get("split") or "") == HEADLINE_SPLIT
        ]
    return site


def observation_for_row(
    row: Mapping[str, Any], *, p2_root: pathlib.Path | str | None = None
) -> tuple[Mapping[str, Any] | None, str]:
    """站点行 ⇒ ``(该站点末条观察, 没读到时的原因)``。

    末条观察 = **得出结论那一刻的页面**（站点步区间的最后一步）——因子 B
    判的是「这条依据说的是不是那一页上真有的东西」。

    ⚠️ **读不到就给 ``(None, 原因)``，不给空 dict**：空 dict 会让
    ``score_d10._observation_usable`` 读成「正文与交互元素皆空」，那是一个
    **可判但判负**的形态；读不到归档是另一个形态（fail-closed，不出分档）。
    """
    located = locate_sample(row, p2_root=p2_root)
    if not located.get("url_found"):
        return None, str(located.get("note") or "没有定位到这一页的现场")
    sample = located.get("sample")
    if not isinstance(sample, Mapping):
        return None, str(located.get("note") or "存档读不出样本")
    six = sample.get("six")
    observations = (
        list(six.get("observations") or ())
        if isinstance(six, Mapping) else []
    )
    site = located.get("site")
    site = site if isinstance(site, Mapping) else {}
    start = int(site.get("step_start") or 0)
    end = int(site.get("step_end") or 0)
    sliced = observations[start:end]
    if not sliced:
        return None, "这一页的步区间里没有观察（切片为空）"
    return sliced[-1], ""


def build_case(
    row: Mapping[str, Any],
    observation: Mapping[str, Any] | None = None,
) -> D10Case:
    """站点行 + 观察 ⇒ :class:`D10Case`（**只装事实**）。

    因子 A 的状态**由代码算**（``hard_agreement``），不从行里读现成标签——
    等价类表是唯一真源，读别人算好的三态会让两处口径分家。
    """
    golden = row.get("golden")
    golden = golden if isinstance(golden, Mapping) else {}
    code = row.get("code")
    code = code if isinstance(code, Mapping) else {}
    agreement = hard_agreement(golden.get("label"), code.get("branch"))
    site_url = str(row.get("url") or row.get("site_url") or "")
    return D10Case(
        state=agreement.state,
        site_url=site_url,
        code_branch=str(code.get("branch") or ""),
        code_branch_label=str(code.get("branch_label") or ""),
        code_evidence=str(code.get("evidence") or ""),
        code_question=str(code.get("question") or ""),
        gold_label=str(golden.get("label") or ""),
        gold_label_label=str(golden.get("label_label") or ""),
        gold_note=str(golden.get("note") or ""),
        observation=observation,
        # ``negative_pool`` 行按设计没有 P1 存档——不是采集缺件，
        # 读不到现场时不许落保守档（rubric v1.6）。
        observation_expected=(
            str(row.get("source_kind") or "") != "negative_pool"
        ),
    )


# ---------------------------------------------------------------------------
# 判读
# ---------------------------------------------------------------------------


def judge_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    llm_client: LLMClient,
    p2_root: pathlib.Path | str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """逐站点跑因子 B，返回 ``(逐行读数, 汇总)``。

    ⚠️ **不吞异常**：``score_d10`` 自己不抛（LLM 失败也落 undetermined），
    本函数只做装配与记账。
    """
    verdicts: list[dict[str, Any]] = []
    located = 0
    for row in rows:
        observation, note = observation_for_row(row, p2_root=p2_root)
        located += 1 if observation is not None else 0
        case = build_case(row, observation)
        verdict = score_d10(case, llm_client=llm_client)
        verdicts.append(
            {
                "golden_id": str(row.get("golden_id") or ""),
                "dimension": "d10",
                "score": verdict.score,
                "kind": verdict.kind,
                "state": verdict.state,
                "factor": verdict.factor,
                "evidence": verdict.evidence,
                "confidence": verdict.confidence,
                "reasons": list(verdict.reasons),
                "site_url": case.site_url,
                "code_branch": case.code_branch,
                "gold_label": case.gold_label,
                "observation_found": observation is not None,
                "observation_note": note,
            }
        )
    return verdicts, summarize(verdicts, located=located)


def summarize(
    verdicts: Sequence[Mapping[str, Any]], *, located: int
) -> dict[str, Any]:
    """计数汇总——**出档 / 保守未核 / 未判定三分账**，原因并排报。

    只报「出了几档」会把「判不出来」读成「判得少」；把「验证过的 4」与
    「现场不可用的缺省 4」（``scored_unverified``）混在一起，则会把缺省值
    读成裁判结论。两个原因分布都单列，瓶颈才看得清。
    """
    by_kind: collections.Counter[str] = collections.Counter()
    by_state: collections.Counter[str] = collections.Counter()
    by_score: collections.Counter[int] = collections.Counter()
    by_score_verified: collections.Counter[int] = collections.Counter()
    by_score_unverified: collections.Counter[int] = collections.Counter()
    reasons: collections.Counter[str] = collections.Counter()
    unverified_reasons: collections.Counter[str] = collections.Counter()
    for verdict in verdicts:
        kind = str(verdict.get("kind") or "")
        by_kind[kind] += 1
        by_state[str(verdict.get("state") or "")] += 1
        score = verdict.get("score")
        if score is not None:
            by_score[int(score)] += 1
            if kind == KIND_SCORED_UNVERIFIED:
                by_score_unverified[int(score)] += 1
            else:
                by_score_verified[int(score)] += 1
        if kind == KIND_UNDETERMINED:
            first = (verdict.get("reasons") or [""])[0]
            reasons[str(first)] += 1
        elif kind == KIND_SCORED_UNVERIFIED:
            first = (verdict.get("reasons") or [""])[0]
            unverified_reasons[str(first)] += 1
    return {
        "rows": len(verdicts),
        "located": located,
        "scored": by_kind.get(KIND_SCORED, 0),
        "unverified": by_kind.get(KIND_SCORED_UNVERIFIED, 0),
        "undetermined": by_kind.get(KIND_UNDETERMINED, 0),
        "by_kind": dict(sorted(by_kind.items())),
        "by_state": dict(sorted(by_state.items())),
        "by_score": {str(k): by_score[k] for k in sorted(by_score)},
        "by_score_verified": {
            str(k): by_score_verified[k] for k in sorted(by_score_verified)
        },
        "by_score_unverified": {
            str(k): by_score_unverified[k] for k in sorted(by_score_unverified)
        },
        "undetermined_reasons": dict(
            sorted(reasons.items(), key=lambda kv: (-kv[1], kv[0]))
        ),
        "unverified_reasons": dict(
            sorted(unverified_reasons.items(), key=lambda kv: (-kv[1], kv[0]))
        ),
    }


# ---------------------------------------------------------------------------
# 跑批
# ---------------------------------------------------------------------------


def default_out_path(version: int) -> pathlib.Path:
    return PIPELINE_ROOT / "calibration" / f"v{version}" / D10_JUDGE_FILE


def run(
    *,
    version: int = 0,
    golden_root: pathlib.Path | str = GOLDEN_ROOT,
    p2_root: pathlib.Path | str | None = None,
    out: pathlib.Path | str = "",
    limit: int = 0,
    sealed: bool = False,
    llm_client: LLMClient | None = None,
) -> int:
    """跑一批因子 B，落盘并打印汇总。返回进程退出码。

    ``llm_client=None`` ⇒ 从 ``TRAJECTORY_LLM_*`` 建；**一个键都没配** ⇒
    退 2（不是把整批跑成 undetermined 还不说）。
    """
    golden_root_path = pathlib.Path(golden_root)
    try:
        resolved = version or latest_version(golden_root_path)
        rows = load_frozen_rows(golden_root_path, resolved)
    except ReadoutError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2

    selected = select_rows(rows, sealed=sealed)
    if limit > 0:
        selected = selected[:limit]
    if not selected:
        print(
            "错误：选不出站点级已标注行（默认只读调参池；"
            "要读封存面加 --show-sealed）",
            file=sys.stderr,
        )
        return 2

    client = llm_client
    if client is None:
        try:
            client = judge_client_from_env()
        except LLMUnavailable as exc:
            print(f"错误：LLM 配置不完整：{exc}", file=sys.stderr)
            return 2
        if client is None:
            print(
                "错误：因子 B 需要 LLM，但 TRAJECTORY_LLM_* 一个键都没配——"
                "不静默跑成整批 undetermined",
                file=sys.stderr,
            )
            return 2

    verdicts, summary = judge_rows(
        selected, llm_client=client, p2_root=p2_root
    )

    out_path = (
        pathlib.Path(out) if out else default_out_path(resolved)
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        "\n".join(
            json.dumps(v, ensure_ascii=False, sort_keys=True) for v in verdicts
        )
        + ("\n" if verdicts else ""),
        encoding="utf-8",
    )
    report = {
        "version": resolved,
        "dimension": "d10",
        "factor": "B",
        "scope": "all" if sealed else HEADLINE_SPLIT,
        "sealed_shown": bool(sealed),
        "out": str(out_path),
        **summary,
    }
    report_path = out_path.with_name(out_path.stem + ".report.json")
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    print(
        f"D-10 因子 B（v{resolved} · {report['scope']}）"
        f"：{summary['rows']} 行 · 现场定位 {summary['located']}"
        f" · 出档 {summary['scored']}"
        f" · 保守未核 {summary['unverified']}"
        f" · 未判定 {summary['undetermined']}"
    )
    if summary["unverified_reasons"]:
        print("  保守未核原因（前 5）：")
        for reason, count in list(summary["unverified_reasons"].items())[:5]:
            print(f"    {count:>4}  {reason}")
    if summary["undetermined_reasons"]:
        print("  未判定原因（前 5）：")
        for reason, count in list(summary["undetermined_reasons"].items())[:5]:
            print(f"    {count:>4}  {reason}")
    print(f"→ {out_path}")
    print(f"→ {report_path}")
    return 0


__all__ = [
    "D10_JUDGE_FILE",
    "D10_JUDGE_REPORT",
    "D10JudgeError",
    "build_case",
    "default_out_path",
    "judge_rows",
    "observation_for_row",
    "run",
    "select_rows",
    "summarize",
]
