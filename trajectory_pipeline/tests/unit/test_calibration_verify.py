"""C-08 内环验证器的守门测试。

设计来源：``docs/设计方案/16-评估器与rubric双向校准回路方案.md`` §5.1（四条判据）·
§9.4（C-08）· §10（验收信号）。

守的是五件事：

1. **H1-α 回放必须驳回**：修 4 / 伤 6 / 净 −2 那次若当时有这门，
   会当场被拦下——尤其第四条（回归集 ``regressed == 0``）与前两条
   （净改善、无类回归）各自独立生效；
2. **总数变好不能盖住类回归**：净 +5 但某一类 F1 掉了 → 照样驳回；
3. **判不了 ≠ 通过**：``not_evaluable`` 的必判项即驳回；同桶清零在
   没有分诊数据时**不参与判定**，但**不许标成 pass**；
4. **不可比的输入直接退 2**（键重复 / 换过档 / 回归集键集或金标变了 /
   schema 不同）——不能把它们算成"回归 0 条"这个绿色结论；
5. **同源**：快照默认根与 ``builder.PIPELINE_ROOT`` 同一处，
   verdict 三面归属覆盖 ``snapshot.VERDICTS`` 全集。
"""

import json

import pytest

from trajectory_pipeline.evaluation.calibration import snapshot, verify
from trajectory_pipeline.evaluation.golden import builder
from trajectory_pipeline.evaluation.scorers import thresholds


# ── 夹具 ──────────────────────────────────────────────────────

PAYWALL = "subscription_wall"
SUCCESS = "success"


def _row(
    gid: str,
    *,
    gold: str = SUCCESS,
    branch: str = SUCCESS,
    split: str = "calibration",
    gold_dims: dict | None = None,
    pred_dims: dict | None = None,
    legacy: str = "",
) -> dict:
    row = {
        "golden_id": gid,
        "source_kind": "archive_outcome",
        "task_id": gid.split("__")[0],
        "run_id": "run00001",
        "url": f"https://{gid}.test/",
        "site_url": f"https://{gid}.test/",
        "__split__": split,
        "code": {"branch": branch, "evidence": f"{gid} 的证据"},
        "golden": {
            "label": gold,
            "note": "",
            "dimension_scores": dict(gold_dims or {}),
        },
        "dimension_scores": dict(pred_dims or {}),
        "scores_detail": [
            {"dimension": d, "score": s, "reasons": [f"{d} 理由"]}
            for d, s in (pred_dims or {}).items()
        ],
    }
    if legacy:
        row["golden_id_legacy"] = legacy
    return row


def _snap(
    rows: list[dict],
    *,
    version: int = 7,
    rubric: str = "1.2",
    evaluator: str = "ev0000000001",
    tolerance: int = 1,
) -> dict:
    return snapshot.build_snapshot(
        rows,
        golden_version=version,
        success_label=SUCCESS,
        rubric_version=rubric,
        evaluator_version=evaluator,
        tolerance=tolerance,
    )


def _h1a_pools(
    *,
    fixed: int = 4,
    regressed: int = 6,
    n_paywall: int = 35,
    n_success: int = 36,
    paywall_tp: int = 7,
    n_regression: int = 6,
    n_holdout: int = 2,
    regress_split: str = "regression",
) -> tuple[list[dict], list[dict]]:
    """H1-α 形态的两轮行集合（``fixed`` 条 PAYWALL FN 被修好，``regressed`` 条 SUCCESS 被误伤）。

    数字取自 [11 号附录 A](../../docs/设计方案/11-外部方案对账.md)：
    35 条 PAYWALL 金标里 baseline 只判对 7 条（FN 28），36 条 SUCCESS 全对；
    H1-α 的宽松判据修 4 条 FN、误伤 6 条 SUCCESS。
    """
    base: list[dict] = []
    curr: list[dict] = []
    for i in range(n_paywall):
        gid = f"P{i:03d}__r1__h"
        ok = i < paywall_tp
        base.append(_row(gid, gold=PAYWALL, branch=PAYWALL if ok else SUCCESS))
        curr_ok = ok or (paywall_tp <= i < paywall_tp + fixed)
        curr.append(_row(gid, gold=PAYWALL, branch=PAYWALL if curr_ok else SUCCESS))
    for i in range(n_success):
        gid = f"S{i:03d}__r1__h"
        base.append(_row(gid, gold=SUCCESS, branch=SUCCESS))
        hurt = i >= n_success - regressed
        curr.append(_row(gid, gold=SUCCESS, branch=PAYWALL if hurt else SUCCESS))
    # 回归集：两轮完全相同（冻结纪律：不得改动）
    for i in range(n_regression):
        gid = f"R{i:03d}__r1__h"
        gold = PAYWALL if i % 3 == 0 else SUCCESS
        branch = gold
        base.append(_row(gid, gold=gold, branch=branch, split=regress_split))
        curr.append(_row(gid, gold=gold, branch=branch, split=regress_split))
    # 持有集：两轮相同，只报条数
    for i in range(n_holdout):
        gid = f"H{i:03d}__r1__h"
        base.append(_row(gid, gold=SUCCESS, branch=SUCCESS, split="holdout"))
        curr.append(_row(gid, gold=SUCCESS, branch=SUCCESS, split="holdout"))
    return base, curr


# ── 1. H1-α 回放：修 4 / 伤 6 必须驳回 ────────────────────────


def test_H1α回放_修4伤6_必须驳回():
    base, curr = _h1a_pools(fixed=4, regressed=6)
    report = verify.analyze(_snap(base), _snap(curr))

    calib = report["calibration"]["d10"]
    assert (calib["fixed"], calib["regressed"], calib["net"]) == (4, 6, -2)
    assert report["gate"] == verify.GATE_REJECT
    # 两条独立理由：净改善 ≤ 0，且 SUCCESS 的 F1 掉了（总数与单类分开看）
    assert report["criteria"]["net_improvement"]["status"] == verify.CRITERION_FAIL
    assert report["criteria"]["class_regression"]["status"] == verify.CRITERION_FAIL
    assert report["calibration"]["per_class"]["SUCCESS"]["regressed"] is True
    # 回归集没被动过 → 第四条判据是过的（它是"修 4 伤 6"之外的另一道门）
    assert (
        report["criteria"]["regression_regressed_zero"]["status"]
        == verify.CRITERION_PASS
    )


def test_总数变好但单类F1掉了_照样驳回():
    # 小类才是这类判据的靶子：三类里 PAYWALL 净 +2，而 BROKEN_CONTENT
    # 只有 2 条支撑，坏掉 1 条就把 1.000 拖到 0.667——**总数在涨，单类在塌**
    # （§5.1 第 2 条："PAYWALL recall 掉了不算改善"）。
    base = [
        _row("P000__r1__h", gold=PAYWALL, branch=SUCCESS),
        _row("P001__r1__h", gold=PAYWALL, branch=SUCCESS),
        _row("B000__r1__h", gold="broken", branch="broken"),
        _row("B001__r1__h", gold="broken", branch="broken"),
        _row("R000__r1__h", gold=SUCCESS, branch=SUCCESS, split="regression"),
    ]
    curr = [
        _row("P000__r1__h", gold=PAYWALL, branch=PAYWALL),
        _row("P001__r1__h", gold=PAYWALL, branch=PAYWALL),
        _row("B000__r1__h", gold="broken", branch="broken"),
        _row("B001__r1__h", gold="broken", branch=SUCCESS),
        _row("R000__r1__h", gold=SUCCESS, branch=SUCCESS, split="regression"),
    ]
    report = verify.analyze(_snap(base), _snap(curr))
    assert report["calibration"]["d10"]["net"] == 1
    assert report["criteria"]["net_improvement"]["status"] == verify.CRITERION_PASS
    assert report["calibration"]["per_class"]["BROKEN_CONTENT"]["regressed"] is True
    assert report["criteria"]["class_regression"]["status"] == verify.CRITERION_FAIL
    assert report["gate"] == verify.GATE_REJECT


def test_净改善为0也算不过_阈值是严格大于():
    base, curr = _h1a_pools(fixed=2, regressed=2)
    report = verify.analyze(_snap(base), _snap(curr))
    assert report["calibration"]["d10"]["net"] == 0
    assert report["criteria"]["net_improvement"]["status"] == verify.CRITERION_FAIL
    assert report["gate"] == verify.GATE_REJECT


def test_干净改善_通过():
    base, curr = _h1a_pools(fixed=10, regressed=0)
    report = verify.analyze(_snap(base), _snap(curr))
    assert report["calibration"]["d10"]["net"] == 10
    assert report["criteria"]["class_regression"]["status"] == verify.CRITERION_PASS
    assert report["criteria"]["regression_regressed_zero"]["status"] == verify.CRITERION_PASS
    assert report["gate"] == verify.GATE_PASS
    assert report["reasons"] == []


# ── 2. 回归集（第四条判据） ───────────────────────────────────


def test_回归集反转即驳回_即使头条在改善(tmp_path):
    base, curr = _h1a_pools(fixed=10, regressed=0)
    # 让回归集里一条原本判对的行翻成判错
    target = next(r for r in curr if r["__split__"] == "regression" and r["golden"]["label"] == SUCCESS)
    target["code"]["branch"] = PAYWALL
    report = verify.analyze(_snap(base), _snap(curr))
    assert report["calibration"]["d10"]["net"] == 10
    assert report["regression"]["d10"]["regressed"] == 1
    assert (
        report["criteria"]["regression_regressed_zero"]["status"]
        == verify.CRITERION_FAIL
    )
    assert report["gate"] == verify.GATE_REJECT
    assert any("regression_regressed_zero" in r for r in report["reasons"])


def test_回归集键集不同_直接退2():
    base, curr = _h1a_pools(fixed=10, regressed=0)
    curr = [r for r in curr if r["golden_id"] != "R000__r1__h"]
    with pytest.raises(verify.VerifyError, match="回归集不得改动"):
        verify.analyze(_snap(base), _snap(curr))


def test_回归集金标变了_直接退2():
    base, curr = _h1a_pools(fixed=10, regressed=0)
    target = next(r for r in curr if r["golden_id"] == "R001__r1__h")
    target["golden"]["label"] = PAYWALL
    with pytest.raises(verify.VerifyError, match="金标在两轮之间变了"):
        verify.analyze(_snap(base), _snap(curr))


def test_换过档的行_直接退2():
    base, curr = _h1a_pools(fixed=10, regressed=0)
    moved = next(r for r in curr if r["golden_id"] == "S000__r1__h")
    moved["__split__"] = "regression"
    with pytest.raises(verify.VerifyError, match="换了档"):
        verify.analyze(_snap(base), _snap(curr))


def test_本轮没有回归集_回归门判不了():
    base, curr = _h1a_pools(fixed=10, regressed=0)
    base = [r for r in base if r["__split__"] != "regression"]
    curr = [r for r in curr if r["__split__"] != "regression"]
    report = verify.analyze(_snap(base), _snap(curr))
    crit = report["criteria"]["regression_regressed_zero"]
    assert crit["status"] == verify.CRITERION_NOT_EVALUABLE
    assert "还没切回归集" in crit["detail"]
    # 判不了 ≠ 通过
    assert report["gate"] == verify.GATE_REJECT


# ── 3. 不可比的输入 ──────────────────────────────────────────


def test_schema不同_直接退2():
    base, curr = _h1a_pools(fixed=10, regressed=0)
    b, c = _snap(base), _snap(curr)
    b["schema_version"] = "0"
    with pytest.raises(verify.VerifyError, match="schema 不同"):
        verify.analyze(b, c)


def test_键重复_直接退2():
    base, curr = _h1a_pools(fixed=10, regressed=0)
    b = _snap(base)
    b["entries"].append(dict(b["entries"][0]))
    with pytest.raises(verify.VerifyError, match="出现两条判定"):
        verify.analyze(b, _snap(curr))


def test_缺golden_id_直接退2():
    base, curr = _h1a_pools(fixed=10, regressed=0)
    b = _snap(base)
    b["entries"][0]["golden_id"] = ""
    with pytest.raises(verify.VerifyError, match="缺 golden_id"):
        verify.analyze(b, _snap(curr))


# ── 4. 判不了的三面归属 ──────────────────────────────────────


def test_判不了的条目不计入修好或弄坏():
    """判不了只出现在**软维度**：d10 的 pred 恒有兜底标签。

    ``snapshot._hard_entry`` 的 pred 是 ``code.branch or success_label``——
    分支缺失会被写成 ``success`` 而不是"判不了"（这是快照的既有口径）。
    因此 d10 上不存在 ``ungraded``，而软维度（一侧缺档）会。
    """
    base = [
        # 这一对：基线 d4 有金标没预测（判不了），本轮有预测且一致
        {**_row("A__r1__h", gold_dims={"d4": 4}), "dimension_scores": {}},
        # 这一对：两轮都有，档差超容差（tier_gap → 算错）
        {
            **_row("B__r1__h", gold_dims={"d4": 4}),
            "dimension_scores": {"d4": 4},
        },
        _row("R000__r1__h", gold=SUCCESS, branch=SUCCESS, split="regression"),
        # d10 上凑一条真修好，让净改善为正
        _row("P000__r1__h", gold=PAYWALL, branch=SUCCESS),
    ]
    curr = [
        {**_row("A__r1__h", gold_dims={"d4": 4}), "dimension_scores": {"d4": 4}},
        {
            **_row("B__r1__h", gold_dims={"d4": 4}),
            "dimension_scores": {"d4": 1},
        },
        _row("R000__r1__h", gold=SUCCESS, branch=SUCCESS, split="regression"),
        _row("P000__r1__h", gold=PAYWALL, branch=PAYWALL),
    ]
    report = verify.analyze(_snap(base), _snap(curr))
    soft = report["calibration"]["other_dimensions"]["d4"]
    assert soft["paired"] == 2
    assert soft["unverifiable"] == 1        # A：基线判不了，本轮对 → 不是"修好"
    assert soft["fixed"] == 0
    assert soft["regressed"] == 1           # B：档差 3 > 容差 1 → 本轮判错
    # d10 侧没有"判不了"
    assert report["calibration"]["d10"]["unverifiable"] == 0


def test_verdict三面覆盖全集():
    assert set(verify.VERDICT_SIDES) == set(snapshot.VERDICTS)
    assert verify.VERDICT_SIDES[snapshot.VERDICT_DETAIL_MISMATCH] == verify.SIDE_OK
    assert verify.VERDICT_SIDES[snapshot.VERDICT_TIER_GAP] == verify.SIDE_BAD
    assert verify.VERDICT_SIDES[snapshot.VERDICT_UNGRADED] == verify.SIDE_UNVERIFIABLE


def test_软维度只出读数不进判据():
    base, curr = _h1a_pools(fixed=10, regressed=0)
    for r in base:
        r["golden"]["dimension_scores"] = {"d4": 4}
        r["dimension_scores"] = {"d4": 4}
    for r in curr:
        r["golden"]["dimension_scores"] = {"d4": 4}
        r["dimension_scores"] = {"d4": 2}
    report = verify.analyze(_snap(base), _snap(curr))
    soft = report["calibration"]["other_dimensions"]
    assert "d4" in soft
    assert soft["d4"]["paired"] > 0
    assert soft["d4"]["regressed"] == soft["d4"]["paired"]
    # 判据五条（四条 §5.1 + 批次级 L-23），软维度不参与（D-C9：新线先出读数）
    assert list(report["criteria"]) == [
        "net_improvement",
        "class_regression",
        "bucket_clear",
        "regression_regressed_zero",
        verify.BATCH_CRITERION,
    ]
    # 本夹具没有 batch_asserts.json，且线未定 ⇒ 只出读数、不参与判定
    batch = report["criteria"][verify.BATCH_CRITERION]
    assert batch["status"] == verify.CRITERION_NOT_EVALUABLE
    assert batch["enforced"] is False
    assert report["gate"] == verify.GATE_PASS


def test_未切档快照按头条计():
    base, curr = _h1a_pools(fixed=10, regressed=0)
    for r in base + curr:
        r.pop("__split__", None)
    report = verify.analyze(_snap(base), _snap(curr))
    assert report["default_headline"] is True
    # 整份没切档 ⇒ 全部按头条：调参 71 + 回归 6 + 持有 2
    assert report["calibration"]["d10"]["paired"] == 35 + 36 + 6 + 2
    assert report["regression"]["d10"]["paired"] == 0


def test_持有集只报条数():
    base, curr = _h1a_pools(fixed=10, regressed=0)
    report = verify.analyze(_snap(base), _snap(curr))
    assert report["holdout"]["paired"] == 2
    assert report["holdout"]["note"] == "只报条数，不判——封存纪律（D-C5）"
    # Q-12：切档按行 ⇒ 持有集不是 N 条独立证据。附注必须带，且**不重算
    # 泄漏条数**（快照里没有 URL，数字的真源在 agreement 的 URL 级读数）。
    assert "不是 N 条独立证据" in report["holdout"]["independence_note"]
    assert "agreement --version" in report["holdout"]["independence_note"]


# ── 5. 同桶清零 ─────────────────────────────────────────────


def _triage(rows: list[dict], bucket: str = "evaluator_logic") -> list[dict]:
    """分诊行必须过 C-05 的校验（六桶 / 理由必填 / bucket 只能人填）。"""
    return [
        {
            "golden_id": r["golden_id"],
            "dimension": "d10",
            "bucket": bucket,
            "triage_by": "owner",
            "triage_evidence": "按明写条款应得另一个值，金标与准则无歧义",
        }
        for r in rows
    ]


def test_同桶清零_没有分诊数据时记n_a且不参与判定():
    base, curr = _h1a_pools(fixed=10, regressed=0)
    report = verify.analyze(_snap(base), _snap(curr))
    crit = report["criteria"]["bucket_clear"]
    assert crit["status"] == verify.CRITERION_NOT_EVALUABLE
    assert crit["enforced"] is False
    assert "不算通过" in crit["detail"]
    assert report["gate"] == verify.GATE_PASS


def test_同桶清零_目标桶仍有残留即驳回():
    base, curr = _h1a_pools(fixed=4, regressed=6)
    # 本轮仍分歧的行：24 条 PAYWALL FN + 6 条误伤
    conflicted = [
        r for r in curr
        if r["__split__"] == "calibration"
        and r["golden"]["label"] != r["code"]["branch"]
    ]
    triage = _triage(conflicted)
    report = verify.analyze(
        _snap(base), _snap(curr), triage=triage, buckets=["evaluator_logic"]
    )
    crit = report["criteria"]["bucket_clear"]
    assert crit["status"] == verify.CRITERION_FAIL
    assert crit["enforced"] is True
    assert "残留 30" in crit["detail"]


def test_同桶清零_分诊覆盖全且目标桶无残留则过():
    base, curr = _h1a_pools(fixed=10, regressed=0)
    # 本轮仍有 18 条 PAYWALL FN：全部分到 gold_label 桶，目标桶 evaluator_logic 里为空
    conflicted = [
        r for r in curr
        if r["__split__"] == "calibration"
        and r["golden"]["label"] != r["code"]["branch"]
    ]
    triage = _triage(conflicted, bucket="gold_defect")
    report = verify.analyze(
        _snap(base), _snap(curr), triage=triage, buckets=["evaluator_logic"]
    )
    crit = report["criteria"]["bucket_clear"]
    assert crit["status"] == verify.CRITERION_PASS
    assert "残留 0" in crit["detail"]
    assert report["gate"] == verify.GATE_PASS


def test_给了分诊表却没给桶_退2():
    base, curr = _h1a_pools(fixed=10, regressed=0)
    with pytest.raises(verify.VerifyError, match="必须给 --bucket"):
        verify.analyze(_snap(base), _snap(curr), triage=[], buckets=[])


def test_分诊表没覆盖全部分歧_目标桶清零也不可信():
    base, curr = _h1a_pools(fixed=4, regressed=6)
    conflicted = [
        r for r in curr
        if r["__split__"] == "calibration"
        and r["golden"]["label"] != r["code"]["branch"]
    ]
    assert len(conflicted) == 30
    # 只分诊 10 条，剩 20 条没桶：目标桶残留 0 也可能只是"没分到它头上"
    triage = _triage(conflicted[:10], bucket="gold_defect")
    report = verify.analyze(
        _snap(base), _snap(curr), triage=triage, buckets=["evaluator_logic"]
    )
    crit = report["criteria"]["bucket_clear"]
    assert crit["status"] == verify.CRITERION_NOT_EVALUABLE
    assert "缺 20 条" in crit["detail"]


# ── 5b. 迁移行（golden_id_legacy）的分诊键 ──────────────────


def _migrated_pools(*, fixed: int = 0, n_migrated: int = 3):
    """**迁移过的行**：``golden_id`` 是新 id、``golden_id_legacy`` 是旧 id。

    真实形态取自 ``golden_refresh_probe/v14``：换键后行留在原地，
    ``golden_id`` 变 ``...__neg_blocked``，旧 id ``...__neg153`` 落进
    ``golden_id_legacy``。
    """
    base: list[dict] = []
    curr: list[dict] = []
    for i in range(n_migrated):
        new_id = f"P{i:03d}__r1__neg_blocked"
        old_id = f"P{i:03d}__r1__neg15{i}"
        base.append(_row(new_id, legacy=old_id, gold=PAYWALL, branch=SUCCESS))
        curr.append(_row(new_id, legacy=old_id, gold=PAYWALL, branch=SUCCESS))
    # 再掺一条没收好的行，凑出"本轮仍有分歧"的池
    for i in range(fixed):
        gid = f"S{i:03d}__r1__h"
        base.append(_row(gid, gold=SUCCESS, branch=SUCCESS))
        curr.append(_row(gid, gold=SUCCESS, branch=SUCCESS))
    return base, curr


def test_迁移行的分诊按新id查得到_旧口径查不到():
    """P1-2：快照配对键折叠到**旧 id**，而卡与分诊表带的是**新 id**。

    旧实现里 ``bucket_of`` 只认 ``golden_id`` ⇒ 迁移行恒配不上 ⇒
    ``n_assigned`` 少算，已归桶的行被读成残留分歧，同桶清零永远判不清。
    """
    base, curr = _migrated_pools()
    snap = _snap(curr)
    migrated = [e for e in snap["entries"] if e.get("golden_id_legacy")]
    assert migrated, "夹具没造出迁移行"
    assert all(e["golden_id_legacy"] != e["golden_id"] for e in migrated)

    alias = verify.alias_of(snap["entries"])
    assert alias == {
        e["golden_id"]: e["golden_id_legacy"] for e in migrated
    }

    triage = _triage(curr[:3], bucket="gold_defect")
    report = verify.analyze(
        _snap(base), _snap(curr), triage=triage, buckets=["evaluator_logic"]
    )
    crit = report["criteria"]["bucket_clear"]
    # 3 条迁移行全部归桶 ⇒ 目标桶残留 0，判得过（而不是"缺 N 条"判不了）
    assert crit["status"] == verify.CRITERION_PASS, crit["detail"]
    assert "残留 0" in crit["detail"]


def test_没迁移的行不进alias表():
    """没收好的行 ``新 id == 配对键``：收录它等于把同一件事写两份。"""
    base, curr = _h1a_pools(fixed=0, regressed=0)
    assert verify.alias_of(_snap(base)["entries"]) == {}


def test_分诊表同一物理行出现新旧两个id时拒绝():
    """折算后落到同一个键 ⇒ 两个桶就是二选一，不许「后写的赢」。"""
    base, curr = _migrated_pools()
    triage = _triage(curr[:1], bucket="gold_defect") + [
        {
            "golden_id": "P000__r1__neg150",
            "dimension": "d10",
            "bucket": "evaluator_logic",
            "triage_by": "owner",
            "triage_evidence": "同一行被抄了两个 id",
        }
    ]
    with pytest.raises(verify.VerifyError, match="出现两个桶"):
        verify.analyze(
            _snap(base), _snap(curr), triage=triage, buckets=["evaluator_logic"]
        )


# ── 6. 类回归容差 ───────────────────────────────────────────


def test_类回归容差放宽后该类不再判回归():
    base, curr = _h1a_pools(fixed=4, regressed=6)
    strict = verify.analyze(_snap(base), _snap(curr))
    loose = verify.analyze(_snap(base), _snap(curr), class_tolerance=0.1)
    assert strict["criteria"]["class_regression"]["status"] == verify.CRITERION_FAIL
    assert loose["criteria"]["class_regression"]["status"] == verify.CRITERION_PASS
    # 但净改善 −2 还在 → 门仍然驳回（放宽一条不会让整门变绿）
    assert loose["gate"] == verify.GATE_REJECT


# ── 7. 归因（金标侧动了 = 新基线，退 2） ──────────────────────


def test_调参池金标变了就退2_不判净改善():
    """**H-4**：以前只打一句警告、退出码不变 ⇒ 改金标可以伪造净改善。

    这里把一条 disagreement 的金标改成与 pred 一致（pred 未动）——
    它会计成 ``fixed +1``。现在必须在判据之前就退 2。
    """
    base, curr = _h1a_pools(fixed=0, regressed=0)
    target = next(r for r in curr if r["golden_id"] == "P010__r1__h")
    target["golden"]["label"] = SUCCESS   # 人把这条的金标改了 → 与 pred 一致
    with pytest.raises(verify.VerifyError, match="调参池金标在两轮之间变了"):
        verify.analyze(_snap(base), _snap(curr))


def test_合成复现_改金标制造净改善_退2不判():
    """审查 H-4 的失败场景：baseline 1 条 disagree，current 同 id 金标改对。

    另加 1 条不变的 calibration + 1 条不变的 regression；修之前 analyze
    会返回 ``gate=pass``、``net_improvement=pass 净改善 1``、退出码 0。
    """
    base = [
        _row("P000__r1__h", gold="blocked", branch=SUCCESS),  # disagree
        _row("C001__r1__h"),                                   # 不变
        _row("R000__r1__h", split="regression"),               # 不变
    ]
    curr = [
        _row("P000__r1__h", gold=SUCCESS, branch=SUCCESS),     # 金标改了 → agree
        _row("C001__r1__h"),
        _row("R000__r1__h", split="regression"),
    ]
    with pytest.raises(verify.VerifyError, match="金标变动 = 新基线"):
        verify.analyze(_snap(base), _snap(curr))


def test_net判据自带归因守卫():
    """``_criterion_net`` 是公开判据构造器：金标变过就**不判净改善**。

    ``analyze`` 已经在更早处退 2；这一层是防御——将来谁直接调判据、
    或把 ``VerifyError`` 改成软处理，也不会让「改金标」伪装成 pass。
    """
    stats = {
        "paired": 2,
        "fixed": 1,
        "regressed": 0,
        "unverifiable": 0,
        "attribution": {"gold_changed": 1, "pred_changed": 0, "both_changed": 0},
    }
    crit = verify._criterion_net(1, stats)
    assert crit["status"] == verify.CRITERION_NOT_EVALUABLE
    assert "不可归因" in crit["detail"]


# ── 8. 同源守卫 ─────────────────────────────────────────────


def test_快照默认根与builder同源():
    assert verify.DEFAULT_SNAPSHOT_ROOT == builder.PIPELINE_ROOT / "calibration"


# ── 9. CLI ──────────────────────────────────────────────────


# ── 10. 第五条判据：批次级断言（L-23） ───────────────────────


def _batch_report(
    runs: list[tuple[str, bool, bool, bool]],
) -> dict:
    """造一份 ``batch_asserts.json`` 形状。

    ``runs`` 每项 = ``(run_id, 有不通过, 缺存档, B-1 测不成)``。
    """
    entries: list[dict] = []
    failed_runs: list[str] = []
    missing_runs: list[str] = []
    for run_id, failed, missing, b1_bad in runs:
        entries.append({
            "run_id": run_id,
            "task_id": "T001",
            "archive_found": not missing,
            "failed": ["B-1"] if failed else [],
            "untestable": ["B-1"] if (missing or b1_bad) else [],
            "readout": ["B-2", "B-4", "B-5"],
            "readings": [],
        })
        if failed:
            failed_runs.append(f"T001__{run_id}")
        if missing:
            missing_runs.append(f"T001__{run_id}")
    return {
        "schema_version": 1,
        "golden_version": 8,
        "runs": entries,
        "summary": {
            "run_count": len(entries),
            "by_clause": {
                "B-1": {"通过": 0, "不通过": 0, "只出读数": 0, "测不成": 0}
            },
            "failed_runs": failed_runs,
            "missing_archive_runs": missing_runs,
        },
    }


def _set_batch_line(monkeypatch, status: str = "已定线") -> None:
    monkeypatch.setitem(
        thresholds.THRESHOLDS[verify.BATCH_THRESHOLD], "status", status
    )


def test_批次判据_线未定只出读数_不参与判定():
    base, curr = _h1a_pools(fixed=10, regressed=0)
    report = verify.analyze(
        _snap(base), _snap(curr),
        batch_asserts_report=_batch_report([("r1", True, False, False)]),
    )
    crit = report["criteria"][verify.BATCH_CRITERION]
    assert crit["status"] == verify.CRITERION_NOT_EVALUABLE
    assert crit["enforced"] is False
    assert "只出读数" in crit["detail"]
    assert "不通过 1 个 run" in crit["detail"]
    # 线未定 ⇒ 不拦人
    assert report["gate"] == verify.GATE_PASS


def test_批次判据_线已定_有不通过即驳回(monkeypatch):
    _set_batch_line(monkeypatch)
    base, curr = _h1a_pools(fixed=10, regressed=0)
    report = verify.analyze(
        _snap(base), _snap(curr),
        batch_asserts_report=_batch_report(
            [("r1", True, False, False), ("r2", False, False, False)]
        ),
    )
    crit = report["criteria"][verify.BATCH_CRITERION]
    assert crit["status"] == verify.CRITERION_FAIL
    assert "1 个 run 有「不通过」" in crit["detail"]
    assert "T001__r1" in crit["detail"]
    assert report["gate"] == verify.GATE_REJECT
    assert any(verify.BATCH_CRITERION in r for r in report["reasons"])


def test_批次判据_有不通过也有缺存档_先报不通过(monkeypatch):
    """两者都驳回，但**归因不同**：确定的坏消息先说，别读成「只是没测全」。"""
    _set_batch_line(monkeypatch)
    base, curr = _h1a_pools(fixed=10, regressed=0)
    report = verify.analyze(
        _snap(base), _snap(curr),
        batch_asserts_report=_batch_report(
            [("r1", True, False, False), ("r2", False, True, False)]
        ),
    )
    crit = report["criteria"][verify.BATCH_CRITERION]
    assert crit["status"] == verify.CRITERION_FAIL
    assert "不通过" in crit["detail"]
    assert "缺 P1 存档" not in crit["detail"]


def test_批次判据_线已定_缺存档判不了_不是通过(monkeypatch):
    _set_batch_line(monkeypatch)
    base, curr = _h1a_pools(fixed=10, regressed=0)
    report = verify.analyze(
        _snap(base), _snap(curr),
        batch_asserts_report=_batch_report([("r1", False, True, False)]),
    )
    crit = report["criteria"][verify.BATCH_CRITERION]
    assert crit["status"] == verify.CRITERION_NOT_EVALUABLE
    assert "判不了不是通过" in crit["detail"]
    assert report["gate"] == verify.GATE_REJECT


def test_批次判据_线已定_零动作B1测不成_也判不了(monkeypatch):
    _set_batch_line(monkeypatch)
    base, curr = _h1a_pools(fixed=10, regressed=0)
    report = verify.analyze(
        _snap(base), _snap(curr),
        batch_asserts_report=_batch_report([("r1", False, False, True)]),
    )
    crit = report["criteria"][verify.BATCH_CRITERION]
    assert crit["status"] == verify.CRITERION_NOT_EVALUABLE
    assert "B-1 测不成" in crit["detail"]
    assert report["gate"] == verify.GATE_REJECT


def test_批次判据_线已定_没有不通过即通过(monkeypatch):
    _set_batch_line(monkeypatch)
    base, curr = _h1a_pools(fixed=10, regressed=0)
    report = verify.analyze(
        _snap(base), _snap(curr),
        batch_asserts_report=_batch_report([("r1", False, False, False)]),
    )
    crit = report["criteria"][verify.BATCH_CRITERION]
    assert crit["status"] == verify.CRITERION_PASS
    assert report["gate"] == verify.GATE_PASS
    assert "批次级断言无「不通过」" in verify.render(report)


def test_批次判据_线已定但本版没产出_驳回(monkeypatch):
    _set_batch_line(monkeypatch)
    base, curr = _h1a_pools(fixed=10, regressed=0)
    report = verify.analyze(_snap(base), _snap(curr))
    crit = report["criteria"][verify.BATCH_CRITERION]
    assert crit["status"] == verify.CRITERION_NOT_EVALUABLE
    assert "没有 batch_asserts.json" in crit["detail"]
    assert report["gate"] == verify.GATE_REJECT
