"""冻结时闸门（方案 16 C-09）：把 :mod:`verify` 挂进「冻结下一版」这一步。

为什么闸门挂在 freeze 上，而不是每次 push
------------------------------------------
快照的 pred 侧取自**冻结行**（``snapshot.PROVIDER_FROZEN_BRANCH`` /
``PROVIDER_ROW_DIMS``），**不由当前代码重算**。所以同一个版本对同一个版本跑
``verify``，结果恒等于「净改善 0」——按 push 跑的门第一天就永远是红的，
然后会被绕过（而绕过过的门比没有门更糟：它给过绿灯）。

能被判的只有一件事：**这一版比上一版好**。它的触发点自然是「新冻结了一版」：

    freeze --version N+1 --from-version N        # 切分/金标变了
    gate   --current-version N+1                 # 这一版比 N 好才算数

闸门做什么
----------
1. **定基线**：``--current-version`` 缺省 = 最新冻结版；基线缺省 = 它之前
   最近的一版。**没有基线 ⇒ 测不成（退 2）**，不是「首版通过」；
2. **出快照**：两版各跑一遍 ``agreement --emit-disagreements``（与人工跑的是
   同一份实现，不抄第二份）。快照不含时间戳，同输入逐字节相同，所以重算
   不引入噪声，也就没有「盘上的旧快照还算不算数」这个坑；
3. **判**：交回 :func:`verify.analyze`，五条判据一条不省（第五条是批次级
   断言 ``batch_asserts_clear``，读本次 ``agreement`` 顺手落的
   ``batch_asserts.json``；线未定时它只出读数、不参与判定）。

退出码（与 ``verify`` 同一套，**1 与 2 语义不同**）
--------------------------------------------------
* ``0`` 通过——这一版可以采纳；
* ``1`` 驳回——判据没过，**这次改动不行**；
* ``2`` **测不成**——没有基线 / 冻结档坏了 / 切分跨档 / 快照读不了。
  工具故障**不许**写成回退：写成 1 会让人去查 rubric，写成 0 更糟。
"""

from __future__ import annotations

import contextlib
import io
import json
import pathlib
import re
from typing import Any, Callable, Mapping, Sequence

from trajectory_pipeline.evaluation.batch.report import (
    BATCH_ASSERTS_FILE,
    BatchReportError,
    load_batch_asserts,
)
from trajectory_pipeline.evaluation.calibration.snapshot import load_snapshot
from trajectory_pipeline.evaluation.calibration.verify import (
    DEFAULT_SNAPSHOT_ROOT,
    GATE_PASS,
    VerifyError,
    analyze,
)
from trajectory_pipeline.evaluation.golden.builder import GOLDEN_ROOT
from trajectory_pipeline.evaluation.golden.splits import SPLIT_FILES
from trajectory_pipeline.evaluation.scorers import thresholds

#: 退出码（C-08 / C-09 共用一套；调用方必须分开报）
EXIT_PASS = 0
EXIT_REJECT = 1
EXIT_UNABLE = 2

MANIFEST_FILE = "manifest.json"
_VERSION_DIR = re.compile(r"^v(\d+)$")


class GateError(Exception):
    """测不成（→ 退出码 2）。**不是**驳回：驳回意味着判据跑过且没过。"""


# --------------------------------------------------------------------------
# 选版本
# --------------------------------------------------------------------------


def list_versions(golden_root: pathlib.Path | str) -> list[int]:
    """冻结版本号（升序）。判据 = 目录里有 ``manifest.json`` 或任一档样本文件。"""
    root = pathlib.Path(golden_root)
    if not root.exists():
        return []
    out: list[int] = []
    for child in root.iterdir():
        m = _VERSION_DIR.match(child.name)
        if not m or not child.is_dir():
            continue
        has = (child / MANIFEST_FILE).exists() or any(
            (child / name).exists() for name in SPLIT_FILES.values()
        )
        if has:
            out.append(int(m.group(1)))
    return sorted(out)


def resolve_versions(
    versions: Sequence[int], *, current: int = 0, baseline: int = 0
) -> tuple[int, int]:
    """定「本轮」与「基线」。缺省：本轮 = 最新，基线 = 它之前最近的一版。

    **不给基线不许通过**：首版没有可比的上一版，那是「测不成」。
    自造一个"空基线"（0 条配对）会让净改善恒为 0 并退 1，看起来像驳回，
    实际什么都没判——两种错都不如直接说测不成。
    """
    have = sorted(int(v) for v in versions)
    if not have:
        raise GateError(
            "找不到任何冻结版本：先 freeze（黄金集数据根里没有 v*/ 目录）"
        )
    cur = int(current) if current else have[-1]
    if cur not in have:
        raise GateError(
            f"v{cur} 不是冻结版本（现有：{', '.join(f'v{v}' for v in have)}）"
        )
    if baseline:
        base = int(baseline)
        if base not in have:
            raise GateError(
                f"v{base} 不是冻结版本（现有：{', '.join(f'v{v}' for v in have)}）"
            )
        if base > cur:
            raise GateError(
                f"基线 v{base} 晚于本轮 v{cur}：闸门判的是「这一版比上一版好」，"
                "反着比出来的数字正负号会反"
            )
        if base == cur:
            raise GateError(
                f"基线与本轮都是 v{cur}：同一版本对同一版本恒等于净改善 0，"
                "这不是驳回也不是通过，是没比（预检就该拦）"
            )
        return cur, base
    earlier = [v for v in have if v < cur]
    if not earlier:
        raise GateError(
            f"v{cur} 是首版，没有可比的基线：闸门判的是「这一版比上一版好」，"
            "首版无基线 ⇒ **测不成**（不是通过）。要放行首版请走 owner 裁定，"
            "不要在闸门上开一个默认放行的口子"
        )
    return cur, earlier[-1]


# --------------------------------------------------------------------------
# 出快照
# --------------------------------------------------------------------------


def _emit_via_builder(
    version: int, *, golden_root: pathlib.Path, calibration_root: pathlib.Path
) -> pathlib.Path:
    """跑 ``agreement --version N --emit-disagreements``（进程内，同一条实现）。"""
    from trajectory_pipeline.evaluation.golden.builder import BuildOptions, GoldenError, run_agreement

    options = BuildOptions(
        golden_root=golden_root,
        version=version,
        emit_disagreements=calibration_root,
        dim_tolerance=int(thresholds.value("soft_dim_tolerance")),
        # 闸门的活儿就是**每次从冻结档重算**快照（盘上那份可能还是上一轮的
        # 读数，复用它就等于拿旧答案判新版本）。所以这里显式允许覆盖——
        # 「不静默覆盖」那道闸（M-29 S3′）守的是**人手重跑 agreement**
        # 把历史快照重新盖章，不是闸门自己的重算。
        force_snapshot=True,
    )
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            run_agreement(options)
    except GoldenError as exc:
        # 冻结档本身不成立（回归集被改过 / 调参池为空 / 尺子版本不认识）——
        # 这些都不是"这次改动不行"，是"这次的输入不可信"。
        raise GateError(f"v{version} 出不了快照：{exc}") from exc
    snap = calibration_root / f"v{version}" / "snapshot.json"
    if not snap.exists():
        tail = "\n".join(buf.getvalue().splitlines()[-6:])
        raise GateError(
            f"v{version} 的 agreement 跑完了但没有落快照（{snap} 不存在）。\n"
            f"命令输出末尾：\n{tail}"
        )
    return snap


Emitter = Callable[..., pathlib.Path]


def ensure_snapshot(
    version: int,
    *,
    golden_root: pathlib.Path | str,
    calibration_root: pathlib.Path | str,
    emit: bool = True,
    emitter: Emitter | None = None,
) -> pathlib.Path:
    """给出 ``v{N}/snapshot.json``。``emit=True`` 时**总是重算**，不复用盘上的旧文件。"""
    cal = pathlib.Path(calibration_root)
    snap = cal / f"v{version}" / "snapshot.json"
    if not emit:
        if not snap.exists():
            raise GateError(
                f"--no-emit 且 v{version} 的快照不存在（{snap}）："
                "要么去掉 --no-emit 让它重算，要么先人工跑 "
                f"agreement --version {version} --emit-disagreements"
            )
        return snap
    fn = emitter or _emit_via_builder
    return fn(
        version,
        golden_root=pathlib.Path(golden_root),
        calibration_root=cal,
    )


# --------------------------------------------------------------------------
# 判
# --------------------------------------------------------------------------


def _manifest_of(golden_root: pathlib.Path | str, version: int) -> dict[str, Any]:
    """读 ``v{N}/manifest.json``；没有就 ``{}``（由冻结档本身的存在性兜底）。"""
    path = pathlib.Path(golden_root) / f"v{int(version)}" / "manifest.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:  # pragma: no cover - 坏档由别处兜
        raise GateError(f"{path} 读不出来：{exc}") from exc


def assert_gold_comparable(golden_root: pathlib.Path | str, current: int) -> None:
    """金标/标签在两版之间变过 ⇒ **新基线，与前版不可比**（``GateError``，退 2）。

    这条预检防的是一类看起来完全正常的读数：填完软维度金标、重冻结一版、
    再拿它跟上一版比——「净改善 +40」读起来像评估器变好了，实际是**尺子
    换了**。§10 的口径是「改金标要新版本 + 人裁」，而人裁的结果就是一个
    **新基线**：本版只与**它的后继**可比。

    判定依据是 manifest 里 ``gold_refresh.baseline_reset``（软维度金标）或
    ``label_refresh.baseline_reset``（D-10 label）——分别由 ``freeze
    --refresh-gold`` / ``freeze --refresh-label`` 写入；**不靠人记得别比**。
    """
    mf = _manifest_of(golden_root, current) or {}
    gold = mf.get("gold_refresh") or {}
    label = mf.get("label_refresh") or {}
    if gold.get("enabled"):
        changed = gold.get("changed_rows")
        raise GateError(
            f"v{int(current)} 重挂过金标（变动 {changed} 行，"
            "`gold_refresh.baseline_reset=true`）：金标变动 = **新基线**，"
            "与前版不可比——「修好/弄坏」只有在同一份金标上才成立。"
            f"下一对可比是 v{int(current)} → v{int(current) + 1}"
        )
    if label.get("enabled"):
        changed = label.get("changed_rows")
        raise GateError(
            f"v{int(current)} 重挂过 D-10 label（变动 {changed} 行，"
            "`label_refresh.baseline_reset=true`）：label 变动 = **新基线**，"
            "与前版不可比——「修好/弄坏」只有在同一份金标上才成立。"
            f"下一对可比是 v{int(current)} → v{int(current) + 1}"
        )


def run(
    *,
    golden_root: pathlib.Path | str = GOLDEN_ROOT,
    calibration_root: pathlib.Path | str = DEFAULT_SNAPSHOT_ROOT,
    current_version: int = 0,
    baseline_version: int = 0,
    triage: Sequence[Mapping[str, Any]] | None = None,
    buckets: Sequence[str] = (),
    class_tolerance: float = 0.0,
    emit: bool = True,
    emitter: Emitter | None = None,
) -> tuple[dict[str, Any], int]:
    """定基线 → 出快照 → 判。返回 ``(报告, 退出码)``；测不成抛 :class:`GateError`。

    报告在 :func:`verify.analyze` 的字段之外多一个 ``gate_meta``：
    下次有人问「这个绿是哪两版比出来的」，答案在文件里，不在命令行历史里。
    """
    cur, base = resolve_versions(
        list_versions(golden_root), current=current_version, baseline=baseline_version
    )
    # 金标变动 = 新基线：本轮重挂过金标的版本**不能**跟上一版比（退 2）。
    assert_gold_comparable(golden_root, cur)
    paths: dict[str, pathlib.Path] = {}
    for name, version in (("baseline", base), ("current", cur)):
        paths[name] = ensure_snapshot(
            version,
            golden_root=golden_root,
            calibration_root=calibration_root,
            emit=emit,
            emitter=emitter,
        )
    try:
        baseline_snap = load_snapshot(paths["baseline"])
        current_snap = load_snapshot(paths["current"])
        try:
            batch_report = load_batch_asserts(
                paths["current"].parent / BATCH_ASSERTS_FILE
            )
        except BatchReportError as exc:
            raise GateError(f"读批次级断言失败：{exc}") from exc
        report = analyze(
            baseline_snap,
            current_snap,
            triage=triage,
            buckets=buckets,
            class_tolerance=class_tolerance,
            batch_asserts_report=batch_report,
        )
    except (OSError, ValueError) as exc:
        raise GateError(f"读快照失败：{exc}") from exc
    except VerifyError as exc:
        # 加一行「这次选的是哪一对」：跨切档是最常见的「测不成」，
        # 而它的解法不是修门，是等到下一版冻结（v{N} 与它的后继才有可比性）。
        raise GateError(
            f"{exc}\n闸门这次选的是 v{base} → v{cur}；若这两版之间恰有一次"
            "切档（C-17），第一对可比的是本轮与它的**后继**"
        ) from exc

    report["gate_meta"] = {
        "baseline_version": base,
        "current_version": cur,
        "baseline_snapshot": str(paths["baseline"]),
        "current_snapshot": str(paths["current"]),
        "emitted": bool(emit),
        "exit_codes": {
            "pass": EXIT_PASS,
            "reject": EXIT_REJECT,
            "unable": EXIT_UNABLE,
        },
    }
    return report, (EXIT_PASS if report.get("gate") == GATE_PASS else EXIT_REJECT)


__all__ = [
    "EXIT_PASS",
    "EXIT_REJECT",
    "EXIT_UNABLE",
    "GateError",
    "ensure_snapshot",
    "list_versions",
    "resolve_versions",
    "run",
]
