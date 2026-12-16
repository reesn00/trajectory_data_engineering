"""Shared unit selection for rationale regeneration."""
from typing import Any, Mapping, Sequence

from .actions import is_native_think


def _regenerate_units(archive: Mapping[str, Any]) -> list[dict[str, Any]]:
    """一份 P1 存档 → 待重生成的**决策单元**列表。

    与 :func:`~trajectory_pipeline.assembler.schema.split_archive` 的切条
    口径**同源**：一个决策单元一条（搜索一条 + 每个站点一条）。
    刻意不从 assembler 里 import 一个切条函数——那里产出的是 ``Sample``
    （带 actions/observations 视图），而这里要的是**能写回原档的路径**
    （改 ``steps[i].rationale`` 与 unit 级 ``reflection``），
    两组东西的形状不同，合成一个只会让两边都别扭。

    每项：``{"label", "steps", "outcome", "unit", "write_reflection"}``。

    ``unit`` 是**单元本体**（搜索单元 = 存档顶层、站点单元 = ``visits[i]``），
    用来判它已经是哪一代口径（``reflection`` 键在不在，同
    :func:`~trajectory_pipeline.assembler.schema.rationale_era_of` 的判据）。
    """
    units: list[dict[str, Any]] = []

    def top_steps() -> list[dict[str, Any]]:
        return list(archive.get("steps") or [])

    if top_steps():
        units.append({
            "label": "search",
            "steps": top_steps(),
            "outcome": None,
            "unit": archive,
            "write_reflection": lambda payload, arc=archive: arc.__setitem__(
                "reflection", payload),
        })
    outcomes = list(archive.get("outcomes") or ())
    for i, visit in enumerate(archive.get("visits") or (), 1):
        vsteps = list(visit.get("steps") or [])
        if not vsteps:
            continue
        units.append({
            "label": f"site-{i}",
            "steps": vsteps,
            "outcome": _outcome_json_in(outcomes, visit),
            "unit": visit,
            "write_reflection": lambda payload, v=visit: v.__setitem__(
                "reflection", payload),
        })
    return units


def _step_written(step: Mapping[str, Any]) -> bool:
    """这一步现有 rationale 是不是**新口径下写成了**。

    ``status`` 是 ``WriteResult.to_json`` 的三态之一。缺键 / 不是 Mapping
    一律按「没写成」处理——重写它是安全的（旧档的 rationale 要么没写成，
    要么会被整段换掉，见 ``--only-old`` 的口径）。
    """
    payload = step.get("rationale")
    return (isinstance(payload, Mapping)
            and str(payload.get("status") or "") == "written")


def _step_native_think(step: Mapping[str, Any]) -> bool:
    """这一步的 rationale 是不是 **agent 的原生 think**（R0-3 的离线侧）。

    判据只认 ``reason``（与 ``actions.is_native_think`` 同一个字面值）。
    ``regenerate-rationales`` 直接改 JSON，绕过 ``StepLog.attach_rationale``
    的守卫——没有这一条，跑一次重生成就能把 agent 决策当时的证据换成
    另一个 LLM 事后配的理由，而命令本身零报错。
    """
    return is_native_think(step.get("rationale"))


def _pending_steps(unit: Mapping[str, Any], only_old: bool) -> list[Mapping[str, Any]]:
    """这个单元里**这一轮要重写**的步骤。

    ``only_old=False`` → 除原生 think 外全部（默认，兼容既有批次行为）。
    ``only_old=True`` → 旧口径单元整段重写；已跨代单元只补没写成的那几步
    （已有 ``written`` 的一个不动——省调用，也不会把好文本换成
    ``unavailable``）。

    ⚠️ **原生 think 永远不重写**（两种口径下都先剔除）：它是 agent 决策
    当时的证据，不是可再生的补记。``--only-old`` 的「已有 written 不动」
    只是顺手挡住了它；默认口径会整段重写，所以守卫必须显式写在这里。
    """
    steps = [s for s in unit["steps"] if not _step_native_think(s)]
    if not only_old:
        return steps
    if "reflection" not in unit["unit"]:
        return steps
    return [s for s in steps if not _step_written(s)]


def _needs_reflection(unit: Mapping[str, Any], only_old: bool) -> bool:
    """这一轮要不要（重）写 unit 级 reflection。

    已有 reflection 键的单元在 ``--only-old`` 下**不重掷**：它是已经写好的
    总结，补缺步骤不该顺带改结论；而旧口径单元根本没有那份总结。
    """
    if not only_old:
        return True
    return "reflection" not in unit["unit"]


def _outcome_json_in(outcomes: Sequence[Mapping[str, Any]],
                     visit: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """按 url 找站点单元的最终判定。**先候选 url、再落地 url。**

    与 :func:`~trajectory_pipeline.assembler.schema._outcome_for` 同款顺序
    （那里的长注释解释了为什么两个都要试）。这里**不 import** 那份实现：
    它返回 ``OutcomeRef``（P2 侧的建模），而这里要喂给 writer 的是
    P1 的原始 JSON——转一次再转回来只是多一次走样机会。
    """
    for want in (str(visit.get("url") or ""), str(visit.get("landed_url") or "")):
        if not want:
            continue
        for o in outcomes:
            if str(o.get("url") or "") == want:
                return o
    return None
