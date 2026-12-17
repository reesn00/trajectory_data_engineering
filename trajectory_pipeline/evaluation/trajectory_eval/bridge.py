"""接线：外部轨迹 → 现有评分器 → 六态报表。

设计方案：``docs/设计方案/14-模型轨迹评估数据契约与双轨映射.md`` §4 / §5。

接线的四条规矩
--------------
1. **只投影，不改评分器**。评分器读的是 ``Sample`` / ``SiteView`` 的
   ``actions`` / ``observations`` / ``outcome`` / ``title`` 四个面——本模块
   把 ``SiteUnit`` 投成这两个形状，评分器一行都不用改。
2. **能力缺失落在态里**。没有 LLM client ⇒ D-2/D-3/D-9/D-10 落
   ``undetermined``；没有金标 ⇒ D-10 落 ``untestable``。不补默认分。
3. **``branch=unresolved`` 是过程级出口**：按 G-9 记 ``scored_unverified``
   5 档（无相反证据），不拿它去撞 D-5 的分支↔判断点配对。
4. **轨道 B 不在这里伪造**。现场核验未运行时 ``track_b`` 全部
   ``untestable``——两轨并列的前提是「B 真的跑过」，没跑就不许拿 A 顶替。
"""

from __future__ import annotations

from contextlib import AsyncExitStack
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

from trajectory_pipeline import toolcatalog
from trajectory_pipeline.assembler.schema import (
    MISSING_OBSERVATION,
    RATIONALE_ERA_PRE_ACTION,
    ActionView,
    OutcomeRef,
    Rationale,
    Sample,
    SiteView,
    TOOL_SPECS_BY_SURFACE,
    gate_of,
)
from trajectory_pipeline.evaluation.batch.asserts import (
    CLAUSE_NAMES,
    STATUS_UNTESTABLE,
    assert_run,
)
from trajectory_pipeline.evaluation.golden.alignment import (
    STATE_UNDETERMINED,
    hard_agreement,
)
from trajectory_pipeline.evaluation.scorers import rubric_version
from trajectory_pipeline.evaluation.scorers.code_scorer import score_d2
from trajectory_pipeline.evaluation.scorers.d10_scorer import D10Case, score_d10
from trajectory_pipeline.evaluation.scorers.d3_scorer import score_d3
from trajectory_pipeline.evaluation.scorers.d4_scorer import score_d4
from trajectory_pipeline.evaluation.scorers.d5_scorer import score_d5
from trajectory_pipeline.evaluation.scorers.d6_scorer import score_d6
from trajectory_pipeline.evaluation.scorers.d9_scorer import score_d9
from trajectory_pipeline.evaluation.trajectory_eval import gold as goldmod
from trajectory_pipeline.evaluation.trajectory_eval import parse as parsemod
from trajectory_pipeline.evaluation.trajectory_eval import report as rpt
from trajectory_pipeline.evaluation.trajectory_eval import states
from trajectory_pipeline.perception.base import Q
from trajectory_pipeline.perception.llm_perceptor import LLMPerceptor
from trajectory_pipeline.perception.rule_perceptor import RulePerceptor
from trajectory_pipeline.evaluation.trajectory_eval import verify as verifymod
from trajectory_pipeline.evaluation.trajectory_eval.record import (
    TrajectoryRecord,
    parse_record,
    validate_record,
)
from trajectory_pipeline.perception.questions import question_of_branch

#: 轨道 B 未接的维度（现场核验未运行时逐项落 ``untestable``）。
TRACK_B_DIMENSIONS: tuple[str, ...] = ("D-4", "D-5", "D-6", "D-10")

#: 轨迹级样本的维度（只出轨道 A）。
SAMPLE_DIMENSIONS: tuple[str, ...] = ("D-2", "D-3", "D-9")

#: 站点级的轨道 A 维度。
SITE_DIMENSIONS: tuple[str, ...] = ("D-4", "D-5", "D-6", "D-10")


def default_scorer_fingerprint(*, llm: str = "absent") -> str:
    """默认指纹：代码侧版本 + LLM 在不在链上。

    ⚠️ 不是完整的内容哈希——那是评分器真源的事。这里只保证**报表能区分
    「同一批数据在 judge 在/不在时出的分」**，而这是本报告最容易被误读的一格。

    v1 → v2：D-9 接线（assistant 思考投影成 rationale 并真跑闸门）+ D-9
    ``not_evaluated`` 改记未核 5 档；站点分支改走生产同款判读链
    （②③④ + ``decision_branch`` + 前置事实核）。旧报表的 D-9 恒
    ``untestable``、站点几乎全 ``unresolved``，与 v2 的分布不可比，
    必须靠版本号分开。
    """
    return f"code:trajectory-eval-v2|llm:{llm}"


def _split_arguments(
    arguments: Mapping[str, Any], surface: str
) -> tuple[Mapping[str, Any], Mapping[str, str] | None]:
    """``arguments`` → ``(params, target)``。

    目标键跟着方言走（``toolcatalog.DIALECTS``），其余键留在 ``params``——
    与 P2 的 ``ActionView`` 同一形状。
    """
    dialect = toolcatalog.dialect_of(surface)
    params = dict(arguments)
    target: dict[str, str] | None = None
    if dialect.kind_key in params or dialect.text_key in params:
        kind_value = params.pop(dialect.kind_key, None)
        text_value = params.pop(dialect.text_key, None)
        target = {
            dialect.kind_key: str(kind_value or ""),
            dialect.text_key: str(text_value or ""),
        }
    return params, target


def _action_view(
    tool: str, arguments: Mapping[str, Any], surface: str,
) -> ActionView:
    params, target = _split_arguments(arguments, surface)
    return ActionView(tool=tool, params=params, target=target, origin="model")


def _system_prompt_of(messages: Sequence[Mapping[str, Any]]) -> str:
    for message in messages:
        if str(message.get("role") or "") == "system":
            return str(message.get("content") or "")
    return ""


def _user_prompt_of(messages: Sequence[Mapping[str, Any]]) -> str:
    for message in messages:
        if str(message.get("role") or "") == "user":
            return str(message.get("content") or "")
    return ""


def _rationales_of(
    messages: Sequence[Mapping[str, Any]], steps: Sequence[parsemod.Step],
) -> tuple[Rationale, ...]:
    """assistant 的思考文本 → 逐步 rationale（D-9 的输入）。

    OpenAI 轨迹里「动作前动机」就是 assistant 发 ``tool_calls`` 时那条消息的
    ``content``：P3 的 openai 视图把它原样放在这里（不混进 ``[动作]`` 前缀），
    所以这一步**不解析、不拼接**，按 ``tool_call_id`` 原样取出。

    ⚠️ 不能省略空条目：``gate_of`` 靠 ``status`` 区分「没写成」与「按设计不写」，
    缺条会让后面的步骤整体前移一格（P2 侧 ``align_rationales`` 同款教训）。
    外部轨迹没有基础设施步（P3 不渲染它们），所以这里不会产出 ``skipped``。
    """
    texts: dict[str, str] = {}
    for message in messages:
        if str(message.get("role") or "") != "assistant":
            continue
        text = str(message.get("content") or "").strip()
        for call in message.get("tool_calls") or ():
            if not isinstance(call, Mapping):
                continue
            call_id = str(call.get("id") or "").strip()
            if call_id:
                texts[call_id] = text
    out: list[Rationale] = []
    for step in steps:
        text = texts.get(step.tool_call_id, "").strip()
        if text:
            out.append(Rationale(step_index=step.index, text=text))
        else:
            out.append(Rationale(
                step_index=step.index,
                text="",
                status="empty",
                reason="该步 assistant 没有思考文本",
            ))
    return tuple(out)


def _trajectory_sample(
    record: TrajectoryRecord,
    steps: Sequence[parsemod.Step],
    surface: str,
    *,
    native_observations: tuple[Mapping[str, Any], ...] | None = None,
) -> Sample:
    """轨迹级 ``Sample``——D-2 / D-3 / D-9 的输入。

    ``actions`` 与 ``observations`` **按位对齐**：没有回执的步用
    :data:`~trajectory_pipeline.assembler.schema.MISSING_OBSERVATION` 占位。
    跳过占位会让之后的每一次观察错位一格，而错位后的观察仍然「看起来正常」。

    ``rationales`` / ``gate`` 也必须**真的**投进来：不投时 ``Sample.gate``
    取默认 ``not_run``，D-9 对每一条外部轨迹都恒「闸门未运行」——
    这一维就成了结构性不可达（``release_decision`` 永远出不了 ``go``）。
    闸门用与 P2 同一份 :func:`~trajectory_pipeline.assembler.schema.gate_of`，
    片名 + 用户原话同样进 ``exempt``（那是任务给的，不是模型从页面看的）。
    """
    native = native_observations is not None
    observations = native_observations if native else tuple(
        step.observation if step.observation else dict(MISSING_OBSERVATION)
        for step in steps
    )
    user_prompt = _user_prompt_of(record.messages)
    rationales = _rationales_of(record.messages, steps)
    written = any(r.status == "written" for r in rationales)
    gate = gate_of(
        rationales,
        action_tools=tuple(step.tool for step in steps),
        observations=observations,
        exempt=f"{record.title} {user_prompt}".strip(),
        rationale_era=RATIONALE_ERA_PRE_ACTION,
    )
    return Sample(
        sample_id=record.trajectory_id,
        task_id=record.task_id,
        title=record.title,
        system_prompt=_system_prompt_of(record.messages),
        tools=record.tools if native else TOOL_SPECS_BY_SURFACE.get(surface, ()),
        user_prompt=user_prompt,
        provenance={
            "source": "trajectory_record",
            "trajectory_id": record.trajectory_id,
            "tool_surface": surface,
        },
        actions=tuple(
            ActionView(tool=step.tool, params=step.arguments) if native else
            _action_view(step.tool, step.arguments, surface)
            for step in steps
        ),
        observations=observations,
        rationales=rationales,
        gate=gate,
        rationale_missing=not written,
        rationale_era=RATIONALE_ERA_PRE_ACTION if written else "",
    )


_BRANCH_QUESTION_OF_SOURCE: Mapping[str, str] = {
    "IS_REACHABLE": Q.IS_REACHABLE,
    "FIND_PLAY_CONTROL": Q.FIND_PLAY_CONTROL,
    "PLAYER_OK": Q.PLAYER_OK,
}


def _site_view(
    record: TrajectoryRecord, unit: parsemod.SiteUnit, surface: str
) -> SiteView:
    """``SiteUnit`` → ``SiteView``（评分器读的就是它）。

    ``question`` 必须跟着判读链的来源走：D-5 用「分支 ↔ 判断点」核相容性，
    传空串会被读成「记录点没传 decision」（缺件、按 G-9 记 5 档），
    而我们明明知道这句话是哪道题问出来的。
    """
    branch = unit.trajectory_branch
    outcome = OutcomeRef(
        url=unit.site_url,
        branch=branch,
        source="trajectory_eval",
        succeeded=branch is None,
        question=_BRANCH_QUESTION_OF_SOURCE.get(unit.branch_source, ""),
        reached_play_page=bool(unit.play_page_url),
        site_url=unit.site_url,
        play_page_url=unit.play_page_url,
    )
    return SiteView(
        sample_id=unit.unit_id,
        task_id=record.task_id,
        run_id=record.trajectory_id.split("__")[-1],
        title=record.title,
        index=unit.site_index,
        url=unit.site_url,
        landed_url=unit.landed_url,
        step_start=unit.step_start,
        step_end=unit.step_end,
        outcome_index=unit.site_index - 1,
        actions=tuple(
            _action_view(action.tool, action.arguments, surface)
            for action in unit.actions
        ),
        observations=unit.observations,
        outcome=outcome,
    )


def _action_dict(action: parsemod.ParsedAction, surface: str) -> dict[str, Any]:
    params, target = _split_arguments(action.arguments, surface)
    return {"tool": action.tool, "params": dict(params), "target": target}


def _archive_of(
    record: TrajectoryRecord,
    units: Sequence[parsemod.SiteUnit],
    surface: str,
    *,
    steps: Sequence[parsemod.Step] = (),
) -> dict[str, Any]:
    """``TrajectoryRecord`` → ``assert_run`` 认的存档投影。

    ⚠️ 每个动作**只放一处**：站点内的进 ``visits[].steps``，站点外的
    （搜索页 goto / 点击搜索结果之前的动作）进顶层 ``steps``。放进哪一处
    都只数一次；都不放会让 B-1 的分母悄悄漏掉搜索阶段的动作
    （实测过：一条只有百度搜索的轨迹被读成「本批没有任何动作」）。
    """
    visits: list[dict[str, Any]] = []
    outcomes: list[dict[str, Any]] = []
    site_indices: set[int] = set()
    for unit in units:
        site_indices.update(range(unit.step_start, unit.step_end))
        site_obs = dict(unit.observations[0]) if unit.observations else {}
        player_obs = None
        if unit.play_page_url:
            for observation in unit.observations:
                if str(observation.get("url") or "") == unit.play_page_url:
                    player_obs = dict(observation)
                    break
        visits.append({
            "url": unit.site_url,
            "landed_url": unit.landed_url,
            "site_obs": site_obs,
            "player_obs": player_obs,
            "steps": [
                {"action": _action_dict(action, surface), "error": ""}
                for action in unit.actions
            ],
        })
        outcomes.append({
            "url": unit.site_url,
            "site_url": unit.site_url,
            "branch": unit.trajectory_branch,
            "evidence": unit.branch_evidence,
            "succeeded": unit.trajectory_branch is None,
            "reached_play_page": bool(unit.play_page_url),
        })
    loose = [
        {
            "action": _action_dict(parsemod.ParsedAction(
                step_index=step.index,
                tool=step.tool,
                arguments=step.arguments,
                tool_call_id=step.tool_call_id,
            ), surface),
            "error": "",
        }
        for step in steps
        if step.index not in site_indices
    ]
    meta = record.meta if isinstance(record.meta, Mapping) else {}
    return {
        "task_id": record.task_id,
        "run_config": dict(meta.get("run_config") or {}),
        "candidates": list(meta.get("candidates") or []),
        "steps": loose,
        "visits": visits,
        "outcomes": outcomes,
    }


def _d10_state(gold: goldmod.GoldRow, branch: str | None) -> str:
    try:
        # None = 成功（与 P1 同口径）；空串会被等价类表当未知标签。
        return hard_agreement(gold.branch_or_success, branch or "success").state
    except KeyError:
        # 标签没登记在等价类表 ⇒ 判不出（fail-closed，不猜一致/不一致）。
        return STATE_UNDETERMINED


def _d9_item(verdict: Any) -> states.ItemState:
    """D-9 verdict → 六态。**``not_evaluated`` 不落 ``untestable``。**

    ``d9_scorer`` 对 ``not_evaluated`` 的契约是「成本控制跳过 / 本维不适用，
    记 5 档、不扣分、不阻断出分」（rubric G-9），它给出的也是 ``score=5``。
    照 :func:`states.item_of_verdict` 的通用映射落 ``untestable`` 会把
    「不适用」读成「没有对象」，于是每条轨迹都恒 ``partial``、
    ``release_decision`` 永远出不了 ``go``——D-9 就成了结构性不可达。

    记 ``scored_unverified`` 而不是 ``scored``：语义层的 LLM 复检确实没跑，
    报表必须能看出这一分是「未核的保守档」，不能冒充核过的分。
    """
    kind = str(getattr(verdict, "kind", "") or "")
    if kind != "not_evaluated":
        return states.item_of_verdict("D-9", verdict)
    score = getattr(verdict, "score", None)
    if score not in (4, 5):
        score = 5
    reasons = tuple(str(r) for r in (getattr(verdict, "reasons", ()) or ()))
    return states.ItemState(
        "D-9", states.SCORED_UNVERIFIED, score,
        reasons + ("语义层未做 LLM 复检（闸门通过 / 本维不适用）——"
                   "按 rubric G-9 记未核档，不阻断出分",),
    )


def _site_items(
    record: TrajectoryRecord,
    unit: parsemod.SiteUnit,
    surface: str,
    *,
    llm_client: Any,
    gold: goldmod.GoldSet | None,
) -> tuple[dict[str, states.ItemState], goldmod.GoldMatch]:
    """一个站点的轨道 A 四项。"""
    view = _site_view(record, unit, surface)
    match = goldmod.match_gold(
        gold,
        task_id=record.task_id,
        url=unit.landed_url or unit.site_url,
        site_url=unit.site_url,
    )
    items: dict[str, states.ItemState] = {}

    # D-4：证据质量（代码段 + LLM 语义段）。
    items["D-4"] = states.item_of_verdict("D-4", score_d4(view))

    # D-5：过程决策。``unresolved`` 是过程级出口 ⇒ G-9，不撞分支配对。
    if unit.trajectory_branch == parsemod.BRANCH_UNRESOLVED:
        items["D-5"] = states.ItemState(
            "D-5", states.SCORED_UNVERIFIED, 5,
            ("轨迹证据不足以判出分支（unresolved）——按 G-9 记 5 档，"
             "无相反证据不扣分",),
        )
    elif not unit.observations:
        items["D-5"] = states.ItemState(
            "D-5", states.UNTESTABLE, None,
            ("该站点没有任何观察——过程决策无对象可判",),
        )
    else:
        items["D-5"] = states.item_of_verdict("D-5", score_d5(view))

    # D-6：结论字段（站点 URL / 播放页 URL / 片名）。
    if not record.title:
        items["D-6"] = states.ItemState(
            "D-6", states.UNTESTABLE, None,
            ("轨迹没带 title——片名项不可核",),
        )
    else:
        items["D-6"] = states.item_of_verdict("D-6", score_d6(view))

    # D-10：分支 vs 金标（因子 A）+ 依据质量（因子 B）。
    if not match.usable:
        items["D-10"] = states.ItemState(
            "D-10", states.UNTESTABLE, None,
            (f"金标不可用（{match.state}）：{match.reason}",),
        )
    else:
        gold_row = match.row
        case = D10Case(
            state=_d10_state(gold_row, unit.trajectory_branch),
            site_url=unit.site_url,
            code_branch=unit.trajectory_branch or "",
            code_branch_label="",
            code_evidence=unit.claimed_outcome.answer_text,
            code_question="",
            gold_label=gold_row.branch_or_success,
            gold_label_label=gold_row.label_of_branch(),
            gold_note=gold_row.note,
            observation=unit.observations[-1] if unit.observations else None,
            observation_expected=gold_row.observation_expected,
        )
        items["D-10"] = states.item_of_verdict(
            "D-10", score_d10(case, llm_client=llm_client))
    return items, match


#: 「一边说完全看不了、另一边说成功」的硬冲突集合（§4.5 ``conflict``）。
_HARD_BLOCK_BRANCHES: frozenset[str] = frozenset({
    "blocked", "broken", "unreachable_hard", "login_required",
})


def _drift_of(trajectory_branch: str | None, verified_branch: str | None) -> str:
    """两轨分支的漂移分类（§4.5）。

    - ``same``：两侧一致（``None`` 都表示成功）；
    - ``conflict``：**一边说看不了、另一边说成功**——这不是过期，是矛盾；
    - ``not_comparable``：任一侧是 ``unresolved``（没结论就没得比）；
    - ``drift``：其余不同。
    """
    left = trajectory_branch or "success"
    right = verified_branch or "success"
    if left == right:
        return rpt.DRIFT_SAME
    if left == "unresolved" or right == "unresolved":
        return rpt.DRIFT_NOT_COMPARABLE
    if (
        (left in _HARD_BLOCK_BRANCHES and right == "success")
        or (right in _HARD_BLOCK_BRANCHES and left == "success")
    ):
        return rpt.DRIFT_CONFLICT
    return rpt.DRIFT_DRIFT


def _fresh_enough(
    captured_at: str, hours: int | None, *, now: datetime | None = None
) -> tuple[bool, str]:
    """金标是否在新鲜窗口内（``gold_freshness_hours`` 为 ``None`` = 不比较）。"""
    if hours is None:
        return False, "gold_freshness_hours=null——未声明新鲜窗口，不与现场比较"
    try:
        captured = datetime.fromisoformat(captured_at.replace("Z", "+00:00"))
    except ValueError:
        return False, f"金标 captured_at={captured_at!r} 不可解析——不可比"
    if captured.tzinfo is None:
        return False, "金标 captured_at 没有时区——不可比"
    moment = now or datetime.now(timezone.utc)
    age_hours = abs((moment - captured).total_seconds()) / 3600.0
    if age_hours > hours:
        return False, (
            f"金标距今 {age_hours:.1f}h，超出新鲜窗口 {hours}h——不可比"
        )
    return True, ""


def _obs_to_dict(observation: Any) -> Mapping[str, Any]:
    """现场 ``Observation`` → 存档形状的 dict。

    复用执行器的 ``_obs_json`` 而不是 ``dataclasses.asdict``：元素/链接的
    条数上限与词汇归一必须与 P1 存档**同一套**，否则同一页在 A 轨
    （读渲染文本）与 B 轨（读现场对象）上的「可核元素数」不是一回事。
    """
    from trajectory_pipeline.executor.orchestrator import _obs_json

    return _obs_json(observation) or {}


def _question_for(branch: str | None) -> str:
    """分支 → 判断点名。注册表里没有就返回空串（由调用方落 ``untestable``）。"""
    if not branch:
        return ""
    try:
        return question_of_branch(branch)
    except KeyError:
        return ""


def _live_view(
    record: TrajectoryRecord,
    unit: parsemod.SiteUnit,
    verification: verifymod.SiteVerification,
) -> SiteView:
    """现场结果 → ``SiteView``（轨道 B 的评分器输入）。

    ``actions`` **刻意为空**：轨道 B 不重放模型动作，动作链只属于 A 轨。
    观察是**现场**的 ``Observation``（完整对象转 dict），不是渲染文本。
    """
    observations: list[Mapping[str, Any]] = []
    for observation in (verification.site_obs, verification.player_obs):
        if observation is not None:
            # 走**存档同一套**转换（限流、元素词汇归一）：评分器读的是
            # 存档形状，现场结果必须投成同一个形状才可比。
            observations.append(_obs_to_dict(observation))
    outcome = verification.outcome
    branch = outcome.branch if outcome is not None else None
    question = ""
    if outcome is not None:
        question = outcome.question or _question_for(branch)
    landed_url = ""
    if verification.site_obs is not None:
        landed_url = verification.site_obs.url
    play_page_url = ""
    if outcome is not None:
        play_page_url = outcome.play_page_url
    if not play_page_url and verification.player_obs is not None:
        play_page_url = verification.player_obs.url
    return SiteView(
        sample_id=f"{unit.unit_id}__verify",
        task_id=record.task_id,
        run_id=record.trajectory_id.split("__")[-1],
        title=record.title,
        index=unit.site_index,
        url=verification.requested_url or unit.site_url,
        landed_url=landed_url or unit.landed_url,
        step_start=0,
        step_end=0,
        outcome_index=0,
        actions=(),
        observations=tuple(observations),
        outcome=OutcomeRef(
            url=(outcome.url if outcome is not None else "")
            or verification.requested_url or unit.site_url,
            branch=branch,
            source=(outcome.source if outcome is not None else "verify"),
            succeeded=branch is None,
            question=question,
            reached_play_page=bool(outcome is not None and outcome.reached),
            site_url=unit.site_url,
            play_page_url=play_page_url,
        ),
    )


def _track_b_items(
    view: SiteView,
    *,
    unit: parsemod.SiteUnit,
    record: TrajectoryRecord,
    verification: verifymod.SiteVerification,
    match: goldmod.GoldMatch,
    gold: goldmod.GoldSet | None,
    llm_client: Any,
) -> dict[str, states.ItemState]:
    """轨道 B 的四项。**只有现场可用且可比时才会走到这里**。"""
    items: dict[str, states.ItemState] = {
        "D-4": states.item_of_verdict("D-4", score_d4(view)),
    }
    branch = view.outcome.branch if view.outcome is not None else None
    question = view.outcome.question if view.outcome is not None else ""
    if branch and not question:
        # §4.3：分支没有可配的判断点 ⇒ 过程决策无可判对象，**不猜**。
        items["D-5"] = states.ItemState(
            "D-5", states.UNTESTABLE, None,
            (f"现场分支 {branch!r} 在 questions 注册表里补不出判断点"
             "——D-5 无可判对象",),
        )
    else:
        items["D-5"] = states.item_of_verdict("D-5", score_d5(view))
    if record.title:
        items["D-6"] = states.item_of_verdict("D-6", score_d6(view))
    else:
        items["D-6"] = states.ItemState(
            "D-6", states.UNTESTABLE, None,
            ("轨迹没带 title——现场核验也无法核片名项",),
        )

    if not match.usable:
        items["D-10"] = states.ItemState(
            "D-10", states.UNTESTABLE, None,
            (f"金标不可用（{match.state}）：现场分支无从比较",),
        )
        return items
    if gold is None or gold.gold_basis != "current":
        basis = gold.gold_basis if gold is not None else "(未提供)"
        items["D-10"] = states.ItemState(
            "D-10", states.UNTESTABLE, None,
            (f"gold_basis={basis!r}——轨道 B 只报 verified_branch 与 drift，"
             "不与金标比较（§4.6）",),
        )
        return items
    ok, why = _fresh_enough(
        match.row.captured_at, gold.gold_freshness_hours)
    if not ok:
        items["D-10"] = states.ItemState(
            "D-10", states.UNTESTABLE, None, (why,))
        return items

    verified_branch = verification.verified_branch
    case = D10Case(
        state=_d10_state(match.row, verified_branch),
        site_url=view.url,
        code_branch=verified_branch or "",
        code_branch_label="",
        # §4.3：轨道 B 的 ``code_evidence`` 是**模型最终答复**，
        # 不是验证器的证据——验证器证据属于 ``gold_note`` 一侧。
        code_evidence=unit.claimed_outcome.answer_text,
        code_question=view.outcome.question if view.outcome else "",
        gold_label=match.row.branch_or_success,
        gold_label_label=match.row.label_of_branch(),
        gold_note=match.row.note,
        observation=view.observations[-1] if view.observations else None,
        observation_expected=match.row.observation_expected,
    )
    items["D-10"] = states.item_of_verdict(
        "D-10", score_d10(case, llm_client=llm_client))
    return items


def _track_b_of(
    unit: parsemod.SiteUnit,
    record: TrajectoryRecord,
    verification: verifymod.SiteVerification | None,
    match: goldmod.GoldMatch,
    *,
    gold: goldmod.GoldSet | None,
    llm_client: Any,
) -> rpt.SiteTrackB:
    """一个站点的轨道 B：不可用/不可比时**整块测不成**，绝不拿 A 顶替。"""
    if verification is None:
        return rpt.unavailable_track_b(
            "现场核验未运行——轨道 B 不出分（两轨并列，不拿 A 顶替）")
    if not verification.ok:
        drift = (
            rpt.DRIFT_UNAVAILABLE
            if verification.status == rpt.VERIFY_UNAVAILABLE
            else rpt.DRIFT_NOT_COMPARABLE
        )
        return rpt.SiteTrackB(
            verification_status=verification.status,
            verified_branch=verification.verified_branch,
            drift=drift,
            items={
                dim: states.ItemState(
                    dim, states.UNTESTABLE, None,
                    (verification.reason or "现场核验不可用",))
                for dim in ("D-4", "D-5", "D-6", "D-10")
            },
            note=verification.reason,
        )

    view = _live_view(record, unit, verification)
    items = _track_b_items(
        view, unit=unit, record=record, verification=verification,
        match=match, gold=gold, llm_client=llm_client,
    )
    return rpt.SiteTrackB(
        verification_status=rpt.VERIFY_OK,
        verified_branch=verification.verified_branch,
        drift=_drift_of(unit.trajectory_branch, verification.verified_branch),
        items=items,
        note="；".join(verification.notes),
    )


def _asserts_of(
    record: TrajectoryRecord,
    units: Sequence[parsemod.SiteUnit],
    surface: str,
    *,
    matches: Sequence[goldmod.GoldMatch],
    d3_category: str | None,
    split: str,
    steps: Sequence[parsemod.Step] = (),
) -> dict[str, Mapping[str, Any]]:
    """跑一个 run 的 B-1..B-5，并返回 JSON 形状的读数表。"""
    archive = _archive_of(record, units, surface, steps=steps)
    gold_rows: list[dict[str, Any]] = []
    for unit, match in zip(units, matches):
        if not match.usable:
            continue
        gold_rows.append({
            "golden": {"label": match.row.branch_or_success},
            "code": {"branch": unit.trajectory_branch or "success"},
        })

    d3_pairs: list[tuple[str, str]] = []
    if d3_category:
        for match in matches:
            if match.usable and match.row.category:
                # 轨迹级 D-3 只有一个类别判定 ⇒ 只进一对，不按站点复制
                # （复制会让同一个判定在分母里出现 N 次）。
                d3_pairs.append((match.row.category, d3_category))
                break

    result = assert_run(
        archive,
        run_id=record.trajectory_id.split("__")[-1],
        task_id=record.task_id,
        gold_rows=gold_rows,
        d3_pairs=d3_pairs,
        split=split,
    )
    readings: dict[str, Mapping[str, Any]] = {
        r.clause: r.to_json() for r in result.readings
    }
    cap = (archive.get("run_config") or {}).get("max_candidates")
    if isinstance(cap, bool) or not isinstance(cap, int) or cap <= 0:
        # ⚠️ 归档路径的 B-2 把「run_config 没记 max_candidates」判**不通过**
        # （rubric B-2 的原话是「候选上限被改过而 run_config 未记录」）。
        # **外部轨迹没有 P1 归档**，「压根没记」与「被改过」不是同一件事
        # ⇒ 本层按设计方案 §3.3 落「测不成」，不把缺元数据读成不通过。
        readings["B-2"] = {
            "clause": "B-2",
            "name": CLAUSE_NAMES["B-2"],
            "status": STATUS_UNTESTABLE,
            "reading": "本轨迹没有 meta.run_config.max_candidates——分母不可知，测不成",
            "numerator": None,
            "denominator": None,
            "rate": None,
            "caveats": [
                "外部轨迹没有 P1 归档，「没记 run_config」不等于「上限被改过」",
            ],
        }
    return readings


def _branch_perceptor(record: TrajectoryRecord, llm_client: Any) -> Any:
    """站点分支判读链的感知器。

    LLM 在链上就用生产同款 :class:`LLMPerceptor`（同一份 questions 注册表、
    同一套 prompt 与 schema，片名按 task 注入）；没有 LLM 退回
    :class:`RulePerceptor`——它只敢回答 ③④，其余如实 ``None``。
    两条路都走 :func:`parse._derive_branch` 的同一套落账纪律。
    """
    if llm_client is not None:
        return LLMPerceptor(llm_client, target_title=record.title)
    return RulePerceptor()


def evaluate_trajectories(
    records: Sequence[Mapping[str, Any] | TrajectoryRecord],
    *,
    gold: goldmod.GoldSet | Mapping[str, Any] | None = None,
    llm_client: Any = None,
    rubric: str = rubric_version.RUBRIC_VERSION,
    scorer_fingerprint: str = "",
    split: str = "calibration",
    verifications: Mapping[str, Mapping[str, verifymod.SiteVerification]]
    | None = None,
) -> rpt.EvalReport:
    """一批轨迹 → 一份 :class:`~.report.EvalReport`。

    Args:
        records: 外部轨迹（Mapping 原始 JSON 或已解析的
            :class:`~.record.TrajectoryRecord`）。
        gold: 金标（Mapping 原始 JSON 或已解析的
            :class:`~.gold.GoldSet`）。``None`` ⇒ 依赖金标的项落 ``untestable``。
        llm_client: LLM 后端；``None`` ⇒ 依赖判读的项落 ``undetermined``。
        rubric / scorer_fingerprint: 报表身份；默认取 rubric 文档版本与
            本模块的默认指纹。
        split: 金标读的是哪一档（写进 B-5 的读数口径）。
        verifications: 现场核验结果 ``trajectory_id -> unit_id -> 结果``。
            缺省 / 缺某条 / 缺某站 ⇒ 轨道 B 对应项 ``untestable``——
            **不拿轨道 A 顶替**。生产入口见
            :func:`evaluate_trajectories_verified`。
    """
    gold_set = (
        gold if isinstance(gold, goldmod.GoldSet)
        else goldmod.parse_gold(gold) if isinstance(gold, Mapping) else None
    )
    raw_records = [
        r.to_json() if isinstance(r, TrajectoryRecord) else dict(r)
        for r in records
    ]
    input_fingerprint = rpt.fingerprint({
        "records": raw_records,
        "gold": gold_set.to_json() if gold_set is not None else None,
        "split": split,
        "verified": sorted(verifications or {}),
    })
    fingerprint_text = scorer_fingerprint or default_scorer_fingerprint(
        llm="present" if llm_client is not None else "absent")

    parsed_records = [
        r if isinstance(r, TrajectoryRecord) else parse_record(r)
        for r in records
    ]
    has_native_nodes = any(_is_native(record) for record in parsed_records)
    if has_native_nodes:
        fingerprint_text += "|hermes-v2"
    ids = [r.trajectory_id for r in parsed_records]
    duplicates = sorted({i for i in ids if i and ids.count(i) > 1})
    if duplicates:
        raise ValueError(
            f"trajectory_id 重复：{duplicates}——同一 id 的两条运行不能并存于"
            "一份报表（拆成两批或改用唯一 id）"
        )

    rows_list: list[rpt.TrajectoryReport] = []
    for parsed in parsed_records:
        try:
            rows_list.append(_evaluate_one(
                parsed,
                gold=gold_set,
                llm_client=llm_client,
                split=split,
                verifications=(
                    (verifications or {}).get(parsed.trajectory_id) or {}),
            ))
        except Exception as exc:  # noqa: BLE001 —— 单条隔离，不许拖垮整批
            rows_list.append(_crashed_row(parsed, exc))
    rows = tuple(rows_list)
    return rpt.EvalReport(
        trajectories=rows,
        model_metrics={"native": {"scope": "nodes", "incomplete": True}} if has_native_nodes else {},
        rubric_version=rubric,
        scorer_fingerprint=fingerprint_text,
        input_fingerprint=input_fingerprint,
    )


def _is_native(record):
    context = record.meta.get("execution")
    return (record.tool_surface.startswith("hermes-")
            or (isinstance(context, Mapping) and context.get("role") in ("target", "intermediate")
                and "trusted" in context))


def _evaluate_one(
    record: TrajectoryRecord,
    *,
    gold: goldmod.GoldSet | None,
    llm_client: Any,
    split: str,
    verifications: Mapping[str, verifymod.SiteVerification] | None = None,
) -> rpt.TrajectoryReport:
    validation = validate_record(record)
    findings = tuple(f.to_json() for f in validation.findings)
    if not validation.ok:
        return rpt.TrajectoryReport(
            trajectory_id=record.trajectory_id,
            task_id=record.task_id,
            status=states.STATUS_INVALID,
            findings=findings,
            fatal=True,
            sample_items={
                dim: states.ItemState(
                    dim, states.INVALID, None,
                    ("轨迹有 fatal 级结构错误——整条不可评",))
                for dim in SAMPLE_DIMENSIONS
            },
            notes=(
                "轨迹结构不可评：整条落 invalid，评分器一条都不跑"
                "（跑出来的分没有对象）",
            ),
        )

    if _is_native(record):
        from trajectory_pipeline.evaluation.trajectory_eval.native import score_node

        return score_node(record, findings=findings, gold=gold, llm_client=llm_client)

    surface = record.surface
    steps = parsemod.steps_of(record.messages)
    units = parsemod.sites_of(
        record.messages,
        trajectory_id=record.trajectory_id,
        # 站点分支判读链：与生产链同一份 questions / LLMPerceptor；
        # 没有 LLM 时退回确定性规则版（能力边界如实 fail-closed）。
        perceptor=_branch_perceptor(record, llm_client),
    )
    sample = _trajectory_sample(record, steps, surface)

    d2 = score_d2(sample, llm_client=llm_client)
    d3 = score_d3(sample, llm_client=llm_client)
    d9 = score_d9(sample, llm_client=llm_client)
    sample_items: dict[str, states.ItemState] = {
        "D-2": states.item_of_verdict("D-2", d2),
        "D-3": states.item_of_verdict("D-3", d3),
        "D-9": _d9_item(d9),
    }
    d3_category = str(d3.category) if d3.category else None

    site_reports: list[rpt.SiteReport] = []
    matches: list[goldmod.GoldMatch] = []
    all_items: list[states.ItemState] = list(sample_items.values())

    for unit in units:
        items, match = _site_items(
            record, unit, surface, llm_client=llm_client, gold=gold)
        matches.append(match)
        all_items.extend(items.values())
        verified = (verifications or {}).get(unit.unit_id)
        site_reports.append(rpt.SiteReport(
            unit_id=unit.unit_id,
            site_url=unit.site_url,
            play_page_url=unit.play_page_url,
            track_a=items,
            track_b=_track_b_of(
                unit, record, verified, match,
                gold=gold, llm_client=llm_client,
            ),
            trajectory_branch=unit.trajectory_branch,
            gold_state=match.state,
            gold_id=match.row.gold_id if match.row else "",
            notes=unit.notes,
        ))

    notes: list[str] = []
    if gold is not None:
        notes.append(f"金标档：{gold.split or '(未冻结)'}")
    if verifications:
        unavailable = sum(
            1 for v in verifications.values() if not v.ok)
        if unavailable:
            notes.append(
                f"{unavailable}/{len(verifications)} 个站点的现场核验不可用"
                "（超时 / 凭据 / 预算 / 驱动不一致）——B 项按测不成处理"
            )
    unresolved = sum(
        1 for unit in units
        if unit.trajectory_branch == parsemod.BRANCH_UNRESOLVED
    )
    if unresolved:
        # ⚠️ 如实报账：``unresolved`` 是**评测侧**的出口（证据不足），不是
        # 模型的行为。B-4 把 ``unresolved`` 算进「异常」，所以这条口径会
        # 影响那份读数——不说破的话，读的人会以为模型异常频发。
        notes.append(
            f"{unresolved}/{len(units)} 个站点证据不足落 unresolved"
            "（评测侧出口）——B-4 把它们计入异常分母，读数按这条口径读"
        )

    return rpt.TrajectoryReport(
        trajectory_id=record.trajectory_id,
        task_id=record.task_id,
        status=rpt.report_status_of(all_items, fatal=False),
        findings=findings,
        fatal=False,
        run_asserts=_asserts_of(
            record, units, surface, steps=steps,
            matches=matches, d3_category=d3_category, split=split,
        ),
        sample_items=sample_items,
        sites=tuple(site_reports),
        veto=any(item.is_veto for item in all_items),
        notes=tuple(notes),
    )


def _crashed_row(
    record: TrajectoryRecord, exc: Exception,
) -> rpt.TrajectoryReport:
    """评分后端异常 → 单条 fail-closed 行。

    **不静默丢**（丢了会让分母悄悄变小），也**不让它拖垮整批**：本行落
    ``invalid`` + fatal，放行结论因此一定是 ``pause``；异常类型与消息写进
    findings，读报表的人能看出这不是轨迹结构问题。
    """
    detail = f"{type(exc).__name__}: {exc}"
    return rpt.TrajectoryReport(
        trajectory_id=record.trajectory_id or "(missing)",
        task_id=record.task_id,
        status=states.STATUS_INVALID,
        findings=(
            {"code": "evaluation_backend_error", "detail": detail,
             "fatal": True},
        ),
        fatal=True,
        sample_items={
            dim: states.ItemState(
                dim, states.INVALID, None, (f"评分后端异常：{detail}",))
            for dim in SAMPLE_DIMENSIONS
        },
        notes=(
            "评分后端异常，本行按 fail-closed 落 invalid（不静默丢弃）；"
            "同批其它轨迹照常评估",
        ),
    )


async def evaluate_trajectories_verified(
    records: Sequence[Mapping[str, Any] | TrajectoryRecord],
    *,
    gold: goldmod.GoldSet | Mapping[str, Any] | None = None,
    llm_client: Any = None,
    driver_factory: Any = None,
    perceptor_factory: Any = None,
    config: verifymod.VerificationConfig | None = None,
    rubric: str = rubric_version.RUBRIC_VERSION,
    scorer_fingerprint: str = "",
    split: str = "calibration",
) -> rpt.EvalReport:
    """**带轨道 B** 的评估入口：先现场核验，再跑双轨报表。

    - 一条轨迹一个 ``driver``：按 ``driver`` 分组，**一组一条会话**
      （现场核验是批处理，每站 launch 一次的代价不可接受）；
    - 驱动起不来 ⇒ 该组全部 ``unavailable``，**不中断整批**、不影响 A 轨；
    - 同一站点在批内只核一次（共享缓存，且**失败不缓存**）；
    - 感知器按轨迹构造（LLM 版要注入目标片名）；缺省走
      ``build_perceptor``（受 ``TRAJECTORY_PERCEPTOR`` 控制）。

    Args:
        driver_factory: ``async with factory(kind) as driver``。缺省
            :func:`~.verify.default_driver`；测试可注入假驱动。
        perceptor_factory: ``factory(title) -> Perceptor``。
        config: 预算 / 驱动选择；缺省见
            :class:`~.verify.VerificationConfig`。
    """
    config = config or verifymod.VerificationConfig()
    factory = driver_factory or verifymod.default_driver
    records_parsed = [
        r if isinstance(r, TrajectoryRecord) else parse_record(r)
        for r in records
    ]

    # 一条轨迹一个驱动名：不同 driver 的轨迹**不能共用一条会话**。
    groups: dict[str, list[TrajectoryRecord]] = {}
    for record in records_parsed:
        if not validate_record(record).ok:
            continue  # 结构不可评的轨迹不核验（它连站点都切不出来）
        if _is_native(record):
            continue
        kind = verifymod.resolve_driver_kind(record, config)
        groups.setdefault(kind, []).append(record)

    verifications: dict[str, dict[str, verifymod.SiteVerification]] = {}
    for kind, group in groups.items():
        cache: dict[tuple[str, str], verifymod.SiteVerification] = {}
        try:
            async with AsyncExitStack() as stack:
                driver = await stack.enter_async_context(factory(kind))
                verifier = verifymod.SiteVerifier(
                    driver, config=config, cache=cache)
                for record in group:
                    units = parsemod.sites_of(
                        record.messages, trajectory_id=record.trajectory_id)
                    perceptor = _perceptor_for(record, perceptor_factory)
                    verifications[record.trajectory_id] = await verifier.verify(
                        units, record=record, perceptor=perceptor)
        except Exception as exc:  # noqa: BLE001 - 整组不可用只降级 B 轨
            reason = (
                f"现场核验会话不可用（{type(exc).__name__}）"
                "——B 项测不成，A 轨不受影响"
            )
            for record in group:
                units = parsemod.sites_of(
                    record.messages, trajectory_id=record.trajectory_id)
                verifications[record.trajectory_id] = {
                    unit.unit_id: verifymod.SiteVerification(
                        unit_id=unit.unit_id,
                        status=verifymod.VERIFY_UNAVAILABLE,
                        driver=kind,
                        comparable=False,
                        reason=reason,
                    )
                    for unit in units
                }

    return evaluate_trajectories(
        records,
        gold=gold,
        llm_client=llm_client,
        rubric=rubric,
        scorer_fingerprint=scorer_fingerprint,
        split=split,
        verifications=verifications,
    )


def _perceptor_for(record: TrajectoryRecord, factory: Any) -> Any:
    """按轨迹构造感知器（LLM 版要注入目标片名）。"""
    if factory is not None:
        return factory(record.title)
    from trajectory_pipeline.perception.factory import build_perceptor

    return build_perceptor(target_title=record.title)


__all__ = [
    "SAMPLE_DIMENSIONS",
    "SITE_DIMENSIONS",
    "TRACK_B_DIMENSIONS",
    "default_scorer_fingerprint",
    "evaluate_trajectories",
    "evaluate_trajectories_verified",
]
