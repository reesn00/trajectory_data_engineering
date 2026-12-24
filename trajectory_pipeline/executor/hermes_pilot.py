"""Project-side validation and dispatch for Hermes nodes."""
import json
import re
from typing import Any
from urllib.parse import urlsplit

from trajectory_pipeline.executor.branches import RunLedger, guarded_branch
from trajectory_pipeline.executor.browser.page_driver import PageDriver
from trajectory_pipeline.executor.gatekeeper import BLOCK_VERDICTS, FailClosed, Verdict, intercept
from trajectory_pipeline.executor.hermes_access import BARRIERS, page_barrier, search_entry
from trajectory_pipeline.executor.hermes_player import external_links, verified_playback, verified_preview
from trajectory_pipeline.executor.hermes_runtime import HermesRuntime, _allowed
from trajectory_pipeline.executor.steps.aggregator import (
    ROLE_AGGREGATOR,
    IntermediateResult,
    resolve_into_candidates,
)
from trajectory_pipeline.executor.steps.search import Candidate
from trajectory_pipeline.executor.steps.visit import VisitResult, admit_landing_host, judge_player
from trajectory_pipeline.outcomerules import reported_urls, urls_in_text
from trajectory_pipeline.perception.base import LinkItem, Observation, Perceptor, Q


HermesPilot = HermesRuntime


def _require_completion(trace):
    status = trace.get("meta", {}).get("status", "completed")
    if status != "completed":
        raise RuntimeError(f"Hermes {status}")


def _answer(content):
    # 部分模型会把唯一的 JSON 对象包在 Markdown 围栏中。只接受整段包裹，保留原始消息。
    fenced = re.fullmatch(r"\s*```(?:json)?\s*(\{.*\})\s*```\s*", content, re.I | re.S)
    return json.loads(fenced.group(1) if fenced else content)


def _selection(trace, hosts, limit):
    system, user, action, reply, final = trace["messages"]
    if [m["role"] for m in (system, user, action, reply, final)] != [
        "system", "user", "assistant", "tool", "assistant"
    ] or final.get("tool_calls"):
        raise ValueError("消息顺序异常")
    call, = action["tool_calls"]
    if (not call["id"] or call["id"] != reply["tool_call_id"]
            or call["function"]["name"] != "read_aggregator"
            or json.loads(call["function"]["arguments"]) != {}
            or trace["meta"]["calls"] != [[call["id"], "ok"]]):
        raise ValueError("取证调用不完整")
    page = json.loads(reply["content"])
    if not _allowed(page["url"], hosts):
        raise ValueError("聚合页落地超出范围")
    links = page["links"]
    answer = _answer(final["content"])
    if not isinstance(answer, dict) or set(answer) != {"selected"}:
        raise ValueError("只允许提名链接编号")
    ids = answer["selected"]
    if not isinstance(ids, list) or len(ids) > limit:
        raise ValueError("链接提名格式或数量不符合要求")
    picks = {}
    for index in ids:
        if type(index) is not int or not 1 <= index <= len(links):
            raise ValueError("提名编号不在页面证据中")
        url, text = links[index - 1]
        if _allowed(url, hosts) and urlsplit(url).hostname != urlsplit(page["url"]).hostname:
            picks.setdefault(url, text)
    return page["url"], list(picks.items())


async def visit_hermes(
    pilot: HermesRuntime, driver: PageDriver, ledger: RunLedger, candidate: Candidate, *,
    task_id: str, title: str, max_links: int, max_chars: int | None,
    engine: str, stats: dict[str, int], seconds: float = 90,
) -> IntermediateResult:
    result = IntermediateResult(role=ROLE_AGGREGATOR, candidate=candidate)
    result.note("Hermes 聚合页")
    try:
        if not _allowed(candidate.url, pilot.allowed_hosts):
            raise ValueError("入口超出试点范围")
        result.hermes_trace = await pilot.run({
            "node": "aggregator", "seconds": seconds,
            "task_id": task_id, "url": candidate.url, "title": title, "limit": max_links,
        })
        _require_completion(result.hermes_trace)
        result.landed_url, picks = _selection(result.hermes_trace, pilot.allowed_hosts, max_links)
    except RuntimeError as exc:
        reason = f"Hermes 子任务失败 ({exc})"
    except (ValueError, TypeError, KeyError) as exc:
        reason = f"Hermes 提名或证据无效 ({type(exc).__name__})"
    else:
        if picks:
            await resolve_into_candidates(
                driver, result, picks, origin=ROLE_AGGREGATOR, engine=engine,
                max_chars=max_chars, max_links=max_links, stats=stats, parent=result.landed_url,
            )
            result.candidates = [
                c for c in result.candidates if _allowed(c.url, pilot.allowed_hosts)
            ]
        if result.candidates:
            return result
        reason = "无通过校验的提名"
    result.note(reason)
    ledger.record(candidate.url, "unresolved", reason, site_url=candidate.url,
                  exit_stage="intermediate.hermes", exit_signal="unresolved")
    return result


def _paired_receipt(trace, limit):
    system, user, *turns, final = trace["messages"]
    if (system["role"] != "system" or not system["content"] or user["role"] != "user"
            or final["role"] != "assistant" or final.get("tool_calls")
            or not turns or len(turns) % 2 or len(turns) > limit * 2):
        raise ValueError("目标站消息不完整")
    ids = []
    for action, reply in zip(turns[::2], turns[1::2]):
        call, = action["tool_calls"]
        if (action["role"] != "assistant" or reply["role"] != "tool"
                or call["function"]["name"] != "player_step"
                or not call["id"] or call["id"] in ids or call["id"] != reply["tool_call_id"]):
            raise ValueError("目标站工具调用未配对")
        ids.append(call["id"])
    if trace["meta"]["calls"] != [[i, "ok"] for i in ids]:
        raise ValueError("存在未完成的动作")
    last = json.loads(turns[-1]["content"])
    action = json.loads(turns[-2]["tool_calls"][0]["function"]["arguments"])["action"]
    return last, action


def reviewed_links(trace: dict, title: str, hosts: set[str], limit: int) -> tuple[str, list[dict]]:
    """Reconstruct an external handoff from paired tool observations, never from model URLs."""
    _require_completion(trace)
    evidence = trace["evidence"]
    receipt, action = _paired_receipt(trace, limit)
    for i, turn in enumerate(trace["messages"][2:-1:2]):
        args = json.loads(turn["tool_calls"][0]["function"]["arguments"])
        if ((i == 0 and args["action"] != "inspect") or set(args) - {"action", "ref"}
                or args["action"] not in ("inspect", "click", "search", "verify")):
            raise ValueError("Invalid discovery action")
    parent = receipt["url"]
    decision = receipt["decision"]
    if (trace["meta"].get("status") != "completed" or trace["title"] != title
            or evidence.get("error") != "external_results" or "blocked" in evidence or "final" in evidence
            or not (action == "search" or search_entry(parent))
            or not _allowed(parent, hosts) or urlsplit(parent).hostname != urlsplit(evidence["initial"]["url"]).hostname
            or receipt["verified"] is not False or receipt["videos"] != 0 or receipt["preroll"] is not False
            or "access" in receipt or "error" in receipt or decision["stop"] is not True
            or decision["options"] != [] or decision["reason"] != "external_results"
            or _answer(trace["messages"][-1]["content"])["reached"] is not False):
        raise ValueError("Invalid external handoff")
    observed = external_links(receipt["snapshot"], parent, title)
    links = [row for row in observed if row["ref"] in receipt["external_refs"]]
    if (not links or [row["ref"] for row in links] != receipt["external_refs"]
            or links != evidence["handoff"]):
        raise ValueError("External link evidence mismatch")
    return parent, links


def _player_receipt(trace, obs, limit, *, terminal=False):
    last, action = _paired_receipt(trace, limit)
    if action not in (("inspect", "verify") if terminal else ("verify",)) or last["url"] != obs.url:
        raise ValueError("末步无播放验收回执")
    return last


def confirmed_barrier(trace: dict, title: str, landed: str, hosts: set[str], limit: int) -> str:
    """Recompute a negative from the same target page and the paired terminal tool receipt."""
    _require_completion(trace)
    evidence = trace["evidence"]
    page = evidence["blocked"]
    obs = Observation(**page)
    if obs.url != landed or not _allowed(landed, hosts) or "final" in evidence:
        return ""
    error = evidence.get("error")
    expected = {"paywall": "subscription_wall", "login_wall": "login_required",
                "broken": "broken", "wrong_content": "wrong_content", "partial_free": "partial_free"}
    if error not in expected or not title:
        return ""
    for turn in trace["messages"][2:-1:2]:
        call, = turn["tool_calls"]
        args = json.loads(call["function"]["arguments"])
        if (args.get("action") not in ("inspect", "click", "search", "verify")
                or set(args) - {"action", "ref"}):
            return ""
    first, = trace["messages"][2]["tool_calls"]
    if json.loads(first["function"]["arguments"]).get("action") != "inspect":
        return ""
    barrier = page_barrier(page, title)
    verdict = intercept(obs)
    if barrier == "access_restricted" or verdict in (Verdict.CAPTCHA, Verdict.BLOCKED_CF):
        return ""
    if error == "partial_free":
        if (barrier in ("wrong_content", "broken", "login_required")
                or verdict == Verdict.LOGIN_WALL or not verified_preview(evidence, title)):
            return ""
    elif barrier != expected[error]:
        return ""
    receipt = _player_receipt(trace, obs, limit, terminal=error != "partial_free")
    if (receipt.get("verified") is False and receipt.get("access") == expected[error]
            and not receipt.get("links") and not receipt.get("preroll")):
        return expected[error]
    return ""


def _player_report(trace, obs, limit, minimum):
    if _player_receipt(trace, obs, limit).get("verified") is not True:
        raise ValueError("末步未验证播放")
    final = trace["messages"][-1]
    report = _answer(final["content"])
    if not isinstance(report, dict) or report.get("reached") is not True:
        raise ValueError("模型放弃或未完成")
    # 中文左括号紧跟 URL 时会被现有证据校验器当成地址的一部分。
    if isinstance(report.get("why"), str):
        report["why"] = re.sub(r"(https?://[^\s（]+)（", r"\1 （", report["why"])
    why = str(report.get("why") or "")
    urls = reported_urls(report)
    visible = {obs.url, *(link.href for link in obs.links or ())}
    rows = report.get("selected")
    if (not why.strip() or len(urls) < max(1, minimum) or obs.url not in urls
            or not (urls | urls_in_text(why)) <= visible
            or not isinstance(rows, (list, tuple)) or not rows):
        raise ValueError("报告缺失或引用未观察的网址")
    selected = []
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("url"), str) or row["url"] not in urls:
            raise ValueError("报告缺失或引用未观察的网址")
        reason = row["why"] if isinstance(row.get("why"), str) else ""
        if not urls_in_text(reason) <= visible:
            raise ValueError("报告缺失或引用未观察的网址")
        selected.append({"url": row["url"], "why": reason})
    return {"reached": True, "why": why, "selected": selected}


async def visit_player(
    pilot: HermesRuntime, perceptor: Perceptor, ledger: RunLedger, result: VisitResult, *,
    task_id: str, title: str, goal: str, minimum: int, steps: int, seconds: float, wait_s: float,
    host_counts: dict[str, int] | None, max_per_host: int,
    events: list[dict[str, Any]], calls: list[dict[str, Any]], alternatives: list[dict] | None = None,
    task_prompt: str | None = None, target_season: int | None = None,
) -> VisitResult:
    url = result.candidate.url
    result.note("Hermes 目标站")
    excluded = [h for h, n in (host_counts or {}).items() if max_per_host and n >= max_per_host]
    if urlsplit(url).hostname in excluded:
        result.skipped_reason = "目标主机预算耗尽"
        return result
    verdict = None
    blocked = None
    confirmed = ""
    try:
        if steps <= 0 or not _allowed(url, pilot.allowed_hosts):
            raise ValueError("目标站预算或入口无效")
        if target_season:
            goal = (f"{goal} 本次只核验《{title}》第{target_season}季的正片入口。"
                    "只报告当前实际播放的季和链接，其他季由控制器汇总。")
            minimum = 1
        trace = await pilot.run({
            "node": "player", "task_id": task_id, "title": title, "goal": goal,
            "url": url, "steps": steps, "seconds": seconds, "excluded": excluded,
            "minimum": minimum, "wait_s": wait_s,
            "discover": result.candidate.origin != "hermes_search",
            **({"alternatives": alternatives} if alternatives else {}),
        })
        result.hermes_trace = trace
        if target_season:
            trace["meta"]["season_target"] = target_season
        for usage in trace.pop("llm_calls", []):
            calls.append(dict(usage, caller="hermes_player", candidate=url,
                              trajectory_id=trace.get("trajectory_id")))
        _require_completion(trace)
        evidence = trace["evidence"]
        if "initial" in evidence:
            result.site_obs = Observation(**evidence["initial"])
            result.landed_url = result.site_obs.url
            result.skipped_reason = admit_landing_host(result, url, host_counts, max_per_host)
            if result.skipped_reason:
                return result
        if "blocked" in evidence:
            blocked = Observation(**evidence["blocked"])
            verdict = intercept(blocked)
            if result.site_obs:
                confirmed = confirmed_barrier(trace, title, result.site_obs.url, pilot.allowed_hosts, steps)
        if evidence.get("error") or verdict in BLOCK_VERDICTS:
            raise ValueError(evidence.get("error") or "页面被拦截")
        if not result.site_obs or "final" not in evidence:
            raise ValueError("未取得播放证据")
        receipt = json.loads(trace["messages"][-2]["content"])
        links = tuple(LinkItem(text=text, href=href) for href, text in receipt.get("links", [])
                      if _allowed(href, pilot.allowed_hosts))
        obs = Observation(**evidence["final"], links=links, media_sample_first=evidence["first"],
                          media_sample_second=evidence["second"])
        if not all(_allowed(o.url, pilot.allowed_hosts) for o in (result.site_obs, obs)):
            raise ValueError("页面超出主机范围")
        if not verified_playback(evidence, receipt, title):
            raise ValueError("视频未推进")
        report = _player_report(trace, obs, steps, minimum)
    except (AttributeError, TypeError, ValueError, KeyError, IndexError, RuntimeError) as exc:
        reason = f"Hermes 未通过验收：{exc}"
        branch, detail, previous = guarded_branch(verdict, blocked)
        if confirmed:
            branch, detail, previous = confirmed, f"（页面与工具回执一致，{confirmed}）", ""
        elif branch in BARRIERS:
            branch, detail, previous = "unresolved", "（缺少匹配的目标页证据或回执）", branch
        reason += detail
        events.append({
            "stage": "agent", "verdict": verdict.value if verdict else "",
            "reason": reason, "disposition": FailClosed(reason, branch).to_event(),
        })
        ledger.record(result.landed_url or url, branch, reason, site_url=url,
                      exit_stage="hermes.player", exit_signal="verification",
                      exit_question=Q.PLAYER_OK, downgraded_from=previous)
        result.note(reason)
        return result
    judge_player(perceptor, ledger, result, obs, pre_obs=result.site_obs, report=report,
                 verified_request=(title, goal if task_prompt is None else task_prompt))
    return result
