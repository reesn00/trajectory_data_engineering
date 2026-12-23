"""Validate real Hermes requests and the bounded site actions in a retrieval session."""
import json
import re

from trajectory_pipeline import projection
from trajectory_pipeline.executor.hermes_player import verified_playback
from trajectory_pipeline.executor.hermes_runtime import _allowed
from trajectory_pipeline.executor.playback_assessment import assess_playback, directory_size
from trajectory_pipeline.executor.retrieval import answer_issues
from trajectory_pipeline.executor.retrieval_worker import OPERATIONS, SYSTEM, TOOLS
from trajectory_pipeline.outcomerules.seasons import episode_matches


def valid_system(prompt: str) -> bool:
    """Accept the frozen legacy prompt or a bounded execution environment suffix."""
    # Hermes trims the final newline on the wire. Preserve the actual archived bytes.
    return prompt == SYSTEM or bool(re.fullmatch(
        re.escape(SYSTEM) + r"\n\nAgent应用：Hermes Agent\n运行环境：\n"
        r"- 系统：[\w .()+/-]{1,128}\n- 平台：[\w .()+/-]{1,128}\n"
        r"- 终端：[\w .+-]{1,80}\n- 时间：\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\+00:00\n?", prompt))


def session_steps(messages: list, tools: list, inputs: list, *, blocked: set | None = None) -> list[tuple]:
    """Enforce the retrieval contract on top of the model request checks."""
    if (not messages or set(messages[0]) != {"role", "content"} or messages[0]["role"] != "system"
            or not valid_system(messages[0]["content"])
            or TOOLS != {t["function"]["name"]: t["function"] for t in tools}):
        raise ValueError("Invalid retrieval instructions or tool definitions")
    steps = projection.session_steps(messages, tools, inputs, blocked=blocked)
    offered = ["get_search_results"]
    for i, (cid, name, _, result) in enumerate(steps):
        if inputs[i]["tools"] != offered:
            raise ValueError("Unexpected tools for retrieval stage")
        if blocked and cid in blocked and result.get("error") and "decision" not in result:
            continue
        if name == "get_search_results":
            offered = (["site_navigate"] if result.get("authorization") else
                       ["recommend_candidates"] if result["candidates"] else [])
        elif name == "recommend_candidates":
            offered = ["site_navigate"] if result.get("authorized") else []
        elif name == "report_site_result":
            offered = []
        elif name != "site_navigate" or result.get("executed") is not False:
            offered = [] if result["decision"]["stop"] else list(OPERATIONS)
            offered.append("report_site_result")
    if inputs[-1]["tools"] != offered:
        raise ValueError("Unexpected tools for final request")
    return steps


def check_site(record: dict, ctx: dict, hosts: list, playback_only: bool) -> str | None:
    """Recheck the authorized URL, content judgment and independent media proof."""
    meta = record["meta"]
    messages = record["messages"]
    steps = session_steps(messages, record["tools"], meta["inputs"])
    if (messages[1]["content"] != ctx["user_prompt"] or not steps or steps[0][1] != "get_search_results"
            or meta["calls"] != [[s[0], "ok"] for s in steps]):
        return "invalid_contract"
    grant = steps[0][3].get("authorization")
    start = 1
    if not grant:
        if steps[1][1] != "recommend_candidates":
            return "missing_recommendation"
        grant = steps[1][3]
        start += 1
    url = ctx["url"]
    results = steps[0][3]
    if (grant.get("authorized") is not True or grant["search_id"] != results["search_id"]
            or grant["url"] != url or meta["entry_url"] != url
            or not any(c["candidate_id"] == grant["candidate_id"] and c["url"] == url
                       for c in results["candidates"])):
        return "invalid_authorization"
    actions = steps[start:-1]
    if (not actions or len(actions) > ctx["limit"] or actions[0][1:3] != ("site_navigate", {"url": url})
            or actions[-1][1] != "verify_playback" or steps[-1][1] != "report_site_result"):
        return "invalid_action"
    snapshot = ""
    for index, (_, name, args, receipt) in enumerate(actions):
        if ((index and name not in OPERATIONS) or not _allowed(receipt.get("url"), hosts)
                or set(args) != set(TOOLS[name]["parameters"]["properties"])):
            return "invalid_action"
        if name in ("site_click", "site_search") and receipt.get("executed") is not False:
            ref = args["ref"]
            if not re.fullmatch(r"e[0-9]+", ref) or len(re.findall(rf"\[(?:ref=)?{ref}\]", snapshot)) != 1:
                return "unobserved_control"
        snapshot = receipt.get("snapshot", "")
    outcome, = ctx["outcomes"]
    report = steps[-1][2]
    evidence = ctx["evidence"]
    if (evidence["initial"]["url"] != ctx["landed_url"] or evidence["final"]["url"] != ctx["player_url"]
            or actions[-1][3]["url"] != ctx["player_url"]
            or actions[-1][3].get("samples") != [evidence["first"], evidence["second"]]
            or not verified_playback(evidence, actions[-1][3], ctx["title"])):
        return "playback_failed"
    if (report.get("matched") is not True or report != outcome["report"]
            or not episode_matches(ctx["user_prompt"], evidence["final"]["page_title"])
            or outcome["play_page_url"] != ctx["player_url"] or outcome["question"] != "player.ok"):
        return "outcome_mismatch"
    assessment = meta["playback_assessment"]
    expected = assess_playback(evidence, scope=ctx["requested_scope"], title=ctx["title"],
                               answer=assessment["judge_answer"], quotes=outcome.get("page_quotes"))
    fact = ctx["facts"][ctx["index"]]
    if (assessment != expected or any(fact.get(k) != v for k, v in expected.items())
            or fact["url"] != ctx["player_url"] or fact["success"] != ctx["success"]
            or fact["title"] != evidence["final"]["page_title"]
            or fact["directory_size"] != directory_size(evidence["final"], ctx["title"])
            or steps[-1][3]["evidence"] != ctx["facts"][:ctx["index"] + 1]):
        return "evidence_mismatch"
    if not playback_only:
        if not ctx["success"] or outcome["branch"] is not None:
            return "visit_rejected"
        if (ctx["issues"] or meta["playback_assessment"]["judge_answer"] is not True
                or meta["playback_assessment"]["review_reason"]
                or answer_issues(messages[-1]["content"], ctx["facts"], check_claims=False)):
            return "invalid_task_answer"
    return None
