"""Site evidence for the Hermes target node, independent of model conclusions."""

import re
from typing import Any

from trajectory_pipeline.executor.branches import error_page_evidence
from trajectory_pipeline.perception.base import Observation
from trajectory_pipeline.perception.rule_perceptor import (
    block_side_evidence,
    edge_challenge_evidence,
    login_gate_evidence,
    paywall_evidence,
)

_DERIVATIVE = re.compile(r"解说|讲解|影评|混剪|速看|看完|\b(?:reaction|review|recap|explained)\b", re.I)
_COPYRIGHT = re.compile(r"版权.{0,18}(?:无法播放|无法观看|不可播放|暂不支持|不能播放|暂不可看|限制播放)")
_NOT_FOUND = re.compile(r"^(?:404|410)(?:\s+(?:not found|gone|页面不存在))?$", re.I)
BARRIERS = frozenset({"wrong_content", "broken", "subscription_wall", "login_required", "partial_free"})


def page_barrier(page: dict, title: str) -> str:
    """Classify explicit page evidence. Missing observations cannot establish a barrier."""
    heading = (page.get("page_title") or "").strip()
    body = page.get("body_text") or ""
    if not body.strip() or page.get("degraded") or edge_challenge_evidence(heading, body):
        return ""
    if (_NOT_FOUND.fullmatch(heading) and body.strip().casefold().startswith(heading.casefold())
            and page.get("elements_total") == page.get("video_tag_count") == 0
            and (page.get("iframe_count") == 0 or body.strip().casefold() == heading.casefold())
            and error_page_evidence(Observation(**page))):
        return "broken"
    target = title.strip().casefold()
    if not target or target not in heading.casefold():
        return ""
    if _COPYRIGHT.search(body[:500]) or block_side_evidence(heading, body):
        return "access_restricted"
    if page.get("video_tag_count") and _DERIVATIVE.search(heading.casefold().replace(target, "")):
        if any(target in line and _DERIVATIVE.search(line.replace(target, ""))
               and line.strip() in heading.casefold() for line in body[:500].casefold().splitlines()):
            return "wrong_content"
        return ""
    if login_gate_evidence(body):
        return "login_required"
    if paywall_evidence(body) and not re.search(r"试看|试播|免费.{0,6}前\s*\d+|前\s*\d+\s*(?:分钟?|秒)免费", body):
        return "subscription_wall"
    return ""


def access_diagnosis(evidence: dict, branch: str | None) -> str:
    """Keep collection failures and site restrictions distinct from confirmed business labels."""
    error = evidence.get("error")
    if branch in BARRIERS:
        return branch
    if error in ("captcha", "blocked_cf", "access_restricted"):
        return "access_review"
    if error in ("player_media_removed", "player_not_mounted", "media_not_ready",
                 "player_frame_unverified", "player_load_timeout", "player_reload_timeout"):
        return "initialization_failure"
    if error in ("wrong_content", "preview_unverified", "offer_unverified", "paywall"):
        return "evidence_insufficient"
    return "execution_failure" if error else "unresolved"


def compare_environments(left: dict, right: dict) -> dict[str, Any]:
    """Contrast independently observed business responses for the exact same target."""
    if (not left.get("url") or not left.get("task") or left.get("url") != right.get("url")
            or left.get("task") != right.get("task") or left.get("engine") == right.get("engine")):
        raise ValueError("Expected the same target in two different environments")
    observations = []
    for doc in (left, right):
        requests = [r for r in doc["requests"] if r.get("endpoint") == "vinfo_proxy"]
        if len(requests) != 1 or not doc.get("engine"):
            raise ValueError("Missing or ambiguous business response")
        response, = requests
        code = response.get("codes", {}).get("ret")
        if response.get("status") != 200 or type(code) is not int:
            status = "transport_or_protocol_error"
        elif code == 0:
            status = "request_accepted"
        elif "版权" in response.get("reason", []):
            status = "copyright_signal"
        else:
            status = "business_error"
        progress = False
        for a, b in zip(doc["checks"], doc["checks"][1:]):
            for x, y in zip(a["media"], b["media"]):
                if (all(m["ready"] >= 2 and not m["paused"] and not m["error"] for m in (x, y))
                        and x["duration"] and x["duration"] == y["duration"]
                        and y["position"] > x["position"] and y["frames"] > x["frames"]):
                    progress = True
        observations.append(dict(engine=doc["engine"], http=response.get("status"), code=code,
                                 status=status, media_progress=progress))
    statuses = {o["status"] for o in observations}
    return dict(task=left["task"], url=left["url"], observations=observations,
                environment_difference="request_accepted" in statuses and len(statuses) == 2,
                pool_eligible=False)
