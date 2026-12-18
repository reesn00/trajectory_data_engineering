"""Site evidence for the Hermes target node, independent of model conclusions."""

import re
from typing import Any
from urllib.parse import urlsplit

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


_QQ_ERROR = re.compile(r"当前浏览器不支持加密播放.{0,180}?错误码[：:\s]+70013080\.14\b", re.S)
_DRM_ERROR = re.compile(
    r"^[ \t]*播放(?:异常|失败).{0,80}?(?:DRM|数字版权管理).{0,60}?当前浏览器"
    r".{0,40}?(?:不支持|版本过低).{0,30}?无法播放.{0,50}?(?:升级|客户端)", re.I | re.M | re.S,
)


def environment_signal(
    page: dict, title: str, *, player_text: str = "", snapshot: str = "",
) -> dict[str, str] | None:
    """Require a target-bound playback error, not a generic DRM mention."""
    heading = page.get("page_title") or ""
    body = page.get("body_text") or ""
    if not any("加密播放" in value or "播放异常" in value or "播放失败" in value
               for value in (player_text, body[:1200], snapshot)):
        return None
    if (not title.strip() or title.casefold() not in heading.casefold() or page.get("degraded")
            or edge_challenge_evidence(heading, body) or block_side_evidence(heading, body)
            or login_gate_evidence(body) or paywall_evidence(body)):
        return None
    try:
        host = urlsplit(page.get("url") or "").hostname
    except ValueError:
        return None
    for source, text in (("player", player_text), ("body", body[:1200]), ("snapshot", snapshot)):
        if not text:
            continue
        if source == "snapshot":
            # 只读独立错误文本块，避免跨控件拼接出一条不存在的提示。
            blocks = re.findall(r"(?m)^\s*- text: (.+)$", text)
        else:
            blocks = [text]
        for block in blocks:
            if host == "v.qq.com" and _QQ_ERROR.search(block[:600]):
                return dict(source=source, rule="qq_encrypted_playback", code="70013080.14")
            if source != "player" and host != "www.iqiyi.com":
                continue
            if _DRM_ERROR.search(block):
                return dict(source=source, rule="drm_browser_incompatible")
    return None


ROUTE_FAILURES = frozenset({
    "unavailable_redirect", "target_unconfirmed", "页面已变化", "搜索页已变化",
    "等待期间页面已变化", "观察期间发生跳转",
})


def search_entry(url: str) -> bool:
    """Identify a search route independently of the result cards it displays."""
    try:
        path = urlsplit(url).path
    except ValueError:
        return False
    return bool(re.match(r"^/(?:so|search)(?:/|$)", path, re.I))


def unavailable_redirect(page: dict) -> bool:
    """Detect an unavailable video with an imminent forced navigation."""
    return bool(page.get("video_tag_count") == 0 and not page.get("degraded")
                and re.search(r"(?:视频|页面|内容)(?:去哪了|不存在|已失效|已删除|不见了)", page["page_title"])
                and re.search(r"(?:视频|页面|内容)(?:不见了|不存在|已删除|已失效).{0,40}?"
                              r"\d+\s*秒后.{0,10}跳转至?首页", page["body_text"], re.S))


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
    if environment_signal(page, title):
        return "encrypted_playback_unsupported"
    if _COPYRIGHT.search(body[:500]) or block_side_evidence(heading, body):
        return "access_restricted"
    if page.get("video_tag_count") and _DERIVATIVE.search(heading.casefold().replace(target, "")):
        if any(target in line and _DERIVATIVE.search(line.replace(target, ""))
               and line.strip() in heading.casefold() for line in body[:500].casefold().splitlines()):
            return "wrong_content"
        return ""
    if login_gate_evidence(body):
        return "login_required"
    if search_entry(page.get("url", "")):
        return ""
    if paywall_evidence(body) and not re.search(r"试看|试播|免费.{0,6}前\s*\d+|前\s*\d+\s*(?:分钟?|秒)免费", body):
        return "subscription_wall"
    return ""


def access_diagnosis(evidence: dict, branch: str | None) -> str:
    """Keep collection failures and site restrictions distinct from confirmed business labels."""
    error = evidence.get("error")
    if branch in BARRIERS:
        return branch
    if error == "external_results":
        return "external_results"
    if error in ROUTE_FAILURES:
        return "evidence_insufficient"
    if error == "encrypted_playback_unsupported":
        return "environment_incompatible"
    if error in ("captcha", "blocked_cf", "access_restricted"):
        return "access_review"
    if error == "media_unobservable":
        return "media_unobservable"
    if error == "media_stalled":
        return "playback_stalled"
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
