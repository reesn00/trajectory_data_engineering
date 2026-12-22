"""Separate observed playback from a judge's verdict and the requested series scope."""
from __future__ import annotations

import re
from typing import Any

_NUMBER = r"[一二三四五六七八九十百两零〇0-9]+"
_SERIES = re.compile(
    rf"全\s*(?:{_NUMBER}\s*)?[季集]|所有[季集]|每一?季|整部剧|"
    rf"第?{_NUMBER}季?\s*(?:至|到|[-~–])\s*第?{_NUMBER}季|\ball seasons\b", re.I,
)
_MEMBERSHIP = re.compile(r"(?:会员|VIP)\s*(?:尊享|专享|可看|观看|看)\s*(?:全集|全季)|全集需会员", re.I)


def requested_scope(prompt: str) -> str:
    """Identify requests for an episode directory or for viewing the full collection."""
    matches = [m.group() for m in _SERIES.finditer(prompt)
               if not re.search(r"(?:不需要|不用|不要|无需|不要求)\s*$", prompt[:m.start()])]
    if not matches:
        return "playback"
    if (all(m == "全集" for m in matches) and re.search(r"网址|链接|入口|地址", prompt)
            and not re.search(r"免费|免会员|每集|每一集|全部可|逐集|免付费", prompt)):
        return "directory"
    return "series"


def directory_size(page: dict, title: str) -> int | None:
    """Return the contiguous episode count evidenced by the target's directory."""
    body = page.get("body_text") or ""
    if not title or title not in (page.get("page_title") or "") or title not in body:
        return None
    # 选集总数须与展开入口相互印证，避免用页尾其他剧目的“集全”标签。
    section = re.split(r"猜你喜欢|相关推荐|为你推荐|精彩短视频", body.split(title, 1)[1][:300])[0]
    count = re.search(r"选集\s+([1-9]\d{0,2})集全\s+(?:第\d+部\s+)*1\s+2\s+(?:\d+\s+)*查看全部[（(]\1[）)]", section)
    if count:
        return int(count[1])
    match = re.search(r"正在播放\s*《" + re.escape(title) + r"》\s*第\d+集\s+"
                      r"((?:\d+-\d+\s+){2,})(?=\d+\s)", body)
    if not match:
        return None
    end = 0
    for left, right in re.findall(r"(\d+)-(\d+)", match[1]):
        if int(left) != end + 1 or int(right) < int(left):
            return None
        end = int(right)
    return end


def coverage(page: dict, title: str, scope: str) -> str:
    """Report only the scope supported by the observed player page."""
    if scope == "series":
        return "partial"
    if scope in ("directory", "legacy") and directory_size(page, title):
        return "episode_directory"
    return "partial" if scope == "directory" else "current_playback"


def assess_playback(
    evidence: dict, *, scope: str, title: str, answer: bool | None, quotes: object,
) -> dict[str, Any]:
    """Assess an already verified player and report without inferring full viewing rights."""
    body = evidence["final"]["body_text"]
    proof = evidence.get("media_proof") or {}
    samples = proof.get("price_samples")
    observations = []
    if isinstance(samples, list) and len(samples) == 2:
        observations = [*samples, proof.get("price_final")]
    local = [s["text"] for s in observations if isinstance(s, dict) and s.get("scoped") is True
             and isinstance(s.get("text"), str)]
    citations = ([q for q in quotes if isinstance(q, str) and q.strip()]
                 if isinstance(quotes, (list, tuple)) else [])
    location = "unknown"
    if citations and len(local) == 3 and all(q in body for q in citations):
        hits = [any(q in text for text in local) for q in citations]
        location = "player" if all(hits) else "mixed" if any(hits) else "page_only"
    covered = coverage(evidence["final"], title, scope)
    reason = ("series_coverage_unverified" if covered == "partial" else
              "judge_conflict" if answer is False else "judge_uncertain" if answer is None else None)
    return dict(playback_verified=True, judge_answer=answer, quote_scope=location,
                series_access="membership_indicated" if _MEMBERSHIP.search(body) else "unknown",
                requested_scope=scope, coverage=covered,
                review_reason=reason)
