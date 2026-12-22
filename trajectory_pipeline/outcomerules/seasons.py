"""Season-level resource requests and deterministic delivery from verified visits."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any
from urllib.parse import urldefrag, urlsplit

_NUM = r"(?:[0-9]{1,2}|[一二两三四五六七八九十]{1,3})"
_SPAN = re.compile(rf"第?({_NUM})季?\s*(?:至|到|[-~–])\s*第?({_NUM})季")
_ALL = re.compile(rf"全\s*({_NUM})\s*季")
_SEASON = re.compile(rf"第\s*({_NUM})\s*季", re.I)


def _number(raw):
    if raw.isdigit():
        return int(raw)
    digits = "零一二三四五六七八九"
    raw = raw.replace("两", "二")
    if re.fullmatch(r"[一二三四五六七八九]?十[一二三四五六七八九]?", raw):
        left, right = raw.split("十")
        return digits.index(left or "一") * 10 + digits.index(right or "零")
    return digits.index(raw) if len(raw) == 1 and raw in digits else 0


def episode_matches(prompt: str, heading: str) -> bool:
    """Check a numbered episode request against the current player title."""
    pattern = rf"第\s*({_NUM}|\d{{3,4}})\s*集"
    requested = {_number(n) for n in re.findall(pattern, prompt)}
    if not requested:
        return True
    observed = {_number(n) for n in re.findall(pattern, heading)}
    return len(requested) == 1 and requested == observed and 0 not in requested


def season_targets(prompt: str) -> tuple[int, ...]:
    """Expand one explicit season count or contiguous season interval."""
    spans = list(_SPAN.finditer(prompt))
    totals = list(_ALL.finditer(prompt))
    if len(spans) + len(totals) != 1:
        return ()
    match = (spans or totals)[0]
    if re.search(r"(?:不需要|不用|不要|无需|不要求)\s*$", prompt[:match.start()]):
        return ()
    first, last = map(_number, match.groups()) if spans else (1, _number(match[1]))
    return tuple(range(first, last + 1)) if 1 <= first < last <= 99 else ()


def season_number(title: str, heading: str) -> int | None:
    """Bind an unambiguous season to the requested title, never to page recommendations."""
    if not title or title not in heading or _SPAN.search(heading) or _ALL.search(heading):
        return None
    suffix = heading.split(title, 1)[1]
    matches = list(_SEASON.finditer(suffix))
    if len(matches) != 1 or suffix[:matches[0].start()].strip(" 》】·-：:"):
        return None
    return _number(matches[0][1]) or None


def search_reference(run: dict, visit: dict) -> dict | None:
    """Return a bound incremental search reference, an empty dict for invalid evidence, or None for normal visits."""
    url = visit.get("url")
    meta = (visit.get("hermes_trace") or {}).get("meta") or {}
    step_index = meta.get("season_search_step")
    candidates = [c for c in run.get("candidates", []) if c.get("url") == url and c.get("origin") == "season_search"]
    if step_index is None and not candidates:
        return None
    try:
        candidate, = candidates
        if type(step_index) is not int or step_index < 1:
            return {}
        row, = [r for r in run["ledger"]["season_searches"] if r["step"] == step_index]
        step = run["steps"][step_index]
        action, page = step["action"], step["observation"]
        added, = [item for item in row["added"] if item["url"] == url]
        if (row["status"] != "queued" or row["season"] != meta["season_target"]
                or row["season"] not in run["run_config"]["season_targets"]
                or action["tool"] != "goto" or action["params"]["url"] != candidate["parent"]
                or step.get("error") or added["url"] != url
                or not any(link["href"] == added["href"] and link["text"] == candidate["text"]
                           for link in page["links"])):
            return {}
        return dict(step=step_index, query=row["query"], season=row["season"], parent=candidate["parent"],
                    landed=page["url"], href=added["href"], text=candidate["text"])
    except (KeyError, TypeError, IndexError, ValueError):
        return {}


def season_summary(run: dict, verified: set[int] | None = None) -> dict[str, Any]:
    """Join distinct verified season pages and expose gaps without claiming full access."""
    prompt = run.get("user_prompt") or ""
    targets = season_targets(prompt)
    if (not targets or list(targets) != run["run_config"].get("season_targets")
            or run["run_config"].get("target_runtime") != "hermes"):
        return {}
    rows = {}
    urls, ids = set(), set()
    for i, visit in enumerate(run.get("visits") or []):
        if verified is not None and i not in verified:
            continue
        page = visit.get("player_obs") or {}
        heading = page.get("page_title") or ""
        number = season_number(run["title"], heading)
        trace = visit.get("hermes_trace") or {}
        uid = trace.get("trajectory_id")
        url = page.get("url")
        if number not in targets or number in rows or not uid or uid in ids or not url:
            continue
        meta = trace.get("meta") or {}
        assessment = meta.get("playback_assessment") or {}
        outcomes = [o for o in run["outcomes"] if o.get("site_url") == visit.get("url")]
        if (run.get("judgement_trustworthy") is not True or run.get("search_blocked")
                or (run.get("provenance") or {}).get("fixture")
                or meta.get("fixture") or meta.get("status", "completed") != "completed"
                or trace.get("title") != run["title"] or trace.get("task_id") != run["task_id"]
                or type(meta.get("season_target")) is not int or meta["season_target"] not in targets
                or assessment.get("playback_verified") is not True or assessment.get("judge_answer") is not True
                or len(outcomes) != 1 or outcomes[0].get("play_page_url") != url
                or outcomes[0].get("exit_signal") != "series_coverage_unverified"):
            continue
        key = urldefrag(url).url
        if key in urls:
            continue
        evidence = trace.get("evidence") or {}
        if (not evidence.get("first") or not evidence.get("second") or not evidence.get("final")
                or evidence.get("error") or "blocked" in evidence):
            continue
        proof = evidence.get("media_proof") or {}
        media = proof.get("media_title") or ""
        if _SEASON.search(media) and season_number(run["title"], media) != number:
            continue
        # 任务视图不依赖执行器。绑定原始工具回执与采样，离线验收再独立重算播放事实。
        payload = json.dumps([trace.get("messages"), evidence, page.get("body_text"), outcomes[0].get("report")],
                             ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        ids.add(uid)
        urls.add(key)
        rows[number] = dict(season=number, visit=i, trajectory_id=uid, url=url, heading=heading,
                            host=urlsplit(url).hostname, requested=meta["season_target"],
                            evidence_sha256=hashlib.sha256(payload.encode()).hexdigest(),
                            series_access=assessment.get("series_access", "unknown"))
    missing = [n for n in targets if n not in rows]
    contract = (run.get("provenance") or {}).get("output_contract") or {}
    minimum = contract.get("min_urls")
    minimum = minimum if type(minimum) is int and minimum > 0 else 1
    # 逐季入口不证明整季免费观看，也不证明每一集都有权限。
    resources = bool(re.search(r"资源|网址|地址|入口|链接", prompt)) and not re.search(
        r"免费|免会员|无需付费|全集|每集|每一集|逐集|所有集|全部集|完整版|无广告|无删减|字幕|高清|[0-9]+[pPkK]", prompt)
    complete = bool(targets and not missing and len(rows) >= minimum and resources)
    reason = ("missing_seasons" if missing else "access_unverified" if not resources else
              "insufficient_urls" if len(rows) < minimum else None)
    return dict(targets=list(targets), missing=missing, sources=[rows[n] for n in sorted(rows)],
                minimum_urls=minimum, resources_only=resources, complete=complete, reason=reason)
