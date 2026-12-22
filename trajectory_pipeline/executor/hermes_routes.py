"""Bounded reordering of previously discovered Hermes targets."""

import json
import re
from dataclasses import replace
from urllib.parse import parse_qs, urlsplit

from trajectory_pipeline.executor import task_events
from trajectory_pipeline.executor.hermes_access import search_entry
from trajectory_pipeline.executor.hermes_pilot import reviewed_links
from trajectory_pipeline.executor.hermes_player import RECOVERABLE_FAILURES, wrong_content
from trajectory_pipeline.executor.hermes_runtime import _allowed
from trajectory_pipeline.executor.steps.search import Candidate
from trajectory_pipeline.executor.steps.site_search import is_site_homepage
from trajectory_pipeline.executor.steps.visit import VisitResult
from trajectory_pipeline.outcomerules.seasons import season_number


_RESTRICTIONS = (
    ("environment", re.compile(r"不支持(?:当前)?浏览器|浏览器不支持|仅限(?:客户端|手机|app)|需(?:要)?(?:开启|启用)drm", re.I)),
    ("payment", re.compile(r"会员专享|(?:vip|付费)专享|付费观看|购买后观看|仅供试看|免费试看|需开通会员", re.I)),
)


def candidate_conflict(title: str, text: str) -> bool:
    """Apply the same title rules to discovery, controls and playback."""
    return wrong_content(title, text)


def _priority(title, text, url):
    target = title.strip().casefold()
    label = text.casefold()
    context = label.replace(target, "") if target else label
    risks = tuple(name for name, pattern in _RESTRICTIONS if pattern.search(context))
    navigation = is_site_homepage(url) or search_entry(url)
    if navigation:
        risks += ("navigation",)
    return (navigation, candidate_conflict(title, text), target not in label, bool(risks)), risks


def select_entries(candidates: list[Candidate], hosts: set[str], title: str,
                   limit: int, stats: dict[str, int], *, seasons: tuple[int, ...] = (),
                   per_host: int = 0) -> list[Candidate]:
    """Keep authorized sites and prefer distinct requested seasons within visit limits."""
    best = {}
    for candidate in candidates:
        host = candidate.host
        if not host or not _allowed(candidate.url, hosts):
            stats["hermes_out_of_scope"] = stats.get("hermes_out_of_scope", 0) + 1
            continue
        score, _ = _priority(title, candidate.text, candidate.url) if title else ((), ())
        number = season_number(title, candidate.text) if seasons else None
        key = (host, number if number in seasons else None)
        if key in best:
            stats["duplicate_host"] = stats.get("duplicate_host", 0) + 1
            if score >= best[key][0]:
                continue
            stats["hermes_replaced_entry"] = stats.get("hermes_replaced_entry", 0) + 1
        best[key] = (score, candidate)
    if seasons:
        # 先为不同季保留名额，再用剩余候选补位。实际认领季数只看终态播放证据。
        ordered = sorted(best.values(), key=lambda pair: (pair[0], pair[1].rank))
        selected, covered, seen, counts = [], set(), set(), {}
        for fill in (False, True):
            for score, item in ordered:
                number = season_number(title, item.text)
                if not fill and (number not in seasons or number in covered or any(score)):
                    continue
                if _key(item.url) in seen or (per_host and counts.get(item.host, 0) >= per_host):
                    continue
                if len(selected) >= limit:
                    break
                selected.append(item)
                covered.add(number)
                seen.add(_key(item.url))
                counts[item.host] = counts.get(item.host, 0) + 1
        if len(best) > len(selected):
            stats["over_limit"] = len(best) - len(selected)
        return sorted(selected, key=lambda c: c.rank)
    if len(best) > limit:
        stats["over_limit"] = len(best) - limit
    # 仅在名额冲突时按风险取舍，保留入选项之间的搜索顺序供回放核对。
    entries = sorted(best.values(), key=lambda pair: (pair[0], pair[1].rank))[:limit]
    return sorted((c for _, c in entries), key=lambda c: c.rank)


def search_results(search_id: str, query: str, candidates: list[Candidate], hosts: set[str]) -> dict:
    """Expose observed labels without assigning neighbouring snippets to untitled links."""
    rows = []
    seen = set()
    for item in candidates:
        if item.rank in seen or not _allowed(item.url, hosts):
            raise ValueError("Invalid retrieval candidate")
        seen.add(item.rank)
        rows.append(dict(candidate_id=item.rank, title=item.text, host=item.host,
                         url=item.url, eligible=True))
    return dict(search_id=search_id, query=query, candidates=rows)


def same_search_page(requested: str, landed: str) -> bool:
    """Require the original engine and query even after a redirect."""
    try:
        source, target = urlsplit(requested), urlsplit(landed)
        query = parse_qs(source.query)
        actual = parse_qs(target.query)
        return (source.scheme == target.scheme == "https" and source.netloc == target.netloc
                and source.path == target.path and bool(query)
                and all(actual.get(k) == v for k, v in query.items()))
    except ValueError:
        return False


def _key(url):
    parsed = urlsplit(url)
    return parsed.scheme, parsed.netloc.lower(), parsed.path or "/", parsed.query


class HermesRoutes:
    """Keep discovery order intact while scheduling each eligible URL at most once."""

    def __init__(self, candidates: list[Candidate], hosts: set[str], limit: int, per_host: int) -> None:
        self.hosts = hosts
        self.per_host = per_host
        self.limit = limit
        self.queue = []
        self.search_seen = set()
        self.season_pending = {}
        seen = set()
        for candidate in candidates[:limit]:
            if _allowed(candidate.url, hosts) and _key(candidate.url) not in seen:
                self.queue.append(candidate)
                seen.add(_key(candidate.url))

    def _available(self, url, counts):
        return _allowed(url, self.hosts) and (
            not self.per_host or counts.get(urlsplit(url).hostname, 0) < self.per_host)

    def season_candidates(self, candidates: list[Candidate], title: str, season: int,
                          counts: dict[str, int], previous: list[Candidate], stats: dict[str, int]) -> list[Candidate]:
        """Return newly observed links matching the missing season and remaining host budget."""
        seen = {_key(item.url) for item in previous} | self.search_seen
        fresh = []
        for item in candidates:
            if not _allowed(item.url, self.hosts):
                reason = "out_of_scope"
            elif _key(item.url) in seen:
                reason = "duplicate"
            elif not self._available(item.url, counts):
                reason = "host_budget"
            elif season_number(title, item.text) != season or candidate_conflict(title, item.text):
                reason = "season_mismatch"
            elif _priority(title, item.text, item.url)[1]:
                reason = "restricted_or_navigation"
            else:
                fresh.append(item)
                seen.add(_key(item.url))
                self.search_seen.add(_key(item.url))
                continue
            stats[reason] = stats.get(reason, 0) + 1
        return fresh

    def enqueue_season(self, candidates: list[Candidate], counts: dict[str, int], missing: list[int]) -> bool:
        """Admit one eligible result, rechecking host and URL budgets at dispatch."""
        if len(candidates) >= self.limit:
            return False
        seen = {_key(c.url) for c in candidates}
        for season in missing:
            if season not in self.season_pending:
                continue
            entry, pending = self.season_pending[season]
            while pending:
                item = pending.pop(0)
                duplicate = _key(item.url) in seen
                accepted = not duplicate and self._available(item.url, counts)
                task_events.record("guardrail", "season_admission", result={
                    "season": season, "url": item.url, "accepted": accepted,
                    "reason": "duplicate" if duplicate else "accepted" if accepted else "unavailable",
                })
                if not accepted:
                    continue
                rank = max((c.rank for c in candidates), default=0) + 1
                candidate = replace(item, origin="season_search", parent=entry["url"], rank=rank)
                self.queue.append(candidate)
                candidates.append(candidate)
                entry["added"].append(dict(url=item.url, href=item.source_href, rank=item.rank))
                entry["status"] = "queued"
                return True
        return False

    def prioritize_season(self, index: int, title: str, missing: list[int], counts: dict[str, int]) -> Candidate:
        """Prefer an available unverified season, keeping source ranks and visit limits intact."""
        for pos in range(index, len(self.queue)):
            item = self.queue[pos]
            if (self._available(item.url, counts) and season_number(title, item.text) in missing
                    and not candidate_conflict(title, item.text) and not _priority(title, item.text, item.url)[1]):
                self.queue.insert(index, self.queue.pop(pos))
                break
        return self.queue[index]

    def options(self, index: int, counts: dict[str, int], title: str = "") -> list[dict]:
        reserved = counts.copy()
        current = urlsplit(self.queue[index].url).hostname
        reserved[current] = reserved.get(current, 0) + 1
        options = [
            dict(id=i, host=urlsplit(c.url).hostname, text=c.text[:100], rank=c.rank)
            for i, c in enumerate(self.queue[index + 1:], start=index + 1)
            if self._available(c.url, reserved)
        ]
        if title:
            # 菜单位置会变化，提名编号必须始终对应派发前的队列。
            def priority(item):
                score, risks = _priority(title, item["text"], self.queue[item["id"]].url)
                if risks:
                    item["risk_hints"] = list(risks)
                return (*score, item["host"] == current)

            options.sort(key=priority)
        return options[:8]

    def discover(self, result: VisitResult, title: str, counts: dict[str, int],
                 candidates: list[Candidate], steps: int) -> None:
        """Append validated cross-site results within both the original task and site budgets."""
        trace = result.hermes_trace
        if (result.success or result.skipped_reason or not trace or result.candidate.origin == "hermes_search"
                or trace.get("evidence", {}).get("error") != "external_results"):
            return
        audit = trace.setdefault("meta", {})["discovery"] = []
        try:
            if (trace["meta"]["entry_url"] != result.candidate.url
                    or result.landed_url != trace["evidence"]["initial"]["url"]):
                raise ValueError("External result source mismatch")
            parent, links = reviewed_links(trace, title, self.hosts, steps)
        except (KeyError, IndexError, TypeError, ValueError, AttributeError, RuntimeError):
            audit.append(dict(status="invalid_evidence"))
            return
        seen = {_key(c.url) for c in candidates}
        reserved = counts.copy()
        for c in self.queue[self.queue.index(result.candidate) + 1:]:
            reserved[c.host] = reserved.get(c.host, 0) + 1
        rank = max((c.rank for c in candidates), default=0)
        for link in links:
            url = link["url"]
            host = urlsplit(url).hostname
            if not _allowed(url, self.hosts):
                status = "out_of_scope"
            elif _key(url) in seen:
                status = "duplicate"
            elif not self._available(url, reserved):
                status = "host_budget"
            elif len(candidates) >= self.limit:
                status = "task_budget"
            else:
                status = "queued"
                rank += 1
                entry = Candidate(url, link["text"], rank, source_href=url, origin="hermes_search", parent=parent)
                candidates.append(entry)
                self.queue.append(entry)
                seen.add(_key(url))
                reserved[host] = reserved.get(host, 0) + 1
            audit.append(dict(ref=link["ref"], host=host, status=status))

    def advance(self, index: int, result: VisitResult, options: list[dict], counts: dict[str, int],
                *, confirmed_branch: str = "") -> None:
        # 重定向可能消耗另一个候选的额度，不能复用派发前的预算判断。
        pending = dict(enumerate(self.queue[index + 1:], start=index + 1))
        landed = result.landed_url
        if landed and _allowed(landed, self.hosts):
            self.queue[index + 1:] = [c for c in self.queue[index + 1:] if _key(c.url) != _key(landed)]
        trace = result.hermes_trace
        if result.success or result.skipped_reason or not trace or not options:
            return
        error = trace.get("evidence", {}).get("error")
        meta = trace.get("meta", {})
        if meta.get("status") != "completed" or not isinstance(error, str):
            return
        # 业务阻断后工具已关闭。仅由控制器重排剩余站点，不采纳模型对受限页面的操作。
        barriers = {"partial_free": "partial_free", "paywall": "subscription_wall",
                    "wrong_content": "wrong_content", "broken": "broken"}
        if confirmed_branch and barriers.get(error) == confirmed_branch:
            for option in options:
                target = pending.get(option["id"])
                if target not in self.queue[index + 1:] or not self._available(target.url, counts):
                    continue
                if self.queue[index + 1] != target:
                    self.queue.insert(index + 1, self.queue.pop(self.queue.index(target, index + 1)))
                    meta["recovery"] = dict(strategy="controller", reason=confirmed_branch,
                                            candidate_id=option["id"], next_url=target.url)
                return
            return
        if error not in RECOVERABLE_FAILURES:
            return
        route = meta["recovery"] = dict(reason=error, strategy="original_order")
        try:
            system, user, *turns, final = trace["messages"]
            if (system["role"] != "system" or user["role"] != "user" or not turns
                    or len(turns) != 2 * len(meta["calls"])):
                return
            seen = set()
            for action, reply, (uid, status) in zip(turns[::2], turns[1::2], meta["calls"]):
                call, = action["tool_calls"]
                if (action["role"] != "assistant" or call["function"]["name"] != "player_step"
                        or reply["role"] != "tool" or not uid or uid in seen
                        or reply["tool_call_id"] != uid or call["id"] != uid
                        or status not in ("ok", "error")):
                    return
                seen.add(uid)
            receipt = json.loads(reply["content"])
            decision = receipt["decision"]
            if ("access" in receipt or decision["options"] != []
                    or decision["stop"] is not True or decision["reason"] != error
                    or receipt["verified"] is not False or decision["alternatives"] != options
                    or final["role"] != "assistant" or final.get("tool_calls")):
                return
            report = json.loads(final["content"])
            if (set(report) != {"reached", "why", "next_candidate"} or report["reached"] is not False
                    or not isinstance(report["why"], str) or not report["why"].strip()):
                return
            choice = report["next_candidate"]
        except (KeyError, IndexError, TypeError, ValueError):
            return
        offered = type(choice) is int and choice in [o["id"] for o in options]
        target = pending.get(choice) if offered else None
        accepted = (target is not None and target in self.queue[index + 1:]
                    and self._available(target.url, counts))
        task_events.record("guardrail", "next_candidate", result={
            "node_id": trace.get("trajectory_id"), "choice": choice, "options": options,
            "accepted": accepted, "reason": "accepted" if accepted else "unavailable" if offered else "not_offered",
        })
        if not accepted:
            return
        self.queue.insert(index + 1, self.queue.pop(self.queue.index(target, index + 1)))
        route.update(strategy="agent", candidate_id=choice, next_url=target.url)
