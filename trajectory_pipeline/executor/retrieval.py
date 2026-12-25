"""Controller decisions for direct single-title Hermes retrieval."""
from __future__ import annotations

import asyncio
import re
from collections import Counter
from dataclasses import replace
from typing import Any
from uuid import uuid4

from trajectory_pipeline.common.task_events import RETRIEVAL
from trajectory_pipeline.executor import task_events
from trajectory_pipeline.executor.claim_checks import claim_findings
from trajectory_pipeline.executor.hermes_player import verified_playback
from trajectory_pipeline.executor.hermes_routes import candidate_conflict, search_results
from trajectory_pipeline.executor.hermes_runtime import _allowed
from trajectory_pipeline.executor.playback_assessment import directory_size
from trajectory_pipeline.executor.steps.visit import VisitResult, judge_player
from trajectory_pipeline.outcomerules.seasons import episode_matches
from trajectory_pipeline.perception.base import LinkItem, Observation, Q


def answer_urls(text: str) -> set[str]:
    """Extract original links, allowing Markdown and Chinese sentence punctuation."""
    return {url.rstrip(".,;!") for url in re.findall(r'https?://[^\s<>"）)\]。，、；！【】]+', text)}


def _restore_answer_urls(answer: str, facts: list[dict]) -> str:
    # 修正会话会重写整段回答并把日期路径的斜杠写成连字符；只在逐字符比对仅差 / 与 - 时回退为实测 URL。
    verified = [row["url"] for row in facts if row.get("success") and row.get("url")]
    for url in sorted(answer_urls(answer), key=len, reverse=True):
        if url in verified:
            continue
        original = next((fact for fact in verified if _separator_only_diff(url, fact)), None)
        if original:
            answer = answer.replace(url, original)
    return answer


def _separator_only_diff(found: str, original: str) -> bool:
    return len(found) == len(original) and all(
        a == b or {a, b} == {"/", "-"} for a, b in zip(found, original))


def answer_issues(text: str, facts: list[dict], *, check_claims: bool = True) -> list[str]:
    """Check the reply against verified playback, independently of the worker."""
    if not text.strip() or text.lstrip().startswith(("{", "[{", "~~~", "\x60\x60\x60")):
        return ["missing_answer"]
    verified = {row["url"] for row in facts if row["success"]}
    urls = answer_urls(text)
    issues = []
    if urls - verified:
        issues.append("unverified_url")
    if verified and not urls:
        issues.append("missing_url")
    if not verified and not re.search(r"未|无|不能|无法|没|失败|受阻|不确定|不足", text):
        issues.append("unsupported_success")
    for finding in claim_findings(text, facts):
        code = finding["code"]
        if code == "unsupported_playback":
            issues.append("unsupported_success")
        elif check_claims or code == "unsupported_series_access":
            issues.append(code)
    if any(f.get("requested_scope") == "directory" and f["success"] for f in facts):
        for fact in facts:
            if not fact["success"]:
                continue
            count = fact.get("directory_size")
            if count and not re.search(rf"(?<!\d){count}(?!\d)", text):
                issues.append("wrong_directory_size")
            episode = re.search(r"第\s*(\d+)\s*集", fact.get("title", ""))
            if episode and not re.search(rf"第\s*0*{int(episode[1])}\s*集", text):
                issues.append("missing_verified_episode")
        if not re.search(r"选集|剧集目录|分集|剧集列表|目录|全集入口", text):
            issues.append("missing_directory")
        if not re.search(r"(未|没有|无法|尚|仅|只).{0,12}(验证|核实|实测|测试|确认|播放|试播|逐集|检查|核验|试看)"
                         r"|(?:验证|实测).{0,6}(?:只有|仅有|仅限)", text):
            issues.append("missing_scope_limit")
    return list(dict.fromkeys(issues))


def _summary(facts):
    verified = [f for f in facts if f["success"]]
    if not verified:
        return dict(finish=True, evidence=facts, instruction="检索已结束。直接说明未能验证的原因，不列出未验证网址。")
    link = verified[-1]["url"]
    return dict(finish=True, evidence=facts, instruction=(
        "检索结束，请直接用两三句话答复。写出片名和实测播放情况。"
        "不要从短时播放推断登录要求、免费范围、会员权限或全片可播。"
        "若有选集目录，只写目录范围、实际验证的集数和其余集数未验证。不可声称每集有独立链接、可看或免费。"
        "以下网址须逐字符复制，保留每个斜杠和查询参数，日期路径中的斜杠不能改成连字符。\n" + link))


class Retrieval:
    """Own the search, admission and termination decisions of a single task."""

    def __init__(self, record: Any, runtime: Any, perceptor: Any, config: Any) -> None:
        self.record = record
        self.runtime = runtime
        self.perceptor = perceptor
        self.config = config
        self.search_id = uuid4().hex
        self.visited = set()
        self.counts = Counter()
        self.current = None
        self.recommended = False
        self.reported = False
        self.facts = []
        self.state = record.retrieval
        self.state.update(flow=RETRIEVAL, sessions=[], answer="", issues=[])
        self.candidates = list(record.candidates)
        self.query = record.query
        self.observation = record.search_obs

    def _eligible(self):
        return [c for c in self.candidates
                if _allowed(c.url, self.runtime.allowed_hosts) and c.url not in self.visited
                and not candidate_conflict(self.record.title, c.text)
                and (not self.config.max_per_host or self.counts[c.host] < self.config.max_per_host)
                and len(self.visited) < self.config.max_candidates]

    def _fallback(self, choices, reason):
        selected = None
        if choices:
            obs = replace(self.observation, interactive_elements=(), links=tuple(
                LinkItem(text=c.text, href=c.url) for c in choices))
            verdict = task_events.decide(self.perceptor, Q.CLASSIFY_SEARCH_LINKS, obs)
            urls = {item.get("url") for item in (verdict.payload or {}).get("video_site", [])
                    if isinstance(item, dict)}
            selected = next((c for c in choices if c.url in urls), None)
            if verdict.answer is None:
                selected = next((c for c in choices if self.record.title in c.text), None)
        task_events.record("decision", "fallback_site", actor="perceptor",
                           result=dict(reason=reason, search_id=self.search_id,
                                       site=selected.host if selected else None))
        return selected

    async def recommend(self, args: dict, reason: str = "") -> dict:
        if self.recommended or self.current:
            raise ValueError("Repeated recommendation")
        self.recommended = True
        options = {c.rank: c for c in self._eligible()}
        ids = args.get("candidate_ids")
        if not reason:
            if args.get("search_id") != self.search_id:
                reason = "stale_search"
            elif (set(args) != {"search_id", "candidate_ids", "reason"}
                  or not isinstance(args["reason"], str) or not args["reason"].strip()
                  or not isinstance(ids, list)):
                reason = "malformed"
            elif not ids:
                reason = "empty"
            elif any(type(i) is not int or i not in options for i in ids) or len(set(ids)) != len(ids):
                reason = "invalid_id"
        if reason:
            selected = await asyncio.to_thread(self._fallback, list(options.values()), reason)
            self.record.candidate_source = "perceptor"
        else:
            selected = options[ids[0]]
            self.record.candidate_source = "hermes"
        if selected is None:
            return dict(authorized=False, reason=reason or "no_site", finish=True)
        return self._grant(selected, reason)

    def _grant(self, candidate, reason):
        if self.current or candidate not in self._eligible():
            raise ValueError("Stale or out-of-scope retrieval target")
        self.visited.add(candidate.url)
        self.counts[candidate.host] += 1
        self.current = VisitResult(candidate=candidate)
        grant = dict(authorized=True, search_id=self.search_id, candidate_id=candidate.rank,
                     url=candidate.url, source="fallback" if reason else "recommendation")
        task_events.record("decision", "select_target", result=grant)
        return grant

    async def exchange(self, uid: str, action: dict, payload: dict) -> dict:
        args = action["arguments"]
        if action["name"] == "recommend_candidates":
            if payload != args:
                raise ValueError("Changed recommendation")
            return await self.recommend(args)
        if action["name"] != "report_site_result" or not self.current or self.reported:
            raise ValueError("Unexpected worker request")
        self.reported = True
        self._assess(args, payload["evidence"], payload["receipt"])
        task_events.record("guardrail", "route_result", result=dict(
            node_trace_id=uid, report_call=action["original_call_id"], **self.facts[-1]))
        if not self.current.success and self._eligible():
            return dict(finish=False, evidence=self.facts,
                        instruction="本次访问已结束，简述本站缺口和换站建议。下一站由编排器重新授权。")
        return _summary(self.facts)

    def _assess(self, report, evidence, receipt):
        site = self.current
        candidate = site.candidate
        site.hermes_trace = {"meta": {}, "evidence": evidence}
        hosts = {candidate.host}
        initial = evidence.get("initial") or {}
        page = evidence.get("final") or {}
        episode_ok = episode_matches(self.record.user_prompt, page.get("page_title", ""))
        if initial and _allowed(initial["url"], hosts):
            site.site_obs = Observation(**initial)
            site.landed_url = initial["url"]
        if (site.site_obs and _allowed(page.get("url"), hosts) and page["url"] == receipt.get("url")
                and verified_playback(evidence, receipt, self.record.title)
                and episode_ok and report.get("matched") is True and isinstance(report.get("reason"), str)
                and report["reason"].strip()):
            obs = Observation(**page, media_sample_first=evidence["first"],
                              media_sample_second=evidence["second"])
            judge_player(self.perceptor, self.record.ledger, site, obs, pre_obs=site.site_obs,
                         verified_request=(self.record.title, self.record.user_prompt), report=report)
        else:
            reason = evidence.get("error") or ("episode_unconfirmed" if not episode_ok
                                               else "agent_mismatch" if report.get("matched") is False
                                               else "playback_unverified")
            self.record.ledger.record(site.landed_url or candidate.url, "unresolved", reason,
                                      site_url=candidate.url, exit_stage="hermes.assessment",
                                      exit_signal=reason, report=report)
            site.note(reason)
        assessment = site.hermes_trace["meta"].get("playback_assessment") or {}
        reason = "已验证当前正片播放" if site.success else self.record.ledger.outcomes[-1].evidence
        self.facts.append(dict(url=page.get("url") or candidate.url, success=site.success,
                               directory_size=directory_size(page, self.record.title),
                               title=page.get("page_title", ""), reason=reason,
                               **assessment))

    async def _session(self, results):
        trace = await self.runtime.run(dict(
            node="retrieval", task_id=self.record.task_id, title=self.record.title,
            goal=self.record.user_prompt, steps=self.config.agent_max_steps or 22,
            seconds=self.config.per_site_timeout_s, wait_s=self.config.hermes_wait_s,
            results=results, _handler=self.exchange))
        uid = trace["trajectory_id"]
        self.state["sessions"].append(uid)
        for usage in trace.pop("llm_calls", []):
            self.record.llm_calls.append(dict(usage, caller="hermes_retrieval", trajectory_id=uid,
                                              candidate=trace["meta"].get("entry_url") or ""))
        return trace

    @staticmethod
    def _answer(trace):
        messages = trace.get("messages") or []
        if (trace["meta"].get("status") == "completed" and messages
                and messages[-1]["role"] == "assistant" and not messages[-1].get("tool_calls")):
            return messages[-1].get("content") or ""
        return ""

    async def run(self, stop: str = "", *, refill: Any = None) -> None:
        """Run a site session and retain the original answer even when rejected."""
        record = self.record
        while True:
            results = search_results(self.search_id, self.query, self._eligible(), self.runtime.allowed_hosts)
            self.current = None
            self.reported = self.recommended = False
            if stop or not results["candidates"]:
                results.update(candidates=[], finish=True, reason=stop or "no_candidates")
            if self.facts:
                results["previous"] = list(self.facts)
            trace = await self._session(results)
            if results["candidates"] and not self.recommended and not self.runtime.circuit_open:
                status = trace["meta"]["status"]
                grant = await self.recommend({}, "refused" if status == "completed" else status)
                # 模型已结束上一段。独立排查的授权以新会话的真实输入交给下一次访问。
                if grant["authorized"]:
                    trace = await self._session(dict(results, authorization=grant))
                else:
                    trace = await self._session(dict(candidates=[], finish=True, reason="no_site"))
            if not self.current:
                break
            if not self.reported:
                self._assess({}, trace.get("evidence") or {}, {})
                self.state["issues"].append("missing_site_report")
            trace["meta"].update(self.current.hermes_trace["meta"])
            self.current.hermes_trace = trace
            record.visits.append(self.current)
            if self.current.success or self.runtime.circuit_open:
                break
            if not self._eligible() and refill and len(self.visited) < self.config.max_candidates:
                fresh = await refill(record)
                refill = None
                if fresh:
                    self.query, self.observation, self.candidates = fresh
                    record.candidates.extend(self.candidates)
                    self.search_id = uuid4().hex
            if not self._eligible():
                break
            task_events.record("decision", "continue_search", result=dict(
                previous=self.current.candidate.url, remaining=len(self._eligible())))
        reason = stop or ("verified" if any(f["success"] for f in self.facts) else "queue_exhausted")
        task_events.record("decision", "stop", result={"reason": reason})
        self.state.update(facts=self.facts, termination=reason)
        answer = self._answer(trace)
        problems = answer_issues(answer, self.facts)
        if problems and not self.runtime.circuit_open:
            retry = await self._session(dict(candidates=[], corrections=problems, reason=reason,
                                             **_summary(self.facts)))
            answer = _restore_answer_urls(self._answer(retry), self.facts)
            problems = answer_issues(answer, self.facts)
        self.state.update(answer=answer, issues=self.state["issues"] + problems)
