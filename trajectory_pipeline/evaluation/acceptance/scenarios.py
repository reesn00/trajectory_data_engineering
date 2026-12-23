"""Observable site scenarios for real Hermes runs and archived evidence."""

import json
import re
from dataclasses import dataclass
from urllib.parse import urlsplit

from trajectory_pipeline.common.browser_controls import observed_control
from trajectory_pipeline.executor.hermes_player import verified_preview
from trajectory_pipeline.outcomerules.seasons import episode_matches
from trajectory_pipeline.perception.rule_perceptor import login_gate_evidence


@dataclass(frozen=True)
class Scenario:
    name: str
    title: str
    seed: int
    hosts: tuple[str, ...]
    entry_query: str | None = None


_TV = ("tv.cctv.com", "www.iqiyi.com", "tv.sohu.com")
_MOVIE = ("www.bilibili.com", "www.iqiyi.com", "v.qq.com")
SCENARIOS = {
    "directory": Scenario("目录与单集实测", "武林外传", 107, ("tv.cctv.com",)),
    "login": Scenario("登录限制", "哪吒之魔童降世", 2, ("m.mgtv.com", "www.le.com", "www.fun.tv", "v.youku.com")),
    "paywall": Scenario("付费限制", "功夫", 18, ("v.qq.com",)),
    "preview": Scenario("受限试看", "功夫", 18, ("www.bilibili.com",)),
    "ad-preview": Scenario("广告后进入试看", "功夫", 18, _MOVIE),
    "ad-main": Scenario("广告结束后正片播放", "狂飙", 108, ("www.iqiyi.com",)),
    "wrong-video": Scenario("错误视频", "功夫", 18, _MOVIE),
    "search": Scenario("站内搜索提交", "武林外传", 107, ("www.iqiyi.com", "so.iqiyi.com"),
                       "爱奇艺电视剧频道 官网"),
    "click": Scenario("点击选集后验证播放", "武林外传", 107, _TV),
    "rejected": Scenario("错误控件操作被拒绝", "武林外传", 107, _TV),
}


def _observations(node, verdict, events):
    messages = node["messages"]
    controls = dict(verdict["items"]["B3"]["controls"])
    successful = {e["action_id"] for e in events if e["kind"] == "action_end" and e["status"] == "success"}
    actions = {e["original_call_id"]: e["action_id"] for e in events if e["kind"] == "action_start"
               and e["actor"] == "hermes" and e["node_id"] == node["trajectory_id"]}
    operations = {}
    for e in events:
        if (e["kind"] == "action_start" and e["actor"] == "browser_tool"
                and e["name"] in ("type", "press", "click", "follow_link") and e["action_id"] in successful):
            operations.setdefault(e["parent_action_id"], []).append(e["name"])
    ads = {e.get("parent_action_id") for e in events if e["kind"] == "observation"
           and e["actor"] == "browser_tool" and e["name"] == "preroll" and e.get("parent_action_id")
           and e["node_id"] == node["trajectory_id"]}
    seen = set()
    episode = ""
    for i, message in enumerate(messages[:-1]):
        calls = message.get("tool_calls") or []
        result = messages[i + 1]
        if len(calls) != 1 or result.get("role") != "tool" or calls[0]["id"] != result.get("tool_call_id"):
            continue
        name = calls[0]["function"]["name"]
        if name not in {"site_click", "site_search", "verify_playback", "player_step", "site_navigate",
                        "site_inspect", "site_scroll", "site_back"}:
            continue
        try:
            receipt = json.loads(result["content"])
        except (TypeError, ValueError):
            continue
        if not isinstance(receipt, dict):
            continue
        action_id = actions.get(calls[0]["id"])
        if name in {"site_click", "site_search", "site_navigate", "site_back"} and not receipt.get("error"):
            seen.discard("ad")
            episode = ""
        if action_id in ads or (receipt.get("preroll") is True and receipt.get("verified") is False):
            seen.add("ad")
        if receipt.get("access") == "partial_free" and "ad" in seen:
            seen.add("ad-preview")
        if name in {"verify_playback", "player_step"} and receipt.get("verified") is True:
            if "ad" in seen and receipt.get("preroll") is False:
                seen.add("verified_after_ad")
            if episode and episode_matches(episode, receipt.get("title") or ""):
                seen.add("click")
        if controls.get(i) == "wrong_control" and receipt.get("error") and action_id not in operations:
            seen.add("rejected")
        if controls.get(i) == "observed" and action_id in successful and not receipt.get("error"):
            if name == "site_search" and operations.get(action_id) == ["type", "press"]:
                seen.add(name)
            if name == "site_click" and operations.get(action_id) in (["click"], ["follow_link"]):
                raw = calls[0]["function"]["arguments"]
                ref = (json.loads(raw) if isinstance(raw, str) else raw)["ref"]
                previous = json.loads(messages[i - 1]["content"])
                control = observed_control(previous["snapshot"], ref)
                if control and re.search(r"第\s*[一二三四五六七八九十两0-9]+\s*集", control[0]):
                    episode = control[0]
    return seen


def assess(scenario: str, nodes: list[dict], task: dict, events: list[dict]) -> dict:
    """Count only witnessed transitions within the same target visit."""
    spec = SCENARIOS[scenario]
    verdicts = {v["trajectory_id"]: v for v in task["nodes"]}
    attempts = []
    for node in nodes:
        ctx = node["meta"]["execution"]
        if ctx["role"] != "target" or ctx["fixture"] or ctx["title"] != spec.title:
            continue
        if (urlsplit(ctx["url"]).hostname not in spec.hosts
                or (node["meta"].get("usage") or {}).get("requests", 0) <= 0):
            continue
        uid = node["trajectory_id"]
        verdict = verdicts[uid]
        ev = ctx["evidence"]
        seen = _observations(node, verdict, events)
        level = verdict["playback_level"]
        reason = verdict["items"]["D3"]["reason"]
        error = ev.get("error")
        attempts.append(f'{urlsplit(ctx["url"]).hostname} {error or reason}')
        positive = level == "E4" and ctx["success"]
        if scenario == "directory":
            hit = any(f.get("directory_size", 0) and f["success"] and f["url"] == ctx.get("player_url")
                      for f in ctx.get("facts", []))
            ok = positive
        elif scenario in ("ad-main", "click", "search", "rejected"):
            marker = {"search": "site_search", "ad-main": "verified_after_ad"}.get(scenario, scenario)
            hit = marker in seen
            ok = positive if scenario in ("ad-main", "click") else True
        else:
            expected = {"login": "login_required", "paywall": "subscription_wall",
                        "wrong-video": "wrong_content", "preview": "partial_free", "ad-preview": "partial_free"}
            hit = expected[scenario] in (error, reason) or (scenario == "paywall" and error == "paywall")
            if scenario == "login" and error == "login_wall":
                page = ev.get("blocked") or {}
                body = page.get("body_text", "")
                hit = (ctx["title"] in page.get("page_title", "") and login_gate_evidence(body)
                       and re.search(r"登\s*[录陆]\s*(?:之后|后)?(?:方可|才可|才可?以|才能|即可|可)?"
                                     r"(?:继续)?(?:观看|播放|观影|看正片)(?!记录|历史|列表)|sign in to watch",
                                     body, re.I))
            ok = not ctx["success"] and level != "E4" and not set(verdict["flags"]) & {"F4", "F5"}
            if scenario in ("preview", "ad-preview"):
                hit = hit and (scenario == "preview" or "ad-preview" in seen)
                ok = ok and verified_preview(ev, ctx["title"])
        if hit:
            return dict(status="PASS" if ok else "FAIL", node=uid,
                        detail=f"{spec.name}，{level}，{error or reason}，观察到 {sorted(seen)}")
    detail = "、".join(attempts) or "没有符合场景要求的真实目标访问"
    return dict(status="REVIEW", node="", detail=f"未观察到{spec.name}，需补采。{detail}")
