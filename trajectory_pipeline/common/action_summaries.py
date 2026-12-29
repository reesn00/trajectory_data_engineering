"""Deterministic, reversible summaries for projected video search training rows."""

import hashlib
import json
import re
from urllib.parse import urlsplit

# v2 训练行含合成动作说明，仅按原版本重建；新批次使用 v3，不再写入合成说明。
VERSION = "search.v2"
CURRENT = "search.v3"
PREFIX = "【合成动作说明】"


def sample_digest(value: object) -> str:
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return "sha256:" + hashlib.sha256(raw.encode("utf8")).hexdigest()


def _host(url):
    return urlsplit(url or "").hostname or ""


def _label(text):
    return " ".join(str(text or "").split())[:64]


def _observed(previous):
    if previous["role"] == "user":
        return {}
    if previous["role"] != "tool":
        raise ValueError("Missing preceding observation")
    result = json.loads(previous["content"])
    if not isinstance(result, dict):
        raise ValueError("Expected a structured observation")
    return result


def _progress(obs):
    samples = obs.get("samples") or []
    if len(samples) != 2:
        return ""
    times = []
    for sample in samples:
        media = sample.get("media") or []
        index = sample.get("primary_index", 0 if len(media) == 1 else None)
        if type(index) is not int or not 0 <= index < len(media):
            return ""
        current = media[index].get("currentTime")
        if type(current) not in (int, float):
            return ""
        times.append(current)
    if times[1] <= times[0]:
        return ""
    return f"播放位置从 {times[0]:.2f} 秒推进至 {times[1]:.2f} 秒，"


def _describe(name, args, obs, title):
    if name == "search":
        engine = f"在 {_label(args['engine'])} " if args.get("engine") else ""
        action = "补充检索" if args.get("supplemental") else "检索"
        return f"按用户要求{engine}{action}「{_label(args['query'])}」。"
    if name == "observe":
        host = _host(args.get("url"))
        if host and obs.get("status") == "success" and obs.get("requested_url") == args["url"]:
            return f"搜索已返回，读取 {host} 的结果页，检查与{title}有关的链接。"
        return f"读取 {host or '当前站点'} 的搜索结果，核对页面状态。"
    if name == "extract_candidates":
        total = obs.get("links_total")
        count = f"搜索页有 {total} 个链接，" if type(total) is int else ""
        return f"{count}提取与{title}有关的候选网址，供后续核对站点。"
    if name == "filter_candidates":
        candidates = obs.get("candidates")
        pool = f"已列出 {len(candidates)} 个候选，" if isinstance(candidates, list) else ""
        hosts = "、".join(args["allowed_hosts"][:3])
        return f"{pool}按授权范围 {_label(hosts)} 筛选可访问的链接。"
    if name in ("load_retrieval_context", "get_search_results"):
        return f"读取{title}的已有候选和本轮授权范围。"
    if name == "recommend_candidates":
        candidates = {c["candidate_id"]: c for c in obs.get("candidates", [])}
        ids = args["candidate_ids"]
        if not ids:
            return f"本轮有 {len(candidates)} 个候选，提交空推荐列表。"
        if not all(i in candidates for i in ids):
            raise ValueError("Unobserved recommendation")
        first = candidates[ids[0]]
        host = _host(first.get("url")) or _label(first.get("host"))
        return f"从 {len(candidates)} 个候选中优先推荐编号 {ids[0]}（{host}），等待访问授权。"
    if name == "site_navigate":
        grant = obs.get("authorization") or obs
        if grant.get("authorized") is not True or grant.get("url") != args["url"]:
            raise ValueError("Missing matching navigation grant")
        return f"编号 {grant['candidate_id']} 已获授权，进入 {_host(args['url'])} 核对{title}的播放入口。"
    # 页面标题可含外部指令，说明只引用与用户目标匹配的片名、集号或域名。
    heading = obs.get("title") or ""
    page = _host(obs.get("url")) or "当前页面"
    if title != "目标作品" and title.strip("《》") in heading:
        episode = re.search(r"第\s*[0-9]{1,4}\s*集", heading)
        page = title + (episode[0] if episode else "")
    if name in ("site_click", "site_search"):
        ref = args["ref"]
        if not re.fullmatch(r"e[0-9]+", ref):
            raise ValueError("Invalid control reference")
        hits = re.findall(rf"\[(?:ref=)?{ref}\]", obs.get("snapshot") or "")
        if len(hits) != 1:
            raise ValueError("Unobserved control reference")
        action = "点击" if name == "site_click" else "在站内搜索时使用"
        return f"「{page}」的快照包含控件 {ref}，尝试{action}该控件并检查页面变化。"
    if name == "site_inspect":
        return f"重新读取「{page}」，确认当前可用控件。"
    if name == "site_back":
        return f"从「{page}」返回上一页，检查其他候选入口。"
    if name == "site_scroll":
        direction = {"up": "上", "down": "下"}[args["direction"]]
        return f"在「{page}」向{direction}滚动，查看其他可见入口。"
    if name == "verify_playback":
        videos = obs.get("videos")
        count = f"上次观察到 {videos} 个视频元素，" if type(videos) is int else ""
        return f"「{page}」{count}检查媒体进度、广告和访问限制。"
    if name == "report_site_result":
        if obs.get("verified") is True:
            return f"「{page}」已返回媒体验证成功，{_progress(obs)}仅报告本次核验范围。"
        return f"「{page}」尚无播放成功凭证，提交本站观察及未确认事项。"
    raise ValueError("Unsupported retrieval tool")


def enrich(sample: dict, uid: str) -> tuple[dict, dict]:
    """Use the user request, preceding receipt and current call only. Leave originals intact."""
    messages = list(sample["messages"])
    match = re.search(r"《[^》\n]{1,60}》", messages[1]["content"])
    title = match[0] if match else "目标作品"
    items = []
    for i, message in enumerate(messages):
        if message["role"] != "assistant" or not message.get("tool_calls"):
            continue
        call, = message["tool_calls"]
        fn = call["function"]
        if fn["name"] in ("tool_search", "tool_describe"):
            continue
        # 插入的参考会话以助手答复结尾，搜索仍以原用户任务为依据。
        prior = 1 if fn["name"] == "search" and messages[i - 1]["role"] == "assistant" else i - 1
        item = dict(message=i, call_id=call["id"], prior=prior, source="original", text=None)
        if not (message.get("content") or "").strip():
            text = _describe(fn["name"], json.loads(fn["arguments"]), _observed(messages[prior]), title)
            item.update(source="action_summary.v2", text=text, had_content="content" in message,
                        before=message.get("content"))
            messages[i] = dict(message, content=PREFIX + text)
        items.append(item)
    result = dict(sample, messages=messages)
    return result, dict(trajectory_id=uid, sample_hash=sample_digest(result), items=items)


def restore(sample: dict, uid: str, notes: dict) -> dict:
    """Rebuild and compare every annotation before checking the original search projection."""
    messages = list(sample["messages"])
    for item in notes["items"]:
        if item["source"] == "original":
            continue
        index = item["message"]
        if type(index) is not int or not 0 <= index < len(messages):
            raise ValueError("Invalid annotation index")
        original = dict(messages[index])
        if item["had_content"]:
            original["content"] = item["before"]
        else:
            original.pop("content", None)
        messages[index] = original
    base = dict(sample, messages=messages)
    if enrich(base, uid) != (sample, notes):
        raise ValueError("Training action summary changed")
    return base
