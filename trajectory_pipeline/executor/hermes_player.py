"""Hermes 目标站节点的受限浏览器操作和同页播放取证。"""

from __future__ import annotations

import json
import re
import time
from threading import Lock
from urllib.parse import parse_qs, urljoin, urlsplit

from trajectory_pipeline.common.browser_controls import observed_control
from trajectory_pipeline.executor.branches import media_signal_evidence
from trajectory_pipeline.executor.gatekeeper import BLOCK_VERDICTS, Verdict, intercept
from trajectory_pipeline.executor.hermes_access import (
    BARRIERS,
    ROUTE_FAILURES,
    environment_signal,
    page_barrier,
    search_entry,
    unavailable_redirect,
)
from trajectory_pipeline.executor.hermes_lifecycle import (
    LIFECYCLE_JS,
    lifecycle_snapshot,
    lifecycle_summary,
)
from trajectory_pipeline.executor.hermes_wait import WaitMonitor
from trajectory_pipeline.executor.probe.media_probe import (
    MEDIA_PROBE_JS,
    PROBE_WAIT_S,
    signal_from_samples,
)
from trajectory_pipeline.outcomerules.seasons import episode_matches
from trajectory_pipeline.perception.base import Observation
from trajectory_pipeline.perception.rule_perceptor import (
    block_side_evidence,
    edge_challenge_evidence,
    login_gate_evidence,
    paywall_evidence,
    paywall_price_evidence,
    subscription_wall_evidence,
)

_GENERIC_TITLES = {"", "腾讯视频", "爱奇艺", "爱奇艺-在线视频网站-海量正版高清视频在线观看"}

INIT_FAILURES = {
    "page_loading": "player_load_timeout",
    "player_empty": "player_not_mounted",
    "player_removed": "player_media_removed",
    "frame_pending": "player_frame_unverified",
    "media_pending": "media_not_ready",
}

RECOVERABLE_FAILURES = ROUTE_FAILURES | frozenset(INIT_FAILURES.values()) | {
    "external_results", "no_progress", "wait_exhausted", "ref_retries_exhausted",
    "encrypted_playback_unsupported", "offer_unverified", "unstable_media", "media_stalled", "media_unobservable",
}

PLAYER_TOOL = {
    "name": "player_step",
    "description": "inspect 进入或刷新观察，search 在搜索框提交指定片名，click 点击播放或片名控件，verify 等待前贴片结束并采样。仅 search 和 click 传快照编号 ref，如 e2，禁止传片名。",
    "parameters": {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["inspect", "click", "search", "verify"]},
            "ref": {"type": "string", "pattern": "^e[0-9]+$"},
        },
        "required": ["action"],
        "additionalProperties": False,
    },
}
# 同页可能同时挂载广告与正片。只跟踪最大可见视频，不把媒体地址带出浏览器。
_PRIMARY = """(() => {
  let area = 0, index = -1, source = null, position = null;
  const visible=n=>{
    const r=n.getBoundingClientRect(), s=getComputedStyle(n);
    return r.width>0 && r.height>0 && r.right>0 && r.bottom>0 &&
      r.left<innerWidth && r.top<innerHeight && s.display!=='none' &&
      s.visibility==='visible' && Number(s.opacity)>0;
  };
  const root=location.hostname==='v.qq.com' && location.pathname.startsWith('/x/cover/')
    && document.querySelector('#main-player');
  const mount=root && visible(root) ? {
    videos:root.querySelectorAll('video').length,
    placeholder:Array.from(root.parentElement.querySelectorAll('.player__preplay-placeholder')).some(visible),
    frame:Array.from(document.querySelectorAll('iframe')).some(f=>{
      if(!visible(f))return false;
      const a=f.getBoundingClientRect(),b=root.getBoundingClientRect();
      return Math.min(a.right,b.right)>Math.max(a.left,b.left) &&
             Math.min(a.bottom,b.bottom)>Math.max(a.top,b.top);
    })
  } : null;
  Array.from(document.querySelectorAll('video,audio')).forEach((m,i)=>{
    if (m.tagName !== 'VIDEO' || (mount && !root.contains(m))) return;
    const r=m.getBoundingClientRect(), style=getComputedStyle(m);
    const size=Math.max(0,Math.min(r.right,innerWidth)-Math.max(0,r.left)) *
               Math.max(0,Math.min(r.bottom,innerHeight)-Math.max(0,r.top));
    if (size<=area || style.visibility!=='visible' || Number(style.opacity)===0) return;
    area=size; index=i; position=m.currentTime;
    const key=Symbol.for('trajectory.media.sample');
    if (!m[key] || m[key].src!==m.currentSrc || m[key].stream!==m.srcObject)
      m[key]={src:m.currentSrc,stream:m.srcObject,id:Math.random().toString(36)};
    source=m[key].id;
  });
  const video=document.querySelectorAll('video,audio')[index];
  if (!video) return {index,source,position,duration:null,mount};
  let box=video.parentElement, text='', scoped=false;
  // Avoid collecting recommendations from the document root as player evidence.
  for(let i=0;i<4 && box && box!==document.body;i++,box=box.parentElement){
    const r=box.getBoundingClientRect(), v=video.getBoundingClientRect();
    if(r.width>v.width*1.25 || r.height>v.height*1.35) break;
    const raw=box.innerText||'';
    scoped=r.width>=v.width*0.9 && r.height>=v.height*0.9 && raw.length<=600;
    text=raw.slice(0,600);
  }
  const movie=location.hostname==='www.iqiyi.com' ? {
    title:document.querySelector('meta[property="og:title"]')?.content?.slice(0,200) || '',
    seconds:Number(document.querySelector('meta[property="video:duration"],meta[property="og:video:duration"]')?.content)
  } : null;
  return {index,mount,text,scoped,movie,media_title:(navigator.mediaSession?.metadata?.title||'').slice(0,200),
    source:video.currentSrc || video.srcObject ? source : null,position,
    duration:Number.isFinite(video.duration) ? video.duration : null,
    networkState:video.networkState,frames:video.getVideoPlaybackQuality?.().totalVideoFrames ?? null,
    paused:video.paused,ended:video.ended,readyState:video.readyState,error:!!video.error};
})()"""
_PAGE = """JSON.stringify({
  primary:%s, lifecycle:%s,
  url:location.href, document_id:performance.timeOrigin,
  page_title:document.title, body_text:(document.body?.innerText || '').slice(0, 6000),
  video_tag_count:document.querySelectorAll('video').length,
  elements_total:document.querySelectorAll('a[href],button,input,select,textarea,[role=button],[tabindex]').length,
  iframe_count:document.querySelectorAll('iframe').length
})""" % (_PRIMARY, LIFECYCLE_JS)
_HANDOFF = """JSON.stringify({document_id:performance.timeOrigin,url:location.href,
  anchors:Array.from(document.links).filter(a=>a.getClientRects().length && !a.hasAttribute('download')
    && getComputedStyle(a).visibility==='visible' && a.href.length<=2048 && /^https?:$/.test(a.protocol))
    .slice(0,300).map(a=>[a.href,(a.innerText||a.getAttribute('aria-label')||'').trim().slice(0,240)])})"""
_LINKS = """JSON.stringify(Array.from(document.links)
  .filter(a => a.getClientRects().length && /^https?:$/.test(a.protocol) &&
    !a.username && !a.password && a.href.length <= 2048)
  .slice(0, 40).map(a => [a.href, a.innerText.trim().slice(0, 100)]))"""
# 同一 URL 可能重载或换源。页面内比较媒体对象与源，避免返回带签名的资源地址。
_SAMPLE = """JSON.stringify({
  primary:%s,
  url:location.href, document_id:performance.timeOrigin,
  heading:document.title, visible_text:(document.body?.innerText || '').slice(0, 6000),
  sources:Array.from(document.querySelectorAll('video,audio'),m=>{
    const key=Symbol.for('trajectory.media.sample');
    if (!m[key] || m[key].src!==m.currentSrc || m[key].stream!==m.srcObject)
      m[key]={src:m.currentSrc,stream:m.srcObject,id:Math.random().toString(36)};
    return m[key].id;
  }),
  sample:JSON.parse(%s)
})""" % (_PRIMARY, MEDIA_PROBE_JS)


def playback_progress(first: dict, second: dict) -> bool:
    if len(first["media"]) != len(second["media"]):
        return False
    if first.get("primary_index") != second.get("primary_index"):
        return False
    for index, (a, b) in enumerate(zip(first["media"], second["media"], strict=True)):
        if "primary_index" in first and index != first["primary_index"]:
            continue
        if not all(
            m["tag"] == "video" and not m["paused"] and not m["ended"]
            and m["readyState"] >= 2 and m["videoWidth"] > 0 and m["videoHeight"] > 0
            and not m["errorCode"] for m in (a, b)
        ):
            continue
        signal, _ = signal_from_samples({"media": [a]}, {"media": [b]})
        # 没有帧计数接口时探针返回两个零，此时仍要求时间轴连续推进。
        frames = [m.get("framesDecoded") or 0 for m in (a, b)]
        if signal.timeupdate_progress and (not any(frames) or frames[1] > frames[0]):
            return True
    return False


_AD = re.compile(
    r"精彩即将开始|(?:关闭|跳过|跳过此|关闭此|倒计时|剩余)\s*广告|广告(?:剩余|倒计时|播放中|后进入)"
    r"|广告\s*\d+\s*秒|\d+\s*秒后(?:可跳过|进入正片)|\bskip ad\b", re.I,
)


_PLAYER_CLOCK = re.compile(r"(?m)^[ \t]*(?:\d+:)?\d{1,2}:\d{2}[ \t]*\r?\n(?:\d+:)?\d{1,2}:\d{2}[ \t]*\r?$")
_PROMO = re.compile(r"(?m)^(?:- text: )?开通会员关闭此广告[ \t]*\r?$")
_SKIP_TIMER = re.compile(r"^[ \t]*(\d{1,3})[ \t]*秒后可跳过广告[ \t]*\r?$", re.M)
_COUNTDOWN = re.compile(r"(?m)^\s*(\d{1,3})\s*\n[^\n]{0,12}关闭此广告")


def preroll_visible(page: dict, snapshot: str = "") -> bool:
    body = page.get("body_text", "")
    text = f"{body}\n{snapshot}"
    # 播放器已显示进度/总时长时，页尾会员套餐仍可能保留静态广告权益文案。
    if _PLAYER_CLOCK.search(body) and not _COUNTDOWN.search(text):
        text = _PROMO.sub("", text)
    return bool(_AD.search(text))


def _episode_seconds(page, title):
    if not title or title not in page.get("page_title", ""):
        return None
    lines = page.get("body_text", "").splitlines()
    for heading, length in zip(lines, lines[1:]):
        if title in heading:
            match = re.fullmatch(r"\s*(\d{1,3})\s*分钟\s*", length)
            if match and int(match[1]):
                return int(match[1]) * 60
    return None


def _matches_duration(duration, expected):
    # 剧集标注包含片头片尾，播放器版本可能更短。换源本身也可能只是下一条广告。
    return bool(duration and expected and abs(duration - expected) <= expected * 0.1)


def _media_proof_valid(proof, first, second):
    index = first.get("primary_index")
    if (not isinstance(index, int) or index < 0 or second.get("primary_index") != index
            or not proof.get("source") or proof.get("source") != proof.get("end_source")):
        return False
    if any(index >= len(sample["media"]) for sample in (first, second)):
        return False
    a, b = first["media"][index], second["media"][index]
    expected = proof.get("expected_s")
    if not all(m.get("duration") and m["duration"] > 0 for m in (a, b)):
        return False
    if expected and not all(_matches_duration(m["duration"], expected) for m in (a, b)):
        return False
    if abs(a["duration"] - b["duration"]) > 1:
        return False
    if not isinstance(proof.get("entry_position"), (int, float)):
        return False
    previous = proof.get("previous")
    if previous and (not isinstance(previous, dict) or not previous.get("source")
                     or not isinstance(previous.get("position"), (int, float))):
        return False
    if previous and previous["source"] == proof["source"]:
        if proof["entry_position"] + 1 >= previous["position"]:
            return False
    return proof["entry_position"] <= a["currentTime"]


_DERIVATIVE = re.compile(
    r"解说|讲解|影评|混剪|速看|看完|预告片?|花絮|片段|剪辑|幕后|盘点|"
    r"\b(?:reaction|review|recap|trailer|explained|highlights)\b", re.I,
)
_TRIAL_LIMIT = re.compile(
    r"(?:免费\s*(?:观看|播放|看)?\s*前|前(?=\s*\d+\s*(?:分钟?|秒)\s*免费)|"
    r"(?:试看|试播)\s*(?:前|时长[:：]?)?)\s*(\d{1,4})\s*(分钟?|秒)"
)
_TRIAL = re.compile(r"试看|试播|\bpreview\b", re.I)
_PAID = re.compile(r"付费|购买|订阅|开通|会员|VIP|subscribe|purchase", re.I)
_UPGRADE = re.compile(r"付费|购买|订阅|(?:开通|升级)\s*(?:VIP|会员)|(?:会员|VIP)\s*(?:观看|看)?全片", re.I)


def wrong_content(title: str, heading: str, media_title: str = "") -> bool:
    """Check the active title, ignoring recommendations and comments elsewhere."""
    target = title.strip().casefold()
    if not target:
        return False
    # 短片名可能只是另一部片名的前缀，如《功夫》和《功夫女足》。
    version = r"(?:原|普通话|国语|粤语|原声|英语|日语|韩语)版(?![\u4e00-\u9fffa-z0-9])"
    episode = r"第[一二三四五六七八九十百零两〇0-9]+[季集](?![a-z0-9]|外传|续集|前传)"
    suffix = re.compile(re.escape(target) + rf"(?!{version}|{episode}|全集|电影|正片|高清|在线)[\u4e00-\u9fffa-z0-9]")
    for value in (heading, media_title):
        name = value.casefold()
        if target in name and (suffix.search(name) or _DERIVATIVE.search(name.replace(target, ""))):
            return True
    return bool(media_title.strip() and target not in media_title.casefold())


def _player_restriction(text):
    return bool(subscription_wall_evidence(text) or login_gate_evidence(text)
                or re.search(r"(?:会员|VIP)专享|付费播放|购买本片|解锁本集", text, re.I))


def _price_sample(heading, video):
    return dict(heading=heading, scoped=video.get("scoped") is True,
                text=video.get("text"), media_title=video.get("media_title"))


def _clear_player(title, sample):
    if not isinstance(sample, dict) or sample.get("scoped") is not True:
        return False
    heading, text, media = (sample.get(k) for k in ("heading", "text", "media_title"))
    if not all(isinstance(s, str) for s in (heading, text, media)):
        return False
    # 价目只来自整页时，仍需剧集标题或媒体元数据印证身份，不能只看视频时长。
    return bool(title and title in heading and not wrong_content(title, heading, media)
                and (title in media or re.search(r"第[一二三四五六七八九十百零两〇0-9]+集", heading))
                and len(text) <= 600 and not _trial_hint(text) and not _player_restriction(text)
                and not preroll_visible({"body_text": text}))


def _price_proof_valid(proof, page):
    samples = proof.get("price_samples")
    final = proof.get("price_final")
    if not isinstance(samples, list) or len(samples) != 2:
        return False
    return (all(_clear_player(proof["title"], s) and s["heading"] == page["page_title"]
                and s["media_title"] == proof.get("media_title") for s in [*samples, final])
            and samples[1]["text"] == proof.get("player_text")
            and not _trial_hint(page["body_text"]) and not login_gate_evidence(page["body_text"]))


def _movie_matches(title, video, movie):
    if not isinstance(movie, dict) or type(movie.get("seconds")) not in (float, int):
        return False
    name = movie.get("title")
    media = video.get("media_title")
    seconds = movie["seconds"]
    return bool(isinstance(name, str) and title and title in name and "电影" in name
                and isinstance(media, str) and title in media and not wrong_content(title, name, media)
                and seconds > 0 and type(video.get("duration")) in (float, int)
                and abs(seconds - video["duration"]) <= 1
                and not _trial_hint(video.get("text", "")) and not paywall_evidence(video.get("text", "")))


def _movie_proof_valid(proof, first, second, url):
    players = proof.get("movie_players")
    if (urlsplit(url).hostname != "www.iqiyi.com" or not isinstance(players, list)
            or len(players) != 2 or not all(isinstance(p, dict) for p in players)
            or players[0].get("movie") != players[1].get("movie")
            or players[0].get("media_title") != players[1].get("media_title")
            or players[1].get("media_title") != proof.get("media_title")):
        return False
    for sample, player in zip((first, second), players):
        media = sample["media"][sample["primary_index"]]
        if not _movie_matches(proof["title"], dict(player, duration=media["duration"]), player.get("movie")):
            return False
    return True


def _trial_hint(text):
    return _TRIAL_LIMIT.search(text) or _TRIAL.search(text)


def _trial_offer(text, duration):
    trial = _trial_hint(text)
    if not trial:
        return False
    context = text[max(0, trial.start() - 40):trial.end() + 40]
    if trial.re is _TRIAL:
        return bool(_PAID.search(context))
    if not _UPGRADE.search(context):
        return False
    seconds = int(trial[1]) * (1 if trial[2] == "秒" else 60)
    # 容器时长可能包含不足一秒的封装偏差。播放位置很短不能证明片源被截断。
    return bool(seconds and duration and abs(duration - seconds) <= 1)


def _pending_player(page):
    url = urlsplit(page["url"])
    if url.hostname != "v.qq.com" or not url.path.startswith("/x/cover/"):
        return False
    return (page["page_title"].strip() in ("", "腾讯视频")
            or (not page["video_tag_count"]
                and bool(re.search(r"00:00\s*/\s*00:00", page.get("body_text", "")))))


def verified_preview(evidence: dict, title: str) -> bool:
    """Require player-local pricing and actual progress of the same visible video."""
    proof = evidence.get("preview_proof") or {}
    page = evidence.get("blocked") or {}
    first, second = evidence.get("first"), evidence.get("second")
    if (not title or title not in page.get("page_title", "") or not page.get("video_tag_count")
            or proof.get("title") != title or proof.get("expected_s") is not None
            or proof.get("url") != page.get("url") or not first or not second
            or not _media_proof_valid(proof, first, second) or not playback_progress(first, second)):
        return False
    index = first["primary_index"]
    samples = proof.get("players", [])
    if len(samples) != 2 or any(
        not _trial_offer(p["text"], sample["media"][index]["duration"])
        or preroll_visible({"body_text": p["text"]})
        or wrong_content(title, page["page_title"], p["media_title"])
        for p, sample in zip(samples, (first, second), strict=True)
    ):
        return False
    return bool(media_signal_evidence(*({"media": [s["media"][index]]} for s in (first, second))))


def playback_obstacle(evidence: dict, receipt: dict, title: str) -> str:
    """Classify the last player observation independently of the agent's verdict."""
    page = evidence.get("final") or {}
    proof = evidence.get("media_proof") or {}
    if not isinstance(proof, dict):
        proof = {}
    for reason in (evidence.get("error"), receipt.get("access")):
        if isinstance(reason, str) and reason in BARRIERS:
            return reason
    if "preview_proof" in evidence:
        return "partial_free"
    heading = page.get("page_title") or ""
    media_title = proof.get("media_title") or ""
    if wrong_content(title, heading, media_title):
        return "wrong_content"
    if (title and heading and heading not in _GENERIC_TITLES and title.casefold() not in heading.casefold()
            and receipt.get("verified") is True and not media_title):
        return "wrong_content"
    if (media_title and re.search(r"第\s*[一二三四五六七八九十两0-9]+\s*集", media_title)
            and not episode_matches(heading, media_title)):
        return "wrong_episode"
    text = proof.get("player_text") or ""
    if receipt.get("preroll") or receipt.get("wait_reason") == "preroll" or preroll_visible({"body_text": text}):
        return "preroll"
    if _trial_hint(text) or (not proof and _TRIAL_LIMIT.search(page.get("body_text") or "")):
        return "partial_free"
    if login_gate_evidence(text) or login_gate_evidence(page.get("body_text") or ""):
        return "login_required"
    if _player_restriction(text) or (not proof and subscription_wall_evidence(page.get("body_text") or "")):
        return "subscription_wall"
    if not proof.get("expected_s") and preroll_visible(page, receipt.get("snapshot") or ""):
        return "preroll"
    return ""


def verified_playback(evidence: dict, receipt: dict, title: str = "") -> bool:
    page = evidence.get("final") or {}
    heading = page.get("page_title", "")
    if title and title.casefold() not in heading.casefold():
        return False
    if title and environment_signal(page, title, snapshot=receipt.get("snapshot") or ""):
        return False
    if (playback_obstacle(evidence, receipt, title) or receipt.get("verified") is not True
            or not page.get("video_tag_count") or evidence.get("error") or "blocked" in evidence):
        return False
    first, second = evidence.get("first"), evidence.get("second")
    if not first or not second or not playback_progress(first, second):
        return False
    if "media_proof" in evidence or evidence.get("execution", {}).get("media_tracking"):
        proof = evidence.get("media_proof")
        return bool(isinstance(proof, dict) and proof.get("title")
                    and (not title or proof["title"] == title)
                    and proof["title"] in page["page_title"]
                    and not wrong_content(proof["title"], page["page_title"], proof.get("media_title", ""))
                    and proof.get("expected_s") == _episode_seconds(page, proof["title"])
                    and not paywall_evidence(page["body_text"])
                    and (not (evidence.get("execution", {}).get("price_review") or "price_samples" in proof
                              or (not proof.get("expected_s") and paywall_price_evidence(page["body_text"])))
                         or _price_proof_valid(proof, page))
                    and _media_proof_valid(proof, first, second)
                    and (proof.get("expected_s") or not (evidence.get("execution", {}).get("offer_review")
                                                        or "movie_players" in proof)
                         or _movie_proof_valid(proof, first, second, page["url"])))
    return True


def _drama_directory(url):
    parsed = urlsplit(url)
    return parsed.hostname == "www.iqiyi.com" and parsed.path.rstrip("/") == "/dianshiju"


def _submitted_search(url, title):
    parsed = urlsplit(url)
    return (parsed.hostname == "www.iqiyi.com" and parsed.path.rstrip("/") == "/search"
            and parse_qs(parsed.query).get("q") == [title])


def control_action(control: tuple[str, str], title: str, page_url: str, hosts: list | set,
                   search_only: bool = False) -> str | None:
    line, href = control
    line = line.casefold()
    title = title.strip().casefold()
    if not title or re.search(r"付费|购买|开通|支付|下载|登录|登入|登錄|訂購|註冊|注册|廣告|广告|subscribe|purchase|skip ad", line):
        return None
    if re.match(r"-?\s*(searchbox|textbox)\b", line) and re.search(r"搜索|搜片|search", line):
        return "search"
    if _drama_directory(page_url):
        return None
    if (search_only or search_entry(page_url)) and (
            not href or title not in line or not re.match(r"-?\s*link\b", line)
            or re.search(r"vip|会员|试看|订阅|收费", line)):
        return None
    if not re.match(r"-?\s*(button|link)\b", line) or wrong_content(title, line):
        return None
    if href:
        try:
            url = urlsplit(urljoin(page_url, href[len("- /url:"):].strip()))
        except ValueError:
            return None
        if (url.scheme not in ("http", "https") or url.username is not None
                or url.hostname not in hosts or url.hostname != urlsplit(page_url).hostname):
            return None
    if title in line or re.search(r'播放(?=["\s]|正片)|观看|第\d+集|\bplay\b', line):
        return "click"
    return None


def external_links(snapshot: str, parent: str, title: str) -> list[dict]:
    """Extract target links with unique snapshot references for controller review."""
    if not title.strip():
        return []
    found = []
    for ref in dict.fromkeys(re.findall(r"\[(?:ref=)?(e\d+)\]", snapshot)):
        control = observed_control(snapshot, ref)
        if not control:
            continue
        line, href = control
        label = re.fullmatch(r'-?\s*link\s+"([^"]{1,240})"\s+\[(?:ref=)?e\d+\]:?', line)
        if not label or not href:
            continue
        text = label[1]
        if (title.casefold() not in text.casefold() or wrong_content(title, text)
                or _PAID.search(text) or _TRIAL.search(text) or re.search(r"登录|支付|下载|广告|收费", text)):
            continue
        raw = href.removeprefix("- /url:").strip()
        if not raw or len(raw) > 2048 or re.search(r"[\s\\\x00-\x1f]", raw):
            continue
        try:
            url = urljoin(parent, raw)
            parsed = urlsplit(url)
            if (parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username is not None
                    or parsed.hostname == urlsplit(parent).hostname or parsed.path in ("", "/")
                    or parsed.port not in (None, 443 if parsed.scheme == "https" else 80)
                    or search_entry(url)):
                continue
        except ValueError:
            continue
        found.append(dict(ref=ref, url=url, text=text))
        if len(found) == 20:
            break
    return found


def _ok(raw):
    result = json.loads(raw)
    if result.get("success") is not True:
        raise RuntimeError("浏览器操作失败")
    return result


class PlayerSession:
    def __init__(self, job: dict, uid: str) -> None:
        self.job = job
        self.uid = uid
        self.lock = Lock()
        self.tab = None
        self.steps = 0
        self.closed = False
        self.last = None
        self.snapshot = ""
        self.used = set()
        self.submitted = set()
        self.ref_failures = 0
        self.inspections = 0
        self.observed = None
        self.failed_probes = 0
        self.read_only_page = False
        self.search_only = False
        self.evidence = {}
        self.preroll_key = None
        self.pending_title_key = None
        self.loading_key = None
        self.deadline = job.get("deadline", time.monotonic() + job.get("seconds", 90)) - 8
        self.wait_remaining = float(job.get("wait_s", 180))
        self.checkpoint = None
        self.events = None
        self.primary = None
        self.ad_media = {}
        self.lifecycle_key = None
        self.lifecycle = None
        self.reloaded = False
        self.preview = False
        self.offer_key = None
        self.episode_s = None
        self.media_key = None
        self.previous_media = None
        self.candidate_media = None
        self.stats = {"wait_budget_s": self.wait_remaining, "wait_ms": 0, "polls": 0,
                      "recoveries": 0, "events": []}
        self.evidence["execution"] = self.stats

    def _event(self, state, **details):
        self.stats["events"].append(dict(step=self.steps, state=state, **details))
        if self.events:
            self.events.note(state, details)
        if self.checkpoint:
            self.checkpoint("player_" + state)

    def _invoke(self, name, args, fn, *values):
        if self.events:
            return self.events.invoke(name, args, fn, *values)
        return fn(*values)

    def _eval(self, expression):
        name = "sample" if expression == _SAMPLE else "page" if expression == _PAGE else "console"
        args = {"probe": "links" if expression == _LINKS else "handoff"} if name == "console" else {}
        result = _ok(self._invoke(name, args, self.browser.browser_console, expression, self.uid))
        if self.browser.client.get_session(self.uid)["tab_id"] != self.tab:
            raise ValueError("标签页发生变化")
        return result["result"]

    def _check_environment(self, page, snapshot=""):
        title = self.job["title"]
        signal = environment_signal(page, title, player_text=(self.primary or {}).get("text", ""),
                                    snapshot=snapshot)
        if signal and not wrong_content(title, page["page_title"]):
            self.evidence["blocked"] = page
            self._event("encrypted_playback_unsupported", **signal)
            raise ValueError("encrypted_playback_unsupported")

    def _page(self, *, read_only=False):
        page = self._eval(_PAGE)
        self.primary = page.pop("primary", None)
        url = urlsplit(page["url"])
        if (url.scheme not in ("http", "https") or url.username is not None
                or url.hostname not in self.job["hosts"]):
            raise ValueError("页面超出主机范围")
        key = (page.pop("document_id"), page["url"])
        snapshot = lifecycle_snapshot(page.pop("lifecycle", None))
        if key != self.lifecycle_key:
            self.lifecycle_key = key
            self.lifecycle = None
        if snapshot is not None and url.hostname == "v.qq.com" and url.path.startswith("/x/cover/"):
            documents = self.stats.setdefault("media_documents", [])
            if self.lifecycle is None:
                self.lifecycle = {}
                documents.append(self.lifecycle)
            self.lifecycle.update(snapshot, summary=lifecycle_summary(snapshot))
        verdict = intercept(Observation(**page))
        self.evidence.setdefault("initial", page)
        title = self.job["title"]
        self.read_only_page = verdict in BLOCK_VERDICTS
        matched = bool(title and title in page["page_title"])
        primary = self.primary or {}
        visible = primary.get("index", -1) >= 0 and "duration" in primary
        expected = _episode_seconds(page, title)
        loading = (url.hostname == "www.iqiyi.com"
                   and page["page_title"] in ("", "爱奇艺", "爱奇艺-在线视频网站-海量正版高清视频在线观看")
                   and (visible or _SKIP_TIMER.search(page["body_text"]) is not None))
        if verdict in BLOCK_VERDICTS and verdict != Verdict.PAYWALL:
            self.evidence["blocked"] = page
            raise ValueError(verdict.value)
        barrier = page_barrier(page, title)
        if barrier in ("broken", "access_restricted"):
            self.evidence["blocked"] = page
            raise ValueError(barrier)
        if self.media_key is not None and key != self.media_key:
            raise ValueError("等待期间页面已变化")
        self._check_environment(page)
        self.search_only = False
        if verdict not in BLOCK_VERDICTS and not primary.get("mount") and unavailable_redirect(page):
            self.evidence["blocked"] = page
            raise ValueError("unavailable_redirect")
        if (self.reloaded and not matched and not _pending_player(page)) or (
                read_only and (page["video_tag_count"] or primary.get("mount"))
                and wrong_content(title, page["page_title"])):
            self.evidence["blocked"] = page
            raise ValueError("wrong_content")
        if self.loading_key is not None:
            if key != self.loading_key or not read_only:
                raise ValueError("加载期间仅允许同页观察")
            if matched:
                self.loading_key = None
            elif page["page_title"].strip() not in ("", "腾讯视频"):
                self.evidence["blocked"] = page
                raise ValueError("wrong_content")
        # 腾讯视频首屏可能同时出现导航会员入口和播放器权益。只在原目标页等待标题，不授权操作。
        if (read_only and verdict == Verdict.PAYWALL and not matched
                and key[1] == self.job["url"] and _pending_player(page)
                and page["page_title"].strip() in ("", "腾讯视频")
                and (page["video_tag_count"] or primary.get("mount"))
                and not (self.media_key or self.offer_key or self.pending_title_key)
                and not login_gate_evidence(page["body_text"])
                and not subscription_wall_evidence(page["body_text"])
                and not block_side_evidence(page["page_title"], page["body_text"])
                and not edge_challenge_evidence(page["page_title"], page["body_text"])):
            if self.loading_key is None:
                self.loading_key = key
                self._event("await_target_title")
            return key, page
        text = primary.get("text", "")
        if (verdict == Verdict.PAYWALL and not subscription_wall_evidence(page["body_text"])
                and not subscription_wall_evidence(text) and not login_gate_evidence(page["body_text"])
                and not block_side_evidence(page["page_title"], page["body_text"])
                and not edge_challenge_evidence(page["page_title"], page["body_text"])
                and not page.get("degraded") and not (self.media_key or self.offer_key or self.pending_title_key)):
            # 搜索结果卡的权益不代表当前播放器。仅允许已核验的搜索框和目标链接。
            # 频道轮播会在首次快照后挂载视频。只允许搜索，不能把轮播当作目标正片。
            if (self.job.get("node") == "retrieval" and _drama_directory(page["url"])
                    and "电视剧频道" in page["page_title"] and not matched
                    and not paywall_evidence(page["body_text"]) and not _player_restriction(text)
                    and not _trial_hint(text)):
                self.search_only = True
                return key, page
            if (self.job.get("node") == "retrieval" and _submitted_search(page["url"], title)
                    and not primary.get("mount") and not (visible and primary.get("scoped"))
                    and not _player_restriction(text) and not paywall_evidence(page["body_text"])):
                self.search_only = True
                return key, page
            if (search_entry(page["url"]) and not page["video_tag_count"]
                    and not primary.get("mount") and not visible):
                self.read_only_page = False
                self.search_only = True
                return key, page
            if (not matched and not loading and not _pending_player(page)
                    and page["page_title"].strip() not in _GENERIC_TITLES and page["video_tag_count"]):
                self.evidence["blocked"] = page
                raise ValueError("target_unconfirmed")
        if not read_only and self._init_phase(page) in INIT_FAILURES:
            raise ValueError("播放器加载期间仅允许观察")
        self.preview = bool(matched and visible and _trial_offer(text, primary.get("duration"))
                            and not preroll_visible({"body_text": text}))
        if self.offer_key is not None and (key != self.offer_key or not read_only or not matched):
            raise ValueError("仅允许同页观察播放器")
        if self.preview:
            self.offer_key = key
            if not read_only:
                raise ValueError("仅允许同页观察播放器")
        if (read_only and matched and verdict == Verdict.PAYWALL and "index" in primary
                and not subscription_wall_evidence(page["body_text"]) and not expected
                and not preroll_visible(page)):
            if self.offer_key is None:
                self._event("offer_observed")
            self.offer_key = key
        if read_only and visible and (self.preview or expected or loading or matched):
            self.media_key = key
            self.stats["media_tracking"] = True
            if expected and self.episode_s and expected != self.episode_s:
                raise ValueError("目标剧集时长发生变化")
            if expected:
                self.episode_s = expected
        if (self.media_key and matched and not self.preview and not self.episode_s
                and paywall_price_evidence(page["body_text"]) and not paywall_evidence(page["body_text"])):
            self.stats["price_review"] = True
            self.read_only_page = True
            if not read_only:
                raise ValueError("仅允许观察播放器")
        if self.offer_key and not self.preview and not self.episode_s:
            self.stats["offer_review"] = True
        if self.media_key is not None:
            # 整页拼接的价目和权益不能证明播放器被锁。只允许同页观察，明确观看门禁仍优先。
            gated = paywall_evidence(page["body_text"]) or _player_restriction(text)
            if (gated and not self.preview) or not (matched or loading):
                self.evidence["blocked"] = page
                raise ValueError("paywall" if matched or loading else "目标片名未确认")
            if not read_only and (not matched or self.previous_media or verdict == Verdict.PAYWALL):
                raise ValueError("仅允许观察播放器")
            if read_only and verdict == Verdict.PAYWALL:
                return key, page
        elif self.offer_key and not subscription_wall_evidence(page["body_text"]):
            return key, page
        else:
            if read_only and preroll_visible(page):
                self.preroll_key = key
            wall = subscription_wall_evidence(page["body_text"])
            if self.pending_title_key is not None:
                if not read_only or key != self.pending_title_key or not (matched or loading) or wall:
                    self.evidence["blocked"] = page
                    raise ValueError("paywall" if verdict == Verdict.PAYWALL else "目标片名未确认")
                if matched:
                    self.pending_title_key = None
            if (read_only and verdict == Verdict.PAYWALL and page["video_tag_count"] > 0
                    and title and key == self.preroll_key and not wall):
                if matched:
                    return key, page
                if loading:
                    self.pending_title_key = key
                    return key, page
        if verdict in BLOCK_VERDICTS:
            self.evidence["blocked"] = page
            raise ValueError(verdict.value)
        return key, page

    def _init_phase(self, page):
        primary = self.primary or {}
        mount = primary.get("mount")
        if _pending_player(page) and (not mount or page["page_title"].strip() in ("", "腾讯视频")):
            return "page_loading"
        if not mount:
            return "page_loading" if self.reloaded else None
        if not mount["videos"]:
            if mount["frame"]:
                return "frame_pending"
            if self.lifecycle and self.lifecycle["summary"]["removed"]:
                return "player_removed"
            return "player_empty"
        if (not primary.get("source") or not primary.get("duration")
                or primary.get("readyState", 0) < 2 or primary.get("error")):
            return "media_pending"
        return "media_ready"

    def _init_failed(self, page, phase):
        reason = INIT_FAILURES[phase]
        self.evidence["blocked"] = page
        self._event("initialization_failed", reason=reason)
        raise ValueError(reason)

    def _can_reload(self, key, page, snapshot):
        return (self.steps == 1 and not self.reloaded and key[1] == self.job["url"]
                and self.job["title"] in page["page_title"]
                and not wrong_content(self.job["title"], page["page_title"])
                and not self.media_key and not self.preroll_key and not page["video_tag_count"]
                and not self.ad_media and not self.candidate_media
                and not subscription_wall_evidence(page["body_text"])
                and not block_side_evidence(page["page_title"], page["body_text"])
                and not edge_challenge_evidence(page["page_title"], page["body_text"])
                and not preroll_visible(page, snapshot)
                and not _trial_hint((self.primary or {}).get("text", ""))
                and min(self.wait_remaining, self.deadline - time.monotonic() - PROBE_WAIT_S) >= 6)

    def _reload_player(self, key, phase):
        self.reloaded = True
        self.stats["recoveries"] += 1
        self._event("player_reload", reason=INIT_FAILURES[phase])
        started = time.monotonic()
        try:
            navigation = _ok(self._invoke("navigate", {"url": key[1], "recovery": True},
                                          self.browser.browser_navigate, key[1], self.uid))
            if (navigation.get("url", key[1]) != key[1]
                    or self.browser.client.get_session(self.uid)["tab_id"] != self.tab):
                raise ValueError("player_reload_redirected")
            # 首次 inspect 尚未取样。旧文档的会员提示和控件引用不能授权新文档。
            self.offer_key = None
            self.snapshot = ""
            current, page = self._page(read_only=True)
            if current[1] != key[1] or current[0] == key[0]:
                raise ValueError("player_reload_unconfirmed")
            if time.monotonic() + PROBE_WAIT_S >= self.deadline:
                raise ValueError("player_reload_timeout")
            self._event("player_reloaded")
            return current, page, self._snapshot()
        finally:
            elapsed = time.monotonic() - started
            self.stats["wait_ms"] += round(elapsed * 1000)
            self.wait_remaining = max(0, self.wait_remaining - elapsed)

    def _waiting(self, page, snapshot):
        return bool(self._wait_reason(page, snapshot))

    def _wait_reason(self, page, snapshot):
        ad = preroll_visible(page, snapshot)
        if self.media_key is None:
            if ad:
                return "preroll"
            return "offer_pending" if self.offer_key else ""
        video = self.primary or {}
        source = video.get("source")
        position = video.get("position")
        duration = video.get("duration")
        if not source or position is None or not duration:
            if ad:
                return "preroll"
            if video.get("error"):
                return "media_error"
            return "media_unknown"
        if self.preview:
            eligible = True
        elif self.episode_s:
            eligible = _matches_duration(duration, self.episode_s)
        else:
            eligible = (self.job["title"] in page["page_title"] and not ad
                        and not paywall_evidence(page["body_text"]))
        if not eligible:
            self.previous_media = dict(source=source, position=position, duration=duration)
            self.candidate_media = None
            if ad:
                return "preroll"
            return "duration_mismatch" if self.episode_s else "identity_pending"
        if self.previous_media and _matches_duration(self.previous_media["duration"], self.episode_s):
            self.previous_media = None
        if _episode_seconds(page, self.job["title"]) != self.episode_s:
            return "identity_pending"
        if video.get("error"):
            return "media_error"
        if video.get("ended"):
            return "ended"
        if video.get("readyState", 0) < 2:
            return "buffering"
        if not self.preview and not self.episode_s and (
                self.stats.get("price_review") or paywall_price_evidence(page["body_text"])):
            if (_trial_hint(page["body_text"]) or login_gate_evidence(page["body_text"])
                    or not _clear_player(self.job["title"], _price_sample(page["page_title"], video))):
                return "price_pending"
            if video.get("paused"):
                return "paused"
        if self.offer_key and not self.preview and not self.episode_s:
            if not _movie_matches(self.job["title"], video, video.get("movie")):
                return "offer_pending"
        if not self.candidate_media or self.candidate_media["source"] != source:
            prior = self.previous_media
            # 仅广告提示消失不能证明已切入正片，仍需换源或同源时间轴重置。
            if prior and prior["source"] == source and position + 1 >= prior["position"]:
                return "source_pending"
            self.candidate_media = dict(source=source, entry_position=position)
            if prior:
                self._event("source_changed" if prior["source"] != source else "timeline_reset")
        return "paused" if video.get("paused") and self.previous_media else ""

    def _snapshot(self):
        return _ok(self._invoke("snapshot", {}, self.browser.browser_snapshot, self.uid))["snapshot"][:8000]

    def _action_for(self, control):
        return control_action(control, self.job["title"], self.last[1], self.job["hosts"], self.search_only)

    def _identity(self, action, control):
        # 控件重绘后 ref 可能改变，同页同一动作不能因此重复提交。
        line, href = control
        label = re.sub(r"\[(?:ref=)?e\d+\]", "", line).strip()
        return self.last[1], action, (label, href) if action == "click" else None

    def _choices(self, *, playback_only=False):
        choices = []
        for ref in dict.fromkeys(re.findall(r"\[(?:ref=)?(e[0-9]+)\]", self.snapshot)):
            control = observed_control(self.snapshot, ref)
            if not control or (self.last, ref) in self.used:
                continue
            action = self._action_for(control)
            if playback_only and not re.match(
                    r'^-?\s*button\s+"(?:立即播放|点击播放|继续播放|播放正片|播放|play|resume)"',
                    control[0], re.I):
                continue
            if action and self._identity(action, control) not in self.submitted:
                choices.append((action, ref, control[0]))
        choices.sort(key=lambda item: (item[0] == "search", self.job["title"] not in item[2]))
        return [dict(action=a, ref=r) for a, r, _ in choices[:5]]

    def _observation(self, key, title, videos, preroll):
        return key, title, videos, (self.primary or {}).get("source"), preroll, len(self.submitted)

    def _handoff(self, action, result):
        if (not self.job.get("discover") or self.closed or result.get("error") or result["videos"]
                or time.monotonic() >= self.deadline or result.get("wait_exhausted")
                or result.get("wait_reason") or result["preroll"] or self.read_only_page or self.media_key or self.offer_key
                or not (action == "search" or search_entry(result["url"]))):
            return []
        links = external_links(self.snapshot, result["url"], self.job["title"])
        if not links or any(c["action"] == "click" for c in self._choices()):
            return []
        # 快照只提供候选，派发前核对同一文档中可见的实际锚点，避免把页面文本当成网址。
        live = self._eval(_HANDOFF)
        if (live["document_id"], live["url"]) != self.last:
            raise ValueError("观察期间发生跳转")
        anchors = {(url, " ".join(text.split())) for url, text in live["anchors"]}
        return [row for row in links if (row["url"], " ".join(row["text"].split())) in anchors]

    def _decision(self, action, result):
        remaining = self.job["steps"] - self.steps
        decision = dict(steps_left=remaining, options=[], stop=True)
        if self.closed:
            reason = result.get("access") or ("verified" if result.get("verified") else "blocked")
            return dict(decision, reason="wait_exhausted" if result.get("wait_exhausted") else reason)
        links = self._handoff(action, result)
        if links:
            self.evidence["handoff"] = links
            result["external_refs"] = [link["ref"] for link in links]
            reason = "external_results"
        elif not remaining or time.monotonic() + PROBE_WAIT_S >= self.deadline:
            reason = "steps_exhausted" if not remaining else "deadline_exhausted"
        elif self.ref_failures >= 2:
            reason = "ref_retries_exhausted"
        elif result.get("wait_exhausted"):
            reason = "wait_exhausted"
        else:
            state = self._observation(self.last, result["title"], result["videos"], result["preroll"])
            if state != self.observed:
                self.observed = state
                self.failed_probes = 0
                self.inspections = 0
            self.inspections = self.inspections + 1 if action == "inspect" else 0
            if action == "verify":
                self.failed_probes += 1
            readonly = (result.get("wait_reason") or result["preroll"] or self.offer_key or self.pending_title_key
                        or self.previous_media or self.read_only_page)
            if _drama_directory(result["url"]) and self.job.get("node") == "retrieval":
                options = [item for item in self._choices() if item["action"] == "search"]
                if options and remaining > 1 and not result.get("wait_reason") and not result["preroll"]:
                    return dict(decision, stop=False, reason="locate_player", options=options)
            if self.job.get("node") == "retrieval" and _submitted_search(result["url"], self.job["title"]):
                options = [item for item in self._choices() if item["action"] == "click"]
                if not options and self.inspections < 2:
                    options = [dict(action="inspect")]
                if options and remaining > 1 and not result.get("wait_reason") and not result["preroll"]:
                    return dict(decision, stop=False, reason="search_results", options=options)
                self.closed = True
                return dict(decision, reason="no_progress")
            probe = result.get("wait_reason") or result["preroll"] or (
                result["videos"] and self.job["title"].casefold() in result["title"].casefold())
            choices = []
            if remaining > 1 and not readonly and (not probe or self.failed_probes):
                choices = self._choices(playback_only=bool(probe))
            if self.inspections > 2:
                choices = []
            elif choices and probe and self.failed_probes and (self.primary or {}).get("paused"):
                return dict(decision, stop=False, reason="resume_playback", options=choices)
            elif self.failed_probes < 2 and (probe or (not choices and not result["videos"])):
                verify = dict(action="verify")
                if self.failed_probes:
                    choices.append(verify)
                else:
                    choices.insert(0, verify)
            elif not choices and not probe and not self.failed_probes and self.inspections < 2 and remaining > 1:
                choices.append(dict(action="inspect"))
            if choices:
                reason = "check_playback" if probe else "locate_player"
                if self.failed_probes:
                    reason = "no_progress"
                reason = result.get("error") or reason
                return dict(decision, stop=False, reason=reason, options=choices)
            reason = "no_progress"
        self.closed = True
        self.evidence["error"] = reason
        if "retryable" in result:
            result["retryable"] = False
        return dict(decision, reason=reason)

    def _act(self, action, ref, key):
        if not isinstance(ref, str) or not re.fullmatch(r"e[0-9]+", ref):
            return "invalid_ref"
        snapshot = self._snapshot()
        current, page = self._page()
        if current != key:
            raise ValueError("页面已变化")
        self._check_environment(page, snapshot)
        control = observed_control(snapshot, ref)
        if not control or control != observed_control(self.snapshot, ref):
            return "stale_ref"
        if preroll_visible({"body_text": ""}, snapshot):
            raise ValueError("仅允许观察播放器")
        if self._action_for(control) != action:
            raise ValueError("仅允许在搜索框提交片名" if action == "search" else "非播放控件")
        identity = self._identity(action, control)
        if (key, ref) in self.used or identity in self.submitted:
            raise ValueError("重复控件")
        if time.monotonic() + PROBE_WAIT_S >= self.deadline:
            raise ValueError("deadline_exhausted")
        self.used.add((key, ref))
        self.submitted.add(identity)
        if action == "search":
            _ok(self._invoke("type", {"ref": ref, "text": self.job["title"]},
                             self.browser.browser_type, ref, self.job["title"], self.uid))
            if self._page()[0] != key:
                raise ValueError("搜索页已变化")
            if time.monotonic() + PROBE_WAIT_S >= self.deadline:
                raise ValueError("deadline_exhausted")
            _ok(self._invoke("press", {"key": "Enter"}, self.browser.browser_press, "Enter", self.uid))
            if _drama_directory(key[1]):
                # 爱奇艺先改地址，再替换频道轮播和结果卡，立即读会返回上一页的控件。
                self._invoke("wait", {"seconds": PROBE_WAIT_S}, time.sleep, PROBE_WAIT_S)
        elif self.job.get("node") == "retrieval" and control[1]:
            # 部分选集链接默认另开标签，Camofox 的点击回执仍指向目录页。
            # 只在刚核对过 ref 和同站 href 后，使用原标签跟随该链接。
            target = urljoin(self.last[1], control[1][len("- /url:"):].strip())
            if "\\" in target or any(c.isspace() for c in target):
                raise ValueError("无效站内地址")
            _ok(self._invoke("follow_link", {"ref": ref, "url": target},
                             self.browser.browser_navigate, target, self.uid))
        else:
            _ok(self._invoke("click", {"ref": ref}, self.browser.browser_click, ref, self.uid))

    def _read_wait_state(self, key):
        for attempt in range(2):
            try:
                current, page = self._page(read_only=True)
                if current != key:
                    raise ValueError("等待期间页面已变化")
                return page, self._snapshot()
            except (TimeoutError, ConnectionError, RuntimeError) as exc:
                if attempt or time.monotonic() >= self.deadline:
                    raise
                self.stats["recoveries"] += 1
                self._event("retry_read", reason=type(exc).__name__)

    def _wait_for_content(self, key, page, snapshot):
        polls = 0
        empty_polls = 0
        offer_polls = 0
        price_polls = 0
        offer_state = None
        phase_polls = 0
        previous_phase = None
        monitor = WaitMonitor()
        while True:
            self._check_environment(page, snapshot)
            phase = self._init_phase(page)
            if phase != previous_phase:
                phase_polls = 0
                previous_phase = phase
                if phase and (self.primary or {}).get("mount"):
                    self._event(phase, mount=self.primary["mount"])
            loading = phase in INIT_FAILURES
            reason = "loading" if loading else self._wait_reason(page, snapshot)
            waiting = not loading and bool(reason)
            if not reason:
                reason = "loading"
            if loading:
                if phase_polls >= 5:
                    if phase in ("player_empty", "player_removed") and self._can_reload(key, page, snapshot):
                        key, page, snapshot = self._reload_player(key, phase)
                        previous_phase = None
                        continue
                    self._init_failed(page, phase)
                phase_polls += 1
            elif reason == "price_pending":
                if price_polls >= 2:
                    self.evidence["blocked"] = page
                    raise ValueError("offer_unverified")
                price_polls += 1
            elif waiting and self.offer_key and not preroll_visible(page, snapshot):
                # 广告轮询不消耗权益核验次数，换源后重新观察，整个节点仍共用等待预算。
                video = self.primary or {}
                state = (video.get("source"), video.get("duration"), video.get("readyState"))
                if offer_state != state:
                    offer_state = state
                    offer_polls = 0
                    self._event("offer_review", duration=state[1], ready_state=state[2])
                previous = self.previous_media
                if (previous and previous["source"] == state[0] and self.preroll_key == key
                        and video.get("position") is not None and video["position"] > previous["position"]
                        and not video.get("paused") and not video.get("error")):
                    previous["position"] = video["position"]
                    offer_polls = 0
                if offer_polls >= 2:
                    self.evidence["blocked"] = page
                    raise ValueError("offer_unverified")
                offer_polls += 1
            elif waiting:
                offer_state = None
                self.preroll_key = key
                if self.media_key is None and self.primary and self.primary.get("source"):
                    self.ad_media[self.primary["source"]] = self.primary["position"]
            elif page["video_tag_count"] or empty_polls >= 2:
                break
            else:
                empty_polls += 1
            countdown = (_SKIP_TIMER.search(page["body_text"]) or _COUNTDOWN.search(page["body_text"])
                         or _SKIP_TIMER.search(snapshot) or _COUNTDOWN.search(snapshot))
            remaining = int(countdown[1]) if countdown else None
            video = self.primary or {}
            available = min(self.wait_remaining, self.deadline - time.monotonic() - PROBE_WAIT_S)
            sample = monitor.observe(video, remaining, self.stats["wait_ms"], polls)
            self.stats["last_wait"] = dict(reason=reason, countdown=remaining, **sample)
            if available < 1:
                self.wait_exhausted = True
                self._event("wait_exhausted", ad=reason == "preroll", reason=reason, **sample)
                if loading:
                    self._init_failed(page, phase)
                break
            if (waiting or loading) and sample["stalled"]:
                self.evidence["blocked"] = page
                observable = video.get("source") and video.get("position") is not None
                error = "media_stalled" if observable else "media_unobservable"
                self._event(error, reason=reason, **sample)
                raise ValueError(error)
            interval = 5 if waiting and (remaining or 0) > 10 else 2
            delay = min(interval, available)
            self._event(reason, countdown=remaining, delay_s=delay, **sample)
            started = time.monotonic()
            try:
                self._invoke("wait", {"seconds": delay}, time.sleep, delay)
                page, snapshot = self._read_wait_state(key)
            finally:
                elapsed = max(delay, time.monotonic() - started)
                self.stats["wait_ms"] += round(elapsed * 1000)
                self.wait_remaining = max(0, self.wait_remaining - elapsed)
                polls += 1
                self.stats["polls"] += 1
        if polls and not waiting and page["video_tag_count"]:
            self._event("video_ready", polls=polls)
        return key, page, snapshot, polls

    def _verify(self, key):
        first = self._eval(_SAMPLE)
        self._invoke("wait", {"seconds": PROBE_WAIT_S}, time.sleep, PROBE_WAIT_S)
        second = self._eval(_SAMPLE)
        if (any((s["document_id"], s["url"]) != key for s in (first, second))
                or (self.media_key is None and first["sources"] != second["sources"])):
            raise ValueError("跨页面或媒体源采样")
        if (not first["sources"] or any(
                len(s["sources"]) != len(s["sample"]["media"]) for s in (first, second))):
            return False
        if self.media_key is not None:
            if not self.candidate_media or any(
                not s.get("primary") or (not self.preview and paywall_evidence(s.get("visible_text", "")))
                or ((self.preview or not self.episode_s)
                    and preroll_visible({"body_text": s.get("visible_text", "")}))
                for s in (first, second)
            ):
                return False
        elif any(preroll_visible({"body_text": s.get("visible_text", "")}) for s in (first, second)):
            self._event("ad_during_sample")
            return False
        a, b = first["sample"], second["sample"]
        if "primary" in first or "primary" in second:
            start, end = first["primary"], second["primary"]
            index = start["index"]
            if (index < 0 or end["index"] != index or not start["source"]
                    or start["source"] != end["source"] or any(
                        index >= len(s["sources"]) or s["sources"][index] != start["source"]
                        for s in (first, second))):
                self._event("no_stable_visible_video")
                return False
            previous = self.ad_media.get(start["source"])
            if previous is not None and start["position"] >= previous:
                self._event("ad_source_continues")
                return False
            a["primary_index"] = b["primary_index"] = index
            if self.media_key is not None:
                players = [dict(text=p.get("text", ""), media_title=p.get("media_title", ""))
                           for p in (start, end)]
                if any(wrong_content(self.job["title"], "", p["media_title"]) for p in players):
                    raise ValueError("wrong_content")
                if not self.preview and any(_trial_hint(p["text"]) for p in players):
                    raise ValueError("preview_unverified")
                proof = dict(self.candidate_media, end_source=end["source"],
                             previous=self.previous_media, expected_s=None if self.preview else self.episode_s,
                             media_title=end.get("media_title", ""), player_text=end.get("text", ""),
                             title=self.job["title"])
                if not _media_proof_valid(proof, a, b):
                    self._event("unstable_media")
                    return False
                if not self.preview and any(_player_restriction(p["text"]) for p in players):
                    raise ValueError("offer_unverified")
                if not self.preview and not self.episode_s and (self.stats.get("price_review") or any(
                        paywall_price_evidence(s.get("visible_text", "")) for s in (first, second))):
                    self.stats["price_review"] = True
                    samples = [_price_sample(s.get("heading"), s["primary"]) for s in (first, second)]
                    if (any(not _clear_player(self.job["title"], s) for s in samples)
                            or any(_trial_hint(s.get("visible_text", "")) or login_gate_evidence(
                                s.get("visible_text", "")) for s in (first, second))):
                        raise ValueError("offer_unverified")
                    proof["price_samples"] = samples
                if self.offer_key and not self.preview and not self.episode_s:
                    proof["movie_players"] = [dict(p, movie=v.get("movie"))
                                              for p, v in zip(players, (start, end))]
                    if not _movie_proof_valid(proof, a, b, key[1]):
                        raise ValueError("offer_unverified")
                if self.preview:
                    self.evidence["preview_proof"] = dict(proof, players=players, url=key[1])
                else:
                    self.evidence["media_proof"] = proof
            if self.media_key is None and self.ad_media:
                self._event("timeline_reset" if previous is not None else "source_changed")
        self.evidence.update(first=a, second=b)
        return playback_progress(a, b)

    def _movie_confirmed(self):
        proof = self.evidence.get("media_proof") or {}
        players = proof.get("movie_players")
        video = self.primary or {}
        return bool(players and players[-1]["movie"] == video.get("movie")
                    and proof["media_title"] == video.get("media_title")
                    and _movie_matches(self.job["title"], video, video.get("movie")))

    def _step(self, args):
        action = args["action"]
        explicit = self.job.get("node") == "retrieval"
        if explicit and action == "navigate":
            if self.steps != 1 or args != {"action": "navigate", "url": self.job["url"]}:
                raise ValueError("入口与授权不符")
            action = "inspect"
        elif explicit and self.last is None:
            raise ValueError("请先打开授权网址")
        elif explicit and action in ("scroll", "back"):
            if (set(args) != ({"action", "direction"} if action == "scroll" else {"action"})
                    or (action == "scroll" and args["direction"] not in ("up", "down"))):
                raise ValueError("无效页面操作")
        elif set(args) - {"action", "ref"} or action not in ("inspect", "click", "search", "verify"):
            raise ValueError("未授权动作")
        if time.monotonic() >= self.deadline:
            raise ValueError("deadline_exhausted")
        if action in ("click", "search") and self.steps == self.job["steps"]:
            raise ValueError("verification_budget")
        if self.last is None:
            if action != "inspect":
                raise ValueError("必须先观察")
            _ok(self._invoke("navigate", {"url": self.job["url"]},
                             self.browser.browser_navigate, self.job["url"], self.uid))
            self.tab = self.browser.client.get_session(self.uid)["tab_id"]
            if not self.tab:
                raise ValueError("缺失标签")
        read_only = action in ("inspect", "verify")
        key, page = self._page(read_only=read_only)
        if not self.last and urlsplit(page["url"]).hostname in self.job["excluded"]:
            raise ValueError("落地主机预算耗尽")
        if action != "inspect" and key != self.last:
            raise ValueError("页面已变化")
        self.wait_exhausted = False
        extra = {}
        verified = False
        if action == "inspect":
            snapshot = self._snapshot()
            if self._init_phase(page) or self._waiting(page, snapshot) or (
                    not page["video_tag_count"] and "正在播放" in page.get("body_text", "")):
                key, page, snapshot, extra["wait_polls"] = self._wait_for_content(key, page, snapshot)
        elif action in ("scroll", "back"):
            if self.read_only_page or self._waiting(page, self.snapshot):
                raise ValueError("仅允许观察播放器")
            if action == "scroll":
                _ok(self._invoke("scroll", {"direction": args["direction"]},
                                 self.browser.browser_scroll, args["direction"], self.uid))
            else:
                _ok(self._invoke("back", {}, self.browser.browser_back, self.uid))
            key, page = self._page()
        elif action in ("click", "search"):
            if self._waiting(page, self.snapshot):
                raise ValueError("仅允许观察播放器")
            reason = self._act(action, args.get("ref"), key)
            if reason:
                self.ref_failures += 1
                self.stats["recoveries"] += 1
                self._event("refresh", reason=reason)
                extra.update(error=reason, executed=False, retryable=True)
            current, page = self._page()
            if reason and current != key:
                raise ValueError("页面已变化")
            key = current
        elif action == "verify":
            self.evidence.pop("media_proof", None)
            self.evidence.pop("first", None)
            self.evidence.pop("second", None)
            if self.failed_probes >= 2 and self.observed == self._observation(
                    key, page["page_title"], page["video_tag_count"], self._waiting(page, self.snapshot)):
                raise ValueError("no_progress")
            key, page, snapshot, polls = self._wait_for_content(key, page, self._snapshot())
            extra["wait_polls"] = polls
            if (page["video_tag_count"] and not self._waiting(page, snapshot)
                    and self.job["title"].casefold() not in page["page_title"].casefold()):
                self.evidence["blocked"] = page
                raise ValueError("wrong_content")
            if (not self._waiting(page, snapshot) and page["video_tag_count"]
                    and time.monotonic() + PROBE_WAIT_S < self.deadline):
                verified = self._verify(key)
        links = []
        if verified and not self.preview and self.job.get("minimum", 0) > 1:
            links = [row for row in self._eval(_LINKS)
                     if urlsplit(row[0]).hostname in self.job["hosts"]]
        self.snapshot = snapshot if action == "inspect" else self._snapshot()
        self.last, page = self._page(read_only=read_only)
        if self.last != key:
            raise ValueError("观察期间发生跳转")
        self._check_environment(page, self.snapshot)
        phase = self._init_phase(page)
        if phase in INIT_FAILURES:
            self._init_failed(page, phase)
        reason = self._wait_reason(page, self.snapshot)
        ad = reason == "preroll"
        if action == "verify" and ("preview_proof" in self.evidence or self.preview):
            self.evidence["blocked"] = page
            proof = self.evidence.get("preview_proof", {})
            if (not verified or not self.preview or proof.get("source") != self.primary.get("source")
                    or not verified_preview(self.evidence, self.job["title"])):
                raise ValueError("preview_unverified")
            self.closed = True
            self.evidence["error"] = "partial_free"
            self._event("partial_free")
            return dict(verified=False, access="partial_free", url=page["url"], links=[])
        if verified and self.media_key is not None:
            proof = self.evidence.get("media_proof") or {}
            if not proof or proof["source"] != (self.primary or {}).get("source"):
                verified = False
                links = []
        if reason or not page["video_tag_count"]:
            verified = False
            links = []
        if verified and self.primary is not None and self.media_key is None:
            raise ValueError("unstable_media")
        if verified and wrong_content(self.job["title"], page["page_title"],
                                      (self.primary or {}).get("media_title", "")):
            self.evidence["blocked"] = page
            raise ValueError("wrong_content")
        if verified and (_trial_hint((self.primary or {}).get("text", ""))
                         or (self.offer_key and not self.episode_s and not self._movie_confirmed())):
            self.evidence["blocked"] = page
            raise ValueError("offer_unverified")
        if verified and self.stats.get("price_review"):
            proof = self.evidence["media_proof"]
            proof["price_final"] = _price_sample(page["page_title"], self.primary or {})
            if not _price_proof_valid(proof, page):
                raise ValueError("offer_unverified")
            self._event("price_review_passed")
        if verified:
            self.closed = True
            self.evidence["final"] = page
        if action == "verify":
            self._event("verified" if verified else "unverified", ad=ad)
        if self.wait_exhausted:
            extra["wait_exhausted"] = True
            if reason:
                self.evidence["error"] = "wait_exhausted"
                self.closed = True
        if reason:
            extra["wait_reason"] = reason
        return {**extra, "preroll": ad, "url": page["url"], "title": page["page_title"],
                "snapshot": self.snapshot,
                "videos": page["video_tag_count"], "verified": verified, "links": links}

    def handle(self, args: dict, **kwargs) -> str:
        with self.lock:
            if self.closed or self.steps >= self.job["steps"] or kwargs.get("task_id") != self.uid:
                raise ValueError("目标站节点已结束或超出预算")
            self.steps += 1
            self.stats["steps"] = self.steps
            try:
                result = self._step(args)
                action = "inspect" if args["action"] == "navigate" else args["action"]
                result["decision"] = self._decision(action, result)
            except Exception as exc:
                self.closed = True
                self.evidence["error"] = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
                result = {"error": "操作被拒绝，请结束任务", "verified": False}
                blocked = self.evidence.get("blocked")
                if blocked and args.get("action") in ("inspect", "verify"):
                    barrier = page_barrier(blocked, self.job["title"])
                    if barrier and barrier != "encrypted_playback_unsupported":
                        result.update(access=barrier, url=blocked["url"], verified=False)
                reason = self.evidence["error"]
                if reason not in ("deadline_exhausted", "verification_budget", "no_progress", "重复控件"):
                    reason = result.get("access", "blocked")
                result["decision"] = dict(steps_left=self.job["steps"] - self.steps,
                                          options=[], stop=True, reason=reason)
            decision = result["decision"]
            error = self.evidence.get("error")
            if error in ("media_stalled", "media_unobservable") and self.stats.get("last_wait"):
                result["wait_reason"] = self.stats["last_wait"]["reason"]
                result["preroll"] = result["wait_reason"] == "preroll"
            if error in RECOVERABLE_FAILURES and decision["stop"]:
                decision["reason"] = error
                if not result.get("access") and self.job.get("alternatives"):
                    decision["alternatives"] = self.job["alternatives"]
            self.stats.setdefault("decisions", []).append(dict(
                step=self.steps, action=args.get("action"), reason=decision["reason"], stop=decision["stop"]))
            return json.dumps(result, ensure_ascii=False)
