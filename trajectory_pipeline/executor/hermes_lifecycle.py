"""Bounded, document-local observations of the Tencent Video player."""

from typing import Any


# Camofox 的逐次快照会错过两次轮询间创建又移除的视频。仅在页面内比较源，归档只留序号。
LIFECYCLE_JS = """(() => {
  if (location.hostname !== 'v.qq.com' || !location.pathname.startsWith('/x/cover/')) return null;
  const key = Symbol.for('trajectory.player.lifecycle.v1');
  if (document[key]) return document[key]();
  const ids = new WeakMap(), active = new Set(), events = [];
  let counter = 0, dropped = 0;
  const since = Math.round(performance.now());
  function emit(video, kind) {
    const state = ids.get(video);
    const src = video.currentSrc || video.getAttribute('src') || '';
    if (src !== state.src || video.srcObject !== state.stream) {
      state.src = src;
      state.stream = video.srcObject;
      state.version++;
    }
    if (events.length === 64) { events.shift(); dropped++; }
    events.push({ms:Math.round(performance.now()), id:state.id, kind,
      source:src || video.srcObject ? state.version : 0,
      ready:video.readyState, network:video.networkState, error:video.error?.code || 0,
      position_ms:Math.round(video.currentTime * 1000) || 0});
  }
  function attach(v, kind) {
    if (active.has(v)) return;
    if (!ids.has(v)) ids.set(v, {id:++counter, version:0});
    active.add(v);
    emit(v, kind);
  }
  for (const v of document.querySelectorAll('#main-player video')) attach(v, 'observed');
  const observer = new MutationObserver(records => {
    for (const r of records) {
      if (r.type === 'attributes') {
        if (active.has(r.target)) emit(r.target, 'src');
        continue;
      }
      for (const n of r.removedNodes) {
        for (const v of active) if (n === v || n.contains(v)) {
          emit(v, 'removed');
          active.delete(v);
        }
      }
      for (const n of r.addedNodes) {
        if (n.nodeType !== 1) continue;
        if (n.matches('video') && (n.closest('#main-player') || r.target.closest?.('#main-player')))
          attach(n, 'added');
        for (const v of n.querySelectorAll('video')) if (v.closest('#main-player')) attach(v, 'added');
      }
    }
  });
  observer.observe(document, {subtree:true, childList:true, attributes:true, attributeFilter:['src']});
  for (const name of ['loadstart','loadedmetadata','canplay','playing','waiting','stalled',
                      'pause','ended','abort','emptied','error','encrypted']) {
    document.addEventListener(name, e => {
      if (active.has(e.target)) emit(e.target, name);
    }, true);
  }
  document[key] = () => ({since, dropped, events:events.slice()});
  return document[key]();
})()"""

_KINDS = frozenset({
    "observed", "added", "removed", "src", "loadstart", "loadedmetadata", "canplay",
    "playing", "waiting", "stalled", "pause", "ended", "abort", "emptied", "error", "encrypted",
})
_FIELDS = ("ms", "id", "source", "ready", "network", "error", "position_ms")


def lifecycle_snapshot(raw: Any) -> dict | None:
    """Retain only known events and integer counters from untrusted page data."""
    if not isinstance(raw, dict) or not isinstance(raw.get("events"), list):
        return None
    if len(raw["events"]) > 64 or any(type(raw.get(k)) is not int for k in ("since", "dropped")):
        return None
    events = []
    for row in raw["events"]:
        if (not isinstance(row, dict) or not isinstance(row.get("kind"), str)
                or row["kind"] not in _KINDS or any(type(row.get(k)) is not int for k in _FIELDS)):
            return None
        events.append({k: row[k] for k in ("kind", *_FIELDS)})
    return dict(since=raw["since"], dropped=raw["dropped"], events=events)


def lifecycle_summary(snapshot: dict) -> dict:
    """Summarize one document without treating media events as playback proof."""
    events = snapshot["events"]
    attached = {}
    removed = 0
    longest = 0
    for event in events:
        key = event["id"]
        if event["kind"] in ("added", "observed"):
            attached[key] = event["ms"]
        elif event["kind"] == "removed" and key in attached:
            removed += 1
            longest = max(longest, event["ms"] - attached.pop(key))
    return {
        "observed": len({event["id"] for event in events}),
        "removed": removed,
        "longest_observed_before_removal_ms": longest if removed else None,
        "playing_event": any(event["kind"] == "playing" for event in events),
        "media_errors": sorted({event["error"] for event in events if event["error"]}),
        "dropped": snapshot["dropped"],
    }
