"""Track observable player progress independently from the decision to wait."""


class WaitMonitor:
    """Monitor one document's passive wait without storing media URLs."""

    def __init__(self) -> None:
        self._last = None
        self._since = 0
        self._progress_at = 0
        self._poll = 0
        self._position = None
        self._timer = None
        self._generation = 0

    def observe(self, video: dict, countdown: int | None, elapsed: int, poll: int) -> dict:
        """Return a bounded diagnostic sample and any sustained lack of progress."""
        source = video.get("source")
        position = video.get("position")
        signal = (source, video.get("duration"), video.get("readyState"), video.get("paused"),
                  video.get("ended"), video.get("error"), video.get("index"))
        changed = self._last is None or self._last != signal
        if self._last is None:
            self._progress_at = elapsed
        if self._last is None or source != self._last[0]:
            self._generation += 1
            self._position = None
        advanced = False
        if position is not None:
            if self._position is None:
                self._position = position
            elif position >= self._position + 0.25:
                self._position = position
                advanced = True
        ticking = countdown is not None and self._timer is not None and countdown < self._timer
        if countdown is not None and (self._timer is None or ticking):
            self._timer = countdown
        if advanced or ticking:
            self._progress_at = elapsed
        if changed or advanced or ticking:
            self._since = elapsed
            self._poll = poll
        self._last = signal
        idle = elapsed - self._progress_at
        # 状态抖动或反复重建空媒体源不应无限刷新进度时钟。
        stalled = (poll - self._poll >= 3 and elapsed - self._since >= 30_000) or (
            poll >= 3 and idle >= 60_000)
        return dict(source_epoch=self._generation if source else None, position=position,
                    duration=video.get("duration"), ready_state=video.get("readyState"),
                    network_state=video.get("networkState"), paused=video.get("paused"),
                    ended=video.get("ended"), error=video.get("error"), frames=video.get("frames"),
                    elapsed_ms=elapsed, advanced=advanced, ticking=ticking, idle_ms=idle,
                    unchanged_ms=elapsed - self._since, stalled=stalled)
