"""Alerting: prints and hands each alert to the senders it was given."""
from __future__ import annotations

import sys
import time
from collections import deque


class Alerter:
    def __init__(self, senders=None, quiet: bool = False):
        self.senders = list(senders or [])
        self.history: list[dict] = []
        self.quiet = quiet

    def alert(self, level: str, title: str, detail: str = ""):
        item = {"t": time.time(), "level": level, "title": title, "detail": detail}
        self.history.append(item)
        if not self.quiet:
            print(f"ALERT [{level}] {title} {detail}", file=sys.stderr, flush=True)
        for send in self.senders:
            try:
                send(item)
            except Exception as exc:            # an alert channel failing must not stop the show
                print(f"alert sender failed: {exc}", file=sys.stderr)


class RecentCounter:
    """Counts events inside a sliding time window."""

    def __init__(self, window: float, now=time.monotonic):
        self.window, self.now, self.times = window, now, deque()

    def add(self) -> int:
        t = self.now()
        self.times.append(t)
        while t - self.times[0] > self.window:
            self.times.popleft()
        return len(self.times)
