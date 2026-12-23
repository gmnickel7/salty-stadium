"""Tiny synchronous pub/sub. The overlay, chat gateway, logs and tests subscribe."""
from __future__ import annotations

import json
import time
from collections import defaultdict
from typing import Callable


class EventBus:
    def __init__(self):
        self._subs: dict[str, list[Callable]] = defaultdict(list)

    def on(self, kind: str, fn: Callable[[str, dict], None]):
        """Subscribe to one event kind, or "*" for all."""
        self._subs[kind].append(fn)

    def emit(self, kind: str, data: dict | None = None):
        data = data or {}
        for fn in self._subs.get(kind, ()):
            fn(kind, data)
        for fn in self._subs.get("*", ()):
            fn(kind, data)


class JsonlSink:
    """Append events to a JSON-lines file. Skips per-bet receipts unless verbose."""

    def __init__(self, path: str, verbose: bool = False):
        self.fh = open(path, "a", buffering=1)
        self.verbose = verbose

    def __call__(self, kind: str, data: dict):
        if kind == "receipt" and not self.verbose:
            return
        self.fh.write(json.dumps({"t": round(time.time(), 3), "kind": kind, **data}, default=str) + "\n")
