"""!move <name>: what a move does, for chat. Data: data/moves.json, read from the game (tools/extract_moves.py)."""
from __future__ import annotations

import difflib
import json
import re
import time

from .chat import RateLimiter
from .config import DATA_DIR

UNKNOWN = "There is no move by that name in this game."


def key(name: str) -> str:
    """Spelling that ignores capitals, spaces, hyphens and other punctuation."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


class MoveDex:
    def __init__(self, cfg, path=DATA_DIR / "moves.json", now=time.monotonic):
        self.cfg, self.now = cfg, now
        try:
            with open(path, encoding="utf-8") as f:
                self.moves = {key(m["name"]): m for m in json.load(f)}
        except (OSError, ValueError) as exc:       # a missing file switches the command off, never the stream
            print(f"!move is off: {exc}", flush=True)
            self.moves = {}
        self.limiter = RateLimiter(cfg.move_limit, cfg.move_window_s, now)
        self._users: dict[str, float] = {}         # viewer -> last answer
        self._told: dict[str, float] = {}          # move -> last answer

    def find(self, name: str) -> dict | None:
        k = key(name)
        if k not in self.moves:                    # a small typo still finds the move
            k = next(iter(difflib.get_close_matches(k, self.moves, 1, 0.85)), "")
        return self.moves.get(k)

    def answer(self, user: str, name: str) -> str | None:
        """The chat line, or None when a cooldown says to stay quiet. Never repeats what the viewer typed."""
        t, user = self.now(), user.lower()
        self._users = {u: at for u, at in self._users.items() if t - at < self.cfg.move_user_cooldown_s}
        if not self.moves or not key(name) or user in self._users:
            return None
        m = self.find(name)
        k = m["name"] if m else ""
        if t - self._told.get(k, -1e9) < self.cfg.move_repeat_s or not self.limiter.try_acquire():
            return None
        self._users[user] = self._told[k] = t
        if not m:
            return UNKNOWN
        power = m.get("power")
        pw = f"Power {power} | " if isinstance(power, int) else (f"{power} | " if power else "")
        return f"{m['name']} | {m['type']} | {m['category']} | {pw}{m['pp']} PP | {m['text']}"
