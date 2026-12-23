"""Now and then, one real Stadium 2 announcer line in chat during a fight.

At most one line per fight, on some fights only (chance), once the fight reaches a randomly
picked turn. It stays quiet while `busy()` is true (e.g. a skip vote is open) and leaves a gap
after the fight starts. Wire it up once in the director:

    self.lines = AnnouncerLines(self.bus, self.outbox.say, busy=lambda: <skip vote open>)
"""
from __future__ import annotations

import os
import random
import time

LINES_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "announcer_lines.txt")


def load_lines(path: str = LINES_FILE) -> list[str]:
    try:
        with open(path, encoding="utf-8") as f:
            rows = [r.strip() for r in f]
    except OSError:
        return []
    return [r for r in rows if r and not r.startswith("#")]


class AnnouncerLines:
    def __init__(self, bus, say, busy=lambda: False, chance: float = 0.25, turns=(2, 5), min_fights: int = 3,
                 min_gap_s: float = 15.0, rng: random.Random | None = None, lines=None,
                 clock=time.monotonic):
        self.say, self.busy, self.chance, self.turns, self.min_gap_s = say, busy, chance, turns, min_gap_s
        self.rng = rng or random.Random()
        self.min_fights = min_fights   # the owner: at most one line every 3 fights
        self._since = min_fights       # fights since the last line
        self.lines = list(lines) if lines is not None else load_lines()
        self.clock = clock
        self._recent: list[str] = []
        self._target = None          # turn at which to speak this fight; None = not this fight
        self._started = 0.0
        bus.on("fighting", self._on)
        bus.on("fight_tick", self._on)
        for kind in ("settled", "fight_aborted", "bets_open"):
            bus.on(kind, self._on)

    def _pick(self) -> str:
        pool = [l for l in self.lines if l not in self._recent] or self.lines
        line = self.rng.choice(pool)
        self._recent = (self._recent + [line])[-min(10, max(0, len(self.lines) - 1)):]
        return line

    def _on(self, kind: str, d: dict):
        if kind == "fighting":
            self._started = self.clock()
            self._since += 1
            ok = self.lines and self._since >= self.min_fights and self.rng.random() < self.chance
            self._target = self.rng.randint(*self.turns) if ok else None
        elif kind == "fight_tick":
            if (self._target is not None and (d.get("turn") or 0) >= self._target
                    and self.clock() - self._started >= self.min_gap_s and not self.busy()):
                self._target = None          # one line per fight at most
                self._since = 0
                self.say(self._pick())
        else:                                # fight over (or a new match): nothing pending
            self._target = None
