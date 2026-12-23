"""Simulated game host and simulated chat viewers for simulation and private modes."""
from __future__ import annotations

import asyncio
import random

from .chat import ChatMessage
from .clock import Clock
from .events import EventBus
from .host import GameState
from .roster import Corner


class SimGame:
    """A stand-in for the real game: turn-based HP race, random moves, rare faults.

    hang_rate: chance a fight freezes (heartbeat stops) to exercise recovery.
    draw_rate: chance of a double knockout.
    """

    def __init__(self, clock: Clock, rng: random.Random, turn_cap: int = 50,
                 turn_seconds: tuple[float, float] = (3.0, 6.0), hang_rate: float = 0.002, draw_rate: float = 0.01):
        self.clock, self.rng, self.turn_cap = clock, rng, turn_cap
        self.turn_seconds, self.hang_rate, self.draw_rate = turn_seconds, hang_rate, draw_rate
        self._state = GameState("idle", 0)
        self._task: asyncio.Task | None = None
        self._hung = False
        self._frozen_beat = 0
        self.force_hang_turn: int | None = None   # tests: freeze every fight at this turn
        self.red = self.blue = None

    async def load_fight(self, red: Corner, blue: Corner):
        self._cancel()
        self.red, self.blue = red, blue
        self._hung = False
        self._state = GameState("intro", self._beat())

    async def start_fight(self):
        self._state.phase = "fighting"
        self._task = asyncio.create_task(self._run())

    async def poll(self) -> GameState:
        st = self._state
        st.heartbeat = self._beat()
        out = GameState(st.phase, st.heartbeat, st.turn, st.red_hp_pct, st.blue_hp_pct, st.winner, st.log)
        st.log = []
        return out

    async def reset(self):
        self._cancel()
        self._hung = False
        self._state = GameState("idle", self._beat())

    def _beat(self) -> int:
        if self._hung:
            return self._frozen_beat
        return int(self.clock.now() * 10)

    def _cancel(self):
        if self._task and not self._task.done():
            self._task.cancel()
        self._task = None

    def _hit(self, atk: Corner, dfn: Corner) -> float:
        a, d = atk.stats, dfn.stats
        offense = a.get("atk", 100) + a.get("spa", 100)
        defense = d.get("def", 100) + d.get("spd", 100)
        bulk = max(d.get("hp", 100), 40) / 100
        r = self.rng.random()
        if r < 0.10:
            return 0.0                                   # miss or status move
        dmg = 7.0 * (offense / defense) ** 0.6 / bulk ** 0.6 * self.rng.uniform(0.4, 1.6)
        return dmg * (2 if r > 0.95 else 1)

    async def _run(self):
        st, rng = self._state, self.rng
        hang_at = self.force_hang_turn or (rng.randint(1, 20) if rng.random() < self.hang_rate else None)
        double_ko = rng.random() < self.draw_rate
        while True:
            await self.clock.sleep(rng.uniform(*self.turn_seconds))
            st.turn += 1
            if hang_at and st.turn >= hang_at:
                self._frozen_beat, self._hung = self._beat(), True
                return                                    # frozen forever, like a crashed emulator
            red_first = self.red.stats.get("spe", 100) * rng.uniform(.8, 1.2) >= \
                self.blue.stats.get("spe", 100) * rng.uniform(.8, 1.2)
            order = [("red", self.red, self.blue), ("blue", self.blue, self.red)]
            if not red_first:
                order.reverse()
            for side, atk, dfn in order:
                move = rng.choice(atk.moves)
                dmg = self._hit(atk, dfn)
                if side == "red":
                    st.blue_hp_pct = max(0.0, st.blue_hp_pct - dmg)
                else:
                    st.red_hp_pct = max(0.0, st.red_hp_pct - dmg)
                st.log.append(f"{atk.fighter.name} used {move}")
                if st.red_hp_pct == 0 or st.blue_hp_pct == 0:
                    break
            if double_ko and min(st.red_hp_pct, st.blue_hp_pct) < 30:
                st.red_hp_pct = st.blue_hp_pct = 0.0
            if st.red_hp_pct == 0 or st.blue_hp_pct == 0 or st.turn >= self.turn_cap:
                if st.red_hp_pct == st.blue_hp_pct:
                    st.winner = None
                else:
                    st.winner = "red" if st.red_hp_pct > st.blue_hp_pct else "blue"
                st.phase = "finished"
                return


class SimViewers:
    """Simulated audience. On bets_open, schedules each viewer's chat lines across the window."""

    def __init__(self, n: int, bus: EventBus, inbox: asyncio.Queue, clock: Clock, rng: random.Random,
                 window_s: float, prefix: str = "viewer", burst: bool = False):
        self.names = [f"{prefix}{i:05d}" for i in range(n)]
        self.styles = [rng.choice(("fixed", "fixed", "pct", "all", "small")) for _ in range(n)]
        self.inbox, self.clock, self.rng, self.window_s, self.burst = inbox, clock, rng, window_s, burst
        self.task: asyncio.Task | None = None
        bus.on("bets_open", self._on_open)

    def _on_open(self, kind, data):
        self.task = asyncio.get_running_loop().create_task(self._spray(data))

    def _amount(self, style: str) -> str:
        r = self.rng
        return {"fixed": str(r.choice((10, 50, 100, 200, 500))), "pct": f"{r.choice((10, 25, 50))}%",
                "all": "all", "small": str(r.randint(1, 30))}[style]

    async def _spray(self, data):
        rng, w = self.rng, self.window_s * 0.8
        start = self.clock.now()
        span = 2.0 if self.burst else w                     # burst: everyone inside 2 seconds
        fav = rng.choice(("red", "blue"))
        plan: list[tuple[float, str, str]] = []
        for name, style in zip(self.names, self.styles):
            if not self.burst and rng.random() > 0.8:
                continue                                    # this viewer sits the match out
            side = fav if rng.random() < 0.6 else ("blue" if fav == "red" else "red")
            word = rng.choice((f"!bet {side}", f"!{side[0]}"))
            plan.append((rng.uniform(0, span), name, f"{word} {self._amount(style)}"))
            roll = rng.random()
            if roll < 0.10:
                plan.append((rng.uniform(0, w), name, f"!{rng.choice('rb')} {self._amount(style)}"))  # changes mind
            elif roll < 0.15:
                plan.append((rng.uniform(0, w), name, "!balance"))
            elif roll < 0.25:
                plan.append((rng.uniform(0, w), name, rng.choice(("PogChamp", "lol blue is cooked", "!bet purple 5"))))
        plan.sort()
        # at high speed-ups real sleeps are coarse, so use fewer, larger delivery steps
        buckets = max(1, min(40, int(w * self.clock.scale / 0.005)))
        step = w / buckets
        i = 0
        for k in range(1, buckets + 1):
            await self.clock.sleep(start + k * step - self.clock.now())   # anchored, so delays do not add up
            while i < len(plan) and plan[i][0] <= k * step:
                _, name, text = plan[i]
                self.inbox.put_nowait(ChatMessage(name, text))
                i += 1
        while i < len(plan):
            _, name, text = plan[i]
            self.inbox.put_nowait(ChatMessage(name, text))
            i += 1
