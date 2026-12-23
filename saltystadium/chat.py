"""Chat gateway interface, outgoing rate limiting and reply batching.

The live Twitch gateway (phase 6) implements ChatGateway. Simulation uses
LocalChat, which collects sent lines instead of posting them anywhere.
"""
from __future__ import annotations

import asyncio
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Protocol


@dataclass
class ChatMessage:
    user: str
    text: str


class ChatGateway(Protocol):
    inbox: asyncio.Queue            # incoming ChatMessage objects

    async def send(self, text: str) -> bool | None: ...   # False: not sent, worth another try


class RateLimiter:
    """Sliding window: at most `limit` sends per `window` seconds."""

    def __init__(self, limit: int, window: float, now=time.monotonic):
        self.limit, self.window, self.now = limit, window, now
        self.sent: deque[float] = deque()

    def try_acquire(self) -> bool:
        t = self.now()
        while self.sent and t - self.sent[0] >= self.window:
            self.sent.popleft()
        if len(self.sent) >= self.limit:
            return False
        self.sent.append(t)
        return True


class LocalChat:
    """Chat that never leaves this machine. Used in simulation and private modes."""

    def __init__(self, echo: bool = False):
        self.inbox: asyncio.Queue = asyncio.Queue()
        self.sent: list[str] = []
        self.echo = echo

    async def send(self, text: str):
        self.sent.append(text)
        if self.echo:
            try:
                print(f"  [bot] {text}", flush=True)
            except UnicodeEncodeError:   # chat art on a cp1252 console
                print(f"  [bot] {text!a}", flush=True)


class Outbox:
    """Everything the bot says goes through here, within Twitch's send limit.

    Order of importance: announcements (bets open/locked, results), then crowd lines (all-ins, pity),
    then replies to !balance / !bal. In a big crowd the less important ones are merged, and they can
    never push an announcement out or use up the whole send limit.
    """
    REPLY_SHARE = 0.4               # replies may use at most this part of the send limit
    MAX_AGE_S = 60.0                # an unsent line older than this is dropped instead of posted late
    COUNTDOWN_AGE_S = 5.0           # ... "10 seconds left to bet!" goes stale much sooner
    TRIES = 4                       # attempts per announcement when Twitch is failing or throttling

    def __init__(self, gateway: ChatGateway, settings, clock_scale: float = 1.0):
        c = settings.chat
        self.gw, self.max_len = gateway, c.max_message_len
        self.batch_s = c.balance_batch_s * clock_scale
        self.scale = clock_scale or 1.0
        window = c.send_window_s * self.scale
        # a little under the limit: Twitch's window and ours never line up exactly
        self.limiter = RateLimiter(max(1, c.send_limit - c.send_limit // 20), window)
        self.reply_limiter = RateLimiter(max(1, int(c.send_limit * self.REPLY_SHARE)), window)
        self.replies: dict[str, tuple[str, float]] = {}      # viewer -> (text, asked at)
        self.queue: deque[tuple[str, float, int]] = deque(maxlen=50)   # (text, said at, failed tries)
        self.crowds: dict[str, list[tuple[str, int, str]]] = {}
        self._merge: dict[str, Callable] = {}
        self._every: dict[str, float] = {}       # crowd kinds said at most once per this many seconds
        self._crowd_said: dict[str, float] = {}
        self.dropped = 0
        self._task: asyncio.Task | None = None

    def say(self, text: str):
        if len(self.queue) == self.queue.maxlen:
            self.dropped += 1
        self.queue.append((text, time.monotonic(), 0))

    def crowd(self, kind: str, who: str, credits: int, text: str, merge: Callable, every_s: float = 0):
        """A line many viewers can cause at once. Up to 3 per batch are said as written; more become
        one line: merge([(who, credits, text), ...]), biggest first. With every_s, this kind is always
        merged and gets at most one line per every_s seconds; later ones wait for the next line."""
        self._every[kind] = every_s
        self.crowds.setdefault(kind, []).append((who, credits, text))
        self._merge[kind] = merge

    def forget(self, kind: str):
        """Drop crowd lines of this kind that were not said yet (they are out of date)."""
        self.crowds.pop(kind, None)

    def reply(self, user: str, text: str):
        old = self.replies.get(user)         # a newer answer replaces an older one, and keeps its place
        self.replies[user] = (text, old[1] if old else time.monotonic())

    def start(self):
        self._task = asyncio.get_running_loop().create_task(self._run())

    async def stop(self):
        if self._task:
            self._task.cancel()
        await self.drain()

    async def drain(self):
        await self._pump()

    def _next_replies(self) -> str:
        """One line of merged replies, oldest first."""
        now, cur = time.monotonic(), ""
        for user in list(self.replies):
            text, asked = self.replies[user]
            if now - asked > self.MAX_AGE_S * self.scale:
                del self.replies[user]
                self.dropped += 1
                continue
            part = f"@{user} {text}"
            if cur and len(cur) + 3 + len(part) > self.max_len:
                break
            cur = f"{cur} · {part}" if cur else part
            del self.replies[user]
        return cur

    def _stale(self, text: str, said: float) -> bool:
        limit = self.COUNTDOWN_AGE_S if text.endswith("seconds left to bet!") else self.MAX_AGE_S
        return time.monotonic() - said > limit * self.scale

    async def _pump(self):
        crowds, self.crowds = self.crowds, {}
        for kind, items in crowds.items():
            every, now = self._every.get(kind, 0) * self.scale, time.monotonic()
            if every:
                if now - self._crowd_said.get(kind, -1e9) < every:
                    self.crowds[kind] = items                # too soon: wait for the next line
                    continue
                self._crowd_said[kind] = now
            if len(items) <= 3 and not every:
                lines = [t for _, _, t in items]
            else:
                lines = [self._merge[kind](sorted(items, key=lambda x: -x[1]))]
            for ln in lines:
                self.say(ln)
        while self.queue:
            text, said, tries = self.queue[0]
            if self._stale(text, said):
                self.queue.popleft()
                self.dropped += 1
                continue
            if not self.limiter.try_acquire():
                return
            self.queue.popleft()
            ok = await self.gw.send(text)
            if ok is False and tries + 1 < self.TRIES:       # Twitch had a hiccup: same line again next time
                if len(self.queue) < self.queue.maxlen:
                    self.queue.appendleft((text, said, tries + 1))
                return
        while self.replies and self.reply_limiter.try_acquire():
            line = self._next_replies()
            if not line or not self.limiter.try_acquire():
                return
            await self.gw.send(line)
            if self.queue:                                   # an announcement came in: it goes first
                return await self._pump()

    async def _run(self):
        while True:
            await asyncio.sleep(max(self.batch_s, 0.001))
            try:
                await self._pump()
            except Exception as exc:         # one bad line must not silence the bot for good
                print(f"chat send loop: {exc!r}", flush=True)
