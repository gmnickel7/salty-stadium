"""Chat gateway: every chat line, from any source, passes through here.

  source (Twitch, local test panel, simulated viewers)
      -> Gateway.offer(line)
         -> InputGuard: allowlist (private mode), duplicate ids, length cap,
            per-user rate limit
         -> BoundedInbox (drops the oldest line when full)
      -> Director.pump_chat

Outgoing text goes through Gateway.send, which strips anything that could be
read as a Twitch command and caps the length, then either posts through the
transport or (private mode without posting) keeps it local.

The limits follow the rewards and security design: commands capped at 100
characters, 5 commands per user per 10 seconds, message ids remembered for
10 minutes, inbox bounded with oldest-first dropping, and admin rights checked
by Twitch user id, never by name.
"""
from __future__ import annotations

import asyncio
import json
import os
import time
import unicodedata
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Callable, Protocol

from .chat import ChatMessage
from .moderation import AutoModerator


@dataclass
class ChatLine(ChatMessage):
    """A chat line with identity. `user` stays the login so the rest of the code keeps working;
    `user_id` is the permanent Twitch id (empty for local and simulated lines)."""
    user_id: str = ""
    display: str = ""
    msg_id: str = ""
    source: str = "local"           # twitch | panel | sim | local
    at: float = 0.0
    trusted: bool = False           # Twitch broadcaster, moderator or VIP badge: never auto-banned
    emotes: dict[str, str] = field(default_factory=dict)   # Twitch emotes in this line: word -> emote id

    @property
    def key(self) -> str:
        """What rate limits and the allowlist key on: the permanent id when there is one."""
        return f"id:{self.user_id}" if self.user_id else f"name:{self.user.lower()}"


class Transport(Protocol):
    async def post(self, text: str) -> bool: ...


# ---------------------------------------------------------------- inbox
class BoundedInbox(asyncio.Queue):
    """An asyncio.Queue that never blocks a producer: when full it drops the oldest line."""

    def __init__(self, maxsize: int = 20_000):
        super().__init__(maxsize)
        self.dropped = 0

    def put_nowait(self, item):
        if self.full():
            try:
                self.get_nowait()
                self.dropped += 1
            except asyncio.QueueEmpty:
                pass
        super().put_nowait(item)


# ---------------------------------------------------------------- guard
_STRIP = {"Cc", "Cf", "Co", "Cs", "Cn"}          # control, format (zero-width), private use, unassigned


def clean_text(text: str) -> str:
    """Remove control and invisible characters and collapse whitespace."""
    from .commands import normalize       # one rule for every command (bets, !move, owner commands)
    return normalize(text)


class InputGuard:
    """Decides whether a line reaches the director. O(1) per line; memory bounded."""

    REASONS = ("ok", "not_command", "too_long", "rate", "duplicate", "not_allowed", "empty")

    def __init__(self, cfg, private: bool, now: Callable[[], float] = time.monotonic):
        self.cfg, self.private, self.now = cfg, private, now
        self.allow = _Allowlist(cfg.allowlist) if private else None
        self.admins = set(str(x) for x in cfg.admin_ids)
        self._recent: dict[str, deque] = {}
        self._seen: OrderedDict[str, float] = OrderedDict()
        self._last_sweep = now()
        self.counts = {r: 0 for r in self.REASONS}

    def check(self, line: ChatLine) -> str:
        r = self._check(line)
        self.counts[r] += 1
        return r

    def _check(self, line: ChatLine) -> str:
        c, t = self.cfg, self.now()
        if self.allow is not None and line.source != "panel" and not self.allow.ok(line):
            return "not_allowed"
        if line.msg_id:
            if line.msg_id in self._seen:
                return "duplicate"
            self._seen[line.msg_id] = t
            while self._seen and (len(self._seen) > c.dedupe_max
                                  or t - next(iter(self._seen.values())) > c.dedupe_window_s):
                self._seen.popitem(last=False)
        text = line.text
        if not text or text[0] != "!":
            return "not_command" if c.commands_only else ("empty" if not text else "ok")
        if len(text) > c.max_command_len:
            return "too_long"
        line.text = clean_text(text)
        if len(line.text) < 2:
            return "empty"
        q = self._recent.get(line.key)
        if q is None:
            q = self._recent[line.key] = deque()
        while q and t - q[0] >= c.user_window_s:
            q.popleft()
        if len(q) >= c.user_limit:
            return "rate"
        q.append(t)
        if t - self._last_sweep > c.user_window_s * 6:
            self._sweep(t)
        return "ok"

    def _sweep(self, t: float):
        w = self.cfg.user_window_s
        for k in [k for k, q in self._recent.items() if not q or t - q[-1] >= w]:
            del self._recent[k]
        self._last_sweep = t

    def is_admin(self, line: ChatLine) -> bool:
        """Admin commands (!freeze, !reverse) are honoured only for Twitch user ids on the list."""
        return bool(line.user_id) and line.user_id in self.admins


class _Allowlist:
    """Entries are Twitch user ids ("id:123"), logins ("alice") or login prefixes ("viewer*")."""

    def __init__(self, entries):
        self.ids, self.names, self.prefixes = set(), set(), []
        for e in entries:
            e = str(e).strip().lower()
            if e.startswith("id:"):
                self.ids.add(e[3:])
            elif e.endswith("*"):
                self.prefixes.append(e[:-1])
            elif e:
                self.names.add(e)

    def ok(self, line: ChatLine) -> bool:
        if line.user_id and line.user_id in self.ids:
            return True
        if line.source == "twitch" and self.ids:
            return False                       # on Twitch, ids win: a name match alone is not enough
        name = line.user.lower()
        return name in self.names or any(name.startswith(p) for p in self.prefixes)


# ---------------------------------------------------------------- outgoing
def safe_outgoing(text: str, max_len: int = 480) -> str:
    """Bot text is built from fixed templates, but guard anyway: one line, no leading command char."""
    # no-break spaces (U+00A0) are kept: the chat-art call to bet uses them to stay on one row
    text = "\u00a0".join(clean_text(part) for part in text.split("\u00a0"))
    while text[:1] in ("/", "."):
        text = text[1:].lstrip()
    if len(text) > max_len:
        text = text[: max_len - 1] + "…"
    return text


class LocalTransport:
    """Keeps bot messages on this machine (simulation and private mode)."""

    def __init__(self, echo: bool = False, keep: int = 200):
        self.sent: deque[str] = deque(maxlen=keep)
        self.echo = echo
        self.connected = True

    async def post(self, text: str) -> bool:
        self.sent.append(text)
        if self.echo:
            try:
                print(f"  [bot] {text}", flush=True)
            except UnicodeEncodeError:   # chat art on a cp1252 console
                print(f"  [bot] {text!a}", flush=True)
        return True


# ---------------------------------------------------------------- gateway
class Gateway:
    """Implements the ChatGateway interface the director expects (`inbox` and `send`)."""

    def __init__(self, settings, transport=None, post: bool | None = None,
                 now: Callable[[], float] = time.monotonic):
        g = settings.gateway
        self.cfg = g
        self.private = settings.mode != "live"
        self.guard = InputGuard(g, self.private, now)
        self.inbox = BoundedInbox(g.inbox_max)
        self.transport = transport or LocalTransport()
        # Links, stream-growth ads and ASCII art are dropped and their senders banned on Twitch.
        self.automod = AutoModerator(self.transport, g.admin_ids)
        # In private mode bot messages stay local unless posting was switched on on purpose.
        self.post_enabled = (not self.private or g.private_post) if post is None else post
        self.local_log: deque[str] = deque(maxlen=200)
        self.max_len = settings.chat.max_message_len
        self.listeners: list[Callable[[ChatLine, str], None]] = []
        # Called with (login, user_id) for every viewer seen in chat or in the chatter list, so a
        # newcomer gets starting credits before their first bet. Must be cheap and idempotent.
        self.arrivals: list[Callable[[str, str], None]] = []
        # Called with the whole chatter list [(login, user_id)] at every presence poll (bot left out).
        self.presence: list[Callable[[list[tuple[str, str]]], None]] = []
        self.sent_count = self.post_failures = 0
        # The bot's own account (logins and Twitch ids, lower case): never a viewer, never gets credits.
        self.ignored: set[str] = set()
        # Chat comes in from two Twitch feeds at once (EventSub and read-only IRC), so a line one
        # feed misses still counts. The same Twitch message id from the second feed is dropped here,
        # before anything else sees it (spam check, owner commands, bets).
        self._ids: OrderedDict[str, str] = OrderedDict()     # message id -> feed that brought it first
        self.feed_counts: dict[str, int] = {}
        self.log_path: str | None = None                   # live: one JSON line per incoming chat line
        self.log_max_bytes = 50_000_000                    # then it moves to <name>.1 (one old file is kept)
        self._log_lines: list[str] = []
        self._log_at = 0.0

    def is_echo(self, line) -> bool:
        """True when a line from the bot's own account is one of the bot's own recent messages coming back
        (the bot chats as the channel account, so the channel owner typing by hand looks the same otherwise)."""
        text = (getattr(line, "text", "") or "").strip()
        return any(text == sent.strip() for sent in self.local_log)

    def _is_ignored(self, login: str, user_id: str = "") -> bool:
        return bool(self.ignored) and ((login or "").lower() in self.ignored or (user_id or "") in self.ignored)

    # incoming
    def offer(self, line: ChatMessage, feed: str = "") -> str:
        if not isinstance(line, ChatLine):
            line = ChatLine(line.user, line.text, source="local")
        if feed:
            self.feed_counts[feed] = self.feed_counts.get(feed, 0) + 1
        if line.msg_id:
            if line.msg_id in self._ids:
                self.guard.counts["duplicate"] += 1
                self._log(line, feed, "dup_of_" + (self._ids[line.msg_id] or "?"))
                return "duplicate"
            self._ids[line.msg_id] = feed
            while len(self._ids) > 50_000:      # one feed may trail the other by a whole busy bet window
                self._ids.popitem(last=False)
        verdict = self._offer(line)
        self._log(line, feed, verdict)
        return verdict

    def _log(self, line, feed: str, verdict: str):
        if not self.log_path:
            return
        self._log_lines.append(json.dumps({"t": round(time.time(), 3), "feed": feed, "id": line.msg_id,
                                           "user": line.user, "uid": line.user_id, "text": (line.text or "")[:120],
                                           "verdict": verdict}, ensure_ascii=False) + "\n")
        if time.monotonic() - self._log_at >= 1.0:
            self.flush_log()

    def flush_log(self):
        """Write the chat log at most once a second: opening the file for every line is too slow in a crowd.
        Also called every 2 s by status(), so the last lines of a burst never wait long."""
        lines, self._log_lines = self._log_lines, []
        self._log_at = time.monotonic()
        if not lines or not self.log_path:
            return
        try:
            if os.path.exists(self.log_path) and os.path.getsize(self.log_path) > self.log_max_bytes:
                os.replace(self.log_path, self.log_path + ".1")
        except OSError:
            pass                                           # open in another program: rotate later
        try:
            with open(self.log_path, "a", encoding="utf-8", errors="replace") as f:
                f.writelines(lines)
        except OSError:
            pass

    def _offer(self, line: ChatLine) -> str:
        if self.automod.check(line):
            for fn in self.listeners:
                fn(line, "spam")
            return "spam"
        if self._is_ignored(line.user, line.user_id):
            for fn in self.listeners:
                fn(line, "self")
            return "self"
        verdict = self.guard.check(line)
        if verdict == "ok":
            self.inbox.put_nowait(line)
        if verdict not in ("not_allowed", "duplicate") and line.user:
            self._arrive(line.user, line.user_id)
        for fn in self.listeners:
            fn(line, verdict)
        return verdict

    def present(self, viewers: list[tuple[str, str]]):
        """Viewers in chat who may never have typed: (login, user_id) pairs from the chatter list."""
        viewers = [(login, uid) for login, uid in viewers if not self._is_ignored(login, uid)]
        for fn in self.presence:
            fn(viewers)
        for login, uid in viewers:
            if self.guard.allow is None or self.guard.allow.ok(ChatLine(login, "", user_id=uid, source="twitch")):
                self._arrive(login, uid)

    def _arrive(self, login: str, user_id: str):
        for fn in self.arrivals:
            fn(login, user_id)

    def feed(self, source: str = "sim") -> "_Feed":
        """Something with put_nowait() that routes through the guard (for SimViewers)."""
        return _Feed(self, source)

    # outgoing
    async def send(self, text: str) -> bool:
        """Post one line. False only when it was not sent and trying again could help."""
        text = safe_outgoing(text, self.max_len)
        if not text:
            return True
        self.local_log.append(text)
        if not self.post_enabled:
            return True
        ok = await self.transport.post(text)
        self.sent_count += 1
        if not ok:
            self.post_failures += 1
        return ok or not getattr(self.transport, "retry_last", False)

    def status(self) -> dict:
        self.flush_log()
        tr = self.transport
        return {"transport": type(tr).__name__, "connected": bool(getattr(tr, "connected", True)),
                "down_since": getattr(tr, "down_since", None), "private": self.private,
                "posting": self.post_enabled, "queued": self.inbox.qsize(), "inbox_dropped": self.inbox.dropped,
                "sent": self.sent_count, "post_failures": self.post_failures, "guard": dict(self.guard.counts),
                "feeds": dict(self.feed_counts), "irc_connected": bool(getattr(self, "irc", None) and self.irc.connected),
                "automod": self.automod.status()}


class _Feed:
    def __init__(self, gw: Gateway, source: str):
        self.gw, self.source = gw, source

    def put_nowait(self, msg: ChatMessage):
        self.gw.offer(ChatLine(msg.user, msg.text, source=self.source))
