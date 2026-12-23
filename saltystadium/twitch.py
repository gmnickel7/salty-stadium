"""Twitch chat transport: EventSub WebSocket in, Helix Send Chat Message out.

Standard library only (a small RFC 6455 client is included). Nothing here runs
unless settings.gateway.twitch_enabled is true AND a secrets file exists; the
default is off, and switching it on is the owner's call.

Incoming: connect to EventSub, subscribe to channel.chat.message for the
channel within 10 seconds of the welcome, then hand each chat line to the
Gateway (which applies the allowlist, de-duplication and rate limits).
Keepalives are watched; silence past the keepalive window, a close frame or a
network error reconnects with exponential backoff. A session_reconnect is
followed by connecting to the given URL first and dropping the old socket
only after the new welcome, so no line is lost.

Outgoing: POST /helix/chat/messages as the bot account. A 401 refreshes the
token once and retries.

Secrets file (JSON, must not be readable by group or others):
  {"client_id": "...", "client_secret": "...", "access_token": "...",
   "refresh_token": "...", "bot_user_id": "...", "broadcaster_user_id": "..."}
client_secret is left out for a Public Twitch app (device sign-in, see twitch_auth.py).
Scopes for the bot token: user:read:chat user:write:chat user:bot moderator:read:chatters.
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import random
import re
import ssl
import stat
import struct
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Callable

from .gateway import ChatLine


class TwitchError(Exception):
    pass


# ---------------------------------------------------------------- minimal WebSocket client
class WebSocket:
    """Client side of RFC 6455: text frames, ping/pong, close. Enough for EventSub."""

    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        self.r, self.w = reader, writer
        self.closed = False

    @classmethod
    async def connect(cls, url: str, timeout: float = 10.0) -> "WebSocket":
        u = urllib.parse.urlsplit(url)
        secure = u.scheme == "wss"
        port = u.port or (443 if secure else 80)
        ctx = ssl.create_default_context() if secure else None
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(u.hostname, port, ssl=ctx, limit=1 << 20), timeout)
        key = base64.b64encode(os.urandom(16)).decode()
        path = (u.path or "/") + (f"?{u.query}" if u.query else "")
        writer.write((f"GET {path} HTTP/1.1\r\nHost: {u.hostname}\r\nUpgrade: websocket\r\n"
                      f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
        await writer.drain()
        head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout)
        if b" 101 " not in head.split(b"\r\n", 1)[0]:
            writer.close()
            raise TwitchError(f"websocket upgrade refused: {head[:80]!r}")
        return cls(reader, writer)

    async def _send(self, opcode: int, payload: bytes):
        mask = os.urandom(4)
        n = len(payload)
        hdr = bytes([0x80 | opcode])
        if n < 126:
            hdr += bytes([0x80 | n])
        elif n < 65536:
            hdr += bytes([0x80 | 126]) + struct.pack("!H", n)
        else:
            hdr += bytes([0x80 | 127]) + struct.pack("!Q", n)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        self.w.write(hdr + mask + masked)
        await self.w.drain()

    async def send_text(self, text: str):
        await self._send(0x1, text.encode())

    async def recv(self) -> str | None:
        """Next text message, or None when the connection closes. Answers pings itself."""
        buf, first_op = b"", None
        while True:
            b0, b1 = await self.r.readexactly(2)
            fin, op, n = b0 & 0x80, b0 & 0x0F, b1 & 0x7F
            if n == 126:
                n = struct.unpack("!H", await self.r.readexactly(2))[0]
            elif n == 127:
                n = struct.unpack("!Q", await self.r.readexactly(8))[0]
            if n > 1 << 22:
                raise TwitchError("frame too large")
            mask = await self.r.readexactly(4) if b1 & 0x80 else None
            data = await self.r.readexactly(n)
            if mask:
                data = bytes(b ^ mask[i & 3] for i, b in enumerate(data))
            if op == 0x9:                                   # ping
                await self._send(0xA, data)
                continue
            if op == 0xA:                                   # pong
                continue
            if op == 0x8:                                   # close
                self.close_code = struct.unpack("!H", data[:2])[0] if len(data) >= 2 else None
                await self.close()
                return None
            if op in (0x1, 0x2):
                first_op, buf = op, data
            elif op == 0x0:
                buf += data
            if fin and first_op is not None:
                return buf.decode("utf-8", "replace")

    async def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            await self._send(0x8, struct.pack("!H", 1000))
        except Exception:
            pass
        self.w.close()


# ---------------------------------------------------------------- secrets and Helix
def load_secrets(path: str) -> dict:
    st = os.stat(path)
    if os.name == "posix" and st.st_mode & (stat.S_IRWXG | stat.S_IRWXO):
        raise TwitchError(f"{path} is readable by other users; run: chmod 600 {path}")
    with open(path) as fh:
        s = json.load(fh)
    missing = [k for k in ("client_id", "access_token", "bot_user_id", "broadcaster_user_id") if not s.get(k)]
    if missing:
        raise TwitchError(f"secrets file is missing {missing}")
    return s


class Helix:
    """The three Twitch API calls the bot needs. `http` is injectable for tests."""

    def __init__(self, cfg, secrets: dict, secrets_path: str | None = None, http=None):
        self.cfg, self.s, self.path = cfg, secrets, secrets_path
        self.http = http or _urllib_http

    def _headers(self):
        return {"Client-Id": self.s["client_id"], "Authorization": f"Bearer {self.s['access_token']}",
                "Content-Type": "application/json"}

    async def _call(self, method: str, path: str, body: dict | None = None, retry: bool = True):
        url = self.cfg.helix_url.rstrip("/") + path
        status, data = await asyncio.to_thread(self.http, method, url, self._headers(),
                                               json.dumps(body).encode() if body is not None else None)
        if status == 401 and retry and self.s.get("refresh_token"):
            await self.refresh()
            return await self._call(method, path, body, retry=False)
        return status, data

    async def refresh(self):
        body = {"grant_type": "refresh_token", "refresh_token": self.s["refresh_token"],
                "client_id": self.s["client_id"]}
        if self.s.get("client_secret"):                     # confidential app; a public app has none
            body["client_secret"] = self.s["client_secret"]
        form = urllib.parse.urlencode(body).encode()
        status, data = await asyncio.to_thread(
            self.http, "POST", self.cfg.token_url, {"Content-Type": "application/x-www-form-urlencoded"}, form)
        if status != 200 or "access_token" not in data:
            raise TwitchError(f"token refresh failed ({status})")
        self.s["access_token"] = data["access_token"]
        self.s["refresh_token"] = data.get("refresh_token", self.s["refresh_token"])
        if self.path:                                       # keep the new token, owner-only file
            tmp = self.path + ".tmp"
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w") as fh:
                json.dump(self.s, fh)
            os.replace(tmp, self.path)

    async def subscribe_chat(self, session_id: str):
        status, data = await self._call("POST", "/eventsub/subscriptions", {
            "type": "channel.chat.message", "version": "1",
            "condition": {"broadcaster_user_id": self.s["broadcaster_user_id"], "user_id": self.s["bot_user_id"]},
            "transport": {"method": "websocket", "session_id": session_id}})
        if status != 202:
            raise TwitchError(f"chat subscription refused ({status}): {str(data)[:200]}")

    async def send_message(self, text: str) -> tuple[bool, str]:
        status, data = await self._call("POST", "/chat/messages", {
            "broadcaster_id": self.s["broadcaster_user_id"], "sender_id": self.s["bot_user_id"], "message": text})
        if status != 200:
            return False, f"http {status}"
        item = (data.get("data") or [{}])[0]
        drop = item.get("drop_reason") or {}
        return bool(item.get("is_sent")), drop.get("code", "")

    async def chatters(self, limit: int = 20_000) -> list[tuple[str, str]]:
        """Everyone connected to the channel's chat as (login, user_id). Needs the bot's
        moderator:read:chatters scope and moderator status. The list lags by a few minutes."""
        out, after = [], ""
        while len(out) < limit:
            q = (f"/chat/chatters?broadcaster_id={self.s['broadcaster_user_id']}"
                 f"&moderator_id={self.s['bot_user_id']}&first=1000" + (f"&after={after}" if after else ""))
            status, data = await self._call("GET", q)
            if status != 200:
                raise TwitchError(f"chatter list refused ({status})")
            out += [(c.get("user_login", ""), str(c.get("user_id", ""))) for c in data.get("data", [])]
            after = (data.get("pagination") or {}).get("cursor", "")
            if not after:
                break
        return out

    async def users(self, ids: list[str]) -> list[dict]:
        """User lookup (created_at is what the verified-viewer rule needs). Up to 100 ids per call."""
        q = "&".join(f"id={urllib.parse.quote(i)}" for i in ids[:100])
        status, data = await self._call("GET", f"/users?{q}")
        return data.get("data", []) if status == 200 else []


def _urllib_http(method: str, url: str, headers: dict, body: bytes | None):
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            raw = resp.read()
            return resp.status, json.loads(raw) if raw else {}
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            return e.code, json.loads(raw)
        except ValueError:
            return e.code, {"raw": raw[:200].decode("utf-8", "replace")}


# ---------------------------------------------------------------- transport
class TwitchTransport:
    """Reads chat into a Gateway and posts the bot's messages. Run with `await transport.run(gateway)`."""

    def __init__(self, cfg, helix: Helix, on_event: Callable[[str, dict], None] | None = None):
        self.cfg, self.helix = cfg, helix
        self.on_event = on_event or (lambda kind, data: None)
        self.connected = False
        self.down_since: float | None = time.time()
        self.session_id = ""
        self.reconnects = 0
        self.retry_last = False         # the last post failed in a way a second try can fix
        self._stop = asyncio.Event()

    async def post(self, text: str) -> bool:
        try:
            ok, reason = await self.helix.send_message(text)
            self.retry_last = not ok and (reason == "http 429" or reason.startswith("http 5"))
        except Exception as exc:        # no answer: if it did arrive, Twitch drops the repeat as a duplicate
            ok, reason, self.retry_last = False, repr(exc), True
        if not ok:
            self.on_event("chat_send_failed", {"reason": reason})
        return ok

    def stop(self):
        self._stop.set()

    def _set_connected(self, up: bool):
        if up and not self.connected:
            self.down_since = None
            self.on_event("chat_connected", {})
        elif not up and self.connected:
            self.down_since = time.time()
            self.on_event("chat_disconnected", {})
        self.connected = up

    async def run(self, gateway):
        delay = 1.0
        while not self._stop.is_set():
            began = time.monotonic()
            try:
                await self._session(gateway)
                delay = 1.0
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if time.monotonic() - began > 60:       # it had been working: start again from a short wait
                    delay = 1.0
                self._set_connected(False)
                self.on_event("chat_error", {"error": repr(exc)[:200]})
                self.reconnects += 1
                await asyncio.sleep(delay * (0.5 + random.random()))
                delay = min(delay * 2, self.cfg.reconnect_max_s)

    async def poll_presence(self, gateway):
        """Give viewers who join without typing their starting credits (see Gateway.present)."""
        every = getattr(self.cfg, "presence_poll_s", 0)
        while every and not self._stop.is_set():
            try:
                gateway.present(await self.helix.chatters())
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.on_event("presence_error", {"error": repr(exc)[:200]})
            await asyncio.sleep(every)

    async def _open(self, url: str) -> tuple[WebSocket, float]:
        ws = await WebSocket.connect(url)
        try:
            welcome = json.loads(await asyncio.wait_for(ws.recv(), 10) or "{}")
            if welcome.get("metadata", {}).get("message_type") != "session_welcome":
                raise TwitchError("no welcome")
        except BaseException:
            await ws.close()
            raise
        sess = welcome["payload"]["session"]
        self.session_id = sess["id"]
        return ws, float(sess.get("keepalive_timeout_seconds") or 30)

    async def _session(self, gateway):
        """One logical session: connect, subscribe, read. Follows Twitch's reconnect hand-over in place."""
        ws, keepalive = await self._open(self.cfg.eventsub_url)
        try:
            await self.helix.subscribe_chat(self.session_id)
            self._set_connected(True)
            while not self._stop.is_set():
                raw = await asyncio.wait_for(ws.recv(), keepalive + 5)
                if raw is None:
                    raise TwitchError(f"closed by server ({getattr(ws, 'close_code', None)})")
                msg = json.loads(raw)
                kind = msg.get("metadata", {}).get("message_type")
                if kind == "notification":
                    self._notification(gateway, msg)
                elif kind == "session_reconnect":
                    # Open the new socket first and drop the old one only after its welcome,
                    # so no line is lost. Subscriptions carry over; no resubscribe.
                    self.on_event("chat_reconnect", {})
                    new, keepalive = await self._open(msg["payload"]["session"]["reconnect_url"])
                    old, ws = ws, new
                    await old.close()
                elif kind == "revocation":
                    self.on_event("chat_revoked", {"status": msg["payload"]["subscription"].get("status")})
                    raise TwitchError("chat subscription revoked")
        finally:
            await ws.close()

    def _notification(self, gateway, msg: dict):
        if msg["metadata"].get("subscription_type") != "channel.chat.message":
            return
        ev = msg["payload"]["event"]
        badges = {b.get("set_id") for b in (ev.get("badges") or []) if isinstance(b, dict)}
        gateway.offer(ChatLine(
            user=ev.get("chatter_user_login", ""), text=(ev.get("message") or {}).get("text", ""),
            user_id=str(ev.get("chatter_user_id", "")), display=ev.get("chatter_user_name", ""),
            msg_id=ev.get("message_id") or msg["metadata"].get("message_id", ""), source="twitch",
            at=time.time(), trusted=bool(badges & TRUSTED_BADGES),
            emotes=fragment_emotes(ev.get("message") or {})), feed="eventsub")


class IrcReader:
    """Second, read-only chat feed: Twitch IRC over websocket as an anonymous viewer (no token).
    Every PRIVMSG goes to Gateway.offer with Twitch's message id (the IRC "id" tag, the same id
    EventSub gives), so a line both feeds deliver counts once, and a line one feed misses still counts."""

    URL = "wss://irc-ws.chat.twitch.tv:443"

    def __init__(self, channel: str, on_event: Callable[[str, dict], None] | None = None):
        self.channel = channel.lower().lstrip("#")
        self.on_event = on_event or (lambda kind, data: None)
        self.connected = False
        self.reconnects = 0
        self._stop = asyncio.Event()

    def stop(self):
        self._stop.set()

    async def run(self, gateway):
        delay = 1.0
        while not self._stop.is_set():
            began = time.monotonic()
            try:
                await self._session(gateway)
                delay = 1.0
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if time.monotonic() - began > 60:
                    delay = 1.0
                self.on_event("irc_error", {"error": repr(exc)[:200]})
            if self.connected:
                self.connected = False
                self.on_event("irc_disconnected", {})
            self.reconnects += 1
            await asyncio.sleep(delay * (0.5 + random.random()))
            delay = min(delay * 2, 60.0)

    async def _session(self, gateway):
        ws = await WebSocket.connect(self.URL)
        try:
            await ws.send_text("CAP REQ :twitch.tv/tags twitch.tv/commands")
            await ws.send_text("PASS SCHMOOPIIE")
            await ws.send_text(f"NICK justinfan{random.randint(10000, 99999)}")
            await ws.send_text(f"JOIN #{self.channel}")
            while not self._stop.is_set():
                raw = await asyncio.wait_for(ws.recv(), 400)     # Twitch PINGs about every 5 minutes
                if raw is None:
                    raise TwitchError("irc closed")
                for ln in raw.split("\r\n"):
                    if not ln:
                        continue
                    if ln.startswith("PING"):
                        await ws.send_text("PONG" + ln[4:])
                        continue
                    line = parse_irc(ln)
                    if line is None:
                        if " JOIN #" in ln and not self.connected:
                            self.connected = True
                            self.on_event("irc_connected", {})
                        elif " RECONNECT" in ln.split(" :", 1)[0] + " ":
                            raise TwitchError("irc asked to reconnect")
                        continue
                    if not self.connected:
                        self.connected = True
                        self.on_event("irc_connected", {})
                    gateway.offer(line, feed="irc")
        finally:
            await ws.close()


_EMOTE_ID = re.compile(r"[A-Za-z0-9_]{1,80}")


def _add_emote(out: dict, word: str, emote_id: str):
    if word and len(word) <= 60 and not any(c.isspace() for c in word) and _EMOTE_ID.fullmatch(emote_id):
        out[word] = emote_id


def fragment_emotes(message: dict) -> dict[str, str]:
    """Twitch emotes in an EventSub chat message, as word -> emote id."""
    out: dict[str, str] = {}
    for f in message.get("fragments") or []:
        if isinstance(f, dict) and f.get("type") == "emote":
            _add_emote(out, str(f.get("text") or "").strip(), str((f.get("emote") or {}).get("id") or ""))
    return out


def tag_emotes(tag: str, text: str) -> dict[str, str]:
    """The same from the IRC "emotes" tag: "425618:0-2,8-10/25:4-8" (character positions in the text)."""
    out: dict[str, str] = {}
    for part in tag.split("/"):
        emote_id, _, spots = part.partition(":")
        start, _, end = spots.split(",", 1)[0].partition("-")
        if start.isdecimal() and end.isdecimal():
            _add_emote(out, text[int(start):int(end) + 1], emote_id)
    return out


def _unescape_tag(v: str) -> str:
    out, i = [], 0
    while i < len(v):
        ch = v[i]
        if ch == "\\" and i + 1 < len(v):
            out.append({"s": " ", ":": ";", "\\": "\\", "r": "\r", "n": "\n"}.get(v[i + 1], v[i + 1]))
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def parse_irc(raw: str) -> "ChatLine | None":
    """A ChatLine from one tagged IRC PRIVMSG line, else None."""
    if not raw.startswith("@"):
        return None
    tags_part, _, rest = raw[1:].partition(" ")
    if not rest.startswith(":"):
        return None
    prefix, _, rest = rest[1:].partition(" ")
    cmd, _, rest = rest.partition(" ")
    if cmd != "PRIVMSG":
        return None
    _chan, _, text = rest.partition(" :")
    tags = {}
    for kv in tags_part.split(";"):
        k, _, v = kv.partition("=")
        tags[k] = _unescape_tag(v)
    if text.startswith("\x01ACTION ") and text.endswith("\x01"):
        text = text[8:-1]
    badges = {b.split("/", 1)[0] for b in tags.get("badges", "").split(",") if b}
    login = prefix.split("!", 1)[0]
    return ChatLine(user=login, text=text, user_id=tags.get("user-id", ""),
                    display=tags.get("display-name", "") or login, msg_id=tags.get("id", ""),
                    source="twitch", at=time.time(), trusted=bool(badges & TRUSTED_BADGES),
                    emotes=tag_emotes(tags.get("emotes", ""), text))


# Channel staff: their lines are never auto-banned (a mod pasting a clip link must not lose mod).
TRUSTED_BADGES = {"broadcaster", "moderator", "lead_moderator", "vip"}


def build_transport(settings, on_event=None) -> TwitchTransport:
    """The only way the rest of the code gets a Twitch connection. Refuses unless switched on."""
    g = settings.gateway
    if not g.twitch_enabled:
        raise TwitchError("Twitch is switched off (gateway.twitch_enabled = false)")
    if settings.mode == "simulation":
        raise TwitchError("simulation mode never connects to Twitch")
    secrets = load_secrets(g.secrets_path)
    return TwitchTransport(g, Helix(g, secrets, g.secrets_path), on_event)
