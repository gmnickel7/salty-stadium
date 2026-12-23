"""Stream overlay: a localhost web server that OBS loads as a browser source.

  GET /            overlay page (1920x1080, transparent; add ?preview to see it on a dark backdrop)
  GET /events      server-sent events: the full overlay state, pushed when it changes
  GET /state       the same state once, as JSON
  GET /panel       private-mode test chat: type as any viewer, see the bot's replies
  POST /panel/say  {"user": "...", "text": "..."} (needs header X-Salty: 1)
  GET /panel/feed  recent panel lines and bot messages

The server binds to 127.0.0.1 only and checks the Host header, so it cannot be
reached from the network or through DNS rebinding. Viewer names are set with
textContent in the page, never as HTML. The page fills in the countdown from a
deadline, so the server pushes only when something changes (a few times a
second at most while bets are open).
"""
from __future__ import annotations

import asyncio
import ipaddress
import json
import random
import re
import time
from collections import deque
from pathlib import Path

from .events import EventBus
from .gateway import ChatLine

STATIC = Path(__file__).resolve().parent / "web"
MUSIC = Path(__file__).resolve().parent.parent / "data" / "music.json"   # Stadium 2 music id -> track name
MODELS = Path(__file__).resolve().parent.parent / "data" / "models"   # <fighter key>.png, transparent cut-outs
_KEY = re.compile(r"^/model/([a-z0-9_]{1,40})\.png$")
MASCOTS = Path(__file__).resolve().parent.parent / "data" / "mascots"   # <dex>.webp idle loops (chars.idle --mascots)
BACKGROUNDS = STATIC / "bg"   # stadium pictures behind the between-fights screens
_BG = re.compile(r"^/bg/([a-z_]{1,20})\.jpg$")
_MASCOT = re.compile(r"^/mascot/([0-9]{3})\.webp$")
VOICES = Path(__file__).resolve().parent.parent / "data" / "voices" / "names"   # <fighter key>.wav, versus.wav
NOTICE = Path(__file__).resolve().parent.parent / "runs" / "restart_notice.json"
VICTORY = Path(__file__).resolve().parent.parent / "runs" / "victory"   # <fighter key>.wav: local only
_VMUSIC = re.compile(r"^/victory_music/([a-z0-9_]{1,40})\.wav$")
_VOICE = re.compile(r"^/voice/([a-z0-9_]{1,40})\.wav$")
_NAME = re.compile(r"^[a-z0-9_]{1,25}$")


class OverlayState:
    """Folds director events into one small JSON-able state."""

    def __init__(self, bus: EventBus, svc=None, clock_scale: float = 1.0, ticker_size: int = 12,
                 victory_s: float = 15.0):
        self.svc, self.scale = svc, clock_scale or 1.0
        self._top_at = 0.0                  # when the top credits list was last worked out
        self.victory_s = victory_s      # the victory screen covers the game this long after a fight
        self.chat: deque = deque(maxlen=40)  # recent chat lines; the overlay shows as many as fit its box
        self.ticker: deque = deque(maxlen=ticker_size)
        self.log: deque = deque(maxlen=4)
        self.version = 0
        self.build = f"{time.time():.3f}"   # a new run: pages from the old one reload themselves
        self._notice = (None, None)          # (mtime, parsed) of runs/restart_notice.json
        self.s: dict = {"phase": "idle", "match": None, "red": None, "blue": None, "deadline": None,
                        "pools": {}, "turn": 0, "hp": {"red": 100.0, "blue": 100.0}, "hp_now": None, "result": None,
                        "winners": [], "moves": [], "shares": {}, "top": [], "betting": True, "stats": {}, "victory": None, "double": None}
        self.s["winners"] = self._biggest_winners(self._last_settled())   # a restart keeps the last fight's winners
        for kind in ("bets_open", "bets_locked", "fighting", "fight_tick", "battle_log", "settled",
                     "fight_aborted", "receipt", "all_in", "restart_wait", "market_open"):
            bus.on(kind, self._on)

    def _touch(self):
        self.version += 1

    def add_chat(self, line, verdict: str):
        """Every viewer line goes to the chat box except spam (banned) and the bot's own lines."""
        if verdict in ("spam", "self", "duplicate") or not (line.text or "").strip():
            return
        name = (getattr(line, "display", "") or line.user or "?")[:25]
        entry = {"user": name, "text": " ".join(line.text.split())[:200]}
        if getattr(line, "emotes", None):       # Twitch emotes in this line: word -> emote id
            entry["emotes"] = dict(line.emotes)
        self.chat.append(entry)
        self._touch()

    def _on(self, kind: str, d: dict):
        # rounds paused to take in changes: the "Applying changes" card covers the screen until the next round
        self.s["paused"] = kind == "restart_wait" or (self.s.get("paused", False) and kind not in ("bets_open",))
        if kind == "restart_wait":
            self._touch()
            return
        s = self.s
        if kind == "receipt":
            if d.get("ok") and d.get("text", "")[:1].isdigit():
                self.ticker.appendleft({"user": d["user"][:25], "text": d["text"][:40]})
                self._touch()
            return
        if kind == "all_in":               # "X is all-in with Y credits on Z!" pop-up, newest wins
            s["allin"] = {"user": str(d.get("user", "?"))[:25], "credits": int(d.get("credits", 0)),
                          "side": d.get("side"), "name": str(d.get("name", ""))[:40],
                          "until": time.time() + 6 * self.scale}
            self._touch()
            return
        if kind == "market_open":          # the new match's bets are accepted from here, before bets_open
            self.ticker.clear()            # (the game loads the fight in between): start its BETS list now
            s["allin"] = None
            self._market = d.get("match")
            self._touch()
            return
        if kind == "bets_open":
            if d.get("match") is None or d.get("match") != getattr(self, "_market", None):
                self.ticker.clear()        # no market_open seen for this match (older callers, tests)
                s["allin"] = None
            s["victory"] = None            # bets open after the victory screen; a skipped fight has none
            s.update(phase="open", match=d.get("match"), red=d.get("red"), blue=d.get("blue"),
                     deadline=time.time() + d.get("window_s", 0) * self.scale, turn=0,
                     hp={"red": 100.0, "blue": 100.0}, hp_now=None, result=None, moves=[], shares={}, song=song_name(d.get("song")), arena=d.get("arena") or "",
                     double=d.get("double") or None,   # house bonus bet: {side: credits added if it wins}
                     house_bonus=d.get("house_bonus") or None)   # {"credits": 300, "word": "Triple"}
            m = d.get("mascot") or {}   # the chat-art Pokemon, shown in the matchup screen's corner
            s["mascot"] = ({"name": str(m.get("name", ""))[:20], "dex": int(m["dex"])}
                           if isinstance(m.get("dex"), int) and 1 <= m["dex"] <= 251
                           and (MASCOTS / f"{m['dex']:03d}.webp").is_file() else None)
            self.log.clear()
        elif kind == "bets_locked":
            s.update(phase="locked", pools=d.get("pools", {}).get("winner", s["pools"]), deadline=None,
                     shares=bet_shares(d.get("viewer_bets") or {}))
        elif kind == "fighting":
            s["phase"] = "fighting"
            s["fight_song"] = song_name(d.get("song"))
            s["arena"] = d.get("arena") or s.get("arena", "")
        elif kind == "fight_tick":
            hp = {"red": round(d.get("red_hp_pct", 0), 1), "blue": round(d.get("blue_hp_pct", 0), 1)}
            moves = d.get("moves") or s["moves"]      # the last 3 moves and what they did (game/movefeed.py)
            now = d.get("shown_hp")                   # HP points on the game's own boxes: "132 / 330 HP"
            now = {"red": now[0], "blue": now[1]} if now else s["hp_now"]
            if hp == s["hp"] and now == s["hp_now"] and d.get("turn") == s["turn"] and moves == s["moves"]:
                return
            s.update(turn=d.get("turn", 0), hp=hp, hp_now=now, moves=moves)
        elif kind == "battle_log":
            self.log.extend(str(x)[:80] for x in d.get("lines", []))
        elif kind == "fight_aborted":
            s.update(phase="aborted", result={"winner": None, "reason": d.get("reason", "")})
            s["victory"] = {**s["result"], "winners": [], "until": time.time() + self.victory_s * self.scale}
        elif kind == "settled":
            r = d.get("result", {})
            w = r.get("winner")
            name = (s.get(w) or {}).get("name") if w else None
            key = (s.get(w) or {}).get("key") if w else None
            s.update(phase="result", turn=r.get("turns", s["turn"]), result={"winner": w, "name": name, "key": key,
                                             "turns": r.get("turns", 0),
                                             "reason": r.get("reason", ""),
                                             "outcome": d.get("outcomes", {}).get("winner", "")},
                     winners=self._biggest_winners(d.get("match")), top=self._top())
            # Kept through the next bet window (the game sits on its team screen then) so the
            # overlay can show it over the game for victory_s seconds.
            # The game's victory track, unless the winner has a victory song of their own (that one plays instead)
            vsong = "" if key and (VICTORY / f"{key}.wav").exists() else song_name(d.get("victory_song"))
            s["victory"] = {**s["result"], "winners": s["winners"], "follow": bool(d.get("follow")), "song": vsong,
                            "until": time.time() + self.victory_s * self.scale}
        self._touch()

    def _last_settled(self):
        """The newest match that paid out (refunded ones don't count), or None."""
        if not self.svc:
            return None
        try:
            return self.svc.ledger.db.execute("SELECT MAX(id) FROM matches WHERE state='settled'").fetchone()[0]
        except Exception:
            return None

    def _biggest_winners(self, match_id, n: int = 3) -> list:
        if not self.svc or match_id is None:
            return []
        try:
            rows = self.svc.ledger.db.execute(
                "SELECT COALESCE(l.label, a.name), b.payout - b.stake AS gain FROM bets b "
                "JOIN accounts a ON a.id = b.account_id LEFT JOIN labels l ON l.account_id = a.id "
                "WHERE b.match_id = ? AND b.payout > b.stake ORDER BY gain DESC LIMIT ?", (match_id, n)).fetchall()
            return [{"user": u[:25], "gain": g} for u, g in rows]
        except Exception:
            return []

    def _top(self, n: int = 5) -> list:
        """Top credits by each viewer's true total (the owner): free credits plus what they have riding on
        the current fight, so a bet never drops them down the list. While bets are open nothing has
        left the balance yet; once locked, the stakes sit in escrow and are added back here."""
        if not self.svc:
            return []
        import heapq
        led, svc = self.svc.ledger, self.svc
        riding = dict(getattr(svc, "_user_total", {}) or {}) if getattr(svc, "state", "") == "locked" else {}
        best = heapq.nlargest(n, ((b + riding.get(a, 0), a) for a, b in led.balances.items()
                                  if a not in led.system_ids and a not in led.hidden))
        return [{"user": led.label(a)[:25], "credits": c} for c, a in best]

    def snapshot(self) -> dict:
        s = dict(self.s)
        if self.svc is not None:
            if s["phase"] == "open":
                s["pools"] = self.svc.pools().get("winner", {})
            s["betting"] = bool(self.svc.enabled)
        if self.svc is not None and (not s["top"] or time.monotonic() - self._top_at >= 1.0):
            s["top"] = self.s["top"] = self._top()       # live: awards, grants and pity show at once
            self._top_at = time.monotonic()
        s["odds"] = odds(s.get("pools") or {}, s.get("double"))
        s["ticker"] = list(self.ticker)
        s["log"] = list(self.log)
        s["chat"] = list(self.chat)
        s["now"] = time.time()
        s["build"] = self.build
        s["notice"] = self.notice()
        return s

    def notice(self):
        """What the "Restarting" card says if this run goes down: runs/restart_notice.json,
        written just before a planned restart: {"eta_min": 2, "adding": ["..."], "at": unix time}."""
        try:
            m = NOTICE.stat().st_mtime
        except OSError:
            return None
        if self._notice[0] != m:
            try:
                d = json.loads(NOTICE.read_text(encoding="utf-8"))
                adding = d.get("adding") or ([d["reason"]] if d.get("reason") else [])   # older notices said "reason"
                eta = d.get("eta_min") or (int(d["eta_s"]) + 59) // 60 if d.get("eta_min") or d.get("eta_s") else 2
                d = {"eta_min": max(1, int(eta)), "at": float(d.get("at", m)),
                     "adding": [str(x)[:80] for x in adding][:6]}
            except (OSError, ValueError, TypeError, AttributeError):
                d = None
            self._notice = (m, d)
        d = self._notice[1]
        return d if d and time.time() - d["at"] < 1800 else None


def bet_shares(bets: dict) -> dict:
    """Each side's share of the credits viewers bet (the house's own stakes left out), as shown: whole
    percents that add up to 100, "<1%" and ">99%" at the edges. {} when no viewer bet; "tie" only if bet on."""
    total = sum(bets.values())
    if total <= 0:
        return {}
    keys = ["red", "blue"] + (["tie"] if bets.get("tie") else [])
    exact = {k: 100 * bets.get(k, 0) / total for k in keys}
    out = {k: int(v) for k, v in exact.items()}
    for k in sorted(keys, key=lambda k: out[k] - exact[k])[:100 - sum(out.values())]:
        out[k] += 1
    return {k: "<1%" if exact[k] > 0 and out[k] == 0 else ">99%" if exact[k] < 100 and out[k] == 100 else f"{out[k]}%"
            for k in keys}


def odds(pools: dict, double: dict | None = None) -> dict:
    """Payout multiplier per side if that side wins: total pool / side pool (stake included).
    double: credits a double house bet adds for each side if it wins."""
    total = sum(v.get("credits", 0) for v in pools.values())
    out = {}
    for side, v in pools.items():
        c = v.get("credits", 0)
        out[side] = {"share": round(c / total, 4) if total else 0.0,
                     "multiplier": round((total + (double or {}).get(side, 0)) / c, 2) if c else None}
    return out


class OverlayServer:
    def __init__(self, state: OverlayState, settings, gateway=None):
        cfg = settings.overlay
        if not ipaddress.ip_address(cfg.host).is_loopback:
            raise ValueError("the overlay serves localhost only (overlay.host must be 127.0.0.1 or ::1)")
        self.state, self.cfg, self.gw = state, cfg, gateway
        self.panel = cfg.panel and settings.mode != "live" and gateway is not None
        self.clients: set[asyncio.Queue] = set()
        self.panel_log: deque = deque(maxlen=60)
        self._server = self._pusher = None
        self.port = cfg.port
        self._last_json = ""
        if gateway is not None:
            gateway.listeners.append(self._on_line)
        self.emotes = SevenTV(_broadcaster_id(settings))
        self._emote_task = None

    def _on_line(self, line: ChatLine, verdict: str):
        self.state.add_chat(line, verdict)
        if line.source == "panel":
            self.panel_log.append({"t": time.time(), "user": line.user, "text": line.text, "verdict": verdict})

    async def start(self):
        self._server = await asyncio.start_server(self._handle, self.cfg.host, self.cfg.port, limit=16384)
        self.port = self._server.sockets[0].getsockname()[1]
        self._pusher = asyncio.get_running_loop().create_task(self._push_loop())
        self._emote_task = asyncio.get_running_loop().create_task(self.emotes.run())
        return self

    async def stop(self):
        if self._pusher:
            self._pusher.cancel()
        if self._emote_task:
            self._emote_task.cancel()
        if self._server:
            self._server.close()
        for q in list(self.clients):
            while q.full():             # a page that stopped reading must not break the shutdown
                q.get_nowait()
            q.put_nowait(None)

    @property
    def url(self) -> str:
        return f"http://{self.cfg.host}:{self.port}/"

    async def _push_loop(self):
        while True:
            await asyncio.sleep(self.cfg.push_interval_s)
            if not self.clients:
                continue
            try:
                payload = json.dumps(self.state.snapshot(), separators=(",", ":"), default=str)
            except Exception as exc:    # keep pushing: one bad state must not freeze the overlay for good
                print(f"overlay push: {exc!r}", flush=True)
                continue
            body = payload.split(',"now":')[0]
            if body == self._last_json:
                continue
            self._last_json = body
            for q in list(self.clients):
                if q.full():
                    try:
                        q.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                q.put_nowait(payload)

    # ------------------------------------------------------------ HTTP
    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        try:
            head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 10)
            lines = head.decode("latin-1").split("\r\n")
            method, target, _ = (lines[0].split(" ") + ["", ""])[:3]
            headers = {}
            for ln in lines[1:]:
                if ":" in ln:
                    k, v = ln.split(":", 1)
                    headers[k.strip().lower()] = v.strip()
            if headers.get("host", "").rsplit(":", 1)[0].strip("[]") not in ("127.0.0.1", "localhost", "::1"):
                return await self._send(writer, 403, "text/plain", b"forbidden")
            path = target.split("?", 1)[0]
            if method == "GET" and path in ("/", "/overlay"):
                if "music" in target.split("?", 1)[-1].split("&") and "?" in target:
                    return await self._file(writer, "music.html")    # OBS's track-1-only victory song page
                return await self._file(writer, "overlay.html")
            if method == "GET" and path == "/state":
                return await self._send(writer, 200, "application/json",
                                        json.dumps(self.state.snapshot(), default=str).encode())
            if method == "GET" and path == "/emotes":
                return await self._send(writer, 200, "application/json", json.dumps(self.emotes.map).encode())
            if method == "GET" and path == "/events":
                return await self._sse(writer)
            m = _KEY.match(path)
            if method == "GET" and m:
                # looping idle animation, if the fighter has one; people have a few (<key>.v1.webp ...),
                # one picked at random per request so each screen shows a different one
                anims = sorted(MODELS.glob(f"{m.group(1)}.webp")) + sorted(MODELS.glob(f"{m.group(1)}.v*.webp"))
                if anims:
                    return await self._send(writer, 200, "image/webp", random.choice(anims).read_bytes())
                f = MODELS / f"{m.group(1)}.png"
                if f.is_file():
                    return await self._send(writer, 200, "image/png", f.read_bytes())
                return await self._send(writer, 404, "text/plain", b"not found")
            m = _BG.match(path)
            if method == "GET" and m:
                f = BACKGROUNDS / f"{m.group(1)}.jpg"
                if f.is_file():
                    return await self._send(writer, 200, "image/jpeg", f.read_bytes())
                return await self._send(writer, 404, "text/plain", b"not found")
            m = _MASCOT.match(path)
            if method == "GET" and m:   # the NEXT FIGHT corner mascot's idle loop
                f = MASCOTS / f"{m.group(1)}.webp"
                if f.is_file():
                    return await self._send(writer, 200, "image/webp", f.read_bytes())
                return await self._send(writer, 404, "text/plain", b"not found")
            m = _VMUSIC.match(path)
            if method == "GET" and m:   # a winner's own victory song (only the ?music page plays these)
                f = VICTORY / f"{m.group(1)}.wav"
                if f.is_file():
                    return await self._send(writer, 200, "audio/wav", f.read_bytes())
                return await self._send(writer, 404, "text/plain", b"not found")
            m = _VOICE.match(path)
            if method == "GET" and m:   # announcer clips for "X versus Y" on the matchup screen
                f = VOICES / "stock" / f"{m.group(1)}.wav"     # the game's own voice for stock Pokemon
                if not f.is_file():
                    f = VOICES / f"{m.group(1)}.wav"
                if f.is_file():
                    return await self._send(writer, 200, "audio/wav", f.read_bytes())
                return await self._send(writer, 404, "text/plain", b"not found")
            if self.panel and method == "GET" and path == "/panel":
                return await self._file(writer, "panel.html")
            if self.panel and method == "GET" and path == "/panel/feed":
                data = {"lines": list(self.panel_log)[-30:], "bot": list(self.gw.local_log)[-30:],
                        "gateway": self.gw.status()}
                return await self._send(writer, 200, "application/json", json.dumps(data).encode())
            if self.panel and method == "POST" and path == "/panel/say":
                return await self._say(reader, writer, headers)
            return await self._send(writer, 404, "text/plain", b"not found")
        except (asyncio.IncompleteReadError, asyncio.LimitOverrunError, asyncio.TimeoutError, ConnectionError):
            pass
        finally:
            if not writer.is_closing():
                writer.close()

    async def _say(self, reader, writer, headers):
        # A custom header cannot be sent cross-site without a CORS preflight, which this server never answers.
        if headers.get("x-salty") != "1":
            return await self._send(writer, 403, "text/plain", b"missing header")
        n = int(headers.get("content-length") or 0)
        if not 0 < n <= 2048:
            return await self._send(writer, 413, "text/plain", b"too large")
        try:
            body = json.loads(await reader.readexactly(n))
            user, text = str(body["user"]).strip().lower(), str(body["text"])
        except (ValueError, KeyError, TypeError):
            return await self._send(writer, 400, "text/plain", b"bad json")
        if not _NAME.match(user):
            return await self._send(writer, 400, "application/json", b'{"verdict":"bad_name"}')
        verdict = self.gw.offer(ChatLine(user, text, source="panel", at=time.time()))
        return await self._send(writer, 200, "application/json", json.dumps({"verdict": verdict}).encode())

    async def _file(self, writer, name: str):
        await self._send(writer, 200, "text/html; charset=utf-8", (STATIC / name).read_bytes())

    async def _send(self, writer, status: int, ctype: str, body: bytes):
        reason = {200: "OK", 400: "Bad Request", 403: "Forbidden", 404: "Not Found", 413: "Too Large"}.get(status, "")
        writer.write((f"HTTP/1.1 {status} {reason}\r\nContent-Type: {ctype}\r\nContent-Length: {len(body)}\r\n"
                      "Cache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\n"
                      "Content-Security-Policy: default-src 'self'; style-src 'self' 'unsafe-inline'; "
                      "script-src 'self' 'unsafe-inline'; img-src 'self' data: https://cdn.7tv.app https://static-cdn.jtvnw.net\r\n"
                      "Connection: close\r\n\r\n").encode() + body)
        await writer.drain()

    async def _sse(self, writer):
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-store\r\n"
                     b"Connection: keep-alive\r\n\r\n")
        q: asyncio.Queue = asyncio.Queue(maxsize=4)
        self.clients.add(q)
        try:
            first = json.dumps(self.state.snapshot(), separators=(",", ":"), default=str)
            writer.write(f"data: {first}\n\n".encode())
            await writer.drain()
            while True:
                try:
                    item = await asyncio.wait_for(q.get(), 15)
                except asyncio.TimeoutError:
                    writer.write(b": ping\n\n")
                    await writer.drain()
                    continue
                if item is None:
                    return
                writer.write(f"data: {item}\n\n".encode())
                await writer.drain()
        finally:
            self.clients.discard(q)


def _broadcaster_id(settings) -> str:
    """The channel's Twitch id, from the bot's secrets file (only when Twitch is on)."""
    g = settings.gateway
    if not getattr(g, "twitch_enabled", False):
        return ""
    try:
        from .twitch import load_secrets
        return str(load_secrets(g.secrets_path).get("broadcaster_user_id", ""))
    except Exception:
        return ""


def popular_7tv() -> dict[str, str]:
    """The reviewed list of well-known 7TV emotes (data/7tv_popular.json, name -> 7TV id), so they show
    without the channel having a 7TV set. A fixed list on purpose: nothing unseen can reach the stream."""
    try:
        d = json.loads((MODELS.parent / "7tv_popular.json").read_text(encoding="utf-8"))
        return {n: f"https://cdn.7tv.app/emote/{i}/2x.webp" for n, i in d.items() if str(i).isalnum()}
    except (OSError, ValueError, AttributeError):
        return {}


class SevenTV:
    """7TV emote names -> image URLs: the reviewed popular list, the global set and the channel's set
    (later ones win), refreshed every 15 min. Fetch failures keep the last good map."""
    API = "https://7tv.io/v3"

    def __init__(self, twitch_id: str = "", refresh_s: float = 900.0):
        self.twitch_id, self.refresh_s = twitch_id, refresh_s
        self.popular = popular_7tv()
        self.map: dict[str, str] = dict(self.popular)

    @staticmethod
    def parse(emotes: list) -> dict:
        out = {}
        for e in emotes or []:
            try:
                name, url = e["name"], e["data"]["host"]["url"]
            except (KeyError, TypeError):
                continue
            if isinstance(name, str) and isinstance(url, str) and url.startswith("//cdn.7tv.app/") and len(name) <= 40:
                out[name] = "https:" + url + "/2x.webp"
        return out

    def _get(self, path: str):
        import urllib.request
        req = urllib.request.Request(self.API + path, headers={"User-Agent": "salty-stadium-overlay"})
        with urllib.request.urlopen(req, timeout=15) as r:
            return json.loads(r.read())

    def fetch(self) -> dict:
        m = {}
        try:
            m.update(self.parse(self._get("/emote-sets/global").get("emotes")))
        except Exception:
            pass
        if self.twitch_id:
            try:
                m.update(self.parse((self._get(f"/users/twitch/{self.twitch_id}").get("emote_set") or {}).get("emotes")))
            except Exception:
                pass
        return m

    async def run(self):
        while True:
            m = await asyncio.to_thread(self.fetch)
            if m:
                self.map = {**self.popular, **m}
            await asyncio.sleep(self.refresh_s if m else 60)


_songs: dict | None = None


def song_name(song_id) -> str:
    """Track name for a Stadium 2 music id (data/music.json, keys like "0x2b"); "" if unknown."""
    global _songs
    if song_id is None:
        return ""
    if _songs is None:
        try:
            _songs = {int(k, 16): str(v) for k, v in json.loads(MUSIC.read_text(encoding="utf-8")).items()}
        except Exception:
            _songs = {}
    return _songs.get(int(song_id), "")
