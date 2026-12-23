"""The director: the match state machine.

  pick -> load fight -> bets open (window) -> lock -> fight -> settle -> repeat

Every money step is written to the database before it is announced. A hung or
overlong fight is aborted and refunded. The ledger is checked after every
settlement; if it is ever wrong, betting pauses and an alert fires while
fights keep running.
"""
from __future__ import annotations

import asyncio
import json
import os
import random
import re
import statistics
import time
from collections import deque
from dataclasses import dataclass, field

from . import commands
from .alerts import Alerter, RecentCounter
from .betting import BettingService
from .chat import ChatGateway, Outbox
from .clock import Clock
from .events import EventBus
from .host import GameHost
from .markets import FightResult
from .moves import MoveDex
from .roster import Roster


def load_chat_art(path: str = "") -> list[str]:
    """The chat-art pictures: every long line of data/chat_art.txt is one picture (one message)."""
    import os
    path = path or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "chat_art.txt")
    try:
        with open(path, encoding="utf-8") as f:
            return [l.strip() for l in f if len(l.strip()) > 100]
    except OSError:
        return []


def chat_art_names(path: str = "") -> dict[str, str]:
    """Picture -> the Pokemon it shows, from the "Name:" line above each picture in the art file."""
    import os
    path = path or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "chat_art.txt")
    names, last = {}, ""
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                t = line.strip()
                if len(t) > 100:
                    if last:
                        names[t] = last
                elif t.endswith(":") and len(t) <= 30:
                    last = t[:-1].strip()
    except OSError:
        pass
    return names

# The result's chat lines wait this long after the Victory screen starts: viewers see the video several
# seconds late, and a knockout is only about 5 s old by then, so chat could name the winner first.
RESULT_CHAT_DELAY_S = 4.0


@dataclass
class Stats:
    matches: int = 0
    settled: int = 0
    refunded: int = 0
    aborted: int = 0
    restarts: int = 0
    bets: int = 0
    commands: int = 0
    rejected: int = 0
    ignored: int = 0
    # recent timings only (capped, so a long-running stream doesn't grow these forever)
    command_us: deque = field(default_factory=lambda: deque(maxlen=2000))   # per command, microseconds
    lock_ms: deque = field(default_factory=lambda: deque(maxlen=500))
    settle_ms: deque = field(default_factory=lambda: deque(maxlen=500))
    staked: int = 0
    bonus_paid: int = 0
    welcomed: int = 0

    def summary(self) -> dict:
        def pct(xs, p):
            if not xs:
                return 0.0
            xs = sorted(xs)
            return round(xs[min(len(xs) - 1, int(p / 100 * len(xs)))], 2)
        return {
            "matches": self.matches, "settled": self.settled, "refunded": self.refunded,
            "aborted": self.aborted, "game_restarts": self.restarts, "bets_locked": self.bets,
            "commands": self.commands, "rejected": self.rejected, "non_commands": self.ignored,
            "credits_staked": self.staked, "bonus_paid": self.bonus_paid,
            "command_us_p50": pct(self.command_us, 50), "command_us_p99": pct(self.command_us, 99),
            "command_us_max": round(max(self.command_us), 1) if self.command_us else 0,
            "lock_ms_p50": pct(self.lock_ms, 50), "lock_ms_max": round(max(self.lock_ms or [0]), 2),
            "settle_ms_p50": pct(self.settle_ms, 50), "settle_ms_max": round(max(self.settle_ms or [0]), 2),
            "settle_ms_mean": round(statistics.fmean(self.settle_ms), 2) if self.settle_ms else 0,
        }


def pacific_day(now: float | None = None) -> str:
    """Today's date in US Pacific time (daylight saving included), as YYYY-MM-DD."""
    import datetime as dt
    now = time.time() if now is None else now
    try:
        from zoneinfo import ZoneInfo
        return dt.datetime.fromtimestamp(now, ZoneInfo("America/Los_Angeles")).date().isoformat()
    except Exception:                              # Windows without tzdata: the US rule by hand
        u = dt.datetime.fromtimestamp(now, dt.timezone.utc).replace(tzinfo=None)
        y = u.year
        mar = dt.datetime(y, 3, 8) + dt.timedelta(days=(6 - dt.datetime(y, 3, 8).weekday()) % 7)
        nov = dt.datetime(y, 11, 1) + dt.timedelta(days=(6 - dt.datetime(y, 11, 1).weekday()) % 7)
        dst = mar + dt.timedelta(hours=10) <= u < nov + dt.timedelta(hours=9)   # 2 AM local, in UTC
        return (u - dt.timedelta(hours=7 if dst else 8)).date().isoformat()


RUNS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runs")
RESTART_FLAG = os.path.join(RUNS, "restart_pending")     # a planned restart is coming: no new bets


def restart_pending(path: str = RESTART_FLAG) -> float | None:
    """Minutes the planned restart should take, if one is queued (flag less than 20 min old)."""
    try:
        if time.time() - os.path.getmtime(path) > 1200:
            return None
    except OSError:
        return None
    try:
        with open(os.path.join(os.path.dirname(path), "restart_notice.json"), encoding="utf-8") as f:
            return float(json.load(f).get("eta_min", 2))
    except (OSError, ValueError, AttributeError):
        return 2.0


def _move(corner, slot):
    try:
        return corner.moves[slot] if slot is not None else None
    except (IndexError, TypeError):
        return None


# What viewers call each corner, matching the game's 1P/2P colours. The keys are the old internal names:
# "red" is the left corner (1P), "blue" the right corner (2P).
SIDE_LABEL = {"red": "blue", "blue": "green", "tie": "tie"}
# Game results (worker "why") that settle with a winner, and draws that pay tie bets. Any other
# result without a winner (a stalled fight, a no-damage or turn-limit draw) refunds every bet.
WIN_REASONS = ("out of PP", "turn limit", "no damage")
REAL_DRAWS = ("double ko", "both out of PP", "tie on HP", "")


def finish_text(result, red, blue) -> str:
    """" Lugia finished Mew with Psychic for 87 damage." / a double KO described; "" if unknown."""
    kos = getattr(result, "kos", None) or {}
    side = {"red": red, "blue": blue}
    other = {"red": "blue", "blue": "red"}
    if result.winner in side:
        loser = other[result.winner]
        k = kos.get(loser) or {}
        mv = _move(side[result.winner], k.get("by_slot"))
        if not mv:
            return ""
        dmg = f" for {k['dmg']:,} damage" if k.get("dmg") else ""
        return f" {side[result.winner].fighter.name} finished {side[loser].fighter.name} with {mv}{dmg}."
    if result.winner is None and not result.aborted and set(kos) == {"red", "blue"}:
        r, b = kos["red"], kos["blue"]
        own_r, own_b = _move(red, r.get("own_slot")), _move(blue, b.get("own_slot"))
        boom = ("Explosion", "Selfdestruct", "Self-Destruct", "Destiny Bond")
        for c, mv in ((red, own_r), (blue, own_b)):
            if mv in boom:
                return f" {c.fighter.name}'s {mv} took both fighters down!"
        hit_r, hit_b = _move(blue, r.get("by_slot")), _move(red, b.get("by_slot"))
        if hit_r and hit_b:
            return (f" Double knockout: {red.fighter.name}'s {hit_b} took out {blue.fighter.name}, "
                    f"and {blue.fighter.name}'s {hit_r} took out {red.fighter.name} in the same turn.")
        return " Both fighters went down at once."
    return ""


def refund_text(reason: str) -> str:
    """Chat wording for a refunded fight's reason (the worker's own reasons are technical)."""
    r = reason or "draw"
    if r.startswith(("stalled", "no menu", "fighters never", "battle context")):
        return "The game got stuck"
    return {"no damage": "Neither side could do damage", "turn limit": "Turn limit reached"}.get(r, r.capitalize())


def seg(text: str) -> str:
    """One more " | part" of a chat announcement, without its closing punctuation; "" if empty."""
    text = text.strip().rstrip(".!")
    return f" | {text}" if text else ""


def at(name: str) -> str:
    """A viewer's name as a chat mention: @name (the owner: always tag viewers in chat)."""
    return "@" + str(name).lstrip("@")


class Director:
    def __init__(self, settings, service: BettingService, game: GameHost, chat: ChatGateway,
                 roster: Roster, clock: Clock, bus: EventBus, alerter: Alerter | None = None):
        self.s, self.svc, self.game, self.chat = settings, service, game, chat
        self.roster, self.clock, self.bus = roster, clock, bus
        self.alerter = alerter or Alerter()
        self.outbox = Outbox(chat, settings, clock.scale)
        self.stats = Stats()
        self.state = "idle"
        self._timeouts = RecentCounter(settings.health.timeout_alert_window_s * clock.scale)
        self._restarts = RecentCounter(settings.health.restart_alert_window_s * clock.scale)
        self._stop = asyncio.Event()
        self._watch: dict[int, float] = {}          # seconds in chat not yet paid, per account
        self._last_presence: float | None = None
        self._victory_until = 0.0
        self._last_follow = None
        try:                                         # keep the fighter cooldown across restarts
            rows = service.ledger.db.execute(
                "SELECT red, blue FROM matches ORDER BY id DESC LIMIT ?", (self.roster.recent.maxlen,)).fetchall()
            self.roster.remember(reversed(rows))
        except Exception:
            pass
        # Skip vote: a fight nobody bet on can be skipped by anyone typing "1" in chat.
        self._skippable = False
        self._double_rng = random.SystemRandom()   # double house bet roll: unpredictable, and apart from the fighter picks
        self._skip_by: str | None = None
        self._corners: dict | None = None
        self._paused_told: dict[str, float] = {}
        self._late_told: tuple = (None, set())     # (match, viewers already told their bet was late)
        self.moves = MoveDex(settings.chat)
        if hasattr(chat, "listeners"):             # the Twitch/stream gateway (not the offline sim chat)
            chat.listeners.append(self._on_chat_line)
        self._is_echo = getattr(chat, "is_echo", None)
        self._daily_names: list[str] = []          # daily rewards not yet acknowledged in chat
        self._daily_said = 0.0
        if settings.chat.announce:                   # now and then a real Stadium 2 announcer line mid-fight
            from .announcer_lines import AnnouncerLines
            self.lines = AnnouncerLines(self.bus, self.outbox.say, busy=lambda: self._skippable)
        self.art = load_chat_art(settings.chat.art_path) if (settings.chat.art_chance or settings.chat.art_on_open) else []
        self._last_art = None
        self.art_names = chat_art_names(settings.chat.art_path) if self.art else {}
        self._art_mtime = self._art_file_mtime()

    def _art_file_mtime(self) -> float:
        import os
        path = self.s.chat.art_path or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "chat_art.txt")
        try:
            return os.path.getmtime(path)
        except OSError:
            return 0.0

    def _reload_art(self):
        """Re-read the art file when it changed (2026-12-22: new art without a restart). The old pictures stay if
        the new file doesn't load, or looks cut short (fewer than 80% as many pictures)."""
        m = self._art_file_mtime()
        if not self.art or not m or m == self._art_mtime:
            return
        self._art_mtime = m
        try:
            new = load_chat_art(self.s.chat.art_path)
            if len(new) >= 0.8 * len(self.art):
                self.art, self.art_names = new, chat_art_names(self.s.chat.art_path)
                print(f"chat art reloaded: {len(new)} pictures", flush=True)
            else:
                print(f"chat art not reloaded: only {len(new)} pictures in the new file", flush=True)
        except Exception as exc:
            print(f"chat art not reloaded: {exc!r}", flush=True)

    # ------------------------------------------------------------ chat side
    def _on_chat_line(self, line, verdict: str):
        """A plain "1" from a viewer skips the current fight, but only when nobody bet on it.
        Also: a viewer's first chat message of the (Pacific) day earns the daily reward."""
        if verdict not in ("spam", "self", "not_allowed") and line.user:
            try:
                self.daily_reward(line.user, getattr(line, "user_id", ""), getattr(line, "display", "") or line.user)
            except Exception:
                pass
        # The channel account (which the bot also chats as) may skip too: its lines arrive as "self",
        # so a hand-typed "1" counts, while the bot's own messages coming back never do.
        own = verdict == "self" and self._is_echo is not None and not self._is_echo(line)
        if own and self.is_owner(line):
            self.owner_command(line.text)
        if (self._skippable and self._skip_by is None and (verdict in ("ok", "not_command") or own)
                and line.text.strip() == "1" and line.user):
            self._skip_by = getattr(line, "display", "") or line.user

    # ------------------------------------------------------------ owner commands (the owner, 2026-12-22)
    # Only the channel account itself (checked by its Twitch user id, never by name; mods get nothing),
    # typed by hand: the bot chats from the same account, and its own lines coming back are echoes.
    OWNER_BET = re.compile(r"^!proxybet (b|g|tie) (\S+)$", re.I)
    OWNER_AWARD = re.compile(r"^!award @?([A-Za-z0-9_]{1,25}) ([1-9][0-9]{0,6}) reason: ?(\S.*)$")
    OWNER_NAME = "saltystadium"
    OWNER_PROXY = "proxy"                    # the owner's own viewer account

    def is_owner(self, line) -> bool:
        oid = str(getattr(getattr(self, "chat", None), "owner_id", "") or "")
        return bool(oid) and str(getattr(line, "user_id", "") or "") == oid

    def owner_command(self, text: str):
        """!proxybet <b|g|tie> <amount>: bet as Proxy through the normal bet path.
        !award <user> <credits> reason:<why>: credits from the mint to an existing viewer, recorded."""
        text = commands.normalize(text or "")      # invisible characters chat apps add (U+034F...)
        if text.lower() == "!hh":                 # Hirohito vs Mao in the next match (the owner, 2026-12-22)
            return self.queue_pair(*self.HH_PAIR)
        if text.lower().startswith("!move "):     # works from the channel account too
            if self.moves.find(text[6:]) is None:  # no usage help in chat for the channel account (the owner)
                return None
            return self.move_info(self.OWNER_NAME, text[6:])
        if text.lower() == "!proxybal":         # Proxy's balance, same form as !bal (the owner, 2026-12-22)
            aid = self.svc.ledger.find(self.OWNER_PROXY)
            if aid is None:
                print("owner command: no Proxy account found", flush=True)
                return None
            who = self.svc.ledger.labels.get(aid, self.OWNER_PROXY)
            text_ = self.svc.balance_text(aid)
            self.outbox.reply(who, text_)
            return text_
        if text.lower().startswith("!proxybet"):
            m = self.OWNER_BET.match(text)
            led = self.svc.ledger
            aid = led.find(self.OWNER_PROXY)
            if not m or commands.parse_amount(m.group(2)) is None:
                print(f"owner command not understood: {text!r}", flush=True)   # no usage help in chat (the owner)
                return None
            if aid is None:
                print("owner command: no Proxy account found", flush=True)
                return None
            key = led.names[aid]
            uid = key[3:] if key.startswith("id:") else ""
            who = led.labels.get(aid, self.OWNER_PROXY)
            r = self.handle(who if uid else key, f"!{m.group(1).lower()} {m.group(2)}", uid, who)
            if r is not None:                     # the owner sees each result (normal bets are silent)
                self.outbox.reply(who, r.text)
            return r
        if text.lower().startswith("!award"):
            m = self.OWNER_AWARD.match(text)
            if not m:
                print(f"owner command not understood: {text!r}", flush=True)   # no usage help in chat (the owner)
                return None
            return self.award(m.group(1), int(m.group(2)), m.group(3).strip())
        return None

    HH_PAIR = ("emperor_hirohito", "mao_zedong")   # roster keys

    def _next_pair_file(self) -> str:
        # beside the database, so a queued matchup survives a restart
        return os.path.join(os.path.dirname(os.path.abspath(self.s.db_path)), "next_pair")

    def queue_pair(self, a: str, b: str) -> bool:
        """The next match to be picked is a vs b; the current one is left alone. Nothing happens (and
        nothing is said in chat) if either fighter isn't in the live roster."""
        fighters = [self.roster.find(k) for k in (a, b)]
        if None in fighters:
            print(f"matchup not queued: {a} or {b} is not in the live roster", flush=True)
            return False
        path = self._next_pair_file()
        if os.path.exists(path):                  # already queued
            return True
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(f"{a} {b}")
        except OSError as exc:
            print(f"matchup not queued: {exc}", flush=True)
            return False
        self.outbox.say(f"Next match: {fighters[0].name} vs {fighters[1].name}")
        return True

    def take_next_pair(self) -> tuple[str, str] | None:
        """The queued matchup, once: it is cleared as it is read. If it can't be cleared it is not used,
        so it can never repeat every match."""
        path = self._next_pair_file()
        try:
            with open(path, encoding="utf-8") as f:
                keys = f.read().split()
            os.remove(path)
        except (OSError, ValueError):
            return None
        return (keys[0], keys[1]) if len(keys) == 2 else None

    def move_info(self, who: str, name: str) -> str | None:
        """!move <name>: type, physical/special/status, PP and description, straight from the game."""
        text = self.moves.answer(who, name)
        if text:
            self.outbox.say(f"{at(who)} {text}")
        return text

    def award(self, who: str, amount: int, reason: str) -> bool:
        led = self.svc.ledger
        aid = led.find(who)
        if aid is None or aid in led.system_ids:
            self.outbox.say(f"Award not given: no viewer named {at(who)} was found.")
            return False
        if aid in led.hidden:
            self.outbox.say(f"Award not given: {at(who)} is banned or hidden.")
            return False
        tid = led.transfer("award", [(led.mint, -amount), (aid, amount)])
        now = time.time()

        def rows(db):
            db.execute("CREATE TABLE IF NOT EXISTS awards(txn_id INTEGER PRIMARY KEY, account_id INTEGER, "
                       "amount INTEGER, reason TEXT, at REAL)")
            db.execute("INSERT INTO awards(txn_id, account_id, amount, reason, at) VALUES (?,?,?,?,?)",
                       (tid, aid, amount, reason[:200], now))
        led.flush(rows)
        name = led.labels.get(aid) or who
        self.outbox.say(f"Award: {at(name)} +{amount:,} credits ({reason[:120]}). Balance {led.balance(aid):,}.")
        return True

    def handle(self, user: str, text: str, user_id: str = "", display: str = ""):
        """Process one chat line. Pure in-memory work; no awaits, no disk.

        Accounts are keyed on the permanent Twitch user id when there is one, so a
        renamed Twitch account keeps its balance instead of starting again at 1,000.
        """
        t0 = time.perf_counter()
        cmd = commands.parse(text, self.svc.markets)
        if cmd is None and commands.looks_like_bet(text, self.svc.markets):
            # A line that starts like a bet but did not parse: retry with only plain letters, digits and
            # %, and if that still fails, record it and alert the owner (a lost bet must not be silent).
            plain = re.sub(r"[^a-z0-9%.,! ]", "", commands.normalize(text).lower())
            cmd = commands.parse(plain, self.svc.markets)
            self._unparsed_bet(user, user_id, text, "retried" if cmd else "unparsed")
        if cmd is None:
            self.stats.ignored += 1
            return None
        if cmd.kind == "move":
            self.stats.commands += 1
            self.move_info(display or user, cmd.selection)
            return None
        eta = restart_pending() if cmd.kind not in ("balance", "top") else None
        if eta is not None and self.svc.state != "open":
            # a restart is queued: no new bets. One reply per viewer per minute at most.
            now = time.monotonic()
            if now - self._paused_told.get(user, -1e9) >= 60:
                self._paused_told[user] = now
                self.outbox.reply(user, f"betting is paused for a quick restart, back in about {eta:g} min")
            return None
        r = self.svc.place(f"id:{user_id}" if user_id else user, cmd, user)
        self.stats.commands += 1
        if not r.ok:
            self.stats.rejected += 1
        if cmd.kind in ("balance", "top"):
            self.outbox.reply(user, r.text)
        else:
            self.bus.emit("receipt", {"user": user, "ok": r.ok, "text": r.text})
            if r.ok and r.all_in and r.market == "winner":
                self._all_in(display or user, r)
        self.stats.command_us.append((time.perf_counter() - t0) * 1e6)
        return r

    def _unparsed_bet(self, user: str, user_id: str, text: str, outcome: str):
        """Every bet-looking line that needed help is logged (runs/unparsed_bets.jsonl); one that could not
        be read at all also raises an alert, at most once a minute."""
        import json
        rec = {"t": round(time.time(), 3), "match": self.svc.match_id, "user": user, "uid": user_id,
               "text": text, "codepoints": [f"U+{ord(c):04X}" for c in text if ord(c) > 126], "outcome": outcome}
        try:
            path = os.path.join(os.path.dirname(os.path.abspath(self.s.db_path)), "unparsed_bets.jsonl")
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=True) + "\n")
        except Exception:
            pass
        print(f"bet line {outcome}: {rec}", flush=True)
        now = time.monotonic()
        if outcome == "unparsed" and now - getattr(self, "_unparsed_alert_at", -1e9) >= 60:
            self._unparsed_alert_at = now
            self.alerter.alert("warn", "A bet could not be read",
                               f"@{user} typed {text!r} on match {self.svc.match_id}. No bet was placed.")

    def drain_chat(self):
        """Handle every chat line already received, now (called just before bets lock)."""
        inbox = getattr(self.chat, "inbox", None)
        while inbox is not None and not inbox.empty():
            self._take(inbox.get_nowait())

    def _take(self, m):
        """One chat line. Whatever goes wrong with it, the next viewers' bets still count."""
        try:
            r = self.handle(m.user, m.text, getattr(m, "user_id", ""), getattr(m, "display", ""))
            if (r is not None and not r.ok and self.svc.state == "locked"
                    and commands.looks_like_bet(m.text, self.svc.markets)):
                self._late_bet(getattr(m, "user_id", "") or m.user, getattr(m, "display", "") or m.user)
        except Exception as exc:
            print(f"chat line failed: {m.text!a}: {exc!r}", flush=True)
            now = time.monotonic()
            if now - getattr(self, "_take_alert_at", -1e9) >= 60:
                self._take_alert_at = now
                self.alerter.alert("warn", "A chat command failed", f"{m.text!r}: {exc!r}")

    LATE_EVERY_S = 10.0

    def _late_bet(self, key: str, who: str):
        """A bet that came after the lock is answered, so nobody thinks it counted. Each viewer once per
        match, everyone merged into one line, at most one line per LATE_EVERY_S. The bet stays refused."""
        if self._late_told[0] != self.svc.match_id:
            self._late_told = (self.svc.match_id, set())
        if not self.s.chat.announce or key in self._late_told[1]:
            return
        self._late_told[1].add(key)

        def line(xs):
            more = f" and {len(xs) - 5} more" if len(xs) > 5 else ""
            return f"{', '.join(at(w) for w, _, _ in xs[:5])}{more}: bets are already locked"
        self.outbox.crowd("late_bet", who, 0, "", line, every_s=self.LATE_EVERY_S)

    def _all_in(self, who: str, r):
        """"X is all-in with Y credits on Z!" in chat and as a pop-up on the overlay."""
        corner = (self._corners or {}).get(r.selection)
        name = corner.fighter.name if corner else SIDE_LABEL.get(r.selection, r.selection).capitalize()
        self.bus.emit("all_in", {"user": who, "credits": r.stake, "side": r.selection, "name": name})
        if self.s.chat.announce:
            self.outbox.crowd("all_in", who, r.stake, f"ALL-IN | {at(who)} put all {r.stake:,} credits on {name}",
                              lambda xs: f"ALL-IN | {len(xs)} viewers just went all-in, biggest: "
                              + ", ".join(f"{at(w)} {c:,}" for w, c, _ in xs[:3]))

    def daily_reward(self, login: str, user_id: str = "", display: str = "", now: float | None = None) -> bool:
        amount = self.s.economy.daily_reward
        if not amount:
            return False
        led = self.svc.ledger
        aid = led.viewer(login, user_id)
        if aid is None or aid in led.hidden:
            return False
        if not led.claim_daily(aid, pacific_day(now), amount):
            return False
        self.bus.emit("daily_reward", {"user": login, "credits": amount})
        self._daily_names.append(display or login)
        self._say_daily()
        return True

    def _say_daily(self):
        """One merged chat line at most every 60 s."""
        t = time.monotonic()
        if self._daily_names and self.s.chat.announce and t - self._daily_said >= 60:
            names, self._daily_names = self._daily_names[:8], self._daily_names[8:]
            more = f" and {len(self._daily_names)} more" if self._daily_names else ""
            self._daily_names = []
            self._daily_said = t
            n = self.s.economy.daily_reward
            self.outbox.say(f"Welcome back {', '.join(at(n) for n in names)}{more}! Daily reward: +{n:,} credits.")

    def welcome(self, login: str, user_id: str = ""):
        """A viewer showed up (chatted or is in the chatter list). New viewers get their
        starting credits now, so they can bet the moment they want to."""
        _, created = self.svc.ledger.account(f"id:{user_id}" if user_id else login, login)
        if created:
            self.stats.welcomed += 1
            self.bus.emit("welcome", {"user": login, "credits": self.svc.ledger.starting_credits})

    async def pump_chat(self):
        inbox = self.chat.inbox
        while True:
            self._take(await inbox.get())
            # drain whatever else is already queued without yielding per message
            for _ in range(inbox.qsize()):
                self._take(inbox.get_nowait())

    # ------------------------------------------------------------ match loop
    def _set(self, state: str, **data):
        self.state = state
        self.bus.emit(state, {"match": self.svc.match_id, **data})

    def ban(self, login: str, user_id: str = "", reason: str = ""):
        """A spammer or bot: no credits and no leaderboard spot. The credits move at the next sweep."""
        led = self.svc.ledger
        aid = led.viewer(login, user_id)
        if aid is None:
            aid, _ = led.account(f"id:{user_id}" if user_id else login, login)
        led.ban(aid, reason)
        if self.svc.state == "idle":
            self.sweep_banned()

    def on_presence(self, viewers: list[tuple[str, str]], now: float | None = None):
        self._say_daily()                          # rate-limited daily-reward thank-yous still waiting
        self._on_presence(viewers, now)

    def _on_presence(self, viewers: list[tuple[str, str]], now: float | None = None):
        """Chatter-list poll: everyone in chat earns watch_award credits per full hour there.
        Time counts only between consecutive polls (capped at 3 poll gaps), so leaving stops it."""
        e, led = self.s.economy, self.svc.ledger
        now = time.monotonic() if now is None else now
        gap = 0.0 if self._last_presence is None else now - self._last_presence
        self._last_presence = now
        if not e.watch_award or gap <= 0:
            return
        gap = min(gap, 3 * max(1.0, self.s.gateway.presence_poll_s))
        present, paid = set(), {}
        for login, uid in viewers:
            aid = led.viewer(login, uid)
            if aid is None or aid in led.hidden:
                continue
            present.add(aid)
            got = self._watch.get(aid, 0.0) + gap
            while got >= e.watch_award_every_s:
                got -= e.watch_award_every_s
                paid[aid] = paid.get(aid, 0) + e.watch_award
            self._watch[aid] = got
        if paid:                                   # one transaction for the whole poll, however many viewers
            led.transfer("watch", [(led.mint, -sum(paid.values())), *paid.items()])
        for aid in list(self._watch):              # left chat: the partial hour starts over
            if aid not in present:
                del self._watch[aid]

    def sweep_banned(self):
        led = self.svc.ledger
        if led.sweep_banned() or led._ban_writes:
            led.flush()

    async def bet_window(self, window: float):
        """Wait out the bet window, posting the countdown marks (15, 10, 5 seconds left)."""
        left = window
        marks = sorted((m for m in (self.s.chat.countdown if self.s.chat.announce else ()) if 0 < m < window),
                       reverse=True)
        for m in marks:
            await self.clock.sleep(left - m)
            left = m
            self.outbox.say(f"{m} seconds left to bet!")
        await self.clock.sleep(left)

    async def run_match(self):
        # Bets open only once the victory screen is over and the next matchup is on screen.
        if self._victory_until:
            await self.clock.sleep(self._victory_until - self.clock.now())
            self._victory_until = 0.0
        while restart_pending() is not None:     # a planned restart is coming: don't open a new round
            if self.state != "restart_wait":
                self._set("restart_wait")
                try:                             # a notice may carry a chat line (the 47-hour Twitch restart)
                    with open(os.path.join(RUNS, "restart_notice.json"), encoding="utf-8") as f:
                        line = json.load(f).get("say")
                    if line:
                        self.outbox.say(line)
                except (OSError, ValueError, AttributeError):
                    pass
            await self.clock.sleep(1.0)
        self.sweep_banned()                 # banned accounts lose their credits between matches
        red, blue = self.roster.pick(self.take_next_pair())
        self._corners = {"red": red, "blue": blue}
        detail = {"red": red.describe(), "blue": blue.describe()}
        # Rolled before bets open and announced with them, so everyone knows before betting.
        self.svc.open(red.fighter.key, blue.fighter.key, detail,
                      double=self._double_rng.random() < self.s.economy.double_house_chance)
        self.outbox.forget("late_bet")      # never "already locked" once the next bets are open
        self.bus.emit("market_open", {"match": self.svc.match_id})   # bets count from now: overlay starts its list
        double = self.svc.double_bonus()
        self.stats.matches += 1
        await self.game.load_fight(red, blue)
        # The chat-art Pokemon is picked first so the NEXT FIGHT screen's corner mascot is the same one.
        art = self._pick_art() if (self.s.chat.announce and self.s.chat.art_on_open and self.art) else None
        self._set("bets_open", window_s=self.s.timing.bet_window_s, song=getattr(self.game, "song", None),
                  arena=getattr(self.game, "arena", None), mascot=self._mascot(), double=double or None,
                  house_bonus=({"credits": self.svc.bonus_multiplier() * self.s.economy.house_stake,
                                "word": {2: "Double", 3: "Triple", 4: "Quadruple"}.get(self.svc.bonus_multiplier(), "Bonus")}
                               if double else None), **detail)
        if self.s.chat.announce:
            if art:   # the picture first, so BETS OPEN is the newest line in chat
                self.outbox.say(art + " " + self._art_call())   # one message; the call wraps onto its own row
            if double:
                h, k = self.s.economy.house_stake, self.svc.bonus_multiplier()
                word = {2: "DOUBLE", 3: "TRIPLE", 4: "QUADRUPLE"}.get(k, f"{k}X")
                self.outbox.say(f"{word} HOUSE BET | The house puts up {k * h:,} credits for the winning side "
                                f"this fight, instead of {h:,}")
            self.outbox.say(f"BETS OPEN | {red.fighter.name} (blue) vs {blue.fighter.name} (green) | "
                            f"!b or !g with an amount, !tie for a double KO")
        await self.bet_window(self.s.timing.bet_window_s)
        # Hidden grace: viewers see the stream a few seconds late and chat takes a moment to arrive,
        # so bets sent as the shown countdown hits 0 still count.
        await self.clock.sleep(self.s.timing.bet_grace_s)

        self.drain_chat()                          # no line received before the lock is left in the queue
        t0 = time.perf_counter()
        n_bets = len(self.svc._book)
        sides = self.svc.side_summary()
        pools = self.svc.lock()
        self.stats.lock_ms.append((time.perf_counter() - t0) * 1000)
        if getattr(self.svc, "last_uncovered", None):
            self.alerter.alert("warn", "Bets without enough credits were removed", f"{len(self.svc.last_uncovered)} viewer(s)")
        self.stats.bets += n_bets
        self.stats.staked += sum(v["credits"] for m in pools.values() for v in m.values())
        self._set("bets_locked", pools=pools, viewer_bets={k: v[0] for k, v in sides.items()})
        if self.s.chat.announce:
            def side(key: str) -> str:
                if key not in sides:
                    return f"{SIDE_LABEL[key].capitalize()}: no bets"
                total, name, top = sides[key]
                return f"{SIDE_LABEL[key].capitalize()}: {total:,}, top {at(name)} {top:,}"
            self.outbox.say(f"BETS LOCKED | {red.fighter.name} (blue) vs {blue.fighter.name} (green) | "
                            f"{side('red')} | {side('blue')}" + (f" | {side('tie')}" if "tie" in sides else ""))

        await self.game.start_fight()
        self._set("fighting", song=getattr(self.game, "fight_song", None), arena=getattr(self.game, "arena", None))
        self._skip_by = None
        self._skippable = n_bets == 0 and self.s.chat.skip_prompt_every_s > 0   # never with real bets
        try:
            result = await self.watch_fight()
        finally:
            self._skippable = False

        t0 = time.perf_counter()
        settlements = self.svc.settle(result)
        self.stats.settle_ms.append((time.perf_counter() - t0) * 1000)
        self.stats.bonus_paid += sum(sum(s.bonus.values()) for s in settlements)
        refunded = getattr(self.svc, "last_refunded", result.aborted or result.winner is None)
        if refunded:
            self.stats.refunded += 1
        else:
            self.stats.settled += 1
        skipped = result.aborted and result.reason == "skipped"
        self._victory_until = 0.0 if skipped else self.clock.now() + self.s.timing.victory_s
        # Now and then (the first result after follow_every_s, never on an ASCII-art result) a polite
        # follow request in chat and in small text on the victory screen.
        show_art = bool(self.art) and not self.s.chat.art_on_open and not (result.aborted or result.winner is None) \
            and self.roster.rng.random() < self.s.chat.art_chance
        now = self.clock.now()
        if self._last_follow is None:
            self._last_follow = now                  # the first ask comes follow_every_s after start
        ask_follow = (self.s.chat.announce and self.s.chat.follow_every_s > 0 and not show_art
                      and not (result.aborted or result.winner is None)
                      and now - self._last_follow >= self.s.chat.follow_every_s)
        if ask_follow:
            self._last_follow = now
        if getattr(self.roster, "allow_force", False) and not (result.aborted or result.winner is None):     # a forced fighter is done once it wins
            from .roster import FORCE_FILE, forced_fighter
            if forced_fighter() == (red if result.winner == "red" else blue).fighter.key:
                try:
                    os.remove(FORCE_FILE)
                except OSError:
                    pass
        self._set("settled", result=result.__dict__, follow=ask_follow,
                  victory_song=None if skipped else getattr(self.game, "victory_song", None),
                  outcomes={s.market: s.outcome for s in settlements},
                  winners=sum(1 for s in settlements for a in s.credits if s.outcome in ("won", "unopposed")))
        if self.s.chat.announce and not skipped:
            await self.clock.sleep(RESULT_CHAT_DELAY_S)     # chat is instant, the video is not
            if refunded:
                tie = seg(finish_text(result, red, blue))
                self.outbox.say(f"NO WINNER | {refund_text(result.reason)}{tie} | All bets refunded")
            elif result.winner is None:                  # a double KO that paid the tie bets
                top = getattr(self.svc, "last_top_win", None)
                won = f" | Biggest win: {at(self.svc.ledger.label(top[0]))} +{top[1]:,}" if top else ""
                self.outbox.say(f"TIE{seg(finish_text(result, red, blue))} | Tie bets pay out{won}")
            else:
                name = (red if result.winner == "red" else blue).fighter.name
                top = getattr(self.svc, "last_top_win", None)
                won = (f" | Biggest win: {at(self.svc.ledger.label(top[0]))} +{top[1]:,}" if top
                       else " | Nobody won credits this time")
                loser = (blue if result.winner == "red" else red).fighter.name
                how = seg(f"{loser} ran out of PP" if result.reason == "out of PP"
                          else "won with more HP left at the turn limit" if result.reason == "turn limit"
                          else "won with more HP left after neither side could do damage" if result.reason == "no damage"
                          else finish_text(result, red, blue))
                turns = f"{result.turns} turn" + ("" if result.turns == 1 else "s")
                self.outbox.say(f"WINNER | {name} in {turns}{how}{won}")
                if show_art:
                    # sometimes, with a result only. Bets for the next fight open right after it, so the
                    # picture ends with a call to bet: rows wrap at spaces, so this sits on its own row at the bottom.
                    self.outbox.say(self._pick_art() + " " + self._art_call())   # one message; the call wraps onto its own row
                if ask_follow:
                    self.outbox.say(self.s.chat.follow_text)
            to = self.s.economy.topup_to
            for aid in getattr(self.svc, "last_topups", []):
                who = self.svc.ledger.label(aid)
                self.outbox.crowd("pity", who, 0, f"{at(who)} was broke: here are {to:,} pity credits to get back in.",
                                  lambda xs: ", ".join(at(w) for w, _, _ in xs[:3])
                                  + f" and {len(xs) - 3:,} more were broke: here are {to:,} pity credits each to get back in.")
        self.check_ledger()

    def _pick_art(self) -> str:
        """A chat-art picture, never the same one twice in a row (Twitch drops repeated messages)."""
        from .pokedex import NOT_PICKED
        self._reload_art()
        pool = [a for a in self.art if a != self._last_art and self.art_names.get(a) not in NOT_PICKED] or self.art
        self._last_art = self.roster.rng.choice(pool)
        return self._last_art

    def _mascot(self) -> dict | None:
        """The Pokemon of the last chat-art picture, for the NEXT FIGHT corner mascot (None: no mascot)."""
        from .pokedex import dex
        name = self.art_names.get(self._last_art or "")
        n = dex(name)
        return {"name": name, "dex": n} if n else None

    def _art_call(self) -> str:
        """The call under a picture: "Pikachu says: Place your bets!" on its own row of the same message."""
        who = self.art_names.get(self._last_art or "")
        text = f"{who} says: Place your bets!" if who else "Place your bets!"
        # Hyphens and slashes are line-break points too ("Ho-Oh" broke after "Ho-", 2026-12-22): a
        # non-breaking hyphen (U+2011) and no slash keep the name on the call's row.
        text = text.replace("-", "\u2011").replace("/", "\u2011")
        # One unbreakable "word": middle dots (U+00B7) between the words. Twitch turns no-break spaces into
        # plain ones and breaks lines at blank braille, so dots are what keeps it whole; at normal chat widths
        # it is too wide to sit beside the last art row and wraps onto a row of its own under the picture.
        return "\u00b7".join(text.split(" "))

    async def watch_fight(self) -> FightResult:
        t = self.s.timing
        started = self.clock.now()
        last_beat, last_change = None, self.clock.now()
        last_st = None
        next_prompt = started + self.s.chat.skip_first_after_s
        while True:
            await self.clock.sleep(t.poll_interval_s)
            now = self.clock.now()
            if self._skippable:
                if self._skip_by:                      # house vs house only: end it, no winner, nothing to pay
                    self.stats.aborted += 1
                    self.outbox.say(f"{at(self._skip_by)} skipped the fight. Bets open on a new one!")
                    return FightResult(None, aborted=True, reason="skipped")
                if now >= next_prompt and self.s.chat.announce:
                    next_prompt = now + self.s.chat.skip_prompt_every_s
                    self.outbox.say("Nobody bet on this fight. Type 1 in chat to skip it and start "
                                    "betting on a new one!")
            st = await self.game.poll()
            now = self.clock.now()
            if st.log:
                self.bus.emit("battle_log", {"lines": st.log, "turn": st.turn})
            # The HP on screen, not the real HP: the game works a turn out seconds before it shows it.
            red_hp, blue_hp = getattr(st, "shown_hp_pct", None) or (st.red_hp_pct, st.blue_hp_pct)
            self.bus.emit("fight_tick", {"turn": st.turn, "red_hp_pct": red_hp, "blue_hp_pct": blue_hp,
                                         "shown_hp": getattr(st, "shown_hp", None),
                                         "moves": getattr(st, "moves", None) or []})
            if st.phase == "finished":
                why = getattr(st, "why", "")
                reason = (why or "draw") if st.winner is None else (why if why in WIN_REASONS else "")
                # A draw only pays tie bets when the game itself ended level (double KO, both out of PP,
                # equal HP at the turn limit). A stall, a no-damage fight or a turn-limit draw refunds.
                refund = st.winner is None and why not in REAL_DRAWS
                if refund:
                    self.stats.aborted += 1
                return FightResult(st.winner, st.turn, refund, reason,
                                   st.red_hp_pct, st.blue_hp_pct, dict(getattr(st, "kos", {}) or {}))
            last_st = st
            if st.heartbeat != last_beat:
                last_beat, last_change = st.heartbeat, now
            elif now - last_change > t.heartbeat_stall_s:
                return await self._abort("game stopped responding", restart=True, last=last_st)
            if now - started > t.fight_timeout_s:
                return await self._abort("fight took too long", restart=True, timeout=True, last=last_st)

    async def _abort(self, reason: str, restart: bool, timeout: bool = False, last=None) -> FightResult:
        self.stats.aborted += 1
        self.bus.emit("fight_aborted", {"match": self.svc.match_id, "reason": reason})
        if timeout and self._timeouts.add() >= self.s.health.timeout_alert_count:
            self.alerter.alert("warn", "Repeated fight timeouts", reason)
        if restart:
            self.stats.restarts += 1
            await self.game.reset()
            if self._restarts.add() >= 2:
                self.alerter.alert("error", "Game restarted twice within the alert window", reason)
        if last is not None:              # keep the real turn count and HP in the record (was always 0)
            return FightResult(None, last.turn, True, reason, last.red_hp_pct, last.blue_hp_pct)
        return FightResult(None, aborted=True, reason=reason)

    def check_ledger(self):
        problems = self.svc.ledger.quick_check()
        every = self.s.health.audit_every_matches
        if not problems and every and self.stats.matches % every == 0:
            if self.svc.ledger.path == ":memory:":
                problems = self.svc.ledger.audit()
            else:                              # reads the whole history: in a thread, so nothing on stream waits
                self._audit = asyncio.create_task(self._audit_disk())
        self._pause_if(problems)

    async def _audit_disk(self):
        try:
            self._pause_if(await asyncio.to_thread(self.svc.ledger.audit_disk))
        except Exception as exc:               # could not read it: say so, but that is not a wrong ledger
            self.alerter.alert("warn", "Ledger audit could not run", repr(exc))

    def _pause_if(self, problems: list[str]):
        if problems:
            self.svc.enabled = False
            self.alerter.alert("critical", "Ledger check failed: betting paused", "; ".join(problems))

    async def run(self, max_matches: int | None = None):
        refunded = self.svc.recover()
        if refunded:
            self.alerter.alert("warn", "Refunded matches left open by a restart", str(refunded))
        last = self.svc.ledger.db.execute("SELECT MAX(id) FROM matches").fetchone()[0]
        if last is not None:                # anyone already under the pity line (the owner, 2026-12-22)
            topped = self.svc.topup_broke(last)
            if topped:
                self.svc.ledger.flush()
            print(f"pity at startup: {len(topped)} topped up", flush=True)
        self.outbox.start()
        pump = asyncio.create_task(self.pump_chat())
        try:
            while not self._stop.is_set() and (max_matches is None or self.stats.matches < max_matches):
                try:
                    await self.run_match()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:          # never let one bad match stop the stream
                    level = getattr(exc, "alert_level", "error")   # e.g. a game restart is a warning
                    self.alerter.alert(level, "Match failed and was refunded",
                                       str(exc) if level != "error" else repr(exc))
                    if self.svc.state == "open":
                        self.svc.void_open(repr(exc))
                    elif self.svc.state == "locked":
                        self.svc.settle(FightResult(None, aborted=True, reason=repr(exc)))
                    await self.game.reset()
        finally:
            pump.cancel()
            await self.outbox.stop()

    def stop(self):
        self._stop.set()
