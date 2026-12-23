"""Health, recovery and alerts.

Three parts:

* Alerts go to a JSON-lines log through AlertRouter, which drops alerts below the minimum
  level and repeats the same alert at most once per cooldown with a count.
  The director's Alerter takes AlertRouter.send as a sender.

* StatusWriter runs inside the director and writes status.json every couple
  of seconds (atomic rename): state, match counts, betting on or paused, chat
  connection, last settlement time.

* Watchdog runs as its own process, so it survives a director crash. It starts
  the director, restarts it with backoff when it exits or its status file goes
  stale, and alerts on repeated restarts, chat down, no settlement for too
  long, betting paused, and low disk, memory or CPU headroom. Once a day it
  logs a summary.
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable

LEVELS = {"info": 0, "warn": 1, "error": 2, "critical": 3}


# ---------------------------------------------------------------- senders
def file_sender(path: str) -> Callable[[dict], None]:
    def send(a: dict):
        with open(path, "a") as fh:
            fh.write(json.dumps(a, default=str) + "\n")
    return send


class AlertRouter:
    """Level filter + per-title cooldown in front of the real senders. Senders run off the caller's thread."""

    def __init__(self, senders: list, min_level: str = "warn", cooldown_s: float = 900.0,
                 now: Callable[[], float] = time.time, background: bool = True):
        self.senders, self.min, self.cooldown, self.now = senders, LEVELS[min_level], cooldown_s, now
        self.background = background
        self._last: dict[str, float] = {}
        self._suppressed: dict[str, int] = {}
        self.sent: deque = deque(maxlen=200)
        self.failures = 0

    def send(self, a: dict):
        if LEVELS.get(a.get("level", "warn"), 1) < self.min and not a.get("force"):
            return False
        key, t = a["title"], self.now()
        if not a.get("force") and t - self._last.get(key, -1e18) < self.cooldown:
            self._suppressed[key] = self._suppressed.get(key, 0) + 1
            return False
        n = self._suppressed.pop(key, 0)
        if n:
            a = {**a, "detail": (a.get("detail") or "") + f" (this happened {n} more times since the last notification; repeats are not sent)"}
        self._last[key] = t
        self.sent.append(a)
        for s in self.senders:
            if self.background:
                try:
                    asyncio.get_running_loop().run_in_executor(None, self._safe, s, a)
                    continue
                except RuntimeError:
                    pass
            self._safe(s, a)
        return True

    def _safe(self, sender, a):
        try:
            sender(a)
        except Exception as exc:                # an alert channel failing must never stop the show
            self.failures += 1
            print(f"alert sender failed: {exc!r}", file=sys.stderr, flush=True)

    def alert(self, level: str, title: str, detail: str = "", force: bool = False):
        return self.send({"t": self.now(), "level": level, "title": title, "detail": detail, "force": force})


def build_router(settings, background: bool = True) -> AlertRouter:
    a = settings.alerts
    senders = []
    if a.log_path:
        senders.append(file_sender(a.log_path))
    return AlertRouter(senders, a.min_level, a.cooldown_s, background=background)


# ---------------------------------------------------------------- inside the director
class StatusWriter:
    """Writes status.json for the watchdog. Cheap: a few hundred bytes every couple of seconds."""

    def __init__(self, path: str, director, gateway=None, every_s: float = 2.0):
        self.path, self.d, self.gw, self.every = path, director, gateway, every_s
        self.last_settle: float | None = None
        self.last_state_change = time.time()
        self._task = None
        director.bus.on("settled", self._settled)
        director.bus.on("*", self._any)

    def _settled(self, kind, data):
        self.last_settle = time.time()

    def _any(self, kind, data):
        if kind not in ("receipt", "fight_tick", "battle_log"):
            self.last_state_change = time.time()

    def snapshot(self) -> dict:
        st = self.d.stats
        return {"t": time.time(), "pid": os.getpid(), "mode": self.d.s.mode, "state": self.d.state,
                "match": self.d.svc.match_id, "matches": st.matches, "settled": st.settled,
                "refunded": st.refunded, "aborted": st.aborted, "restarts": st.restarts,
                "betting_enabled": bool(self.d.svc.enabled), "last_settle": self.last_settle,
                "last_state_change": self.last_state_change,
                "viewers": self.d.svc.ledger.viewer_count(),
                "chat": self.gw.status() if self.gw is not None else None}

    def write(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(self.snapshot(), fh, default=str)
        os.replace(tmp, self.path)

    def start(self):
        async def loop():
            while True:
                try:
                    self.write()
                except Exception as exc:
                    print(f"status write failed: {exc!r}", file=sys.stderr)
                await asyncio.sleep(self.every)
        self._task = asyncio.get_running_loop().create_task(loop())
        return self

    def stop(self):
        if self._task:
            self._task.cancel()


# ---------------------------------------------------------------- system checks
def system_health(path: str = ".") -> dict:
    out = {}
    du = shutil.disk_usage(path)
    out["disk_free_pct"] = round(100 * du.free / du.total, 1)
    out["mem_free_pct"] = _windows_mem_free_pct() if os.name == "nt" else _linux_mem_free_pct()
    try:
        out["load_per_core"] = round(os.getloadavg()[0] / (os.cpu_count() or 1), 2)
    except (OSError, AttributeError):                     # Windows has no load average: check skipped
        out["load_per_core"] = None
    return out


def _linux_mem_free_pct():
    try:
        info = {}
        with open("/proc/meminfo") as fh:
            for ln in fh:
                k, v = ln.split(":", 1)
                info[k] = int(v.split()[0])
        return round(100 * info["MemAvailable"] / info["MemTotal"], 1)
    except (OSError, KeyError, ValueError):
        return None


def _windows_mem_free_pct():
    try:
        import ctypes

        class MemStatus(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + \
                       [(n, ctypes.c_ulonglong) for n in ("total", "avail", "pagetotal", "pageavail",
                                                          "virttotal", "virtavail", "extavail")]
        m = MemStatus()
        m.dwLength = ctypes.sizeof(MemStatus)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            return None
        return round(100 * m.avail / m.total, 1)
    except (AttributeError, OSError, ZeroDivisionError):
        return None


# ---------------------------------------------------------------- the watchdog process
@dataclass
class WatchState:
    started_at: float = 0.0
    restarts: deque = field(default_factory=deque)       # restart times
    attempt: int = 0
    next_start: float = 0.0
    chat_down_alerted: bool = False
    summary_day: str = ""
    totals: dict = field(default_factory=lambda: {"restarts": 0, "alerts": 0})
    last_matches: int = 0
    game_restarts: tuple = (0, 0)  # (director pid, game restarts it reported), to alert on new ones
    problems: dict = field(default_factory=dict)          # key -> [title, since, last sent]
    seen: tuple = ()                                      # (state, match) and when it last changed
    seen_at: float = 0.0


class Watchdog:
    """Supervises one director process. check() is a pure step so tests can drive it with a fake clock."""

    def __init__(self, settings, cmd: list[str] | None, router: AlertRouter, now: Callable[[], float] = time.time,
                 spawn=None, health: Callable[[], dict] | None = None, keeper=None, beat_path: str = ""):
        self.s, self.cfg, self.cmd, self.router, self.now = settings, settings.watchdog, cmd, router, now
        self.spawn = spawn or (lambda c: subprocess.Popen(c))
        self.health = health or (lambda: system_health(os.path.dirname(os.path.abspath(self.cfg.status_path))))
        self.proc = None
        self.w = WatchState()
        self.keeper, self.beat_path = keeper, beat_path

    # stream-down alerts (the owner, 2026-12-22): repeated at most every
    # REPEAT_S while it lasts, and one "Recovered" message when it clears. Planned restarts never get here.
    REPEAT_S = 600.0
    STALL_S = {"fighting": 660.0}         # a fight may run to fight_timeout_s (600) before it's refunded
    STALL_DEFAULT_S = 240.0
    OBS_DOWN_S = 120.0
    TWITCH_DOWN_S = 240.0

    def _problem(self, key, title, detail=""):
        t = self.now()
        p = self.w.problems.get(key)
        if p is None:
            self.w.problems[key] = p = [title, t, -1e18]
        if t - p[2] >= self.REPEAT_S:
            p[2] = t
            if self.router.alert("error", title, detail, force=True):
                self.w.totals["alerts"] += 1

    def _ok(self, key):
        p = self.w.problems.pop(key, None)
        if p is not None:
            self.router.alert("info", f"Recovered: {p[0]}", f"after {max(1, round((self.now() - p[1]) / 60))} min", force=True)

    def _alert(self, level, title, detail=""):
        if self.router.alert(level, title, detail):
            self.w.totals["alerts"] += 1

    def read_status(self) -> dict | None:
        try:
            with open(self.cfg.status_path) as fh:
                return json.load(fh)
        except (OSError, ValueError):
            return None

    # process control
    def start_child(self):
        if not self.cmd:
            return
        self.proc = self.spawn(self.cmd)
        self.w.started_at = self.now()

    def kill_child(self):
        p = self.proc
        if p is None:
            return
        try:
            if os.name == "nt" and isinstance(p, subprocess.Popen):
                # Windows has no SIGTERM: end the whole tree, or the emulator worker is left running
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
            else:
                p.send_signal(signal.SIGTERM)
            p.wait(timeout=10)
        except Exception:
            try:
                p.kill()
            except Exception:
                pass
        self.proc = None

    def _restart(self, why: str):
        t = self.now()
        self.kill_child()
        self.w.restarts.append(t)
        self.w.totals["restarts"] += 1
        while self.w.restarts and t - self.w.restarts[0] > self.cfg.restart_window_s:
            self.w.restarts.popleft()
        backoff = self.cfg.restart_backoff_s
        delay = backoff[min(self.w.attempt, len(backoff) - 1)]
        self.w.attempt += 1
        self.w.next_start = t + delay
        self.w.seen_at = 0.0                                # the new director starts its own clock
        self._problem("bot", "Stream down: the bot stopped and is restarting",
                      f"{why}; {len(self.w.restarts)} restart(s) in {self.cfg.restart_window_s / 60:.0f} min")

    def check(self) -> list[str]:
        """One watchdog pass. Returns what it did, for logs and tests."""
        t, cfg, did = self.now(), self.cfg, []
        # 1. process
        if self.cmd:
            if self.proc is None:
                if t >= self.w.next_start:
                    self.start_child()
                    did.append("started")
                return did
            code = self.proc.poll()
            if code is not None:
                self.proc = None
                self._restart(f"director exited with code {code}")
                return did + ["exited"]
        st = self.read_status()
        grace = cfg.stale_s + 30
        if st is None or t - st.get("t", 0) > cfg.stale_s:
            if self.cmd and t - self.w.started_at > grace:
                self._restart("status file stale" if st else "no status file")
                return did + ["stale"]
            if not self.cmd and st is not None:
                self._alert("error", "Director status is stale", f"last update {t - st.get('t', 0):.0f}s ago")
                did.append("stale")
            return did
        self._ok("bot")
        self._stream_checks(st, t)
        if self.w.attempt and t - self.w.started_at > 300:
            self.w.attempt = 0                                  # healthy for 5 minutes: reset backoff
        # 2. director health
        pid, n = st.get("pid", 0), st.get("restarts", 0)
        seen_pid, seen = self.w.game_restarts
        if n > (seen if pid == seen_pid else 0):
            self._problem("game", "Stream stalled: the game crashed and is restarting",
                          f"the emulator was restarted {n} time(s) in this run; the match in progress was refunded")
            did.append("game_restart")
        self.w.game_restarts = (pid, n)
        if not st.get("betting_enabled", True):
            self._alert("critical", "Betting is paused", "the director paused betting (ledger check); fights continue")
            did.append("paused")
        last = st.get("last_settle") or self.w.started_at or st.get("t")
        if last and t - last > cfg.no_settle_alert_s:
            self._alert("error", "No match settled recently", f"last settlement {int((t - last) / 60)} min ago; state {st.get('state')}")
            did.append("no_settle")
        chat = st.get("chat") or {}
        down = chat.get("down_since")
        if chat and not chat.get("connected", True) and down and t - down > cfg.chat_down_alert_s:
            if not self.w.chat_down_alerted:
                self._alert("error", "Chat connection down", f"down for {int(t - down)}s; reconnecting with backoff")
                self.w.chat_down_alerted = True
            did.append("chat_down")
        elif chat.get("connected", True) and self.w.chat_down_alerted:
            self._alert("info", "Chat connection back", "", )
            self.w.chat_down_alerted = False
        # 3. machine
        h = self.health()
        if h.get("disk_free_pct") is not None and h["disk_free_pct"] < cfg.disk_free_min_pct:
            self._alert("critical", "Disk nearly full", f"{h['disk_free_pct']}% free")
            did.append("disk")
        if h.get("mem_free_pct") is not None and h["mem_free_pct"] < cfg.mem_free_min_pct:
            self._alert("error", "Memory nearly full", f"{h['mem_free_pct']}% available")
            did.append("mem")
        if h.get("load_per_core") is not None and h["load_per_core"] > cfg.load_per_core_max:
            self._alert("warn", "CPU overloaded", f"load {h['load_per_core']} per core")
            did.append("cpu")
        # 4. daily summary
        now_dt = datetime.fromtimestamp(t, timezone.utc)
        day = now_dt.strftime("%Y-%m-%d")
        if now_dt.hour == cfg.daily_summary_hour_utc and self.w.summary_day != day:
            self.w.summary_day = day
            m = st.get("matches", 0)
            self.router.alert("info", f"Daily summary {day}",
                              f"{m - self.w.last_matches} matches since last summary ({st.get('settled', 0)} settled, "
                              f"{st.get('refunded', 0)} refunded in this run), {st.get('viewers', 0)} viewers, "
                              f"{self.w.totals['restarts']} restarts, {self.w.totals['alerts']} alerts, "
                              f"disk {h.get('disk_free_pct')}% free", force=True)
            self.w.last_matches = m
            did.append("summary")
        return did

    def _stream_checks(self, st: dict, t: float):
        # a match that stops moving: the same state and match for too long
        cur = (st.get("state"), st.get("match"))
        if cur != self.w.seen or not self.w.seen_at:
            self.w.seen, self.w.seen_at = cur, t
            self._ok("game")
        limit = self.STALL_S.get(cur[0], self.STALL_DEFAULT_S)
        if cur[0] != "restart_wait" and t - self.w.seen_at > limit:
            self._problem("stall", "Stream stalled: the match isn't moving",
                          f"stuck in {cur[0]} on match {cur[1]} for {int((t - self.w.seen_at) / 60)} min")
        else:
            self._ok("stall")
        k = self.keeper
        if k is None:
            return
        since = k.last_active or k.started
        if t - since > self.OBS_DOWN_S:
            self._problem("obs", "Stream down: OBS isn't streaming",
                          f"no stream output for {int((t - since) / 60)} min (OBS closed, crashed or disconnected)")
            return
        self._ok("obs")
        if k.twitch_ok_at and t - k.twitch_ok_at < 300:     # only when Twitch's API is answering
            live = k.twitch_live_at or k.started
            if t - live > self.TWITCH_DOWN_S:
                self._problem("twitch", "Stream down: Twitch shows the channel offline",
                              f"OBS is sending, but Twitch hasn't listed the stream for {int((t - live) / 60)} min")
            else:
                self._ok("twitch")

    def beat(self):
        if self.beat_path:
            try:
                with open(self.beat_path, "w") as fh:
                    fh.write(str(os.getpid()))
            except OSError:
                pass

    async def run(self):
        self.router.alert("info", "Watchdog started", " ".join(self.cmd or []), force=True)
        try:
            while True:
                self.beat()
                try:
                    did = self.check()
                    if did:
                        print(f"watchdog: {','.join(did)}", file=sys.stderr, flush=True)
                except Exception as exc:
                    self._alert("error", "Watchdog check failed", repr(exc))
                await asyncio.sleep(self.cfg.check_every_s)
        finally:
            self.kill_child()
