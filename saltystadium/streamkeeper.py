"""Keeps the Twitch broadcast up (the owner, 2026-12-21).

Twitch ends any single broadcast at 48 hours. At the first match end after 47 hours this does a
planned quick stop and start of the stream (bets paused with the usual restart notice), and if
OBS ever stops streaming on its own while we are live, it starts the stream again. OBS's own
auto-reconnect (basic.ini Reconnect) still handles short network blips first.
Talks to OBS over its local websocket; any failure is logged and retried, never fatal."""
from __future__ import annotations

import json
import os
import threading
import time

RUNS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runs")
PLAN_AFTER_S = 47 * 3600
DOWN_GRACE_S = 60          # OBS reconnects by itself first; after this long down, start it again
PARK_TIMEOUT_S = 20 * 60   # waiting for the match to end: give up waiting after this and go anyway
SAY = "Twitch ends streams after 48 hours, so we're starting a fresh one. Back in about a minute, balances are safe!"


class StreamKeeper:
    def __init__(self, connect, runs: str = RUNS, clock=time.time, sleep=time.sleep, log=print,
                 plan_after_s: float = PLAN_AFTER_S):
        self.connect, self.runs, self.clock, self.sleep, self.log = connect, runs, clock, sleep, log
        self.plan_after_s = plan_after_s
        self.down_since = None
        self.planned_at = None
        self.stop = threading.Event()
        # health for the watchdog's alerts (the owner, 2026-12-22): when OBS last said it was streaming,
        # and when Twitch last said the channel was live (twitch_check: () -> True/False, None = unknown)
        self.started = clock()
        self.last_active = None
        self.twitch_check = None
        self.twitch_live_at = None
        self.twitch_ok_at = None

    # files shared with the director
    def _flag(self):
        return os.path.join(self.runs, "restart_pending")

    def _notice(self):
        return os.path.join(self.runs, "restart_notice.json")

    def _state(self) -> str:
        try:
            with open(os.path.join(self.runs, "status.json"), encoding="utf-8") as f:
                return json.load(f).get("state", "")
        except (OSError, ValueError):
            return ""

    def _plan(self):
        with open(self._notice(), "w", encoding="utf-8") as f:
            json.dump({"eta_min": 1, "at": self.clock(), "adding": ["A fresh Twitch stream (48-hour limit)"],
                       "say": SAY}, f)
        open(self._flag(), "w").close()
        self.planned_at = self.clock()
        self.log("streamkeeper: 47 hours live, planned stream restart at the next match end")

    def _clear(self):
        for p in (self._flag(), self._notice()):
            try:
                os.remove(p)
            except OSError:
                pass
        self.planned_at = None

    def _restart_stream(self, ws):
        ws.request("StopStream")
        for _ in range(60):
            self.sleep(1)
            if not ws.request("GetStreamStatus").get("outputActive"):
                break
        self.sleep(3)
        ws.request("StartStream")
        for _ in range(60):
            self.sleep(1)
            if ws.request("GetStreamStatus").get("outputActive"):
                break
        self.log("streamkeeper: fresh Twitch stream started")

    def step(self):
        """One check. Returns nothing; every OBS error is the caller's to log."""
        ws = self.connect()
        try:
            st = ws.request("GetStreamStatus")
            active, reconnecting = st.get("outputActive"), st.get("outputReconnecting")
            if self.planned_at is not None:
                if self._state() == "restart_wait" or self.clock() - self.planned_at > PARK_TIMEOUT_S:
                    try:
                        self._restart_stream(ws)
                    finally:
                        self._clear()
                        self.down_since = None
                elif not os.path.exists(self._flag()):      # someone else restarted meanwhile
                    self.planned_at = None
                return
            if active:
                self.last_active = self.clock()
                self.down_since = None
                if (st.get("outputDuration") or 0) / 1000 >= self.plan_after_s:
                    self._plan()
                return
            if reconnecting:
                return
            now = self.clock()
            if self.down_since is None:
                self.down_since = now
            elif now - self.down_since >= DOWN_GRACE_S:
                self.log("streamkeeper: OBS was not streaming, starting the stream again")
                ws.request("StartStream")
                self.down_since = None
        finally:
            ws.close()

    def run(self, every_s: float = 20.0):
        while not self.stop.is_set():
            try:
                self.step()
            except Exception as e:          # OBS restarting, websocket not up yet...: try again later
                self.log(f"streamkeeper: {e!r}")
            self._check_twitch()
            self.stop.wait(every_s)

    def _check_twitch(self, every_s: float = 60.0):
        now = self.clock()
        if self.twitch_check is None or (self.twitch_ok_at and now - self.twitch_ok_at < every_s):
            return
        try:
            live = self.twitch_check()
        except Exception as e:
            self.log(f"streamkeeper: twitch check failed: {e!r}")
            return
        if live is None:
            return
        self.twitch_ok_at = now
        if live:
            self.twitch_live_at = now


def twitch_live(secrets_path: str):
    """() -> True if Twitch lists the channel as live, False if not, None if it can't tell."""
    def check():
        from .twitch import load_secrets
        from .twitch_channel import _call
        s = load_secrets(secrets_path)                   # read fresh: the bot refreshes the token
        st, data = _call(s, "GET", f"/streams?user_id={s['broadcaster_user_id']}")
        return bool(data.get("data")) if st == 200 and isinstance(data, dict) else None
    return check


def start_thread(port: int = 4455, twitch_check=None) -> StreamKeeper:
    from .obs_socket import OBSSocket
    from .obs import websocket_password
    keeper = StreamKeeper(lambda: OBSSocket(websocket_password(), port=port))
    keeper.twitch_check = twitch_check
    threading.Thread(target=keeper.run, name="streamkeeper", daemon=True).start()
    return keeper
