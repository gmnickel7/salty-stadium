"""EmuGame: the GameHost the director talks to, backed by worker.py in its own process.

The worker owns the emulator. A crash or hang there never takes the director
down: reset() kills the process and starts a fresh one from the ready savestate.
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys

from ..host import GameState
from ..roster import Corner
from .fighters import FighterSpec

HERE = os.path.dirname(os.path.abspath(__file__))
_PHASE = {"idle": "idle", "loaded": "intro", "starting": "fighting", "fighting": "fighting",
          "ending": "fighting", "finished": "finished"}


class GameRestarted(RuntimeError):
    """The emulator process had stopped (crash or kill) and was started again; the match in progress
    can't continue, so the director refunds it. An expected recovery, so it alerts as a warning."""
    alert_level = "warn"


class EmuGame:
    def __init__(self, rom: str, ready_state: str, display: str | None = None, realtime: bool = False,
                 reply_timeout_s: float = 20.0):
        self.rom, self.ready = rom, ready_state
        self.display = display or os.environ.get("DISPLAY")
        self.realtime = realtime
        self.reply_timeout_s = reply_timeout_s
        self.proc: asyncio.subprocess.Process | None = None
        self._io = asyncio.Lock()
        self._last = GameState("idle", 0)

    async def _spawn(self):
        cmd = [sys.executable, "-u", os.path.join(HERE, "worker.py"), self.rom, self.ready]
        if not self.display and os.name != "nt":
            xvfb = shutil.which("xvfb-run")
            if not xvfb:
                raise RuntimeError("no X display and no xvfb-run: install xvfb or set DISPLAY")
            cmd = [xvfb, "-a", "-s", "-screen 0 1024x768x24"] + cmd
        env = dict(os.environ, SALTY_REALTIME="1" if self.realtime else "0")
        self.proc = await asyncio.create_subprocess_exec(
            *cmd, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL, env=env)
        await self._read()  # {"ready": true}

    async def _read(self) -> dict:
        while True:
            line = await asyncio.wait_for(self.proc.stdout.readline(), self.reply_timeout_s * 3)
            if not line:
                raise RuntimeError("game worker exited")
            if line.startswith(b"{"):
                return json.loads(line)

    async def _call(self, **msg) -> dict:
        async with self._io:
            if self.proc is None or self.proc.returncode is not None:
                crashed = self.proc is not None             # None = first start or after reset()
                await self._spawn()
                if crashed and msg.get("cmd") not in ("load", "quit"):
                    raise GameRestarted("the game had stopped and was restarted; this match is refunded")
            self.proc.stdin.write((json.dumps(msg) + "\n").encode())
            await self.proc.stdin.drain()
            out = await asyncio.wait_for(self._read(), self.reply_timeout_s)
        if not out.get("ok"):
            raise RuntimeError(f"game worker: {out.get('error')}")
        return out

    # ---------------------------------------------------------------- GameHost
    async def load_fight(self, red: Corner, blue: Corner) -> None:
        out = await self._call(cmd="load", red=FighterSpec.from_corner(red).to_json(),
                               blue=FighterSpec.from_corner(blue).to_json())
        self.song = out.get("song")     # Stadium 2 music id playing during the bet window
        self.arena = out.get("arena_name")   # battle arena picked for this fight

    async def start_fight(self) -> None:
        self.victory_song = None
        out = await self._call(cmd="start")
        self.fight_song = out.get("song")   # Stadium 2 battle theme picked for this fight

    async def poll(self) -> GameState:
        try:
            s = await self._call(cmd="poll")
        except (RuntimeError, asyncio.TimeoutError):
            return GameState(self._last.phase, self._last.heartbeat)  # frozen heartbeat = hung
        if s.get("state") == "finished":
            self.victory_song = s.get("victory_song")   # Stadium 2 victory track playing on the victory screen
        hp = s.get("hp")
        pct = [round(100 * a / b, 1) if b else 0.0 for a, b in hp] if hp else [100.0, 100.0]
        self._last = GameState(_PHASE.get(s["state"], "idle"), s["heartbeat"], s.get("turns", 0),
                               pct[0], pct[1], s.get("winner"), s.get("log", []), s.get("why") or "",
                               s.get("kos") or {}, moves=s.get("moves") or [])
        shown = s.get("shown")
        if shown and hp:                # the HP bars on screen; the real HP runs seconds ahead of the picture
            self._last.shown_hp_pct = [round(min(100.0, 100 * v / m), 1) if m else 0.0 for v, (_, m) in zip(shown, hp)]
        if hp:                          # the same in HP points; a finished fight shows its final HP
            self._last.shown_hp = [min(int(v), m) for v, (_, m) in zip(shown or [h[0] for h in hp], hp)]
        return self._last

    async def screenshot(self, path: str) -> None:
        await self._call(cmd="shot", path=os.path.abspath(path))

    async def reset(self) -> None:
        if self.proc and self.proc.returncode is None:
            self.proc.kill()
            await self.proc.wait()
        self.proc = None
        self._last = GameState("idle", 0)

    async def close(self) -> None:
        if self.proc and self.proc.returncode is None:
            try:
                await asyncio.wait_for(self._call(cmd="quit"), 5)
            except Exception:
                pass
            await self.reset()
