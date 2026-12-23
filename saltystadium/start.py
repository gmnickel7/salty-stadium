"""One command for the whole private setup:

  python -m saltystadium.start [--viewers 30] [--record] [--no-obs]

1. builds the game the first time (about 3 minutes),
2. opens OBS on the stream scene (preview only; --record also records to runs/recordings),
3. runs the director on the real game with simulated viewers, the overlay and the test chat
   page, under the watchdog: a crash or a hang restarts it.

Private mode (default): nothing connects to Twitch and nothing is streamed. Stop ends everything.

  python -m saltystadium.start --live

goes live: the director runs in live mode with the Twitch chat bot (real viewers only, no simulated
ones, game sound at 100%) and OBS starts streaming to Twitch. Needs the bot signed in
(saltystadium.twitch_auth) and a stream key (saltystadium.obs streamkey). Stop ends the stream.
"""
from __future__ import annotations

import argparse
import asyncio
import os
import signal
import sys

from . import config, obs
from .watchdog import Watchdog, build_router


def director_cmd(a, gamedata: str) -> list[str]:
    cmd = [sys.executable, "-u", "-m", "saltystadium.stream", "serve", "--game", "real",
           "--gamedata", gamedata, "--viewers", str(a.viewers)]
    if a.settings:
        cmd += ["--settings", a.settings]
    if a.live:
        cmd.append("--live")
    return cmd


def main(argv=None) -> int:
    from .priority import boost, keep_awake
    boost()
    keep_awake()                      # no idle sleep while the stream runs
    p = argparse.ArgumentParser(prog="python -m saltystadium.start")
    p.add_argument("--settings")
    p.add_argument("--viewers", type=int, default=30)
    p.add_argument("--gamedata", default="gamedata", help="folder for the built ROM and saves")
    p.add_argument("--recordings", default="recordings")
    p.add_argument("--record", action="store_true", help="also record to the recordings folder")
    p.add_argument("--no-obs", action="store_true")
    p.add_argument("--live", action="store_true", help="go live on Twitch: chat bot on, OBS streams")
    p.add_argument("--game-display", help="Linux testing: X display the emulator draws on")
    a = p.parse_args(argv)
    settings = config.load(a.settings)
    if settings.mode == "simulation":
        settings.mode = "private"
    if a.live:
        from .twitch import load_secrets
        try:
            load_secrets(settings.gateway.secrets_path)
        except (OSError, ValueError) as exc:
            raise SystemExit(f"the chat bot isn't signed in ({exc}); use 'Connect the Twitch chat bot' first")
        if not obs.has_stream_key():
            raise SystemExit("no stream key saved; use 'Set Twitch stream key' first")
        a.viewers = 0
        print("GOING LIVE on Twitch: chat bot on, OBS will start streaming. Stop ends the stream.", flush=True)
    else:
        if settings.mode != "private":
            raise SystemExit("this button only runs private mode")
        if settings.gateway.twitch_enabled:
            raise SystemExit("Twitch is switched on in settings; this private button refuses to run with it")
    gamedata = os.path.abspath(a.gamedata)

    from .game.__main__ import ensure_prepared
    ensure_prepared(gamedata)                     # before the watchdog, so a 3-minute build isn't "stale"

    if os.name == "nt":
        os.environ.setdefault("SALTY_VIDEO_SIZE", "1440x1080")
    elif sys.platform == "darwin":                # fits a MacBook screen; OBS scales it to 1080p
        os.environ.setdefault("SALTY_VIDEO_SIZE", "960x720")
    viewer = None
    # A restart that keeps the stream up: OBS is left running (KEEP_OBS flag) and adopted here.
    # Its overlay shows the "Restarting" card meanwhile and reloads itself when this run is up.
    keep_flag = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runs", "keep_obs")
    already = obs.running_pids() if not a.no_obs else []
    if already:
        viewer = obs.Running(already[0])
        if getattr(obs, "MAC", False):
            obs.follow_game_window()              # the new game window goes into the kept OBS
        print("OBS: already running" + (" and streaming" if a.live else "") + "; kept as is", flush=True)
    elif not a.no_obs:
        obs.write_config(f"http://127.0.0.1:{settings.overlay.port}/", a.recordings, a.game_display)
        viewer = obs.launch(record=a.record, stream=a.live)
        print("OBS: stream scene open" + (", STREAMING to Twitch" if a.live else "")
              + (", recording" if a.record else "" if a.live else " (preview only)"), flush=True)
    for flag in (keep_flag, os.path.join(os.path.dirname(keep_flag), "restart_pending")):
        try:
            os.remove(flag)                       # the restart is done: bets may open again
        except OSError:
            pass

    runs = os.path.dirname(keep_flag)
    beat = os.path.join(runs, "watchdog_beat")
    router = build_router(settings)
    keeper = None
    cmd = director_cmd(a, gamedata)
    if a.game_display:                            # Linux testing: the emulator draws on its own display
        cmd = ["env", f"DISPLAY={a.game_display}"] + cmd
    print(f"overlay:   http://127.0.0.1:{settings.overlay.port}/", flush=True)
    print(f"test chat: http://127.0.0.1:{settings.overlay.port}/panel", flush=True)
    print("watchdog: running the director on the real game; restarts it on a crash or hang", flush=True)
    if os.name != "nt":                           # Stop on Linux sends SIGTERM: shut down like Ctrl+C
        signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    if a.live:                                    # Twitch's 48-hour cap and OBS dropping the stream
        from .streamkeeper import start_thread, twitch_live
        keeper = start_thread(obs.WEBSOCKET_PORT, twitch_live(settings.gateway.secrets_path))
    try:
        asyncio.run(Watchdog(settings, cmd, router, keeper=keeper, beat_path=beat if a.live else "").run())
    except KeyboardInterrupt:
        pass
    finally:
        if viewer is not None and not os.path.exists(keep_flag):   # Stop ends the stream; a restart doesn't
            obs._stop_obs(viewer)
    return 0


if __name__ == "__main__":
    sys.exit(main())
