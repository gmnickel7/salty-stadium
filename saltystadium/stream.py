"""Stream-side entry point: director + chat gateway + overlay + status file, and the watchdog.

  python -m saltystadium.stream serve --viewers 30          private mode, simulated game and viewers,
                                                            overlay at http://127.0.0.1:8377/,
                                                            test chat at http://127.0.0.1:8377/panel
  python -m saltystadium.stream watchdog -- python -m saltystadium.stream serve
                                                            supervise the director, alert on trouble
  python -m saltystadium.stream alert-test                  write one test alert to the alert log

Nothing connects to Twitch unless gateway.twitch_enabled = true is set in the
settings file (or --live is given) and a secrets file exists.
"""
from __future__ import annotations

import argparse
import json
import time
import asyncio
import os
import random
import signal
import sys

from . import config, markets
from .alerts import Alerter
from .betting import BettingService
from .clock import Clock
from .director import Director
from .events import EventBus, JsonlSink
from .gateway import Gateway, LocalTransport
from .ledger import Ledger
from .moderation import AutoModerator
from .overlay import OverlayServer, OverlayState
from .roster import Roster
from .sim import SimGame, SimViewers
from .watchdog import StatusWriter, Watchdog, build_router


class BanAlerts:
    """One alert per chat-filter action (ban, timeout, flag), up to 5 in 10 minutes. In a bot raid
    the rest become one alert per 10 minutes: hundreds would bury the ones that matter."""
    LIMIT, WINDOW_S = 5, 600.0

    def __init__(self, alerter, now=time.monotonic):
        self.alerter, self.now = alerter, now
        self.start, self.sent, self.held = -1e9, 0, []

    def __call__(self, user, user_id, why, text, action="banned"):
        t = self.now()
        if t - self.start >= self.WINDOW_S:
            held, self.start, self.sent, self.held = self.held, t, 0, []
            if held:
                self.alerter.alert("warn", f"Banned or timed out {len(held)} more accounts", ", ".join(held[:20]))
        if self.sent < self.LIMIT:
            self.sent += 1
            short = action.split(" (")[0].split(";")[0]
            title = f"Banned {user}" if action == "banned" else f"Chat filter: {user} {short}"
            return self.alerter.alert("warn", title,
                                      f"{action}. Reason: {why}. Their message: {text[:150]}")
        self.held.append(f"{user} ({action.split(' (')[0].split(';')[0]})")
        if len(self.held) == 1:
            self.alerter.alert("warn", "Many chat-filter actions at once", "Looks like a bot raid. Further "
                               "bans and timeouts are listed together instead of one alert each.")


def timeout_notices(outbox):
    """Says each timeout notice through the bot's send limit. More than 3 at once (a raid) become one
    line, so they can't use up the messages that bets and results need."""
    return lambda text: outbox.crowd("timeout", "", 0, text, lambda xs:
                                     f"{len(xs)} accounts timed out: please no chat art or links here.")


def _load_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def build_stack(settings, viewers: int = 0, transport=None, game=None, echo: bool = False):
    """Everything the stream runs, wired the same way in every mode. Returns a dict of parts."""
    rng = random.Random(settings.seed)
    clock = Clock(settings.timing.time_scale)
    bus = EventBus()
    router = build_router(settings)
    ledger = Ledger(settings.db_path, settings.economy.starting_credits)
    svc = BettingService(ledger, markets.build(settings), settings, bus)
    roster = Roster(settings.roster_path, rng)
    if settings.mode == "live":                    # no half-made fighter goes on stream
        roster.allow_force = True
        left_out = roster.keep_complete(os.path.dirname(os.path.abspath(settings.roster_path)))
        for key, parts in left_out.items():
            print(f"roster: {key} left out until it has: {', '.join(parts)}", flush=True)
    game = game or SimGame(clock, rng, settings.timing.turn_cap)
    gw = Gateway(settings, transport or LocalTransport(echo=echo))
    director = Director(settings, svc, game, gw, roster, clock, bus, Alerter([router.send], quiet=not echo))
    gw.arrivals.append(director.welcome)           # newcomers get credits on arrival, not on first bet
    crowd = (SimViewers(viewers, bus, gw.feed("sim"), clock, rng, settings.timing.bet_window_s)
             if viewers else None)
    state = OverlayState(bus, svc, clock.scale, settings.overlay.ticker_size)
    return {"director": director, "gateway": gw, "overlay_state": state, "router": router, "bus": bus,
            "crowd": crowd, "svc": svc, "clock": clock}


def real_game(gamedata: str):
    """The real Stadium 2 game host (emulator worker); builds the game on first use."""
    from .game.__main__ import _paths, ensure_prepared
    from .game.emuhost import EmuGame
    ensure_prepared(gamedata)
    return EmuGame(*_paths(gamedata))


def hide_bot(settings, gw, ledger):
    """The bot account is the coordinator, not a viewer: its lines are ignored, it never gets
    credits, and an account it got earlier is kept off the leaderboard."""
    from .twitch import load_secrets
    try:
        s = load_secrets(settings.gateway.secrets_path)
    except (OSError, ValueError):
        return
    for k in ("bot_user_id", "bot_login"):
        if s.get(k):
            gw.ignored.add(str(s[k]).lower())
    if s.get("broadcaster_user_id"):          # the channel owner: owner-only chat commands
        gw.owner_id = str(s["broadcaster_user_id"])
    for key in (f"id:{s.get('bot_user_id')}", str(s.get("bot_login", "")).lower()):
        if key in ledger.ids:
            ledger.ban(ledger.ids[key], "the bot account")


def apply_ban_list(settings, ledger) -> list[str]:
    """banned.txt next to the database: one login, display name or Twitch user id per line
    (# starts a comment). Those accounts lose their credits and their leaderboard spot."""
    path = os.path.join(os.path.dirname(os.path.abspath(settings.db_path)), "banned.txt")
    done = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for raw in f:
                who = raw.split("#", 1)[0].strip()
                aid = ledger.find(who) if who else None
                if aid is not None:
                    ledger.ban(aid, "ban list")
                    done.append(who)
    if done:
        print("ban list: " + ", ".join(done), flush=True)
    return done


async def serve(settings, viewers: int, matches: int | None, events: str | None = None, game=None):
    parts = build_stack(settings, viewers, game=game)
    d, gw = parts["director"], parts["gateway"]
    if events:
        d.bus.on("*", JsonlSink(events))
    tasks = []
    if settings.gateway.twitch_enabled:
        from .twitch import build_transport
        chat_events = os.path.join(os.path.dirname(os.path.abspath(settings.db_path)), "chat_events.jsonl")

        def on_chat_event(k, data):
            d.bus.emit(k, data)
            if k.startswith(("chat_", "irc_")):            # reconnects and errors, kept for tracing
                try:
                    with open(chat_events, "a", encoding="utf-8") as f:
                        f.write(json.dumps({"t": round(time.time(), 3), "kind": k, **data}) + "\n")
                except Exception:
                    pass
        tr = build_transport(settings, on_event=on_chat_event)
        gw.transport = tr
        gw.automod = AutoModerator(tr, settings.gateway.admin_ids)   # bans go through the Twitch transport
        gw.post_enabled = not gw.private or settings.gateway.private_post   # live always posts
        hide_bot(settings, gw, parts["svc"].ledger)
        tasks.append(asyncio.create_task(tr.run(gw)))
        tasks.append(asyncio.create_task(tr.poll_presence(gw)))
        gw.log_path = os.path.join(os.path.dirname(os.path.abspath(settings.db_path)), "chat_in.jsonl")
        if getattr(settings.gateway, "irc_backup", True):  # second chat feed: a line one feed misses still counts
            from .twitch import IrcReader, load_secrets
            try:
                channel = load_secrets(settings.gateway.secrets_path).get("broadcaster_login", "")
            except (OSError, ValueError):
                channel = ""
            if channel:
                gw.irc = IrcReader(channel, on_event=on_chat_event)
                tasks.append(asyncio.create_task(gw.irc.run(gw)))
    if settings.mode == "live":                     # credits backup every 12 hours (the owner)
        from .backup import every
        tasks.append(asyncio.create_task(every(settings.db_path)))
    gw.presence.append(d.on_presence)               # 5 credits per 5 minutes in chat
    gw.automod.on_flag.append(d.ban)                # spammers lose their credits and leaderboard spot
    am = gw.automod                                  # ban ladder rules: see moderation.py (the owner)
    am.strikes_path = os.path.join(os.path.dirname(os.path.abspath(settings.db_path)), "strikes.json")
    am.strikes = _load_json(am.strikes_path)
    led = d.svc.ledger
    proxy = set()                  # Twitch user ids set privately

    def _top_or_proxy(uid: str) -> bool:
        if uid in proxy:
            return True
        aid = led.ids.get(f"id:{uid}")
        return aid is not None and aid in {a for _, a in __import__("heapq").nlargest(
            5, ((b, a) for a, b in led.balances.items() if a not in led.system_ids and a not in led.hidden))}
    am.spared.append(_top_or_proxy)
    am.say = timeout_notices(d.outbox)
    am.on_action.append(BanAlerts(d.alerter))      # one alert per action, merged in a bot raid
    apply_ban_list(settings, d.svc.ledger)
    server = await OverlayServer(parts["overlay_state"], settings, gw).start()
    status = StatusWriter(settings.watchdog.status_path, d, gw, settings.watchdog.status_every_s).start()
    print(f"overlay:   {server.url}   (OBS browser source, 1920x1080)", flush=True)
    print(f"preview:   {server.url}?preview", flush=True)
    if server.panel:
        print(f"test chat: {server.url}panel", flush=True)
    # Stop promptly: cancel the run. A match left open is voided and a locked one refunded on the next
    # start (BettingService.recover), the same path as a crash, so no credits are lost.
    loop = asyncio.get_running_loop()
    main = asyncio.current_task()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, main.cancel)
        except (NotImplementedError, RuntimeError):
            pass
    try:
        await d.run(matches)
    except asyncio.CancelledError:
        print("stopped", flush=True)
    finally:
        status.write()
        status.stop()
        for t in tasks:
            t.cancel()
        gw.flush_log()
        await server.stop()
        d.svc.ledger.close()
        if hasattr(d.game, "close"):
            await d.game.close()


def main(argv=None):
    from .priority import boost
    boost()
    argv = list(sys.argv[1:] if argv is None else argv)
    child = None
    if "--" in argv:
        i = argv.index("--")
        argv, child = argv[:i], argv[i + 1:]
    p = argparse.ArgumentParser(prog="saltystadium.stream")
    p.add_argument("command", choices=("serve", "watchdog", "alert-test"))
    p.add_argument("--settings")
    p.add_argument("--viewers", type=int, default=30)
    p.add_argument("--matches", type=int)
    p.add_argument("--scale", type=float, help="time scale; 0.1 runs 10x faster")
    p.add_argument("--port", type=int)
    p.add_argument("--db")
    p.add_argument("--events")
    p.add_argument("--fresh", action="store_true", help="start with an empty database")
    p.add_argument("--game", choices=("sim", "real"), default="sim", help="real = Pokemon Stadium 2 in the emulator")
    p.add_argument("--gamedata", default="gamedata", help="real game: folder for the built ROM and saves")
    p.add_argument("--live", action="store_true", help="live mode: Twitch chat on, real viewers, full game sound")
    args = p.parse_args(argv)
    settings = config.load(args.settings)
    if args.live:
        settings.mode = "live"
        settings.gateway.twitch_enabled = True
        settings.audio.volume_pct = 100
        args.viewers = 0
        if not args.db:                          # real viewers' balances never mix with test runs
            settings.db_path = "live.db"
    os.environ["SALTY_VOLUME"] = str(settings.audio.volume_pct)   # the emulator worker reads this
    os.environ["SALTY_AUDIO_DEVICE"] = settings.audio.output_device
    if args.db:
        settings.db_path = args.db
    if args.port is not None:
        settings.overlay.port = args.port
    if args.command == "serve":
        if settings.mode == "simulation":
            settings.mode = "private"            # serve is the private test mode: real overlay, local chat
        if args.scale:
            settings.timing.time_scale = args.scale
        if args.fresh:
            for suffix in ("", "-wal", "-shm"):
                if os.path.exists(settings.db_path + suffix):
                    os.remove(settings.db_path + suffix)
        game = real_game(args.gamedata) if args.game == "real" else None
        asyncio.run(serve(settings, args.viewers, args.matches, args.events, game))
    elif args.command == "watchdog":
        cmd = child or [sys.executable, "-m", "saltystadium.stream", "serve"] + (
            ["--settings", args.settings] if args.settings else [])
        asyncio.run(Watchdog(settings, cmd, build_router(settings)).run())
    else:
        r = build_router(settings, background=False)
        r.alert("info", "Salty Stadium test alert", "If you can read this, alerts work.", force=True)
        print(f"sent to {len(r.senders)} channel(s); failures: {r.failures}")


if __name__ == "__main__":
    main()
