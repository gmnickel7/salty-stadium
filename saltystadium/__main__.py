"""Command line entry point.

  python -m saltystadium sim      --matches 1000 --viewers 300   run fast simulated matches, then audit
  python -m saltystadium loadtest --viewers 5000 --matches 20    5,000 bettors all betting at once
  python -m saltystadium play     --viewers 30                   real-time run; type "name !b 100" to bet

Nothing here connects to Twitch. Live mode does not exist yet.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
import threading
import time

from . import config, markets
from .alerts import Alerter
from .betting import BettingService
from .chat import ChatMessage, LocalChat
from .clock import Clock
from .director import Director
from .events import EventBus, JsonlSink
from .ledger import Ledger
from .roster import Roster
from .sim import SimGame, SimViewers


def build(settings, viewers: int, burst: bool = False, echo: bool = False, quiet_alerts: bool = False):
    if settings.mode == "live":
        sys.exit("live mode is not available yet: the Twitch gateway is built in phase 6")
    rng = random.Random(settings.seed)
    clock = Clock(settings.timing.time_scale)
    bus = EventBus()
    ledger = Ledger(settings.db_path, settings.economy.starting_credits)
    svc = BettingService(ledger, markets.build(settings), settings, bus)
    roster = Roster(settings.roster_path, rng)
    game = SimGame(clock, rng, settings.timing.turn_cap)
    chat = LocalChat(echo=echo)
    director = Director(settings, svc, game, chat, roster, clock, bus, Alerter(quiet=quiet_alerts))
    crowd = SimViewers(viewers, bus, chat.inbox, clock, rng, settings.timing.bet_window_s, burst=burst) if viewers else None
    return director, crowd


def economy(ledger: Ledger) -> dict:
    users = [b for a, b in ledger.balances.items() if a not in ledger.system_ids]
    return {"viewers": len(users), "credits_held_by_viewers": sum(users),
            "richest": max(users, default=0), "at_or_below_100": sum(1 for b in users if b <= 100),
            "mint": ledger.balance(ledger.mint), "escrow": ledger.balance(ledger.escrow),
            "house": ledger.balance(ledger.house)}


def fresh_db(path: str):
    for suffix in ("", "-wal", "-shm"):
        if os.path.exists(path + suffix):
            os.remove(path + suffix)


async def _sim(args, settings):
    director, _ = build(settings, args.viewers, quiet_alerts=args.quiet)
    if args.events:
        director.bus.on("*", JsonlSink(args.events))
    t0 = time.perf_counter()
    every = max(1, args.matches // 10)
    director.bus.on("settled", lambda k, d: (not args.quiet and director.stats.matches % every == 0)
                    and print(f"  {director.stats.matches} matches...", flush=True))
    await director.run(args.matches)
    wall = time.perf_counter() - t0
    audit = director.svc.ledger.audit()
    report = {"wall_seconds": round(wall, 1), **director.stats.summary(), **economy(director.svc.ledger),
              "alerts": len(director.alerter.history), "ledger_audit": audit or "OK"}
    director.svc.ledger.close()
    return report


def _throughput(settings, n_users: int, n_cmds: int) -> dict:
    """Raw command handling speed with no event loop in the way."""
    settings.db_path = settings.db_path + ".bench"
    fresh_db(settings.db_path)
    director, _ = build(settings, 0, quiet_alerts=True)
    svc = director.svc
    svc.open("a", "b")
    rng = random.Random(1)
    lines = [(f"u{rng.randrange(n_users)}", rng.choice(("!b 10", "!g 25%", "!bet green all", "!tie 5", "!balance", "hi")))
             for _ in range(n_cmds)]
    t0 = time.perf_counter()
    for user, text in lines:
        director.handle(user, text)
    secs = time.perf_counter() - t0
    t1 = time.perf_counter()
    svc.lock()
    lock_ms = (time.perf_counter() - t1) * 1000
    from .markets import FightResult
    t2 = time.perf_counter()
    svc.settle(FightResult("red", 10))
    settle_ms = (time.perf_counter() - t2) * 1000
    audit = svc.ledger.audit()
    svc.ledger.close()
    fresh_db(settings.db_path)
    return {"commands": n_cmds, "commands_per_second": int(n_cmds / secs), "first_time_viewers": n_users,
            "lock_ms": round(lock_ms, 1), "settle_ms": round(settle_ms, 1), "ledger_audit": audit or "OK"}


async def _play(args, settings):
    director, _ = build(settings, args.viewers, echo=True)
    bus, svc = director.bus, director.svc

    def show(kind, d):
        if kind == "bets_open":
            r, b = d["red"], d["blue"]
            print(f"\n=== Match {d['match']}: BLUE {r['name']} {r['moves']}  vs  GREEN {b['name']} {b['moves']}")
            print(f"    bets open for {d['window_s']:.0f}s. Type: <name> !b 100   or  <name> !bal")
        elif kind == "bets_locked":
            w = d["pools"].get("winner", {})
            print(f"--- locked. blue {w.get('red')}  green {w.get('blue')}")
        elif kind == "receipt" and not d["user"].startswith("viewer"):
            print(f"    {d['user']}: {'OK' if d['ok'] else 'NO'} {d['text']}")
        elif kind == "settled":
            print(f"--- result {d['result']['winner'] or 'no winner'} in {d['result']['turns']} turns, {d['outcomes']}")
        elif kind == "fight_aborted":
            print(f"--- aborted: {d['reason']}")
    bus.on("*", show)
    loop = asyncio.get_running_loop()

    def reader():
        for line in sys.stdin:
            parts = line.strip().split(None, 1)
            if len(parts) == 2:
                loop.call_soon_threadsafe(director.chat.inbox.put_nowait, ChatMessage(parts[0], parts[1]))
    threading.Thread(target=reader, daemon=True).start()
    await director.run(args.matches)
    print(json.dumps(economy(svc.ledger)))


def main(argv=None):
    p = argparse.ArgumentParser(prog="saltystadium")
    p.add_argument("command", choices=("sim", "loadtest", "play"))
    p.add_argument("--settings", help="TOML settings file")
    p.add_argument("--matches", type=int)
    p.add_argument("--viewers", type=int)
    p.add_argument("--scale", type=float, help="time scale; 0.001 runs 1000x faster than real time")
    p.add_argument("--db", help="database path")
    p.add_argument("--seed", type=int)
    p.add_argument("--events", help="write events to this JSON-lines file")
    p.add_argument("--keep-db", action="store_true", help="continue an existing database")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)
    settings = config.load(args.settings)
    if args.seed is not None:
        settings.seed = args.seed
    if args.db:
        settings.db_path = args.db

    if args.command == "sim":
        args.matches = args.matches or 1000
        args.viewers = 300 if args.viewers is None else args.viewers
        settings.timing.time_scale = args.scale or 0.0005
        if not args.keep_db:
            fresh_db(settings.db_path)
        print(json.dumps(asyncio.run(_sim(args, settings)), indent=2))
    elif args.command == "loadtest":
        args.matches = args.matches or 20
        args.viewers = args.viewers or 5000
        settings.timing.time_scale = args.scale or 0.002
        settings.health.audit_every_matches = 5
        fresh_db(settings.db_path)
        bench = _throughput(config.load(args.settings, db_path=settings.db_path), args.viewers, 100_000)
        director, _ = build(settings, args.viewers, burst=True, quiet_alerts=True)
        t0 = time.perf_counter()
        asyncio.run(director.run(args.matches))
        wall = time.perf_counter() - t0
        audit = director.svc.ledger.audit()
        out = {"raw_throughput": bench,
               "end_to_end": {"wall_seconds": round(wall, 1), **director.stats.summary(),
                              **economy(director.svc.ledger), "ledger_audit": audit or "OK"}}
        director.svc.ledger.close()
        print(json.dumps(out, indent=2))
    else:
        args.viewers = 30 if args.viewers is None else args.viewers
        settings.timing.time_scale = args.scale or 1.0
        settings.mode = "private"
        if not args.keep_db:
            fresh_db(settings.db_path)
        asyncio.run(_play(args, settings))


if __name__ == "__main__":
    main()
