"""Real game host commands (Linux, needs mupen64plus, the arachnoid video plugin and xvfb).

  python -m saltystadium.game prepare [BASEROM] [--out DIR]   build the ROM and the ready savestate
                                                              (fight and run do this on first use)
  python -m saltystadium.game fight RED BLUE [--out DIR]      one real 1v1 by fighter key, prints the winner
  python -m saltystadium.game run [--matches N] [--out DIR]   the betting director on the real game,
                                                              simulated viewers, private (no Twitch)
DIR defaults to ./gamedata; it holds the built ROM and savestates. Never commit it.
Windows: the emulator is downloaded once (emu_setup.py) and plays in a window.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def _paths(out):
    return os.path.join(out, "salty.z64"), os.path.join(out, "ready.st")


def find_rom(out: str, given: str | None = None) -> str:
    """The user's Stadium 2 ROM: --rom, then the path remembered in OUT, then the project's rom
    folder, then a file picker. The builder checks the MD5, so a wrong file is refused there."""
    remembered = os.path.join(out, "rom_path.txt")
    candidates = [given, os.environ.get("SALTY_ROM")]
    if os.path.exists(remembered):
        candidates.append(open(remembered).read().strip())
    project = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
    candidates += [os.path.join(project, "rom", "baserom.us.z64"),
                   os.path.join(project, "Pokemon Stadium 2 (USA).n64")]
    rom = next((c for c in candidates if c and os.path.exists(c)), None)
    if not rom:
        try:
            import tkinter
            from tkinter import filedialog
            tkinter.Tk().withdraw()
            rom = filedialog.askopenfilename(title="Pick your Pokemon Stadium 2 (USA) ROM",
                                             filetypes=[("N64 ROM", "*.z64 *.n64 *.v64"), ("All files", "*.*")])
        except Exception:
            rom = None
    if not rom:
        sys.exit("No ROM found. Pass --rom PATH (Pokemon Stadium 2 USA, .z64 or .n64).")
    os.makedirs(out, exist_ok=True)
    with open(remembered, "w") as f:
        f.write(rom)
    return rom


def build_inputs_id() -> str:
    """Fingerprint of everything the ROM build reads besides the base ROM: hook tables, the
    character roster and its voice clips, and the builder code. A change rebuilds the ROM."""
    import hashlib
    data = os.path.abspath(os.path.join(HERE, "..", "..", "data"))
    files = [os.path.join(HERE, "rombuild.py"), os.path.join(HERE, "voices.py"),
             os.path.join(data, "characters.yaml")]
    for d in (os.path.join(HERE, "hooks"), os.path.join(data, "voices")):
        if os.path.isdir(d):
            files += sorted(os.path.join(d, f) for f in os.listdir(d) if f.endswith((".json", ".mort")))
    # fighter skins (head textures, shape) and the character builder: a skins-only change must rebuild too
    skip = ("portrait", "preview", "check")
    skins = os.path.join(data, "skins")
    if os.path.isdir(skins):
        for k in sorted(os.listdir(skins)):
            d = os.path.join(skins, k)
            if os.path.isdir(d):
                files += sorted(os.path.join(d, f) for f in os.listdir(d)
                                if f.endswith((".json", ".png")) and not f.startswith(skip))
    chars = os.path.join(HERE, "chars")
    if os.path.isdir(chars):
        files += sorted(os.path.join(chars, f) for f in os.listdir(chars) if f.endswith(".py"))
    h = hashlib.sha1()
    for f in files:
        if os.path.exists(f):
            h.update(os.path.relpath(f, data if f.startswith(data) else HERE).encode())
            with open(f, "rb") as fh:
                h.update(fh.read())
    return h.hexdigest()[:16]


def ensure_prepared(out: str, rom: str | None = None):
    """Build the ROM and the ready savestate the first time (about 3 minutes), and again
    whenever the build inputs change (build_id.txt in OUT remembers the last build)."""
    built, ready = _paths(out)
    stamp, want = os.path.join(out, "build_id.txt"), build_inputs_id()
    have = open(stamp).read().strip() if os.path.exists(stamp) else None
    _stock_names(out, rom)
    if os.path.exists(built) and os.path.exists(ready) and have == want:
        return
    _build(out, rom)
    with open(stamp, "w") as f:
        f.write(want)


def _stock_names(out: str, rom: str | None = None):
    """The stock Pokemon's names for the "X versus Y" line, cut from the game's own announcer
    (local only, git-ignored). Quick; skipped when the clips exist. Never stops a start."""
    try:
        sys.path.insert(0, HERE)
        from stock_voices import ensure_stock_names
        n = ensure_stock_names(find_rom(out, rom))
        if n:
            print(f"Cut {n} stock Pokemon names from the game's announcer.", flush=True)
    except Exception as e:  # a missing ROM is reported by the build itself
        print(f"(stock announcer names skipped: {e})", flush=True)


def _build(out: str, rom: str | None = None):
    base = find_rom(out, rom)
    print("Building the game ROM and the ready-to-fight save (about 3 minutes)...", flush=True)
    if os.name != "nt" and not os.environ.get("DISPLAY"):  # Linux without a screen: virtual display
        import subprocess
        subprocess.run(["xvfb-run", "-a", "-s", "-screen 0 1024x768x24", sys.executable, "-u",
                        os.path.join(HERE, "prepare.py"), base, out], check=True)
        return
    sys.path.insert(0, HERE)
    import prepare
    prepare.main(base, out)


async def _fight(args):
    from ..roster import Roster
    from .emuhost import EmuGame
    ensure_prepared(args.out, args.rom)
    rom, ready = _paths(args.out)
    roster = Roster(args.roster, random.Random(args.seed))
    by_key = {f.key: f for f in roster.fighters}
    red, blue = roster.pick()
    from ..roster import Corner
    if args.red:
        red = Corner(by_key[args.red], red.moves)
    if args.blue:
        blue = Corner(by_key[args.blue], blue.moves)
    game = EmuGame(rom, ready)
    t0 = time.time()
    await game.load_fight(red, blue)
    await game.start_fight()
    print("red ", red.describe(), "\nblue", blue.describe(), flush=True)
    try:
        while True:
            await asyncio.sleep(1)
            st = await game.poll()
            print(f"{time.time() - t0:6.1f}s turn {st.turn} red {st.red_hp_pct}% blue {st.blue_hp_pct}% {st.log or ''}",
                  flush=True)
            if st.phase == "finished":
                print(json.dumps({"winner": st.winner, "turns": st.turn, "seconds": round(time.time() - t0, 1)}))
                break
            if time.time() - t0 > args.timeout:
                print("timeout"); break
        if args.shot:
            await game.screenshot(args.shot)
    finally:
        await game.close()


async def _run(args):
    from .. import config
    from ..__main__ import build, economy, fresh_db
    from .emuhost import EmuGame
    ensure_prepared(args.out, args.rom)
    rom, ready = _paths(args.out)
    settings = config.load(args.settings)
    os.environ.setdefault("SALTY_VOLUME", str(settings.audio.volume_pct))
    settings.mode = "private"
    settings.db_path = os.path.join(args.out, "real_game.db")
    settings.timing.bet_window_s = args.bet_window
    settings.timing.heartbeat_stall_s = 30
    fresh_db(settings.db_path)
    director, _ = build(settings, args.viewers, quiet_alerts=True)
    director.game = EmuGame(rom, ready)
    director.bus.on("bets_open", lambda k, d: print(f"match {d.get('match')}: {d['red']['name']} {d['red']['moves']} vs "
                                                     f"{d['blue']['name']} {d['blue']['moves']}", flush=True))
    director.bus.on("settled", lambda k, d: print("settled", json.dumps(d, default=str)[:300], flush=True))
    t0 = time.time()
    try:
        await director.run(args.matches)
    finally:
        await director.game.close()
    print(json.dumps({"wall_s": round(time.time() - t0, 1), **director.stats.summary(),
                      **economy(director.svc.ledger), "ledger_audit": director.svc.ledger.audit() or "OK"}, indent=1))


def main():
    ap = argparse.ArgumentParser(prog="python -m saltystadium.game")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare"); p.add_argument("baserom", nargs="?"); p.add_argument("--out", default="gamedata")
    f = sub.add_parser("fight"); f.add_argument("red", nargs="?"); f.add_argument("blue", nargs="?")
    f.add_argument("--out", default="gamedata"); f.add_argument("--seed", type=int)
    f.add_argument("--roster", default=os.path.join(HERE, "..", "..", "data", "roster.toml"))
    f.add_argument("--timeout", type=float, default=900); f.add_argument("--shot"); f.add_argument("--rom")
    r = sub.add_parser("run"); r.add_argument("--matches", type=int, default=3)
    r.add_argument("--viewers", type=int, default=50); r.add_argument("--bet-window", type=float, default=10)
    r.add_argument("--out", default="gamedata"); r.add_argument("--settings"); r.add_argument("--rom")
    a = ap.parse_args()
    if a.cmd == "prepare":
        sys.path.insert(0, HERE)
        import prepare
        prepare.main(find_rom(a.out, a.baserom), a.out)
    elif a.cmd == "fight":
        asyncio.run(_fight(a))
    else:
        asyncio.run(_run(a))


if __name__ == "__main__":
    main()
