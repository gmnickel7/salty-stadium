"""In-game preview of the characters: real screenshots from the emulator, five characters per sheet.

usage: python -m saltystadium.game.showcase [--characters FILE] [--only NAME ...] [--out DIR] [--rom BASEROM]

Builds the game with the characters file (default data/characters.yaml) into OUT/build, then
for each pair of characters starts a real battle (1P vs 2P) and takes a screenshot as each one
comes out. Writes OUT/showcase_NN.png (five characters each) and opens nothing.
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CHARS = os.path.join(HERE, "..", "..", "data", "characters.yaml")
SHOT_FRAMES = (220, 380)   # game frames after the battle starts: close-ups of 1P, then 2P, after the send-out


def _spec(c):
    from .fighters import gen2_stats, move_info
    ids, pps = zip(*(move_info(m) for m in ("Splash",) * 4))  # harmless: nobody faints mid-preview
    return {"species": c["slot"], "name": c["name"][:10], "moves": list(ids), "pp": list(pps),
            "stats": gen2_stats({})}


async def _shoot(rom, ready, chars, outdir):
    from .emuhost import EmuGame
    shots = []
    game = EmuGame(rom, ready)
    try:
        for k in range(0, len(chars), 2):
            a = chars[k]
            b = chars[k + 1] if k + 1 < len(chars) else chars[0]
            await game._call(cmd="load", red=_spec(a), blue=_spec(b))
            await game.start_fight()
            f0 = (await game.poll()).heartbeat
            for who, n in zip((a, b), SHOT_FRAMES):
                while (await game.poll()).heartbeat - f0 < n:
                    await asyncio.sleep(0.05)
                path = os.path.join(outdir, "shots", f"{who['name']}.png")
                await game.screenshot(path)
                shots.append((who, path))
                print("shot", who["name"], flush=True)
            await game.reset()
    finally:
        await game.close()
    return shots


def contact_sheets(shots, outdir, per_sheet=5):
    from PIL import Image, ImageDraw
    seen, ordered = set(), []
    for c, p in shots:
        if c["name"] not in seen and os.path.exists(p):
            seen.add(c["name"]); ordered.append((c, p))
    paths = []
    for k in range(0, len(ordered), per_sheet):
        group = ordered[k:k + per_sheet]
        ims = [Image.open(p).convert("RGB") for _, p in group]
        w, h = ims[0].size
        sheet = Image.new("RGB", (w * len(ims), h + 22), (18, 18, 20))
        d = ImageDraw.Draw(sheet)
        for i, ((c, _), im) in enumerate(zip(group, ims)):
            sheet.paste(im.resize((w, h)), (i * w, 22))
            base = c.get("base") or c.get("donor")
            d.text((i * w + 6, 5), f"{c['name']}  (body: {base})", fill=(235, 235, 235))
        path = os.path.join(outdir, f"showcase_{k // per_sheet + 1:02d}.png")
        sheet.save(path)
        paths.append(path)
    return paths


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m saltystadium.game.showcase")
    ap.add_argument("--characters", default=DEFAULT_CHARS)
    ap.add_argument("--only", nargs="*", help="character names (default: all)")
    ap.add_argument("--out", default="showcase")
    ap.add_argument("--rom", help="your Stadium 2 (USA) ROM (default: as for the game commands)")
    args = ap.parse_args(argv)
    sys.path.insert(0, HERE)
    import prepare
    from chars.apply import load_roster
    from .__main__ import find_rom
    chars = load_roster(args.characters)
    if args.only:
        want = {n.upper() for n in args.only}
        chars = [c for c in chars if c["name"].upper() in want]
    build = os.path.join(args.out, "build")
    os.makedirs(os.path.join(args.out, "shots"), exist_ok=True)
    remembered = os.path.join(os.path.dirname(os.path.abspath(args.out)), "gamedata", "rom_path.txt")
    if not args.rom and os.path.exists(remembered):  # the ROM the game buttons already use
        args.rom = open(remembered).read().strip()
    base = find_rom(build, args.rom)
    print(f"Building the game with {len(chars)} characters and the ready save (about 3 minutes)...", flush=True)
    if os.name != "nt" and not os.environ.get("DISPLAY"):
        import subprocess
        subprocess.run(["xvfb-run", "-a", "-s", "-screen 0 1024x768x24", sys.executable, "-u",
                        os.path.join(HERE, "prepare.py"), base, build, os.path.abspath(args.characters)],
                       check=True)
    else:
        prepare.main(base, build, args.characters)
    shots = asyncio.run(_shoot(os.path.join(build, "salty.z64"), os.path.join(build, "ready.st"),
                               chars, args.out))
    for p in contact_sheets(shots, args.out):
        print(p)
    if os.name == "nt":
        os.startfile(os.path.abspath(args.out))


if __name__ == "__main__":
    main()
