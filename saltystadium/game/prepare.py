"""Build the game ROM and the 'ready' savestate the worker starts every fight from.

usage: python3 prepare.py BASEROM OUTDIR
Writes OUTDIR/salty.z64 and OUTDIR/ready.st (both stay on this machine; never commit them).
The ready state is Free Battle, 1P vs 2P, Anything Goes, rentals for both sides, both
team orders chosen, both paused on "Is this OK?" (A on both pads starts the battle)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rombuild
from m64 import Emu

# (buttons, frames to wait after[, port]) from power-on; found and checked with screenshots.
# 1P vs 2P so both sides are driven by scripted pads (random moves on both sides).
PATH = [(None, 200),
        ("A", 40), ("DOWN", 30), ("A", 60), ("A", 90),   # 1P, then 2P as the opponent, Anything Goes
        ("A", 90),                                       # stage Free Battle -> 1P entry screen
        ("RIGHT", 20), ("RIGHT", 20), ("A", 120)]        # Rental Only
PICK = [("A", 40), ("A", 60)]
PICK6 = PICK * 6   # the cursor moves on to the next entry by itself after each pick


def on2(seq):
    return [(b, w, 1) for b, w in seq]


OK_2P_ENTRY = [("A", 150)] + on2([("RIGHT", 20), ("RIGHT", 20), ("A", 120)])   # 1P OK, then 2P: Rental Only
TO_ORDER = on2([("A", 150)]) + [("w", 150), ("w", 150)]                        # 2P OK, wait for team order
ALL6 = [("B", 30), ("L_CBTN", 30), ("U_CBTN", 30), ("A", 30), ("D_CBTN", 30), ("R_CBTN", 60)]
ORDER = ALL6 + on2(ALL6)        # every slot in order on both sides -> both show "Is this OK?"


CHARACTERS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "characters.yaml")
CHAR_PACKAGES = {"numpy": "numpy", "yaml": "pyyaml", "crunch64": "crunch64"}


def _ensure_char_packages():
    """The colour characters need numpy, PyYAML and crunch64; install them for this user once."""
    import importlib.util
    import subprocess
    missing = [pip for mod, pip in CHAR_PACKAGES.items() if importlib.util.find_spec(mod) is None]
    if missing:
        print("Installing", ", ".join(missing), "(once)...", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "--user", *missing], check=True)
        # A first --user install creates the user site folder after Python started, so this
        # process doesn't have it on sys.path yet (seen on Windows). Add it and refresh caches.
        import importlib
        import site
        user_site = site.getusersitepackages()
        if os.path.isdir(user_site) and user_site not in sys.path:
            site.addsitedir(user_site)
        importlib.invalidate_caches()
        still = [pip for mod, pip in CHAR_PACKAGES.items() if importlib.util.find_spec(mod) is None]
        if still:
            raise SystemExit("Installed but still not importable: " + ", ".join(still)
                             + ". Run the button again.")


def main(base, outdir, characters=CHARACTERS):
    os.makedirs(outdir, exist_ok=True)
    rom = os.path.join(outdir, "salty.z64")
    chars = os.path.abspath(characters) if characters and os.path.exists(characters) else None
    if chars:
        _ensure_char_packages()
    print(rombuild.build(base, rom, characters=chars))
    e = Emu(rom, workdir=os.path.join(outdir, "emu"), count_per_op=1)

    def run(seq, tag):
        for btn, wait, *port in seq:
            if btn in (None, "w"):
                e.step(wait)
            else:
                e.press(btn, frames=4, after=wait, port=port[0] if port else 0)
        e.screenshot(os.path.join(outdir, f"prep_{tag}.png"))

    run(PATH, "1_rentals_1p")
    run(PICK6, "2_picked_1p")
    run(OK_2P_ENTRY, "3_rentals_2p")
    run(on2([("DOWN", 30)] + PICK6), "4_picked_2p")   # 2P starts a row lower: its lead differs from 1P's
    run(TO_ORDER, "5_order")
    run(ORDER, "6_ready")
    e.save_state(os.path.join(outdir, "ready.st"))
    e.stop()
    print("ready state written")


if __name__ == "__main__":
    main(*sys.argv[1:4])
