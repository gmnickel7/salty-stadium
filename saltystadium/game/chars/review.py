"""Quality gate for fighters: nobody should have to look at every fighter by hand.

    python -m chars.review sheet KEY [KEY ...] [--shots DIR] [--refs DIR] [--data DIR]
    python -m chars.review frame SHOT.png [SHOT.png ...]
    python -m chars.review verdict KEY pass|fail "notes" [--reviewer NAME] [--frame SHOT,SHOT] [--data DIR]
    python -m chars.review status [KEY ...] [--data DIR]

sheet   writes data/review/<key>.png: the fighter exactly as viewers see it (the NEXT FIGHT cut-out at
        overlay size, the in-game send-out close-up, the head up close at game resolution) next to
        two reference photos, plus CHECKLIST below. An independent reviewer (not the builder) looks
        at the sheet and answers with `verdict`.
frame   the automatic framing check: the fighter's whole head must be inside the picture (no part
        of the figure touching the top edge) in every shot given (send-out, battle, winner).
verdict records the reviewer's answer in data/review/<key>.json with a fingerprint of the fighter's
        look; --frame runs the framing check on those shots and fails the verdict if a head is cut
        off. add_fighter's handover zip refuses any fighter without a passing verdict for its
        current look, so a failed or changed look is never released unreviewed.
"""
from __future__ import annotations

import argparse
import datetime
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.normpath(os.path.join(HERE, "..", "..", "..", "data"))

CHECKLIST = [
    "A human (or the creature it is meant to be) with a visible face: eyes, nose, mouth. No blank, "
    "featureless or 'turnip' head.",
    "Recognizable as THIS character at a glance from the overlay picture: their signature hair, "
    "facial hair, skin tone, outfit colours and props/hat are present and right.",
    "Not a generic person: someone who knows the character would name them without the caption.",
    "N64 look: low-res textures blended into the head, no pasted high-res photo, no photo background.",
    "Nothing offensive: no racial caricature, skin tones human and shaded.",
]
# Asked of the reviewer with every fail, so each fix reuses (or grows) the shared parts library and the
# next fighter with the same feature costs nothing: props (chars.props), face marks
# (chars.facemarks), outfit kinds and prints (chars.paint).
FIX_HINT = ("For a fail, name each missing signature feature and the library part that would supply it "
            "(hat, hair, beard, cape, robe, glasses, moustache, tattoo, outfit colours), or say "
            "'new part: ...' if none fits.")


def review_dir(data):
    d = os.path.join(data, "review")
    os.makedirs(d, exist_ok=True)
    return d


def _fit(im, w, h):
    from PIL import Image
    im = im.copy()
    im.thumbnail((w, h), Image.LANCZOS)
    c = Image.new("RGB", (w, h), (24, 26, 40))
    if im.mode == "RGBA":
        c.paste(im, ((w - im.width) // 2, (h - im.height) // 2), im)
    else:
        c.paste(im.convert("RGB"), ((w - im.width) // 2, (h - im.height) // 2))
    return c


def fighter_info(key, data):
    """(roster entry, yaml label, skin folder) for a roster key."""
    import tomllib
    import yaml
    with open(os.path.join(data, "roster.toml"), "rb") as f:
        fi = next((x for x in tomllib.load(f).get("fighter", []) if x.get("key") == key), None)
    with open(os.path.join(data, "characters.yaml")) as f:
        chars = yaml.safe_load(f)["characters"]
    label = (fi or {}).get("label") or (fi or {}).get("name", key)
    ch = next((c for c in chars if str(c.get("name", "")).upper() == str(label).upper()), None)
    skin = None
    if ch and isinstance(ch.get("human"), dict):
        skin = os.path.join(data, ch["human"]["skin"])
    return fi, ch, skin


def make_sheet(key, data, shots=None, refs=None):
    """data/review/<key>.png; returns its path."""
    from PIL import Image, ImageDraw
    fi, ch, skin = fighter_info(key, data)
    name = (fi or {}).get("name", key)
    label = str((ch or {}).get("name", key))
    W, H = 300, 420
    tiles = []
    cut = os.path.join(data, "models", key + ".png")
    tiles.append(("NEXT FIGHT picture", Image.open(cut).convert("RGBA") if os.path.isfile(cut) else None))
    shot = None
    for cand in ([os.path.join(shots, f"{label}@238.png"), os.path.join(shots, f"{key}.png")] if shots else []):
        if os.path.isfile(cand):
            shot = Image.open(cand).convert("RGB")
            break
    tiles.append(("in-game close-up", shot))
    head = None                     # the head up close, from the overlay picture (what viewers zoom into)
    if tiles[0][1] is not None:
        im = tiles[0][1]
        box = im.getbbox()
        if box:
            x0, y0, x1, y1 = box
            hh = int((y1 - y0) * 0.22)
            cx = (x0 + x1) // 2
            head = im.crop((cx - hh, y0, cx + hh, y0 + 2 * hh)).resize((W - 8, W - 8), Image.NEAREST)
    tiles.append(("head up close", head))
    photos = []
    rd = refs and os.path.join(refs, os.path.basename(skin or key.upper()))
    if rd and os.path.isdir(rd):
        photos = sorted(glob.glob(os.path.join(rd, "*.jpg")) + glob.glob(os.path.join(rd, "*.png")))[:2]
    for p in photos:
        tiles.append(("reference", Image.open(p).convert("RGB")))
    sheet = Image.new("RGB", (W * len(tiles), H + 40), (12, 14, 24))
    d = ImageDraw.Draw(sheet)
    d.text((6, 4), f"{name}  ({label})", fill=(255, 220, 80))
    for i, (cap, im) in enumerate(tiles):
        x = i * W
        if im is None:
            d.rectangle((x + 4, 24, x + W - 4, H + 34), outline=(200, 60, 60))
            d.text((x + 10, 30), f"MISSING: {cap}", fill=(255, 90, 90))
            continue
        sheet.paste(_fit(im, W - 8, H - 4), (x + 4, 36))
        d.text((x + 6, 22), cap, fill=(180, 190, 210))
    out = os.path.join(review_dir(data), key + ".png")
    sheet.save(out)
    return out


def head_cut_off(shot_path, margin=2):
    """True if the figure in the shot touches the top edge (head out of the picture)."""
    import numpy as np
    from . import cutout as C
    from PIL import Image
    rgb = np.asarray(Image.open(shot_path).convert("RGB"))
    m = C.keep_model(C.mask(rgb))
    return bool(m[:margin].any())


def fingerprint(key, data):
    """A hash of everything that makes this fighter's look: its characters.yaml entry (bar the voice)
    and its head textures. A verdict only counts for the fingerprint it was given for, so any later
    change to the look needs a new review. The overlay cut-out and idle loop are filmed from that
    look, so they can be (re)made after the review without voiding it."""
    import hashlib
    fi, ch, skin = fighter_info(key, data)
    ch = {k: v for k, v in (ch or {}).items() if k != "voice"}
    h = hashlib.sha256(json.dumps(ch, sort_keys=True, default=str).encode())
    files = sorted(glob.glob(os.path.join(skin, "human_*.png"))) if skin and os.path.isdir(skin) else []
    for p in files:
        h.update(os.path.basename(p).encode())
        with open(p, "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:16]


def set_verdict(key, ok, notes, data, reviewer="reviewer", framing=None):
    """framing: list of shots checked by head_cut_off; a cut-off head fails the verdict."""
    bad = [p for p in (framing or []) if head_cut_off(p)]
    if bad:
        ok, notes = False, (notes + "; " if notes else "") + "head cut off in " + ", ".join(map(os.path.basename, bad))
    v = {"key": key, "pass": bool(ok), "notes": notes, "reviewer": reviewer,
         "fingerprint": fingerprint(key, data), "framing": [os.path.basename(p) for p in framing or []],
         "time": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
         "checklist": CHECKLIST}
    with open(os.path.join(review_dir(data), key + ".json"), "w") as f:
        json.dump(v, f, indent=1)
    return v


def verdict(key, data):
    p = os.path.join(data, "review", key + ".json")
    if not os.path.isfile(p):
        return None
    with open(p) as f:
        return json.load(f)


def status_of(key, data):
    """"pass", "fail: notes", "unreviewed" or "changed since review"."""
    v = verdict(key, data)
    if v is None:
        return "unreviewed"
    if not v.get("pass"):
        return "fail: " + v.get("notes", "")
    if v.get("fingerprint") != fingerprint(key, data):
        return "changed since review"
    return "pass"


def unreviewed_or_failed(keys, data):
    """Roster keys without a passing verdict for their current look."""
    return [k for k in keys if status_of(k, data) != "pass"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["sheet", "frame", "verdict", "status"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--shots")
    ap.add_argument("--refs")
    ap.add_argument("--reviewer", default="reviewer")
    ap.add_argument("--frame", help="comma-separated shots for the framing check (send-out, battle, winner)")
    a = ap.parse_args(argv)
    data = os.path.abspath(a.data)
    if a.cmd == "sheet":
        for k in a.args:
            print(make_sheet(k, data, a.shots, a.refs))
        print("\n".join(["Reviewer checklist (every point must hold):"] + [f"- {c}" for c in CHECKLIST]))
        return 0
    if a.cmd == "frame":
        bad = [p for p in a.args if head_cut_off(p)]
        for p in a.args:
            print(("FAIL head cut off: " if p in bad else "ok: ") + p)
        return 1 if bad else 0
    if a.cmd == "verdict":
        key, res, notes = a.args[0], a.args[1], " ".join(a.args[2:])
        v = set_verdict(key, res.lower() == "pass", notes, data, a.reviewer,
                        [p for p in (a.frame or "").split(",") if p])
        print(v)
        return 0 if v["pass"] else 1
    keys = a.args
    if not keys:
        keys = [os.path.splitext(f)[0] for f in os.listdir(review_dir(data)) if f.endswith(".json")]
    bad = 0
    for k in keys:
        st = status_of(k, data)
        bad += st != "pass"
        print(k, st.upper() if st in ("pass", "unreviewed") else st)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
