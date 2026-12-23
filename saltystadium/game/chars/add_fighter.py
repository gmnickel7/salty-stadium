"""Add one fighter in one run: free slot, face from photos, body, roster + characters.yaml entries,
a check picture, and optionally a handover zip. Nothing existing is replaced or removed.

    python -m chars.add_fighter KEY "Full Name" --photos DIR [options]      a real person
    python -m chars.add_fighter KEY "Full Name" --look '{"colors": [[r,g,b]]}' --donor Growlithe
                                                                             a recoloured Pokemon body
    python -m chars.add_fighter --slots                                      free slots and capacity

Run from saltystadium/game (like the other chars tools). Options:
    --label L         in-game name, 10 characters at most (default: last word of the name, upper case)
    --slot N          species slot to take over (default: the best free one, see free_slots)
    --gender female   a woman: roster gets gender = "female" (attack DV 0, so the HP box shows
                      the female sign) and only slots that can show it are picked
    --build k=v,...   body type: height shoulders chest waist belly hips arms legs neck head bust (1.0 = average)
                      or a JSON object, which can also hold "extras" (tubes: ears, tails, tentacles; see human.py)
    --outfit JSON     outfit (kind: casual, hoodie, suit, robe, dress, basketball, soccer, football, baseball,
                      military) and colours; "parts": hats, hair, beards, capes from chars.props, coloured
                      by "props" (up to 4 colours); "pendant": [rim, face] necklace; "hstripes": stripes; "TOP" uses the colour measured from the photos, "SKIN" the skin. Default: casual, measured top, jeans
    --style JSON      face options for chars.likeness: lead (photo to line the others up on), skip
                      and "marks": painted face marks, e.g. ["glasses", "handlebar:30,24,20"]
    --skin r,g,b / --hair r,g,b   fix the measured colours when the photos' lighting is off
    --stats hp,atk,def,spa,spd,spe and --types a/b   default: the slot's species (data/species_gen2.csv)
    --rom PATH        the user's Stadium 2 (USA) ROM (default $BASEROM or baserom.us.z64)
    --data DIR        the data folder (default: ../../data next to this package)
    --zip OUT.zip     also write a handover zip (+ OUT-files.txt) of every fighter named in --zip-keys
                      (default: this one), paths relative to the project folder; it includes each
                      fighter's overlay cut-out data/models/<key>.png and warns when one is missing
    --palette N       colours per head texture for the N64 look (default 20; 0 keeps full colour)
    --idle GAMEDATA   film the fighter's idle loop in the built game (GAMEDATA = salty.z64 + ready.st
                      with the fighter in it; chars.idle): writes data/models/<key>.webp, the animated
                      NEXT FIGHT / VICTORY model, and the still <key>.png too when there is none yet, so
                      no separate shot is needed. Every fighter needs both before it ships. `--idle DIR`
                      with KEY (or --zip-keys) alone adds them later. ~50 s per fighter, cloud only.
    --shot PNG        an in-game send-out shot of the fighter (1P side): writes the overlay cut-out
                      data/models/<key>.png (chars.cutout). Every fighter needs one before it ships, or
                      the NEXT FIGHT screen shows no model. `--shot` alone with KEY adds it later.
    --say TEXT        phonetic spelling for the announcer when the name is easy to misread (e.g. "Bob Sajjit")
    --no-voice        skip the announcer voices (and the call-out space check) (made by default, about 1.5 min per fighter)
    --voice           with KEY alone: (re)make that fighter's voices later, e.g. with a new --say
Voices: tools/voicegen (cloud only; `bash tools/voicegen/setup.sh` once) makes the call-out
data/voices/<LABEL>.wav + .mort and the "X versus Y" clips data/voices/names/<key>.wav and
<key>_end.wav in the announcer's cloned voice, checks each by speech recognition and voice match,
retakes failures, and adds `voice:` to the fighter's characters.yaml entry. The handover zip
includes them and warns when any is missing.
Call-out space: every call-out shares one pool in the ROM (voices.room). With --rom, a fighter is
refused (exit 4) before any work when no ~10 KB gap is left, and --zip refuses (exit 3) when the
roster's clips don't fit, so the ROM build can't stop on "no room for a call-out". --slots shows it.
The check picture (data/skins/KEY/check.png) shows the photo portrait, the game head textures and
a front view of the body; an in-game look is the launcher's "Preview the characters in the game".
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import tomllib
import subprocess
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.normpath(os.path.join(HERE, "..", "..", "..", "data"))
HEAD_BASE = 122            # Mr. Mime's head: its face sits flat on the front, best for photo faces
MAX_LABEL = 10

# Slots that can never be taken: Pikachu (the game draws stock Pikachu whatever the slot holds),
# the rental leads the fight harness copies over (Abra 1P, Ampharos 2P), and Steelix (the game
# hard-codes a send-out camera for it that only shows a person's legs).
FORBIDDEN = {25, 63, 181, 208}
# Hard rule from the owner: no person ever gets a monkey or ape species' slot (its cry, sounds and
# name in the game's data): Mankey, Primeape, Aipom.
NO_PEOPLE = {56, 57, 190}
# Species with their own special case in the battle code (camera offsets, animation timing; 178 Xatu
# frames a person too low and makes them float),
# environment maps): they work, but are used last.
SPECIAL = {178, 3, 18, 23, 34, 46, 48, 50, 51, 84, 85, 89, 90, 95, 104, 106, 110, 120, 122, 130, 135, 153,
           163, 168, 173, 174, 175, 180, 185, 187, 193, 199, 205, 211, 216, 217, 218, 222, 226, 231,
           232, 234, 235, 236, 243, 249, 250}
SPECIES_COUNT = 251
VOICEGEN = os.environ.get("SALTY_VOICEGEN", os.path.join(os.path.dirname(DATA), "tools", "voicegen", "voicegen.py"))
VOICEGEN_PY = os.path.expanduser("~/voicegen/venv/bin/python")


def species(data=DATA) -> dict:
    """id -> row of data/species_gen2.csv (name, types, base stats, gender_rate, shape)."""
    with open(os.path.join(data, "species_gen2.csv")) as f:
        rows = csv.DictReader(line for line in f if not line.startswith("#"))
        return {int(r["id"]): r for r in rows}


def roster_fighters(data=DATA) -> list:
    with open(os.path.join(data, "roster.toml"), "rb") as f:
        return tomllib.load(f)["fighter"]


def sign_ok(gender_rate, gender) -> bool:
    """True if the HP box shows the right sign for a person of `gender` on a species with
    this gender_rate. A woman's DVs (attack DV 0) give the female sign on any species that has
    females; male-only (0) and genderless (-1) species can't show it. A man shows the male
    sign except on a female-only species (8)."""
    r = int(gender_rate)
    return r not in (0, -1) if gender == "female" else r != 8


def free_slots(data=DATA, person=True, gender="male") -> list:
    """Free species slots, best first: no special battle code, then by species number.
    For a person: never a monkey/ape species, and only species whose HP box shows the
    person's own sign (sign_ok)."""
    used = {f["slot"] for f in roster_fighters(data)}
    sp = species(data)
    free = [i for i in range(1, SPECIES_COUNT + 1)
            if i not in used and i not in FORBIDDEN and not (person and i in NO_PEOPLE)
            and not (person and not sign_ok(sp[i]["gender_rate"], gender))]
    return sorted(free, key=lambda i: (i in SPECIAL, i))


def sign_mismatches(data=DATA) -> list:
    """[(key, slot, gender)] of human fighters whose HP box would show the wrong sign."""
    import yaml
    with open(os.path.join(data, "characters.yaml")) as f:
        chars = yaml.safe_load(f)["characters"]
    human = {str(c["name"]).upper() for c in chars if c.get("human")}
    sp = species(data)
    return [(f["key"], f["slot"], f.get("gender", "male")) for f in roster_fighters(data)
            if f.get("enabled", True) and str(f.get("label") or f.get("name", "")).upper() in human
            and not sign_ok(sp[f["slot"]]["gender_rate"], f.get("gender", "male"))]


def monkey_slots(data=DATA) -> list:
    """[(key, slot)] of human fighters sitting on a NO_PEOPLE species slot (must be empty)."""
    import yaml
    with open(os.path.join(data, "characters.yaml")) as f:
        chars = yaml.safe_load(f)["characters"]
    human = {str(c["name"]).upper() for c in chars if c.get("human")}
    return [(f["key"], f["slot"]) for f in roster_fighters(data)
            if f["slot"] in NO_PEOPLE and str(f.get("label") or f.get("name", "")).upper() in human]


def capacity_report(data=DATA) -> str:
    fighters = roster_fighters(data)
    free = free_slots(data)
    plain = [i for i in free if i not in SPECIAL]
    return (f"{len(fighters)} fighters in the roster, {SPECIES_COUNT} species slots in the game.\n"
            f"{len(free)} slots free ({len(plain)} without special battle code, {len(free) - len(plain)} with it).\n"
            f"Never usable: {sorted(FORBIDDEN)}. Past the free slots the game has no more species ids: "
            f"a new fighter then has to take over an existing fighter's slot, which only happens on request.")


# A new fighter's call-out needs about this many bytes of ROM (clips run 4-10 KB); the early check
# keeps room for one this size, the exact check runs again once the clip exists.
NEW_CLIP_BYTES = 10240


def voice_room(data=DATA, rom_path=None):
    """Announcer call-out space in the ROM after packing every fighter's clip (voices.room):
    dict need / free / left / largest_left / largest_clip in bytes, or a string saying why the
    clips don't fit. None when there is no ROM to read (the check is then skipped)."""
    if not rom_path or not os.path.isfile(rom_path):
        return None
    import yaml
    if os.path.dirname(HERE) not in sys.path:
        sys.path.insert(0, os.path.dirname(HERE))
    import voices
    with open(os.path.join(data, "characters.yaml"), encoding="utf-8") as f:
        y = yaml.safe_load(f) or {}
    chars = y.get("characters", [])
    entries = [(c["slot"], c["voice"]) for c in chars if c.get("voice")]
    used = set(y.get("kept_species", [])) | {c["slot"] for c in chars}
    with open(rom_path, "rb") as f:
        rom = f.read()
    try:
        return voices.room(rom, entries, data, used)
    except voices.VoiceError as e:
        return str(e)


def voice_room_problem(room, new_clip=0):
    """None when the call-outs fit (with room for one more clip of new_clip bytes), else the reason."""
    if room is None:
        return None
    if isinstance(room, str):
        return room
    if new_clip and room["largest_left"] < new_clip:
        return (f"announcer call-out space is full: {room['left']} bytes left (largest gap "
                f"{room['largest_left']}), a new call-out needs about {new_clip}. The ROM build would fail.")
    return None


def voice_room_line(room):
    if room is None:
        return "Call-out space: no ROM given (--rom), not checked."
    if isinstance(room, str):
        return "Call-out space: DOES NOT FIT: " + room
    return (f"Call-out space: {room['need']} of {room['free']} bytes used, {room['left']} left "
            f"(about {room['left'] // 7000} more fighters at ~7 KB each).")


def parse_kv(text: str) -> dict:
    """"height=1.1,chest=1.2", or a JSON object (needed for "extras": ears, tails, tentacles)."""
    if (text or "").lstrip().startswith("{"):
        return json.loads(text)
    out = {}
    for part in filter(None, (text or "").split(",")):
        k, v = part.split("=", 1)
        out[k.strip()] = float(v)
    return out


# A robe, long coat or dress hangs from the waist to below the knees: a cloth cone round the legs, cut from
# the plain lower back of the robe's own texture. Added unless the build already has one
# (outfit "skirt": false turns it off; "skirt": number sets its length, default 1).
def with_parts(build: dict, outfit: dict) -> dict:
    """outfit "parts" (chars.props names) -> build extras, tagged so a rerun replaces them."""
    if not isinstance(outfit, dict) or not outfit.get("parts"):
        return build
    from . import props as PR
    build = dict(build)
    keep = [e for e in build.get("extras") or [] if not e.get("part")]
    build["extras"] = keep + [dict(e, part=1) for e in PR.parts(outfit["parts"])]
    return build


def with_skirt(build: dict, outfit: dict) -> dict:
    if not isinstance(outfit, dict) or outfit.get("kind") not in ("robe", "dress") or outfit.get("skirt") is False:
        return build
    build = dict(build)
    extras = list(build.get("extras") or [])
    if any(e.get("skirt") for e in extras):
        return build
    n = float(outfit.get("skirt", 1.0) if outfit.get("skirt") is not True else 1.0)
    dress = outfit["kind"] == "dress"          # a dress is longer and flares more
    extras.append({"skirt": 1, "tex": "torso_back", "at": "torso", "u": [0.2, 0.8], "v": [0.5, 0.8],
                   "path": [[0, -2.0, 0], [0, -2.0 - (3.6 if dress else 3.0) * n, 0], [0, -2.0 - (7.2 if dress else 6.0) * n, 0]],
                   "r": [[2.3, 1.5], [2.9, 2.0], [3.6, 2.6]] if dress else [[2.3, 1.5], [2.7, 1.8], [3.0, 2.0]],
                   "caps": [0, 0], "n": 10})
    build["extras"] = extras
    return build


def rgb(text):
    return [int(x) for x in text.split(",")] if text else None


def default_label(name: str) -> str:
    return re.sub(r"[^A-Z0-9 .]", "", name.split()[-1].upper())[:MAX_LABEL]


def yaml_line(label: str, slot: int, donor: str, rest: str) -> str:
    return f'  - {{name: "{label}", slot: {slot}, donor: {donor}, {rest}}}'


def donor_name(rom_path: str, slot: int) -> str:
    """The slot's species name as the ROM spells it (apply_characters checks donor against it)."""
    from .apply import species_names
    with open(rom_path, "rb") as f:
        return species_names(f.read())[slot - 1]


def append_entries(data, key, name, label, slot, sp_row, line, stats, types, gender=None):
    roster = os.path.join(data, "roster.toml")
    with open(roster) as f:
        text = f.read()
    if f'key = "{key}"' in text:
        raise SystemExit(f"{key} is already in the roster; pick another key")
    st = ", ".join(f"{k} = {v}" for k, v in stats.items())
    block = (f'\n[[fighter]]\nkey = "{key}"\nname = "{name}"\nlabel = "{label}"\nkind = "custom"\n'
             f'slot = {slot}\ndonor = "{sp_row["name"].title()}"\ntypes = {json.dumps(types)}\nstats = {{ {st} }}\n'
             + ('gender = "female"\n' if gender == "female" else ""))
    with open(roster, "w") as f:
        f.write(text.rstrip("\n") + "\n" + block)
    chars = os.path.join(data, "characters.yaml")
    with open(chars) as f:
        lines = f.read().rstrip("\n").split("\n")
    last = max(i for i, ln in enumerate(lines) if ln.startswith("  - {"))
    lines.insert(last + 1, line)
    with open(chars, "w") as f:
        f.write("\n".join(lines) + "\n")


def n64_textures(tex, colours=20):
    """N64 look: each head texture (not the plain neck) cut to a small palette, no dithering, and to
    5 bits per channel like the game's own 16-bit textures, so a face never reads as a pasted photo."""
    from PIL import Image
    import numpy as np
    out = {}
    for name, a in tex.items():
        a = np.asarray(a)
        if name == "neck" or not colours:
            out[name] = a
            continue
        rgb = Image.fromarray(np.ascontiguousarray(a[..., :3]).astype(np.uint8))
        q = np.asarray(rgb.quantize(colors=colours, method=Image.Quantize.MEDIANCUT,
                                    dither=Image.Dither.NONE).convert("RGB"))
        q = (q >> 3 << 3) | 4
        out[name] = np.concatenate([q, a[..., 3:]], -1).astype(a.dtype) if a.shape[-1] == 4 else q.astype(a.dtype)
    return out


def build_head(key, photos, rom, data, style, skin=None, hair=None, palette=20):
    """Face from photos -> data/skins/KEY (portrait, head textures, colours). Returns colours."""
    import pickle
    from . import likeness as LK, portrait as PT, paint as P, human as H
    out = os.path.join(data, "skins", key)
    cache = os.path.join(out, "portrait.pkl")
    po = None
    if os.path.exists(cache):
        with open(cache, "rb") as fh:
            po = pickle.load(fh)
    if po is None:
        po = PT.build(LK.photos_in(photos), lead=style.get("lead"), skip=style.get("skip", ()))
    LK.build(photos, HEAD_BASE, out, rom, style, po)
    os.makedirs(out, exist_ok=True)
    with open(cache, "wb") as fh:
        pickle.dump(po, fh)
    with open(os.path.join(out, "colours.json")) as f:
        col = json.load(f)
    if skin or hair:
        col["skin"], col["hair"] = skin or col["skin"], hair or col["hair"]
        col.setdefault("style", {}).update({k: v for k, v in (("skin_rgb", skin), ("hair_rgb", hair)) if v})
        with open(os.path.join(out, "colours.json"), "w") as f:
            json.dump(col, f, indent=1)
    shape = P.head_shape(po)
    tex = P.head_textures(po, shape, col["skin"], col["hair"], match=bool(skin))
    marks = style.get("marks") or []   # painted glasses, moustache, tattoo (chars.facemarks)
    if marks:
        from . import facemarks as FM
        tex = FM.apply(tex, shape, col["hair"], marks, col["skin"])
    col.setdefault("style", {})["marks"] = list(marks)
    with open(os.path.join(out, "colours.json"), "w") as f:
        json.dump(col, f, indent=1)
    H.save_skin(out, {"shape": shape, "skin": col["skin"], "hair": col["hair"]}, n64_textures(tex, palette))
    return col


def check_picture(key, data, human):
    """portrait | head textures | outfit textures, one PNG for a quick look."""
    from PIL import Image, ImageDraw
    from . import human as H, paint as P
    folder = os.path.join(data, "skins", key)
    info, head = H.load_skin(folder)
    body = P.body_textures(human["outfit"], info["skin"])
    tiles = [Image.open(os.path.join(folder, "portrait.png")).convert("RGB")]
    for tex in list(head.values()) + list(body.values()):
        im = Image.fromarray(tex[..., :3]) if hasattr(tex, "shape") else tex.convert("RGB")
        tiles.append(im.resize((im.width * 3, im.height * 3), Image.NEAREST))
    tiles[0].thumbnail((240, 240))
    w = sum(t.width for t in tiles) + 6 * len(tiles)
    sheet = Image.new("RGB", (min(w, 2400), 260 * (1 + w // 2400)), "white")
    x = y = 0
    for t in tiles:
        if x + t.width > sheet.width:
            x, y = 0, y + 260
        sheet.paste(t, (x, y))
        x += t.width + 6
    ImageDraw.Draw(sheet).text((4, sheet.height - 14), key, fill="black")
    path = os.path.join(folder, "check.png")
    sheet.save(path)
    return path


def fighter_key(skin, data):
    """Roster key of the fighter whose skin folder is `skin` (older fighters' skins are named
    differently from their keys, e.g. LAURIE for hugh_laurie); falls back to skin.lower()."""
    label = None
    with open(os.path.join(data, "characters.yaml"), encoding="utf-8") as f:
        for line in f:
            if f'skins/{skin}"' in line:
                m = re.search(r'name: "?([^",}]+)"?', line)
                label = m and m.group(1).strip().upper()
    for fi in roster_fighters(data) if label else []:
        if (fi.get("label") or fi["name"]).upper() == label:
            return fi["key"]
    return skin.lower()


def voice_files(key, data):
    """The announcer files a fighter needs: call-out (.wav + .mort) and both versus name clips."""
    try:
        fighters = roster_fighters(data)
    except KeyError:                      # roster with no fighters yet
        fighters = []
    fi = next((f for f in fighters if f["key"] == key), None)
    label = (fi.get("label") or fi["name"]).upper().replace(" ", "_") if fi else key.upper()
    v = os.path.join(data, "voices")
    return [os.path.join(v, label + ".wav"), os.path.join(v, label + ".mort"),
            os.path.join(v, "names", key + ".wav"), os.path.join(v, "names", key + "_end.wav")]


def set_voice_line(data, label):
    """Add voice: "voices/<LABEL>.wav" to the fighter's characters.yaml entry (once)."""
    chars = os.path.join(data, "characters.yaml")
    with open(chars, encoding="utf-8") as f:
        lines = f.read().split("\n")
    tag = f'  - {{name: "{label}",'
    for i, ln in enumerate(lines):
        if ln.startswith(tag) and "voice:" not in ln and ln.rstrip().endswith("}"):
            lines[i] = ln.rstrip()[:-1] + f', voice: "voices/{label.replace(" ", "_")}.wav"}}'
    with open(chars, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def add_voice(key, name, label, say, data, rom):
    """Announcer voices for one fighter via tools/voicegen; True when every file exists."""
    if not (os.path.isfile(VOICEGEN) and os.path.isfile(VOICEGEN_PY)):
        print(f"WARNING: no voices made: run `bash {os.path.dirname(VOICEGEN)}/setup.sh` once, then "
              f"`python -m chars.add_fighter {key} --voice`")
        return False
    cmd = [VOICEGEN_PY, VOICEGEN, "--data", data, "--rom", rom, key, name, label]
    if say:
        cmd += ["--say", say]
    env = dict(os.environ, HF_HUB_DISABLE_XET="1")
    run = subprocess.run(cmd, env=env, capture_output=True, text=True)
    for ln in run.stdout.splitlines():
        if ln.startswith("{") or "passed" in ln:
            print("voice:", ln)
    if run.returncode or not all(os.path.isfile(p) for p in voice_files(key, data)):
        print("WARNING: voices failed:", (run.stderr or "").strip().splitlines()[-1:] or "missing files")
        return False
    set_voice_line(data, label)
    return True


def missing_voices(keys, data):
    """Fighter keys of the skins `keys` that lack any announcer file."""
    out = [fighter_key(k, data) for k in keys]
    return [k for k in out if not all(os.path.isfile(p) for p in voice_files(k, data))]


def missing_cutouts(keys, data):
    """Fighter keys of the skins `keys` with no overlay cut-out (data/models/<key>.png)."""
    out = [fighter_key(k, data) for k in keys]
    return [k for k in out if not os.path.isfile(os.path.join(data, "models", k + ".png"))]


def missing_idle_loops(keys, data):
    """Fighter keys of the skins `keys` with no idle loop (data/models/<key>.webp)."""
    out = [fighter_key(k, data) for k in keys]
    return [k for k in out if not os.path.isfile(os.path.join(data, "models", k + ".webp"))]


def add_idle_loops(keys, gamedata, data):
    """Film and cut out the idle loops of roster keys (chars.idle); True if all were written."""
    from chars import idle
    res = idle.make_loops(keys, gamedata, data)
    for k, v in res.items():
        print(f"idle loop {k}: {v}" if v == "ok" else f"WARNING: no idle loop for {k}: {v}")
    return all(v == "ok" for v in res.values())


def handover_zip(out, keys, data):
    """Zip roster.toml, characters.yaml, the skins of `keys` and their overlay cut-outs,
    paths relative to the project folder."""
    root = os.path.dirname(data)
    files = [os.path.join(data, "roster.toml"), os.path.join(data, "characters.yaml")]
    if os.path.isfile(os.path.join(data, "species_gen2.csv")):   # the slot and sign checks read it
        files.append(os.path.join(data, "species_gen2.csv"))
    for k in keys:
        for ext in (".png", ".webp"):          # still cut-out and idle loop
            model = os.path.join(data, "models", fighter_key(k, data) + ext)
            if os.path.isfile(model):
                files.append(model)
        files += [p for p in voice_files(fighter_key(k, data), data) if os.path.isfile(p)]
        folder = os.path.join(data, "skins", k)
        if os.path.isdir(folder):
            files += sorted(os.path.join(folder, n) for n in os.listdir(folder)
                            if os.path.isfile(os.path.join(folder, n)) and not n.endswith(".pkl"))
    rel = [os.path.relpath(f, root).replace(os.sep, "/") for f in files]
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f, r in zip(files, rel):
            z.write(f, r)
    with open(os.path.splitext(out)[0] + "-files.txt", "w") as f:
        f.write("\n".join(rel) + "\n")
    return rel


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m chars.add_fighter", description=__doc__.split("\n")[0])
    ap.add_argument("key", nargs="?")
    ap.add_argument("name", nargs="?")
    ap.add_argument("--slots", action="store_true")
    ap.add_argument("--label")
    ap.add_argument("--slot", type=int)
    ap.add_argument("--gender", choices=("male", "female"), default="male",
                    help="a person's sex as the HP box shows it (female: female sign, female-capable slot)")
    ap.add_argument("--photos")
    ap.add_argument("--look")
    ap.add_argument("--donor")
    ap.add_argument("--build", default="")
    ap.add_argument("--outfit")
    ap.add_argument("--style", default="{}")
    ap.add_argument("--skin")
    ap.add_argument("--hair")
    ap.add_argument("--stats")
    ap.add_argument("--types")
    ap.add_argument("--rom", default=os.environ.get("BASEROM", "baserom.us.z64"))
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--zip")
    ap.add_argument("--zip-keys")
    ap.add_argument("--shot")
    ap.add_argument("--idle", metavar="GAMEDATA")
    ap.add_argument("--palette", type=int, default=20)
    ap.add_argument("--say")
    ap.add_argument("--no-voice", action="store_true")
    ap.add_argument("--voice", action="store_true")
    a = ap.parse_args(argv)
    data = os.path.abspath(a.data)
    if a.slots:
        print(capacity_report(data))
        print(voice_room_line(voice_room(data, a.rom)))
        print("best free slots:", free_slots(data)[:20])
        return 0
    if a.voice and a.key and not (a.photos or a.look):
        fi = next((f for f in roster_fighters(data) if f["key"] == a.key.lower()), None)
        if not fi:
            ap.error(f"{a.key} is not in the roster")
        return 0 if add_voice(fi["key"], fi["name"], (fi.get("label") or fi["name"]).upper(),
                              a.say, data, a.rom) else 1
    if a.shot and a.key and not (a.photos or a.look):
        return 0 if add_cutout(a.key, a.shot, data) else 1
    if a.idle and not (a.photos or a.look):
        keys = [a.key.lower()] if a.key else [fighter_key(k.strip().upper(), data) for k in (a.zip_keys or "").split(",") if k.strip()]
        if not keys:
            ap.error("--idle needs KEY or --zip-keys")
        return 0 if add_idle_loops(keys, a.idle, data) else 1
    if not (a.key and a.name) or not (a.photos or a.look):
        ap.error("need KEY, NAME and --photos (a person) or --look (a recoloured body)")
    key, label = a.key.lower(), (a.label or default_label(a.name)).upper()
    if len(label) > MAX_LABEL:
        ap.error(f"label {label!r} is longer than {MAX_LABEL} characters")
    if not a.no_voice:                     # fail before any work when the call-outs can't fit
        problem = voice_room_problem(voice_room(data, a.rom), NEW_CLIP_BYTES)
        if problem:
            print("REFUSED:", problem)
            return 4
    sp = species(data)
    fighters = roster_fighters(data)
    if label in {(f.get("label") or f["name"]).upper() for f in fighters}:
        ap.error(f"label {label} is already used")
    if a.donor and not a.slot:
        want = a.donor.lower().replace(". ", "-").replace(".", "-")
        a.slot = next((i for i, r in sp.items() if r["name"] == want), None)
        if a.slot is None:
            ap.error(f"unknown species {a.donor}")
    slot = a.slot or free_slots(data, person=bool(a.photos), gender=a.gender)[0]
    if slot in NO_PEOPLE and a.photos:
        print(f"REFUSED slot {slot}: monkey/ape species slots are never used for people (NO_PEOPLE)")
        return 2
    if a.photos and not sign_ok(sp[slot]["gender_rate"], a.gender):
        print(f"REFUSED slot {slot}: {sp[slot]['name']} can't show the {a.gender} sign; "
              f"free ones: {free_slots(data, gender=a.gender)[:10]}")
        return 2
    if slot in FORBIDDEN or slot in {f["slot"] for f in fighters}:
        ap.error(f"slot {slot} is taken or can't be used; free ones: {free_slots(data)[:10]}")
    row = sp[slot]
    stats = dict(zip(("hp", "atk", "def", "spa", "spd", "spe"),
                     [int(x) for x in a.stats.split(",")] if a.stats else
                     [int(row[k]) for k in ("hp", "atk", "def", "spa", "spd", "spe")]))
    types = a.types.split("/") if a.types else row["types"].split("/")
    donor = json.dumps(donor_name(a.rom, slot), ensure_ascii=False)
    skin_key = re.sub(r"[^A-Z0-9_]", "_", key.upper())
    if a.photos:
        col = build_head(skin_key, a.photos, a.rom, data, json.loads(a.style), rgb(a.skin), rgb(a.hair), a.palette)
        outfit = json.loads(a.outfit) if a.outfit else {"kind": "casual", "top": "TOP", "bottom": [62, 82, 128],
                                                        "shoes": [28, 28, 32], "sleeves": "short"}
        fill = {"TOP": col.get("outfit") or [90, 90, 100], "SKIN": col["skin"]}     # "SKIN": bare chest
        outfit = {k: fill.get(v, v) if isinstance(v, str) else v for k, v in outfit.items() if v is not None}
        human = {"skin": f"skins/{skin_key}", "build": with_skirt(with_parts(parse_kv(a.build), outfit), outfit), "outfit": outfit}
        line = yaml_line(label, slot, donor, f'base: "Machoke", human: {json.dumps(human)}')
    else:
        human = None
        line = yaml_line(label, slot, donor, f"look: {json.dumps(json.loads(a.look))}, tier: A")
    append_entries(data, key, a.name, label, slot, row, line, stats, types,
                   a.gender if a.photos else None)
    print(f"added {a.name} as {label} on slot {slot} ({row['name']}), key {key}")
    if human:
        print("check picture:", check_picture(skin_key, data, human))
    if not a.no_voice and add_voice(key, a.name, label, a.say, data, a.rom):
        problem = voice_room_problem(voice_room(data, a.rom))
        if problem:                        # exact check with the real clip
            print("WARNING:", problem)
    if a.shot:
        add_cutout(key, a.shot, data)
    elif not os.path.isfile(os.path.join(data, "models", key + ".png")):
        print(f"TODO overlay cut-out: build the game, take a send-out shot, then "
              f"`python -m chars.add_fighter {key} --shot SHOT.png`")
    if a.idle:
        print("note: --idle films the game in GAMEDATA, so build it with this fighter first, then run "
              f"`python -m chars.add_fighter {key} --idle GAMEDATA`")
    elif not os.path.isfile(os.path.join(data, "models", key + ".webp")):
        print(f"TODO idle loop: build the game with this fighter, then "
              f"`python -m chars.add_fighter {key} --idle GAMEDATA`")
    if a.zip:
        keys = [k.strip().upper() for k in (a.zip_keys or skin_key).split(",")]
        bad = monkey_slots(data)
        if bad:                            # hard rule, checked over the whole roster on every handover
            for k, slot in bad:
                print(f"REFUSED {k}: a person on monkey/ape slot {slot}; move them to a free slot")
            return 3
        bad = sign_mismatches(data)
        if bad:                            # the HP box must show each person's own sign
            for k, slot, g in bad:
                print(f"REFUSED {k}: slot {slot} shows the wrong sign for a {g} fighter; "
                      f"set gender or move them (free: {free_slots(data, gender=g)[:5]})")
            return 3
        problem = voice_room_problem(voice_room(data, a.rom))
        if problem:                        # the build would stop in voices.apply_voices
            print("REFUSED:", problem)
            return 3
        from chars import review
        failed = {k: review.status_of(fighter_key(k, data), data) for k in keys}
        failed = {k: v for k, v in failed.items() if v != "pass"}
        if failed:                         # the quality gate: no handover without a passing review
            for k, v in failed.items():
                print(f"REFUSED {k}: review {v}. Make the sheet with `python -m chars.review sheet "
                      f"{fighter_key(k, data)} --shots SHOTS --refs REFS`, have an independent reviewer "
                      f"judge it, record `python -m chars.review verdict ...`, fix and repeat until it passes.")
            return 3
        files = handover_zip(a.zip, keys, data)
        print(f"handover: {a.zip} ({len(files)} files)")
        for k in missing_cutouts(keys, data):
            print(f"WARNING: no overlay cut-out data/models/{k}.png: the NEXT FIGHT screen will show no model")
        for k in missing_voices(keys, data):
            print(f"WARNING: {k} has no announcer voices: `python -m chars.add_fighter {k} --voice`")
        for k in missing_idle_loops(keys, data):
            print(f"WARNING: no idle loop data/models/{k}.webp: NEXT FIGHT / VICTORY will show a still picture")
    return 0


def add_cutout(key, shot, data):
    from chars import cutout
    out = cutout.model_path(data, key)
    try:
        w, h = cutout.cut(shot, out)
    except (ImportError, ValueError) as e:
        print(f"WARNING: overlay cut-out failed ({e}); install rembg[cpu] and scipy, or use another shot")
        return False
    print(f"overlay cut-out: {out} ({w}x{h})")
    return True


if __name__ == "__main__":
    sys.exit(main())
