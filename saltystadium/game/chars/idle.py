"""Idle loops for the overlay: each fighter filmed standing in the real game, cut out frame by frame,
saved as a looping transparent animated WebP (data/models/<fighter key>.webp). The overlay's NEXT FIGHT
and VICTORY screens play it, and fall back to the still data/models/<key>.png.

    python -m chars.idle KEY [KEY ...] [--gamedata DIR] [--data DIR]     some fighters
    python -m chars.idle --all [--missing] [--gamedata DIR]               every roster fighter
                                                                          (--missing: only those with no loop)
    python -m chars.idle --mascots [1-251|25,94] [--missing] --gamedata STOCK
        stock Pokemon for the NEXT FIGHT corner mascot -> data/mascots/<dex>.webp. STOCK is a game
        built with no custom fighters (`python prepare.py BASEROM STOCK /nonexistent`), so every
        species slot still holds its own Pokemon.

Run from saltystadium/game, after the game is built with the fighters in it (`python -m
saltystadium.game prepare`, GAMEDATA holds salty.z64 + ready.st). Never run it beside the live
stream: it starts its own emulator (headless under xvfb-run on Linux) for about 20 s per fighter,
plus ~30 s of cut-out work. Needs `pip install "rembg[cpu]" scipy`.

How: the game only shows a fighter from the front in its send-out close-up, where it plays its cry.
A capture copy of the ROM makes every clip of every pose bank the idle clip (0) and pulls the
close-up camera back a little (tall heads stay in the picture). The fighter goes on the 2P side;
its close-up plays the idle as a play-once clip, and the game cuts away when that clip reaches its
last frame. Holding the clip's frame counter below the end keeps the camera there while the idle
plays, so every frame of the loop can be filmed with a still camera.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import tomllib
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GAME = os.path.dirname(HERE)
DATA = os.path.normpath(os.path.join(HERE, "..", "..", "..", "data"))

# 2P battler animation block (USA ROM, Free Battle): scene state, play mode, clip header pointer
# (u16 frame count at +10), frame counter in the high 16 bits.
SCENE, MODE, CLIP, FRAME = 0x80274B64, 0x80274BC0, 0x80274BC4, 0x80274BC8
CLOSEUP = 0x500
CAMERA_ROWS = 0x49B780 + 0x22E0     # apply.BATTLE_TABLES + BATTLE_ROWS[1]: 0x30 per species, +4 distance
ZOOM = 1.25
VIDEO = "2560x1920"                  # sharp: a short fighter still stands ~700 px tall
STILL_AIM = 43.8                     # highest camera aim that keeps the still close-up (people)
SETTLE = 90                          # frames for the send-out smoke to clear before filming
MAX_H = 800                          # WebP height at most: the overlay shows it at its own size (up to 820 px)
OPPONENT = 25                        # 1P: Pikachu (never a fighter slot)
STAGE_PTR = 0x8009DF70               # *(ptr)+0x14 = arena 0-29 (worker.ARENAS)
STAGE = int(os.environ.get("SALTY_IDLE_STAGE", "-1"))  # fighters: -1 = the ready state's own arena
# Mascots are filmed twice, on a white arena and on a dark one. The Pokemon looks the same in both and
# the background doesn't, so the difference says exactly what is background (no floor in arm gaps,
# dark wings on the dark arena and white bellies on the white one both kept).
# SALTY_SKIPDRAW=1: quicker filming (byte-identical pictures): no speed limit, and frames nobody keeps aren't
# drawn. Needs the small preload library (helper-kit/extras/skipdraw.so) at SKIPDRAW_SO.
SKIPDRAW = os.environ.get("SALTY_SKIPDRAW") == "1"
SKIPDRAW_SO = os.environ.get("SALTY_SKIPDRAW_SO", "/tmp/ivx/skipdraw.so")
SYNC_CLOCK = int(os.environ.get("SALTY_IDLE_SYNC", "1"))   # 2P battler clock at block + 0x6C
FILM_STEP = 2                        # frames filmed: every 2nd (loop_webp's default step; 30 fps loops)
MASCOT_STAGES = (6, 8)
# People are filmed on arena 27 (classroom): on the park arena the cut-out tore dark hats, pale hair and
# blue clothes that matched the sky or floor (Degas, Goldblum, Warhol, Genghis, 2026-12-22)
PERSON_STAGE = int(os.environ.get("SALTY_PERSON_STAGE", "27"))  # 7 (dark navy) for tan hats/hair
# Species whose idle clip (0) doesn't face the camera; another clip of the same bank is filmed instead.
# (clip, (from, to) share of it, played back and forth). Snorlax's idle is a slumped sleep that shows
# the top of its head; the second half of clip 3 is a calm front-facing sway.
FRONT_CLIP = {
    10: (0, (0.15, 0.65)),     # Caterpie: its idle starts and ends looking away
    137: (0, (0.6, 1.0)),      # Porygon: turns its back for the first half of its idle
    155: (6, (0.35, 0.62)),    # Cyndaquil: idle crouches face-down; stands up facing the camera here
    143: (3, (0.45, 1.0)),
}
# Mascots whose spread wings reach the HP boxes and the arena's edges at the usual distance: filmed
# from farther back (the loop is scaled to the same height anyway).
WIDE = {144: 1.8, 145: 1.8, 146: 1.8}
# Every fighter (people and Pokemon) is filmed like the mascots: the same frames over a white arena and a
# dark one, and the difference gives the exact outline. One arena plus a guessing model dropped hats,
# pale hair and wings that looked like the arena (Warhol, Van Gogh, Lugia, 2026-12-22).
FIGHTER_STAGES = MASCOT_STAGES
FIGHTER_WIDE = {**WIDE, 249: 1.5, 250: 1.5}       # Lugia, Ho-Oh: wings reached the frame edge


# ---------------------------------------------------------------- capture ROM
def capture_rom(built: str, ready: str, outdir: str, clip_for: dict | None = None, zoom_for: dict | None = None,
                variant: int = 0, person_slot: int | None = None):
    """Write OUTDIR/idle.z64 + idle.st from the built game: idle clip everywhere, camera pulled back.
    clip_for: {species: clip} plays another clip of that species' bank instead (see FRONT_CLIP).
    variant > 0: the people's shared pose bank gets idle variant `variant` (chars.idlevariants) as its
    idle; person_slot = any person's slot (they all share one bank)."""
    sys.path.insert(0, GAME)
    from chars import archive as A
    from chars.apply import RES_POSES
    rom = bytearray(open(built, "rb").read())
    poses = A.Archive.parse(rom, A.res_addr(rom, RES_POSES))
    if variant:
        _variant_bank(rom, poses, variant, person_slot)
    for i in range(poses.count):
        if not poses.entries[i][1]:
            continue
        base = poses.rom_off(i)
        try:
            bank = A.Archive.parse(rom, base)
        except ValueError:
            continue
        c = (clip_for or {}).get(i, 0)
        if c >= bank.count or not bank.entries[c][1]:
            c = 0
        ents = [bank.entries[c] if (k or c) and size else (off, size) for k, (off, size) in enumerate(bank.entries)]
        rom[base:base + 16 + 16 * bank.count] = A.header_bytes(bank.tag, bank.total, ents)
    for sp in range(1, 252):
        at = CAMERA_ROWS + 0x30 * (sp - 1) + 4
        struct.pack_into(">f", rom, at, struct.unpack_from(">f", rom, at)[0] * (zoom_for or {}).get(sp, ZOOM))
        # Past an aim height of about 44 the game swaps the still close-up for a wide shot that sways (Zeus, Shaq,
        # Paul Bunyan, Cthulhu): no single background fits it. Keep tall people just under the limit.
        row = struct.unpack_from(">12f", rom, at - 4)
        if row[5] > STILL_AIM and [round(row[i], 3) for i in (4, 6, 7, 8)] == [1.3, -1.7, 15.0, 0.9]:
            struct.pack_into(">f", rom, at + 0x10, STILL_AIM)
    rom_out, st_out = os.path.join(outdir, "idle.z64"), os.path.join(outdir, "idle.st")
    open(rom_out, "wb").write(rom)
    raw = bytearray(gzip.open(ready).read())        # retarget_state: the state names the ROM's MD5
    raw[12:44] = hashlib.md5(bytes(rom)).hexdigest().upper().encode()
    with gzip.open(st_out, "wb") as f:
        f.write(raw)
    return rom_out, st_out


def _variant_bank(rom, poses, v, slot):
    """Put idle variant v into the people's pose bank, in place (it must fit where the bank is)."""
    from chars import archive as A, human as H, model as M, motion as MO, yay0, idlevariants as IV
    from chars.apply import RES_MODELS
    models = A.Archive.parse(rom, A.res_addr(rom, RES_MODELS))
    rig = MO.Rig.of(M.Model(yay0.unpack(models.record(rom, H.DONOR)), species=H.DONOR))
    base = poses.rom_off(slot)
    old = A.Archive.parse(rom, base)
    new = MO.encode_bank(IV.bank(rig, MO.decode_bank(poses.record(rom, slot)), v))
    if len(new) > old.total:
        raise ValueError(f"idle variant {v} needs {len(new)} bytes, the bank has {old.total}")
    rom[base:base + old.total] = new + bytes(old.total - len(new))


# ---------------------------------------------------------------- filming (runs in its own process)
def film(rom: str, ready: str, outdir: str, pairs):
    """Frames OUTDIR/<key>/NNN.png of each (key, slot[, arena]) idle loop, one loop each."""
    sys.path.insert(0, GAME)
    import worker as W
    from saltystadium.game.showcase import _spec
    w = W.Worker(rom, ready)
    e = w.emu
    import ctypes
    if SKIPDRAW:     # M64CMD_CORE_STATE_SET, M64CORE_SPEED_LIMITER off: the same pictures, sooner
        e.core.CoreDoCommand(17, 5, ctypes.byref(ctypes.c_int(0)))

    def skip(on):
        """Throw away the drawing of frames nobody keeps (extras/skipdraw.c, preloaded with SALTY_SKIPDRAW=1)."""
        try:
            ctypes.c_int.in_dll(ctypes.CDLL(None), "idle_skip").value = int(on)
        except ValueError:
            pass

    scans = 0
    base = SCENE   # the block is on the heap: it moves when a build changes earlier data (stock game: +0x70)

    def setf(k):
        e.w32(base + (FRAME - SCENE), k << 16)

    def closeup():
        """2P close-up playing its play-once clip. The block is on the heap and moves when the build or
        the arena changes, so look for it: scene 0x500, a play-once mode, a clip pointer."""
        nonlocal base, scans
        if e.r32(base) == CLOSEUP and e.r32(base + (MODE - SCENE)) and not e.r32(base + (MODE - SCENE)) & 0xFFFF \
                and e.r32(base + (CLIP - SCENE)) >> 24 == 0x80:
            return True
        scans += 1
        if scans % 6:            # a full scan of RDRAM is slow: every 6th frame is soon enough
            return False
        a = np.frombuffer(e.rdram, dtype=np.uint32)
        idx = np.nonzero(a == CLOSEUP)[0]
        idx = idx[idx + 0x18 < len(a)]
        m = a[idx + (MODE - SCENE) // 4]
        near = np.abs((idx * 4).astype(np.int64) - (SCENE & 0x7FFFFF)) < 0x8000
        # play-once modes; a few Pokemon (Slowpoke) loop their close-up clip (mode 0): only trusted at
        # the usual place of the block
        idx = idx[((m != 0) | near) & (m & 0xFFFF == 0) & (a[idx + (CLIP - SCENE) // 4] >> 24 == 0x80)]
        if not len(idx):
            return False
        base = 0x80000000 | int(idx[np.argmin(np.abs(idx * 4 - (SCENE & 0x7FFFFF)))]) * 4
        return True

    try:
        for key, slot, *more in pairs:
            stage = more[0] if more else STAGE
            part = more[1] if len(more) > 1 else None     # (from, to) share of the clip, played back and forth
            w.handle({"cmd": "load", "red": _spec({"slot": OPPONENT, "name": "B"}),
                      "blue": _spec({"slot": slot, "name": "A"})})
            if stage >= 0:
                e.w16(e.r32(STAGE_PTR) + 0x14, stage)
            for p in (0, 1):
                e.set_buttons(p, W._BTN["A"])
            e.step(4)
            for p in (0, 1):
                e.set_buttons(p, 0)
            e.step(2)
            w.state = "starting"
            w.fight["next_input"] = 10 ** 9          # nobody presses anything: no attacks
            n = 0
            skip(True)
            while not closeup() and n < 1500:   # play-once (0x20000; Lugia 0x70000)
                w._tick()
                n += 1
            if n >= 1500:
                print(f"FAIL {key}: no 2P close-up", flush=True)
                continue
            loop = e.r16(e.r32(base + (CLIP - SCENE)) + 10) - 1        # poses 0..n-2; reaching n-1 ends the clip
            for k in range(SETTLE):
                if k == SETTLE - 10:
                    skip(False)
                setf(k % loop)
                w._tick()
            d = os.path.join(outdir, key)
            os.makedirs(d, exist_ok=True)
            ks = list(range(0, loop, FILM_STEP))   # the cut-out keeps every FILM_STEP-th frame only
            if part:   # a calm stretch of a longer clip, forwards then backwards so the loop has no jump
                ks = [k for k in ks if part[0] * loop <= k < part[1] * loop]
                ks = ks + ks[-2:0:-1]
            setf(ks[0])
            w._tick()                    # the first picture otherwise still shows the last settle pose
            for i, k in enumerate(ks):
                setf(k)
                if SYNC_CLOCK:   # the battler's own clock drives wing flaps etc.: same value in every film
                    e.w32(base + 0x6C, 0x1000 + i * FILM_STEP)
                e.screenshot(os.path.join(d, f"{i * FILM_STEP:03d}.png"))
            print(("OK" if e.r32(base) == CLOSEUP else "FAIL") + f" {key}: {loop} frames", flush=True)
    finally:
        e.stop()


# ---------------------------------------------------------------- cut-out
_SESSION = None


def _mask(im):
    global _SESSION
    from PIL import Image
    from rembg import new_session, remove
    if _SESSION is None:
        _SESSION = new_session("isnet-general-use")
    a = np.array(remove(Image.fromarray(im), session=_SESSION, only_mask=True))
    return a[..., 0] if a.ndim == 3 else a


def _max3(d):
    return np.maximum(np.maximum(d[..., 0], d[..., 1]), d[..., 2])


def _plate(frames, bg):
    """The arena behind the Pokemon: each pixel from a frame where it is background, holes filled from
    around them (normalized blur at quarter size)."""
    from PIL import Image
    from scipy import ndimage
    known = bg.any(0)
    plate = frames[0].copy()          # (no stack of every frame: 1.3 GB)
    first = np.argmax(bg, 0)
    for i in range(1, len(frames)):
        m = first == i
        plate[m] = frames[i][m]
    plate = plate.astype(np.float32)
    H, W = known.shape
    small = lambda a: np.array(Image.fromarray(a).resize((W // 4, H // 4), Image.BOX), np.float32)
    k = small((known * 255).astype(np.uint8)) / 255.0
    ps = np.stack([small(np.ascontiguousarray(plate[..., c]).astype(np.uint8)) for c in range(3)], -1) * k[..., None]
    fill = np.zeros_like(ps)
    w = np.zeros_like(k)
    for sigma in (2, 6, 18, 54):
        num = np.stack([ndimage.gaussian_filter(ps[..., c], sigma) for c in range(3)], -1)
        den = ndimage.gaussian_filter(k, sigma)
        take = (w == 0) & (den > 1e-3)
        fill[take] = num[take] / den[take][..., None]
        w[take] = 1
    big = np.stack([np.array(Image.fromarray(fill[..., c].clip(0, 255).astype(np.uint8)).resize((W, H), Image.BILINEAR))
                    for c in range(3)], -1).astype(np.float32)
    return np.where(known[..., None], plate, big)


def _triangulate(white, dark, core=None, solid=False, roi=None):
    """Colour and alpha from the same poses over two known backgrounds (white and dark arena):
    A = aF + (1-a)Pw, B = aF + (1-a)Pd. Exact for see-through parts (wings, gas) and soft edges.
    core: where the model cut-out saw the Pokemon (the scenery checks below skip it)."""
    from scipy import ndimage
    d = np.stack([_max3(np.maximum(a, b) - np.minimum(a, b)) for a, b in zip(white, dark)])
    dptp = np.ptp(np.stack([_max3(k) for k in dark]), 0)
    bg = d > 100                                   # the arenas differ a lot everywhere; the Pokemon doesn't
    # (150 missed the white arena's grey wall emblem: its plate was guessed from the fog -> a smudge)
    # where the arenas look less unlike (the white arena's grey wall emblem against the dark one) a pixel
    # the dark film never changes, away from the model cut-out, is bare arena too
    if core is not None:
        # (d > 40: black hair over the black arena never changes in the dark film either, but it is black in
        # the white film too, so the two films agree there: without this a black braid was erased in places)
        bg |= ((dptp < 8) & ~core)[None] & (d > 40)
        bg |= (d > 75) & ~core[None]
    pw, pd = _plate(white, bg), _plate(dark, bg)
    diff = pw - pd
    n2 = np.maximum((diff ** 2).sum(-1), 400.0)
    H, W = d.shape[1:]
    out = ~core if core is not None else np.ones((H, W), bool)
    # the HP boxes: the same in both films and never moving, in the top corners (big birds' wings
    # reach them; their moving wings are never still)
    ws = np.ptp(np.stack([_max3(w) for w in white]), 0)
    still = (d < 24).all(0) & (ws < 6)
    corner = np.zeros((H, W), bool)
    corner[: int(H * 0.3), : int(W * 0.35)] = True
    corner[: int(H * 0.3), int(W * 0.65):] = True
    empty = ndimage.binary_dilation(still & corner, iterations=3)
    # scenery that moves in one film only (drifting fog in the white arena, swinging lamps in the dark
    # one): where the other film never changes, a frame only counts as Pokemon where it is clearly
    # unlike the bare arena in the moving film too (a dark tail over the dark floor is still far from
    # the white fog)
    ds_all = dptp < 8
    # still in both films and unlike in the two arenas: scenery the model cut-out may take for part of a
    # big Pokemon (the white arena's wall emblem, the dark arena's lamp); a still part of the Pokemon
    # itself looks about the same in both films
    empty |= (ws < 8) & ds_all & (d.min(0) > 90)
    # two small fixed marks of the arenas look alike in both films (2560x1920: x 1230-1310 y 84-95, x 900-1010
    # y 150-180) and showed as dark crumbs beside tall hats: never fighter while they stay still
    if (H, W) == (1920, 2560):
        marks = np.zeros((H, W), bool)
        marks[80:100, 1225:1316] = True
        marks[145:186, 895:1016] = True
        empty |= marks & (ws < 8) & ds_all
    # (d > 40: where the two films agree it is the fighter, never the arena. A pure black coat never changes
    # in either film, and the model misses it over the black arena: these rules used to cut it to shreds)
    apart = d.min(0) > 40
    ws_still = (ws < 8) & out & apart
    ds_still = ds_all & out
    del ws, d
    rgb, al = [], []
    # only the area around the figure counts (the caller clears everything outside roi)
    y0, y1, x0, x1 = 0, H, 0, W
    if roi is not None and roi.any():
        ys, xs = np.nonzero(roi.any(1))[0], np.nonzero(roi.any(0))[0]
        y0, y1, x0, x1 = max(0, ys[0] - 4), min(H, ys[-1] + 5), max(0, xs[0] - 4), min(W, xs[-1] + 5)
    box = (slice(y0, y1), slice(x0, x1))
    pw, pd, diff, n2, empty, ws_still, ds_still = (q[box] for q in (pw, pd, diff, n2, empty, ws_still, ds_still))
    for wf, df in zip(white, dark):
        a, b = wf[box], df[box]
        a, b = a.astype(np.float32), b.astype(np.float32)
        alpha = np.clip(1 - ((a - b) * diff).sum(-1) / n2, 0, 1)
        alpha[empty] = 0
        alpha[ds_still & (_max3(np.abs(a - pw)) < 80) & (_max3(np.abs(a - b)) > 40)] = 0
        alpha[ws_still] = 0          # nothing of the Pokemon ever passed there in the white film
        f = (b - (1 - alpha[..., None]) * pd) / np.maximum(alpha, 0.05)[..., None]
        if solid:   # fighters are opaque: the two arenas light them a little differently, which reads as
            # half see-through skin and hats; inside the outline they are solid, in their own colours
            # (a small shaded spot inside him, like a neck under a chin, can read as nearly see-through, and
            # dividing by that turned it into red and yellow specks: such spots are solid too. Bare arena
            # between hair and neck stays open: it reads as fully see-through)
            body = alpha > 0.3
            lab, k = ndimage.label(ndimage.binary_fill_holes(body) & ~body)
            if k:
                ids = range(1, k + 1)
                spot = (ndimage.sum(lab > 0, lab, ids) < 0.005 * body.sum()) & (ndimage.mean(alpha, lab, ids) > 0.05)
                body |= np.isin(lab, 1 + np.nonzero(spot)[0])
            inner = ndimage.binary_erosion(body, iterations=1)
            alpha[inner] = 1
            f[inner] = (a[inner] + b[inner]) / 2
        full, fa = wf.copy(), np.zeros((H, W), np.uint8)
        full[box] = np.clip(f, 0, 255).astype(np.uint8)
        fa[box] = (alpha * 255).astype(np.uint8)
        rgb.append(full)
        al.append(fa)
    return rgb, np.stack(al)


KEYS = 3          # long loops: the cut-out model runs on every KEYS-th frame, the rest come from the plate
PLATE_OFF = 0.03  # share of a key frame's background that may differ from the plate before the plate is dropped


def _opened(a, shape):
    """ndimage.binary_opening(a, structure=shape), same result; much faster where OpenCV is installed."""
    try:
        import cv2
    except ImportError:
        from scipy import ndimage
        return ndimage.binary_opening(a, structure=shape)
    k, edge = shape.astype(np.uint8), dict(borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return cv2.dilate(cv2.erode(a.astype(np.uint8), k, **edge), k, **edge).astype(bool)


def _center_solid(m):
    """The model sometimes punches a hole in pale skin or white cloth in the middle of the chest (Ayaya's
    neckline, Snoop Dogg's hoodie strings, classroom arena). Holes and half see-through patches on the
    body's centre line are made solid; the real gaps (arm to body, hair to neck) are off to the sides and
    stay. Worked out at quarter size."""
    from scipy import ndimage
    s = m[::4, ::4]
    ys, xs = np.nonzero(s > 128)
    if not len(xs):
        return m
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    s = np.pad(s[y0:y1, x0:x1], 6)
    solid = s > 128
    r = np.hypot(*np.mgrid[-3:4, -3:4]) <= 3
    full = ndimage.binary_fill_holes(ndimage.binary_closing(solid, structure=r)) | solid
    full = ndimage.binary_erosion(full)
    w = np.percentile(xs, 99) - np.percentile(xs, 1)
    off = np.abs(np.arange(s.shape[1]) - 6 + x0 - np.median(xs)) / w
    bad = full & (s < 250)
    fill = bad & (off < 0.07)[None]
    lab, k = ndimage.label(bad)
    for i, (sy, sx) in enumerate(ndimage.find_objects(lab)):
        if off[(sx.start + sx.stop) // 2] < 0.12 and sx.stop - sx.start < 0.35 * w:
            fill[sy, sx] |= lab[sy, sx] == i + 1
    fill = (ndimage.binary_dilation(fill, iterations=1) & full)[6:-6, 6:-6]
    m = m.copy()
    part = m[y0 * 4:y1 * 4, x0 * 4:x1 * 4]
    part[np.repeat(np.repeat(fill, 4, 0), 4, 1)[:part.shape[0], :part.shape[1]]] = 255
    return m


def _masks(ims):
    """Alpha of every frame. Short loops: the cut-out model on each frame. Long loops (the camera never
    moves): the model on every KEYS-th frame; a pixel that is background in any of them gives the
    plate, and a frame's alpha is how far it is from the plate (pixels no key frame saw as background
    take the nearest key frame's alpha). About half the cost, same look."""
    from scipy import ndimage
    n = len(ims)
    if n <= 24:
        return np.stack([_mask(im) for im in ims]).astype(np.uint8)
    keys = list(range(0, n, KEYS))
    km = np.stack([_center_solid(_mask(ims[i])) for i in keys])
    full = np.zeros((n,) + ims[0].shape[:2], np.uint8)
    ys, xs = np.nonzero((km > 16).any(0))
    if not len(ys):
        return full
    H, W = full.shape[1:]       # work around the figure only (the motions are small)
    y0, y1, x0, x1 = max(0, ys.min() - 80), min(H, ys.max() + 81), max(0, xs.min() - 80), min(W, xs.max() + 81)
    km = km[:, y0:y1, x0:x1]
    ims = [im[y0:y1, x0:x1] for im in ims]
    bg = km < 10
    known = bg.any(0)
    first = np.argmax(bg, 0)
    plate = np.zeros_like(ims[0])
    for j, i in enumerate(keys):
        sel = first == j
        plate[sel] = ims[i][sel]
    near = [min(range(len(keys)), key=lambda j: min(abs(f - keys[j]), n - abs(f - keys[j]))) for f in range(n)]
    # the plate only holds when the camera is still (tall fighters get a wide shot that sways): check it
    # on the key frames, and if it disagrees with the model, run the model on every frame instead
    off = np.mean([(np.abs(ims[i].astype(np.int16) - plate).max(-1) > 30)[bg[j]].mean()
                   for j, i in enumerate(keys)])     # still camera: 0; swaying wide shot: 0.1-0.4
    if off > PLATE_OFF:
        for f in range(n):
            full[f, y0:y1, x0:x1] = km[keys.index(f)] if f in keys else _mask(ims[f])
        return full
    for f, im in enumerate(ims):
        d = np.abs(im.astype(np.int16) - plate).max(-1)
        a = np.clip((d - 8) * (255 / 22), 0, 255)
        a[~known] = km[near[f]][~known]      # where no key frame saw the background (key frames are close)
        # inside the figure the model wins: a hat, crown or pale hair close in colour to the arena behind
        # it would come out partly see-through from the plate alone (the plate only trims the edges)
        a = np.maximum(a, ndimage.binary_erosion(km[near[f]] > 200, iterations=3) * 255.0)
        solid = a > 128
        holes = ndimage.binary_fill_holes(solid) & ~solid      # clothes that match the ground: small holes
        lab, k = ndimage.label(holes)
        if k:
            sizes = ndimage.sum(holes, lab, range(1, k + 1))
            a[np.isin(lab, 1 + np.nonzero(sizes < 600)[0])] = 255
        full[f, y0:y1, x0:x1] = a.astype(np.uint8)
    return full


def loop_webp(frames_dir: str, out: str, still: str | None = None, step: int = 2, person: bool = False,
              max_h: int = MAX_H, dark_dir: str | None = None, solid: bool = False):
    """Cut every `step`-th frame out (30 fps), steady the edges, write the animated WebP (and the
    middle frame as a still PNG if `still`). Returns (width, height, frames, edges touched)."""
    from PIL import Image
    from scipy import ndimage
    fs = sorted(f for f in os.listdir(frames_dir) if f.endswith(".png") and int(f[:-4]) % step == 0)
    ims = [np.array(Image.open(os.path.join(frames_dir, f)).convert("RGB")) for f in fs]
    if not ims:
        raise ValueError("no frames")
    H, W = ims[0].shape[:2]
    if dark_dir:
        # The same poses on a dark arena. The Pokemon looks about the same in both films (the light
        # differs a little), the background never does: the difference is the cut-out. The model
        # cut-out runs on a few frames only, to mark the area around the Pokemon (the HP boxes are the
        # same in both films too).
        dk = [np.array(Image.open(os.path.join(dark_dir, f)).convert("RGB")) for f in fs]
        roi = np.zeros((H, W), bool)
        both = np.zeros((H, W), bool)
        for i in sorted({0, len(ims) // 4, len(ims) // 2, 3 * len(ims) // 4}):
            mw, md = _mask(ims[i]) > 64, _mask(dk[i]) > 64
            roi |= mw | md
            both |= mw & md
        # the model cut-out in BOTH films: scenery it mistakes for the Pokemon (the white arena's wall
        # emblem, the dark arena's lamp) is only in one of them
        core = ndimage.binary_dilation(both, iterations=8)
        # generous: wings and tails swing well past the sampled poses; the biggest-blob step below
        # still drops anything that only looks alike in both arenas (the HP boxes)
        roi = ndimage.binary_dilation(roi, iterations=90)
        ims, al = _triangulate(ims, dk, core, solid=solid, roi=roi)
        al *= roi
        del dk
    else:
        al = _masks(ims)
    # isnet sometimes keeps the ground seen through a gap (between an arm and the body). The camera
    # never moves, so every pixel that is background in any frame gives a background plate, and a
    # pixel that matches the plate in another frame is background there too.
    # work on the area around the fighter only (frames are large)
    ys, xs = np.nonzero((al > 16).any(0))
    if len(ys):
        cy0, cy1 = max(0, ys.min() - 40), min(H, ys.max() + 41)
        cx0, cx1 = max(0, xs.min() - 40), min(W, xs.max() + 41)
        ims = [im[cy0:cy1, cx0:cx1].copy() for im in ims]
        al = np.ascontiguousarray(al[:, cy0:cy1, cx0:cx1])
        hud = (cy0, cx0, H, W)
        H, W = al.shape[1:]
    else:
        hud = (0, 0, H, W)
    bg = al < 10
    if not dark_dir:
        known = bg.any(0)
        first = np.argmax(bg, 0)       # frame by frame: a 16-bit copy of the whole film took gigabytes
        plate = np.zeros(ims[0].shape, np.int16)
        for i in range(len(ims)):
            plate[first == i] = ims[i][first == i]
        same = np.stack([(np.abs(im - plate).max(-1) < 14) & known for im in ims])
        # only real see-through gaps: solid patches, not speckles where clothes match the ground colour
        blob = np.hypot(*np.mgrid[-3:4, -3:4]) <= 3
        for i in range(len(same)):
            m = _opened(same[i], blob)
            lab, n = ndimage.label(m)
            if n:
                sizes = ndimage.sum(m, lab, range(1, n + 1))
                m = np.isin(lab, 1 + np.nonzero(sizes >= 600)[0])
            same[i] = ndimage.binary_dilation(m, iterations=2) & same[i]
        al = np.where(same, 0, al).astype(np.uint8)
        if person:
            al = np.stack([_center_solid(x) for x in al])
        del same
    # steady edges: median over neighbouring frames (the loop wraps)
    # (not for two-arena cut-outs: they are exact per frame, and a median erases fast wing beats)
    if not dark_dir:
        pr, nx = np.roll(al, 1, 0), np.roll(al, -1, 0)      # median of three, without a float copy
        al = np.maximum(np.minimum(pr, al), np.minimum(np.maximum(pr, al), nx))
        del pr, nx
    # the fighter is the biggest blob of all frames together; the HP boxes (top corners) never count
    disk = np.hypot(*np.mgrid[-4:5, -4:5]) <= 4
    union = ndimage.binary_opening((al > 128).any(0), structure=disk)
    lab, n = ndimage.label(union)
    if not n:
        raise ValueError("nothing cut out")
    sizes = ndimage.sum(np.ones_like(union), lab, range(1, n + 1))
    for i, sl in enumerate(ndimage.find_objects(lab)):
        oy, ox, FH, FW = hud          # HP boxes sit in the top corners of the full frame
        if sl[0].stop + oy <= FH * 0.3 and (sl[1].stop + ox <= FW * 0.32 or sl[1].start + ox >= FW * 0.68):
            sizes[i] = 0
    keep = ndimage.binary_dilation(lab == 1 + int(np.argmax(sizes)), structure=disk, iterations=2)
    al = np.where(keep[None], al, 0).astype(np.uint8)
    if dark_dir:
        # per frame: faint haze off, and loose specks (far smaller than the body) dropped
        al[al < (40 if solid else 12)] = 0     # fighters: faint streaks of arena haze go too
        for i in range(len(al)):
            lab, n = ndimage.label(al[i] > 0)
            if n > 1:
                sizes = ndimage.sum(np.ones(lab.shape), lab, range(1, n + 1))
                # faint detached patches are left-over scenery (solid detached parts, like a
                # Haunter's hands, stay)
                faint = ndimage.mean(al[i], lab, range(1, n + 1)) < 90
                drop = (sizes < 0.01 * sizes.max()) | (faint & (sizes < sizes.max()))
                al[i][np.isin(lab, 1 + np.nonzero(drop)[0])] = 0
            # pale patches inside the body (a muzzle lit a little differently in the two arenas) come
            # out half see-through: small enclosed patches that aren't bare arena are made solid
            solid = al[i] > 128
            holes = ndimage.binary_fill_holes(solid) & ~solid
            hl, hn = ndimage.label(holes)
            if hn:
                hs = ndimage.sum(np.ones(hl.shape), hl, range(1, hn + 1))
                small = np.isin(hl, 1 + np.nonzero(hs < 0.03 * solid.sum())[0])
                al[i][small & (al[i] >= 40)] = 255
            if person:
                # faint arena specks beside tall hats: people are opaque, so nothing under half opacity
                # belongs to them more than 3 px away from the solid figure (soft edges are closer)
                near = ndimage.binary_dilation(al[i] > 200, iterations=3)
                al[i][(al[i] < 128) & ~near] = 0
    ys, xs = np.nonzero((al > 16).any(0))
    pad = 6
    y0, y1 = max(0, ys.min() - pad), min(H, ys.max() + pad + 1)
    x0, x1 = max(0, xs.min() - pad), min(W, xs.max() + pad + 1)
    touches = [k for k, v in (("top", y0 == 0), ("bottom", y1 == H), ("left", x0 == 0), ("right", x1 == W)) if v]
    k = min(1.0, max_h / (y1 - y0))
    size = (max(1, round((x1 - x0) * k)), max(1, round((y1 - y0) * k)))
    frames = []
    for im, a in zip(ims, al):
        rgba = np.dstack([im, a])[y0:y1, x0:x1]
        rgba[rgba[..., 3] < 8] = 0
        frames.append(Image.fromarray(rgba).resize(size, Image.LANCZOS))
    if person:
        frames = upper(frames, fill=0.0 if evenly_lit(out) else FILL)
        frames = [fill_slivers(f)[0] for f in frames]
        frames = [fill_small_holes(f) for f in frames]
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    mid = frames[len(frames) // 2]
    # the game's own speed (frames are every `step`-th pose of 30 fps), each loop with its own start
    # frame and a slightly different pace (from its file name): two fighters never move in sync
    seed = zlib.crc32(os.path.basename(out).encode())
    start = seed % len(frames)
    frames = frames[start:] + frames[:start]
    pace = round(1000 * step / 30 * (0.88 + 0.24 * ((seed >> 8) % 1000) / 999))
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=pace, loop=0,
                   lossless=False, quality=72, alpha_quality=90, method=4)
    if still:
        mid.save(still)
    return size[0], size[1], len(frames), touches


# People are shown from the head to the waist, larger, with the face's shadows filled in
# (the owner: faces matter, clothes don't; in-game light leaves dark eye sockets).
TOP = 0.56        # share of the figure kept, from the top of the head
HEAD = 0.30       # head band (share of the crop) whose shadows are filled
FILL = 0.55       # how far the face's shadows move toward its middle tone (the skin tone stays)
TARGET = 760      # people's loop height after enlarging (at most 2x)
FADE = 0.35       # people: bottom share of the crop that fades out (no hard cut at the waist)


def evenly_lit(out: str) -> bool:
    """A fighter whose photo face is lit evenly (skins/KEY/human.json shape.even): it has no shadows to fill,
    and lifting its dark hair and lashes turns them red. out: the loop file, data/models/<key>[.vN].webp."""
    key = os.path.basename(out).split(".")[0].upper()
    p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(out))), "skins", key, "human.json")
    try:
        with open(p, encoding="utf-8") as f:
            return bool((json.load(f).get("shape") or {}).get("even"))
    except (OSError, ValueError):
        return False


def upper(frames, person=True, fill=FILL):
    """Crop a person's loop frames (RGBA PIL images) to head + upper body, enlarge, fill face shadows."""
    from PIL import Image

    arr = [np.array(f.convert("RGBA")) for f in frames]
    a = np.stack([x[..., 3] for x in arr]) > 16
    ys, xs = np.nonzero(a.any(0))
    y0, y1 = ys.min(), ys.max() + 1
    if person:
        y1 = y0 + int((y1 - y0) * TOP)
        sub = a[:, y0:y1].any(0)
        xs = np.nonzero(sub.any(0))[0]
    x0, x1 = max(0, xs.min() - 6), xs.max() + 7
    y0 = max(0, y0 - 6)
    h = y1 - y0
    k = min(2.0, TARGET / h) if person else 1.0
    w = np.ones(h, np.float32)
    fade = waist_fade(h)
    if person:
        yy = np.arange(h) / h
        w = np.clip((HEAD + 0.1 - yy) / 0.1, 0, 1)           # 1 on the head, fading out below it
    out = []
    for x in arr:
        c = x[y0:y1, x0:x1].astype(np.float32)
        if person:
            # fill the face's shadows toward its own middle tone: dark eye sockets go, the skin
            # tone itself stays (no overall brightening)
            rgb = c[..., :3]
            lum = rgb.mean(-1) + 1
            band = (w > 0.99)[:, None] & (c[..., 3] > 128)
            if band.any():
                med = np.median(lum[band])
                f = np.where(lum < med, 1 + fill * (med / lum - 1), 1.0)
                f = 1 + (np.minimum(f, 1.8) - 1) * w[:, None]
                c[..., :3] = rgb * f[..., None]
        if person:
            c[..., 3] = np.where(c[..., 3] < 12, 0, c[..., 3]) * fade[:, None]   # no faint halo box
        im = Image.fromarray(np.clip(c, 0, 255).astype(np.uint8))
        if k != 1.0:
            im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS)
        out.append(im)
    return out


def fill_small_holes(im, share=0.002):
    """Small holes anywhere inside a person (a slot in a mortarboard where the two arenas light the hat
    differently) take the colour of the cloth next to them; big gaps (between arm and body) stay."""
    from PIL import Image
    from scipy import ndimage
    p = np.array(im.convert("RGBA")); a = p[..., 3]; m = a > 128
    holes = ndimage.binary_fill_holes(m) & (a < 250)
    lab, n = ndimage.label(holes)
    if not n:
        return im
    sizes = ndimage.sum(holes, lab, range(1, n + 1))
    fill = np.isin(lab, 1 + np.nonzero(sizes < share * m.sum())[0])
    if not fill.any():
        return im
    src = a >= 250
    iy, ix = ndimage.distance_transform_edt(~src, return_distances=False, return_indices=True)
    p[fill, :3] = p[iy[fill], ix[fill], :3]; p[fill, 3] = 255
    return Image.fromarray(p)


def fill_slivers(im):
    """The human models' collars have thin holes (the arena shows between neck and shirt). Thin enclosed gaps
    around the neck take the colour of the cloth next to them; wider gaps (arms, long hair) stay."""
    from PIL import Image
    from scipy import ndimage
    p = np.array(im.convert("RGBA")); a = p[..., 3]; h, w = a.shape
    y0, y1 = int(h * .30), int(h * .60)
    s = a[y0:y1] > 128
    xs = np.nonzero(s.any(0))[0]
    if not len(xs): return im, 0
    mid, sw = np.median(np.nonzero(s)[1]), xs[-1] - xs[0]
    r = max(2, round(h / 250)); disk = np.hypot(*np.mgrid[-r:r+1, -r:r+1]) <= r
    q = np.pad(s, r + 1)
    full = ndimage.binary_fill_holes(ndimage.binary_closing(q, structure=disk))[r+1:-r-1, r+1:-r-1] | s
    full[-2:] = s[-2:]
    gap = full & (a[y0:y1] < 250)
    gap &= ndimage.binary_dilation(full & ~s, iterations=2)      # with its soft rim
    lab, n = ndimage.label(gap); fill = np.zeros_like(gap)
    for i, sl in enumerate(ndimage.find_objects(lab)):
        m = lab[sl] == i + 1; cx = (sl[1].start + sl[1].stop) / 2
        if abs(cx - mid) < .22 * sw and m.sum() >= 6 and ndimage.distance_transform_edt(np.pad(m, 1)).max() < h * .016:
            fill[sl] |= m
    if fill.any():
        src = (a[y0:y1] >= 250) & ~ndimage.binary_dilation(fill, iterations=1)
        iy, ix = ndimage.distance_transform_edt(~src, return_distances=False, return_indices=True)
        b = p[y0:y1]; b[fill, :3] = b[iy[fill], ix[fill], :3]; b[fill, 3] = 255
    return Image.fromarray(p), int(fill.sum())


def waist_fade(h: int):
    """Alpha ramp for the bottom FADE of a head-to-waist crop: the body fades out instead of ending in a
    straight cut that looks like the picture was clipped."""
    t = np.clip((h - 1 - np.arange(h)) / max(1.0, h * FADE), 0, 1).astype(np.float32)
    return t * t        # eases out slowly: bright skin (bare arms) still reaches zero gradually


# ---------------------------------------------------------------- driver
def roster_slots(data=DATA) -> dict:
    with open(os.path.join(data, "roster.toml"), "rb") as f:
        return {x["key"]: x["slot"] for x in tomllib.load(f).get("fighter", []) if x.get("enabled", True)}


TALL = 1.2     # people this tall (build height) are filmed in the game's wide shot, which sways: their
               # idle variants would jump in size, so they keep only the game idle


def people_slots(data=DATA, variants: bool = False) -> set:
    """Slots drawn as people (characters.yaml entries with a human: body); variants: only the people
    that get idle variants (shorter than TALL)."""
    import yaml
    with open(os.path.join(data, "characters.yaml"), encoding="utf-8") as f:
        chars = (yaml.safe_load(f) or {}).get("characters") or []
    return {c["slot"] for c in chars if c.get("human")
            and not (variants and float((c["human"].get("build") or {}).get("height", 1.0)) >= TALL)}


def missing_loops(keys, data=DATA, variant: int = 0) -> list:
    """Keys without their loop; variant > 0: people without that idle variant (<key>.v<N>.webp)."""
    if variant:
        slots, people = roster_slots(data), people_slots(data, variants=True)
        keys = [k for k in keys if slots.get(k) in people]
    name = (lambda k: f"{k}.v{variant}.webp") if variant else (lambda k: k + ".webp")
    return [k for k in keys if not os.path.isfile(os.path.join(data, "models", name(k)))]


def make_loops(keys, gamedata: str, data=DATA, workers: int = 1, variant: int = 0) -> dict:
    """Film and cut out the idle loop of each roster key; returns {key: "ok" | reason}.
    variant > 0: people only, their idle variant N (chars.idlevariants) -> data/models/<key>.v<N>.webp."""
    slots = roster_slots(data)
    people = people_slots(data)
    unknown = [k for k in keys if k not in slots]
    result = {k: "not in roster.toml (or disabled)" for k in unknown}
    if variant:
        short = people_slots(data, variants=True)
        keys = [k for k in keys if slots.get(k) in short]
    models = os.path.join(data, "models")
    name = (lambda k: f"{k}.v{variant}") if variant else (lambda k: k)
    jobs = [(name(k), slots[k], os.path.join(models, name(k) + ".webp"),
             None if variant or os.path.isfile(os.path.join(models, k + ".png")) else os.path.join(models, k + ".png"),
             slots[k] in people)
            for k in keys if k in slots]
    result.update(_film_and_cut(jobs, gamedata, workers, MAX_H, FIGHTER_STAGES, None, FIGHTER_WIDE, variant=variant,
                                person_slot=min(people) if variant and people else None, solid=True))
    return result


MASCOT_H = 320                       # the NEXT FIGHT mascot is shown about 220 px tall


def mascot_path(dex: int, data=DATA) -> str:
    return os.path.join(data, "mascots", f"{dex:03d}.webp")


def ensure_stock_game(gamedata: str, rom_from: str | None = None):
    """A game with no custom fighters in GAMEDATA (salty.z64 + ready.st), built once (~3 min) from the
    ROM the stream uses (found like the stream finds it; rom_from = a gamedata folder that remembers it)."""
    if all(os.path.isfile(os.path.join(gamedata, f)) for f in ("salty.z64", "ready.st")):
        return
    root = os.path.abspath(os.path.join(GAME, "..", ".."))
    for p in (GAME, root):
        if p not in sys.path:
            sys.path.insert(0, p)
    import prepare
    from saltystadium.game.__main__ import find_rom
    print("Building a stock copy of the game for the mascots (once, about 3 minutes)...", flush=True)
    prepare.main(find_rom(rom_from or gamedata), gamedata, characters=None)


def make_mascots(nums, gamedata: str, data=DATA, workers: int = 1) -> dict:
    """Idle loops of stock Pokemon (national dex numbers) for the corner mascot; {dex: "ok" | reason}."""
    ensure_stock_game(gamedata, os.path.join(os.path.dirname(os.path.abspath(gamedata)), "gamedata"))
    jobs = [(f"{n:03d}", n, mascot_path(n, data), None, False) for n in nums]
    return _film_and_cut(jobs, gamedata, workers, MASCOT_H, MASCOT_STAGES, FRONT_CLIP, WIDE)


def _film_and_cut(jobs, gamedata: str, workers: int, max_h: int, stages=None, clip_for=None,
                  zoom_for=None, variant: int = 0, person_slot: int | None = None, solid: bool = False) -> dict:
    clip_for = clip_for or {}
    """jobs: (name, species slot, webp out, still png out or None, person). Films 2P close-ups, cuts them out."""
    result = {}
    if not jobs:
        return result
    if stages:   # white arena -> frames/<name>, dark arena -> frames/<name>_dark
        pairs = [p for name, slot, *_ in jobs for p in ([name, slot, stages[0]], [name + "_dark", slot, stages[1]])]
        for p in pairs:
            if p[1] in clip_for:
                p.append(clip_for[p[1]][1])
    else:   # people on the classroom arena: hats, pale hair and clothes never match its backdrop
        pairs = [[name, slot, PERSON_STAGE] if person else [name, slot] for name, slot, _, _, person in jobs]
    tmp = tempfile.mkdtemp(prefix="idle_")
    try:
        rom, st = capture_rom(os.path.join(gamedata, "salty.z64"), os.path.join(gamedata, "ready.st"), tmp,
                              {sp: c[0] for sp, c in clip_for.items()}, zoom_for, variant, person_slot)
        frames = os.path.join(tmp, "frames")
        env = dict(os.environ, SALTY_VIDEO_SIZE=VIDEO, PYTHONPATH=os.pathsep.join(
            [os.path.abspath(os.path.join(GAME, "..", "..")), os.environ.get("PYTHONPATH", "")]))
        if SKIPDRAW:
            if not os.path.exists(SKIPDRAW_SO):
                raise FileNotFoundError(f"SALTY_SKIPDRAW=1 needs {SKIPDRAW_SO} (copy helper-kit/extras/skipdraw.so)")
            env["LD_PRELOAD"] = SKIPDRAW_SO
        procs = []
        for i in range(max(1, workers)):
            part = pairs[i::max(1, workers)]
            if not part:
                continue
            cmd = [sys.executable, "-u", os.path.abspath(__file__), "--film", rom, st, frames, json.dumps(part)]
            if os.name != "nt" and not os.environ.get("DISPLAY") and shutil.which("xvfb-run"):
                cmd = ["xvfb-run", "-a", "-s", "-screen 0 1400x1100x24"] + cmd
            wenv = dict(env, M64_WORKDIR=os.path.join(tmp, f"emu{i}"))   # own screenshot folder per emulator
            procs.append(subprocess.Popen(cmd, env=wenv, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                          text=True, cwd=GAME))
        for p in procs:
            for line in p.stdout:
                if line.startswith(("OK ", "FAIL ")):
                    print(line.rstrip(), flush=True)
            p.wait()
        for name, _, out, still, person in jobs:
            d = os.path.join(frames, name)
            dark = os.path.join(frames, name + "_dark") if stages else None
            if not os.path.isdir(d) or (dark and not os.path.isdir(dark)):
                result[name] = "not filmed"
                continue
            try:
                w, h, n, touches = loop_webp(d, out, still=still, person=person, max_h=max_h, dark_dir=dark, solid=solid)
            except Exception as ex:   # report and go on with the others
                result[name] = f"cut-out failed: {ex}"
                continue
            shutil.rmtree(d, ignore_errors=True)
            if dark:
                shutil.rmtree(dark, ignore_errors=True)
            result[name] = "ok"
            print(f"{name}: {w}x{h}, {n} frames" + (f", touches the {'/'.join(touches)} edge" if touches else ""),
                  flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return result


def parse_nums(spec: str) -> list:
    """"1-251", "25,94", "1-9,25" -> dex numbers (1-251 only: the game has gen 1 and 2)."""
    out = []
    for part in (spec or "1-251").split(","):
        a, _, b = part.strip().partition("-")
        out += range(int(a), int(b or a) + 1)
    bad = [n for n in out if not 1 <= n <= 251]
    if bad:
        raise ValueError(f"not a gen 1-2 dex number: {bad}")
    return sorted(set(out))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "--film":
        film(argv[1], argv[2], argv[3], json.loads(argv[4]))
        return 0
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("keys", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--missing", action="store_true")
    ap.add_argument("--gamedata", default=os.environ.get("SALTY_GAMEDATA", "gamedata"))
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--variants", default="0,1,2,3", help="which loops: 0 = the idle (everyone), 1-3 = "
                    "people's idle variants (chars.idlevariants)")
    ap.add_argument("--mascots", nargs="?", const="1-251", default=None, metavar="DEX",
                    help="stock Pokemon mascot loops (default all of 1-251)")
    a = ap.parse_args(argv)
    if a.mascots is not None:
        nums = parse_nums(a.mascots)
        if a.missing:
            nums = [n for n in nums if not os.path.isfile(mascot_path(n, a.data))]
        if not nums:
            print("nothing to do")
            return 0
        res = make_mascots(nums, a.gamedata, a.data, a.workers)
        bad = {k: v for k, v in res.items() if v != "ok"}
        for k, v in bad.items():
            print(f"WARNING: no mascot loop for #{k}: {v}")
        print(f"{len(res) - len(bad)} of {len(res)} mascot loops written to {os.path.join(a.data, 'mascots')}")
        return 1 if bad else 0
    keys = list(roster_slots(a.data)) if a.all else a.keys
    res = {}
    for v in [int(x) for x in a.variants.split(",")]:
        todo = missing_loops(keys, a.data, v) if a.missing else keys
        if todo:
            res.update(make_loops(todo, a.gamedata, a.data, a.workers, v))
    if not res:
        print("nothing to do")
        return 0
    bad = {k: v for k, v in res.items() if v != "ok"}
    for k, v in bad.items():
        print(f"WARNING: no idle loop for {k}: {v}")
    print(f"{len(res) - len(bad)} of {len(res)} idle loops written to {os.path.join(a.data, 'models')}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
