"""Make Twitch-chat braille art of Pokemon from their official artwork (PokeAPI sprites repo).

  python tools/chat_art.py            writes data/chat_art.txt: one picture for every gen 1 and 2
                                      Pokemon (national dex 1-251), in dex order. Pictures already in
                                      the file are kept as they are; only missing ones are downloaded.
  python tools/chat_art.py --all      remakes every picture

Only gen 1 and 2 Pokemon go in the file (the game is Pokemon Stadium 2): anything else in it is dropped.

Each picture is 24 braille characters wide (48 x up to 56 dots), drawn as thin lines: the outline,
the colour edges and the darkest parts (eyes, mouth, cracks), with the body left empty. A filled style
read as a blob in chat (Graveler). Every new picture must pass blob_check (solid cells, height, length). Rows are joined with spaces,
so Twitch chat wraps them into the picture. Blank cells before a row's last dot use a single-dot
character, because on Windows the empty braille character is narrower and would shift the row.
Standard library only (a small PNG reader is included).
"""
from __future__ import annotations

import math
import os
import struct
import sys
import urllib.request
import zlib

BASE = "https://raw.githubusercontent.com/PokeAPI/sprites/master/sprites/pokemon/other"
# (label, national dex number, artwork set, darkest colour that still counts as body)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from saltystadium.pokedex import NAMES   # noqa: E402  national dex 1-251, index + 1 = dex number
# per-Pokemon tweaks: dex number -> (artwork set, darkest colour that still counts as body)
TWEAKS = {}   # dex -> (art folder, dark) for the FILLED style
# Wide poses shrink to a few unreadable rows at 24 characters: keep the part that says who it is
# (head, body, one raised wing). dex number -> (left, right, top, bottom) share of the Pokemon's box.
CROP = {146: (0.38, 1.0, 0.0, 1.0)}
BLANK, DOT = "\u2800", "\u2804"
# Blob check (the owner 2026-12-22: Graveler "looked like a blob"): solid-cell share and height limits.
MAX_DENSE, MIN_ROWS = 0.30, 7
# Kept in the older filled style because a reviewer read them better that way.
FILLED = {60, 61, 62, 140, 15, 73, 85, 151, 165, 251}
# Line style with fewer inner lines (only strong colour edges): these were named blind only this way.
EDGE = {4: 110, 14: 110, 19: 110, 24: 110, 39: 110, 40: 110, 53: 110, 54: 110, 80: 110, 95: 110, 100: 110, 109: 110, 124: 110, 134: 110, 149: 110, 154: 110, 159: 110, 172: 110, 178: 110, 179: 110, 185: 110, 186: 110, 192: 110, 207: 110, 212: 110}
# Geodude (74) and Graveler (75) are drawn by hand (front view: face, four arms, cracks).
# The rest are made from a front view of the Pokemon's own Stadium idle loop (data/mascots/NNN.webp), because the
# official art is a wide pose that shrinks to a few rows. This tool keeps their pictures from the file.
FROM_LOOP = {49, 56, 62, 63, 74, 75, 81, 88, 89, 98, 99, 118, 140, 142, 145, 146, 167, 169, 171, 193, 220,
             226, 227, 232, 239}


def read_png(data: bytes):
    """RGBA rows of an 8-bit, non-interlaced PNG (colour types 2, 3, 6)."""
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos, idat, plte, trns = 8, b"", None, None
    while pos < len(data):
        n, typ = struct.unpack(">I4s", data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + n]
        if typ == b"IHDR":
            w, h, depth, ctype, _, _, inter = struct.unpack(">IIBBBBB", body)
            assert depth == 8 and inter == 0, (depth, inter)
        elif typ == b"PLTE":
            plte = body
        elif typ == b"tRNS":
            trns = body
        elif typ == b"IDAT":
            idat += body
        pos += 12 + n
    bpp = {2: 3, 3: 1, 6: 4}[ctype]
    raw, stride, out, prev = zlib.decompress(idat), w * bpp, [], bytearray(w * bpp)
    for y in range(h):
        f, line = raw[y * (stride + 1)], bytearray(raw[y * (stride + 1) + 1:(y + 1) * (stride + 1)])
        for i in range(stride):
            a = line[i - bpp] if i >= bpp else 0
            b, c = prev[i], (prev[i - bpp] if i >= bpp else 0)
            if f == 1: line[i] = (line[i] + a) & 255
            elif f == 2: line[i] = (line[i] + b) & 255
            elif f == 3: line[i] = (line[i] + (a + b) // 2) & 255
            elif f == 4:
                p = a + b - c; pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                line[i] = (line[i] + (a if pa <= pb and pa <= pc else b if pb <= pc else c)) & 255
        prev = line
        row = []
        for x in range(w):
            if ctype == 6: row.append(tuple(line[x * 4:x * 4 + 4]))
            elif ctype == 2: row.append(tuple(line[x * 3:x * 3 + 3]) + (255,))
            else:
                k = line[x]; row.append(tuple(plte[k * 3:k * 3 + 3]) + ((trns[k] if trns and k < len(trns) else 255),))
        out.append(row)
    return w, h, out


def grid(w, h, px, max_w=48, max_h=56, crop=None):
    """Average colour and coverage of each dot, the picture cropped and scaled to fit 48 x 56.
    crop: (left, right, top, bottom) share of the Pokemon's own box to keep (see CROP)."""
    xs = [x for y in range(h) for x in range(w) if px[y][x][3] > 20]
    ys = [y for y in range(h) for x in range(w) if px[y][x][3] > 20]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    if crop:
        bw, bh = x1 - x0, y1 - y0
        x0, x1 = x0 + int(bw * crop[0]), x0 + int(bw * crop[1])
        y0, y1 = y0 + int(bh * crop[2]), y0 + int(bh * crop[3])
        xs = [x for y in range(y0, y1 + 1) for x in range(x0, x1 + 1) if px[y][x][3] > 20]
        ys = [y for y in range(y0, y1 + 1) for x in range(x0, x1 + 1) if px[y][x][3] > 20]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    bw, bh = x1 - x0 + 1, y1 - y0 + 1
    s = min(max_w / bw, max_h / bh)
    W, H, ox = max_w, math.ceil(bh * s / (8 if max_w > 48 else 4)) * (8 if max_w > 48 else 4), (max_w - bw * s) / 2
    G = []
    for yy in range(H):
        row = []
        for xx in range(W):
            sxa, sya, sxb, syb = x0 + (xx - ox) / s, y0 + yy / s, x0 + (xx + 1 - ox) / s, y0 + (yy + 1) / s
            r = g = b = A = n = 0.0
            for j in range(math.floor(sya), max(math.floor(sya) + 1, math.ceil(syb))):
                for i in range(math.floor(sxa), max(math.floor(sxa) + 1, math.ceil(sxb))):
                    n += 1
                    if not (0 <= i < w and 0 <= j < h):
                        continue
                    pr, pg, pb, pa = px[j][i]; a = pa / 255
                    A += a; r += a * pr; g += a * pg; b += a * pb
            row.append((A / n if n else 0, r / A if A else 0, g / A if A else 0, b / A if A else 0))
        G.append(row)
    return G


def sticker(G, edge=60, dark=40):
    """Dot on for body colour; off outside, on very dark colour, and on the darker side of a colour edge."""
    H, lum = len(G), (lambda p: 0.299 * p[1] + 0.587 * p[2] + 0.114 * p[3])
    dist = lambda p, q: math.dist(p[1:], q[1:])
    on = []
    for y in range(H):
        row = []
        for x in range(48):
            p = G[y][x]
            v = p[0] >= 0.5 and lum(p) >= dark
            if v:
                for q in (G[y][x + 1] if x < 47 else None, G[y + 1][x] if y < H - 1 else None,
                          G[y][x - 1] if x > 0 else None, G[y - 1][x] if y > 0 else None):
                    if q and q[0] >= 0.5 and dist(p, q) > edge and lum(p) < lum(q):
                        v = False
                        break
            row.append(v)
        on.append(row)
    return on


def lines(G2, edge=60, dark=55):
    """Line style (default since 2026-12-22): outline, colour edges and very dark parts (eyes, mouth) as
    thin lines, body left empty. G2 is a double-size grid (96 wide); each dot is on if any of its 2x2 is."""
    H, W = len(G2), len(G2[0])
    lum = lambda p: 0.299 * p[1] + 0.587 * p[2] + 0.114 * p[3]
    ins = [[G2[y][x][0] > 0.5 for x in range(W)] for y in range(H)]
    at = lambda y, x: 0 <= y < H and 0 <= x < W and ins[y][x]
    m = [[False] * W for _ in range(H)]
    for y in range(H):
        for x in range(W):
            if not ins[y][x]:
                continue
            p = G2[y][x]
            if lum(p) < dark or not (at(y - 1, x) and at(y + 1, x) and at(y, x - 1) and at(y, x + 1)):
                m[y][x] = True
            for qy, qx in ((y, x + 1), (y + 1, x)):
                if at(qy, qx):
                    q = G2[qy][qx]
                    if math.dist(p[1:], q[1:]) > edge:
                        if lum(p) <= lum(q): m[y][x] = True
                        else: m[qy][qx] = True
    return [[any(m[y][x] for y in (2 * yy, 2 * yy + 1) if y < H for x in (2 * xx, 2 * xx + 1))
             for xx in range(W // 2)] for yy in range((H + 1) // 2)]


def blob_check(line):
    """A picture fails if it is mostly solid cells (reads as a blob in chat) or too short to show a shape.
    Returns the problem, or "" when it is fine."""
    rows = line.split(" ")[1:]
    cells = [c for r in rows for c in r if c not in (BLANK, DOT)]
    dense = sum(1 for c in cells if bin(ord(c) - 0x2800).count("1") >= 7) / max(1, len(cells))
    if dense > MAX_DENSE:
        return f"{dense:.0%} solid cells (max {MAX_DENSE:.0%})"
    if len(rows) < MIN_ROWS:
        return f"only {len(rows)} rows (min {MIN_ROWS})"
    if len(line) > 400:
        return f"{len(line)} characters (max 400)"
    return ""


def braille(on):
    bits = ((0, 0, 1), (0, 1, 2), (0, 2, 4), (1, 0, 8), (1, 1, 16), (1, 2, 32), (0, 3, 64), (1, 3, 128))
    rows = []
    for by in range(0, len(on), 4):
        rows.append("".join(chr(0x2800 + sum(bt for dx, dy, bt in bits if by + dy < len(on) and on[by + dy][bx + dx]))
                            for bx in range(0, 48, 2)))
    while rows and set(rows[0]) == {BLANK}: rows.pop(0)
    while rows and set(rows[-1]) == {BLANK}: rows.pop()
    return rows


def chat_line(rows):
    def fix(r):
        last = max((i for i, ch in enumerate(r) if ch != BLANK), default=-1)
        return "".join(DOT if ch == BLANK and i < last else ch for i, ch in enumerate(r))
    return " ".join([BLANK * 24] + [fix(r) for r in rows])


def read_art(path):
    """{label: picture line} from an existing art file ("Label:" line, then the picture)."""
    art, last = {}, ""
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                t = line.strip()
                if len(t) > 100 and last:
                    art[last] = t
                elif t.endswith(":") and len(t) <= 30:
                    last = t[:-1].strip()
    except OSError:
        pass
    return art


def make(num: int) -> str:
    src, dark = TWEAKS.get(num, ("official-artwork", 40))
    with urllib.request.urlopen(f"{BASE}/{src}/{num}.png", timeout=30) as r:
        w, h, px = read_png(r.read())
    if num in FILLED:
        line = chat_line(braille(sticker(grid(w, h, px, crop=CROP.get(num)), dark=dark)))
    else:
        line = chat_line(braille(lines(grid(w, h, px, max_w=96, max_h=112, crop=CROP.get(num)), edge=EDGE.get(num, 60))))
    bad = blob_check(line)
    if bad:
        raise SystemExit(f"#{num}: {bad}. Fix it (CROP, FILLED) before it ships.")
    return line


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(root, "data", "chat_art.txt")
    old = read_art(path)
    redo = "--all" in argv
    dropped = [k for k in old if k not in NAMES]
    out = ["Salty Stadium chat art (gen 1 and 2). Each picture is ONE line: copy the whole line under the name",
           "and paste it as one Twitch chat message. Made by tools/chat_art.py from the official artwork.", ""]
    made = 0
    for num, label in enumerate(NAMES, 1):
        line = old.get(label) if (num in FROM_LOOP or not redo) else None
        if not line:
            line = make(num)
            made += 1
            print(f"#{num} {label}: {len(line)} chars", flush=True)
        out += [f"{label}:", line, ""]
    for num, label in enumerate(NAMES, 1):
        bad = blob_check(out[out.index(f"{label}:") + 1])
        if bad and num not in FROM_LOOP:
            print(f"BLOB CHECK #{num} {label}: {bad}")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    print(f"{len(NAMES)} pictures ({made} new)" + (f"; dropped (not gen 1-2): {', '.join(dropped)}" if dropped else ""))


if __name__ == "__main__":
    sys.exit(main())
