"""Parts library: hats, hair, beards, capes and collars as 3D extras for a person's body.

Reuse these for every new fighter, and add a new part here (not in a one-off script) when a
character needs one, so the next fighter with that feature costs nothing.

In add_fighter, list parts in the outfit JSON:
    "parts": ["beret", ["long_beard", {"length": 2.0}], ["horns", {"up": 2.2}]],
    "props": [[30, 30, 34], [220, 200, 60]]      # colours of the "prop" texture bands 0..3
Each part takes `src`: where its colour comes from. Defaults: band(0) / band(1) of "props",
HAIR (the hair colour at the back of the head), {"tex": "neck"} (skin), {"tex": "shoe"}, ...
A part given as ["name", {"src": "hair"}] can name a source: hair, skin, band0..band3.

Units are the head's eye distances, x to the figure's left, y up, z forward; "torso" parts hang
off the chest. Thin rings or discs seen edge-on vanish in game: paint small face features
(glasses, moustaches, tattoos) with chars.facemarks instead.
"""
HAIR = {"tex": "head_back", "u": [0.3, 0.7], "v": [0.2, 0.6]}
def band(i): return {"tex": "prop", "v": [i / 4 + 0.05, (i + 1) / 4 - 0.05]}
def _e(src, path, r, caps=(1, 1), n=8, at="head"):
    d = dict(src); d.update(at=at, path=path, r=r, caps=list(caps), n=n); return d

def beret(src=band(0), y=1.45, r=1.65):
    return [_e(src, [[0, y, -0.4], [0, y + 0.85, -0.4]], [[r, r + 0.1], [r - 0.1, r]], n=10)]
def flat_cap(src=band(0), y=1.5, r=1.6):      # Tudor / scholar cap
    return [_e(src, [[0, y, -0.3], [0, y + 0.5, -0.3]], [[r + 0.25, r + 0.35], [r + 0.2, r + 0.3]], n=10)]
def crown(src=band(0), y=1.35, r=1.5, h=0.8):
    return [_e(src, [[0, y, -0.35], [0, y + h, -0.35]], [[r, r + 0.1], [r + 0.15, r + 0.25]], caps=(0, 0), n=8)]
def top_hat(src=band(0), y=1.5, r=1.4, h=1.9):
    return [_e(src, [[0, y, -0.3], [0, y + 0.12, -0.3]], [[r + 0.7, r + 0.8], [r + 0.7, r + 0.8]], n=10),
            _e(src, [[0, y, -0.3], [0, y + h, -0.3]], [[r, r + 0.1], [r, r + 0.1]], n=10)]
def cowboy_hat(src=band(0), y=1.45, r=1.45):
    return [_e(src, [[0, y, -0.3], [0, y + 0.12, -0.3]], [[r + 1.1, r + 1.0], [r + 1.1, r + 1.0]], n=12),
            _e(src, [[0, y, -0.3], [0, y + 1.1, -0.3]], [[r, r + 0.1], [r - 0.2, r - 0.25]], n=8)]
def wizard_hat(src=band(0), y=1.4, r=1.6, h=3.2):
    return [_e(src, [[0, y, -0.3], [0, y + 0.12, -0.3]], [[r + 0.8, r + 0.9], [r + 0.8, r + 0.9]], n=12),
            _e(src, [[0, y, -0.3], [0, y + h * 0.5, -0.5], [0, y + h, -0.9]], [[r, r + 0.1], [r * 0.5, r * 0.5], [0.05, 0.05]], n=10)]
def hood_cap(src=band(0), y=1.3, r=1.6, h=1.8):   # Robin Hood's pointed cap, tip back
    return [_e(src, [[0, y, -0.2], [0, y + h * 0.5, -0.6], [0, y + h * 0.7, -1.6]], [[r, r + 0.1], [r * 0.6, r * 0.6], [0.08, 0.08]], n=8)]
def helmet(src=band(0), y=0.9, r=1.75):            # dome over the skull
    return [_e(src, [[0, y, -0.35], [0, y + 0.8, -0.35], [0, y + 1.5, -0.35]], [[r, r + 0.15], [r - 0.05, r + 0.1], [r * 0.55, r * 0.6]], caps=(0, 1), n=10)]
def crest(src=band(1), y=2.1):                     # Greek helmet crest, front to back
    return [_e(src, [[0, y, 1.0], [0, y + 0.9, -0.3], [0, y + 0.3, -2.2]], [[0.15, 0.3], [0.2, 0.6], [0.15, 0.4]], n=4)]
def horns(src=band(1), y=1.6, x=1.0, up=1.8, out=0.9, back=0.4):
    return [_e(src, [[s * x, y, -0.2], [s * (x + out * 0.6), y + up * 0.55, -0.2 - back * 0.5], [s * (x + out), y + up, -0.2 - back]],
               [[0.35, 0.35], [0.22, 0.22], [0.04, 0.04]], caps=(1, 1), n=6) for s in (-1, 1)]
def long_beard(src=HAIR, length=2.5, w=1.0):
    return [_e(src, [[0, -1.3, 0.95], [0, -1.3 - length * 0.5, 0.95], [0, -1.3 - length, 0.55]], [[w, 0.45], [w * 0.85, 0.4], [w * 0.3, 0.2]], n=6)]
def long_hair(src=HAIR, length=3.5, w=1.3, side=1.25, z=-0.3):
    """Hair hanging behind and beside the head. length: 1 ~ chin, 2 ~ shoulders, 3.5 ~ mid-back
    (the head is about 3.8 eye distances tall). side/z: where the side locks hang."""
    bot = 0.9 - length * 1.8
    # full locks that touch the head and each other: thin tubes and a flat back panel read as
    # separate slabs with gaps between them
    return [_e(src, [[s * side, 1.0, z], [s * (side + 0.2), (0.9 + bot) / 2, z - 0.25], [s * (side + 0.1), bot, z - 0.4]], [[0.6, 0.8], [0.65, 0.85], [0.45, 0.55]], n=6) for s in (-1, 1)] + \
           [_e(src, [[0, 1.0, -0.6], [0, (0.9 + bot) / 2, -1.0], [0, bot, -1.0]], [[w + 0.1, 0.95], [w + 0.2, 0.75], [w, 0.5]], n=8)]
def tall_hair(src=HAIR, h=2.6, r=1.55):            # powdered pouf / big hair
    return [_e(src, [[0, 0.8, -0.5], [0, 0.8 + h * 0.6, -0.6], [0, 0.8 + h, -0.7]], [[r, r + 0.2], [r * 1.05, r * 1.1], [r * 0.6, r * 0.65]], n=10)]
def queue(src=HAIR):                                # 18th-century tied ponytail
    return [_e(src, [[0, 0.2, -1.5], [0, -1.0, -1.75], [0, -2.0, -1.6]], [[0.3, 0.3], [0.25, 0.25], [0.12, 0.12]], n=5)]
def side_curls(src=HAIR, rolls=2, r=0.42):          # powdered wig rolls over the ears, stacked
    return [_e(src, [[s * 1.55, 0.55 - 0.75 * k, -0.7], [s * 1.55, 0.55 - 0.75 * k, 0.15]], [[r, r], [r, r]], n=6)
            for s in (-1, 1) for k in range(rolls)]
def headscarf(src=band(0), y=-1.6, r=1.75):        # kerchief over the head, tied under the chin
    return [_e(src, [[0, 1.2, -0.45], [0, 2.05, -0.45]], [[r, r + 0.15], [r * 0.7, r * 0.8]], caps=(0, 1), n=10)] + \
           [_e(src, [[s * 1.6, 1.1, -0.4], [s * 1.55, -0.6, -0.45], [s * 0.6, y, 0.3]], [[0.18, 0.5], [0.18, 0.5], [0.15, 0.15]], n=4) for s in (-1, 1)]
def fur_hat(src=band(0), y=1.2, r=1.75, h=1.2):
    return [_e(src, [[0, y, -0.35], [0, y + h, -0.35]], [[r, r + 0.15], [r - 0.05, r + 0.1]], n=10)]
def topknot(src=HAIR, y=1.9):
    return [_e(src, [[0, y, -0.5], [0, y + 0.8, -0.5]], [[0.45, 0.45], [0.35, 0.35]], n=6)]
def bow_tie(src=band(1)):
    return [_e(src, [[-0.45, -2.6, 0.95], [0.45, -2.6, 0.95]], [[0.35, 0.12], [0.35, 0.12]], n=4)]
def jabot(src=band(0), length=1.6):    # 18th-century lace cravat falling from the collar
    return [_e(src, [[0, -2.45, 0.8], [0, -2.45 - length * 0.5, 0.85], [0, -2.45 - length, 0.75]],
               [[0.45, 0.2], [0.55, 0.22], [0.4, 0.15]], n=5)]
def cape(src={"tex": "prop", "v": [0.3, 0.45]}, length=6.4, w=2.6):   # flares back, ends above the knees: legs never swing through it
    return [_e(src, [[0, 0.6, -1.3], [0, -length * 0.5, -2.3], [0, -length, -3.0]], [[w, 0.08], [w + 0.4, 0.08], [w + 0.8, 0.08]], caps=(0, 0), n=4, at="torso")]

def bicorne(src=band(0), y=1.4, w=2.7, h=1.3):     # worn side to side: wide, thin front to back
    return [_e(src, [[0, y, -0.3], [0, y + h * 0.6, -0.3], [0, y + h, -0.3]], [[w, 0.75], [w * 0.8, 0.6], [w * 0.35, 0.3]], n=8)]
def tricorn(src=band(0), y=1.45, r=1.9):
    return [_e(src, [[0, y, -0.3], [0, y + 0.55, -0.3]], [[r, r], [r * 0.95, r * 0.95]], n=3)] + \
           [_e(src, [[0, y + 0.3, -0.3], [0, y + 0.9, -0.3]], [[1.3, 1.35], [1.2, 1.25]], n=8)]
def laurel(src=band(0), y=1.2, r=1.62):
    return [_e(src, [[0, y, -0.3], [0, y + 0.28, -0.3]], [[r, r + 0.1], [r + 0.05, r + 0.15]], caps=(0, 0), n=10)]
def ruff(src=band(1), y=-2.35, r=1.9):
    return [_e(src, [[0, y, -0.3], [0, y + 0.45, -0.3]], [[r, r], [r * 0.9, r * 0.9]], n=12)]
def ball_cap(src=band(0)):
    return helmet(src=src, y=0.95, r=1.72) + [_e(src, [[0, 1.2, 0.9], [0, 1.15, 2.4]], [[1.25, 0.07], [1.05, 0.07]], n=6)]
def headphones(src=band(1)):
    return [_e(src, [[s * 1.65, -0.1, -0.3], [s * 2.05, -0.1, -0.3]], [[0.7, 0.8], [0.7, 0.8]], n=8) for s in (-1, 1)] + \
           [_e(src, [[-1.95, 0.3, -0.3], [-1.5, 2.1, -0.3], [0, 2.7, -0.3], [1.5, 2.1, -0.3], [1.95, 0.3, -0.3]], [[0.15, 0.3]] * 5, n=4)]
def chin_curtain(src=HAIR, length=1.1):
    return [_e(src, [[s * 1.3, -0.2, 0.0], [s * 1.15, -1.3, 0.5], [s * 0.4, -1.9 - length * 0.3, 0.9]], [[0.25, 0.35], [0.3, 0.35], [0.35, 0.3]], n=5) for s in (-1, 1)] + \
           [_e(src, [[0, -1.75, 0.9], [0, -1.75 - length, 0.75]], [[0.75, 0.4], [0.5, 0.3]], n=6)]
def wild_hair(src=HAIR, r=1.0):
    return [_e(src, [[s * 1.45, 1.0, -0.5], [s * 1.9, 0.5, -0.6], [s * 1.85, -0.4, -0.8]], [[r * 0.8, r], [r, r], [r * 0.6, r * 0.6]], n=6) for s in (-1, 1)] + \
           [_e(src, [[0, 1.4, -0.6], [0, 2.3, -0.8]], [[1.7, 1.6], [1.2, 1.1]], n=8)]
def braids(src=HAIR, n=7, length=3.0):
    out = []
    for i in range(n):
        a = -1.3 + 2.6 * i / (n - 1)
        out.append(_e(src, [[a, 1.0, -0.9 - 0.4 * (1 - abs(a) / 1.3)], [a * 1.15, -0.5, -1.2], [a * 1.1, 0.9 - length, -1.2]], [[0.2, 0.2], [0.19, 0.19], [0.15, 0.15]], n=4))
    return out
def pompadour(src=HAIR, h=1.0):
    return [_e(src, [[0, 1.3, 0.3], [0, 1.6 + h * 0.6, 0.0], [0, 1.6 + h * 0.4, -1.0]], [[1.2, 0.6], [1.25, 0.8], [1.1, 0.7]], n=8)]

def headband(src=band(0), y=0.85, r=1.66):          # sweatband round the forehead
    return [_e(src, [[0, y, -0.25], [0, y + 0.35, -0.25]], [[r, r + 0.12], [r, r + 0.12]], caps=(0, 0), n=10)]
def beanie(src=band(0), y=0.8, r=1.72):             # knit cap pulled down to the brow
    return [_e(src, [[0, y, -0.35], [0, y + 0.9, -0.4], [0, y + 1.5, -0.45]], [[r, r + 0.12], [r * 0.95, r], [r * 0.45, r * 0.5]], caps=(0, 1), n=10)]
def kangol(src=band(0), y=1.2, r=1.75):             # rounded flat cap seated on the head, worn back to front
    return [_e(src, [[0, y, -0.4], [0, y + 0.55, -0.45], [0, y + 0.8, -0.5]], [[r, r + 0.15], [r * 0.95, r + 0.1], [r * 0.5, r * 0.55]], caps=(0, 1), n=10)]
def dome(src={"tex": "neck"}, y=0.9, r=1.6):        # rounded skull top (bald heads that read flat)
    return [_e(src, [[0, y, -0.35], [0, y + 0.7, -0.35], [0, y + 1.15, -0.35]], [[r, r + 0.1], [r * 0.85, r * 0.9], [r * 0.3, r * 0.3]], caps=(0, 1), n=10)]

def homburg(src=band(0), y=1.35, r=1.55):          # felt hat: curled brim, dented crown (Churchill)
    return [_e(src, [[0, y, -0.3], [0, y + 0.12, -0.3]], [[r + 0.55, r + 0.65], [r + 0.55, r + 0.65]], n=10),
            _e(src, [[0, y, -0.3], [0, y + 0.8, -0.3], [0, y + 1.05, -0.3]], [[r, r + 0.1], [r - 0.05, r], [r - 0.35, r - 0.3]], n=10)]
def toque(src=band(0), y=1.2, r=1.6, h=2.0):         # chef's hat: band, then a puffed top
    return [_e(src, [[0, y, -0.3], [0, y + h * 0.45, -0.3]], [[r, r + 0.1], [r, r + 0.1]], caps=(0, 0), n=10),
            _e(src, [[0, y + h * 0.45, -0.3], [0, y + h * 0.8, -0.3], [0, y + h, -0.3]], [[r + 0.25, r + 0.35], [r + 0.4, r + 0.5], [r * 0.6, r * 0.7]], n=10)]
def flower_crown(src=None, y=1.35, r=1.65, n=7):  # flowers in a band over the brow and pinned-up hair
    out = []
    for i in range(n):
        a = -2.4 + 4.8 * i / (n - 1)                      # front arc, ear to ear
        x, z = r * __import__("math").sin(a / 2), r * __import__("math").cos(a / 2) - 0.3
        out.append(_e(band(i % 3 + 1) if src is None else src, [[x, y, z], [x, y + 0.35, z]], [[0.32, 0.32], [0.3, 0.3]], n=6))
    return out
def spiky_hair(src=HAIR, h=1.6):                      # tufts standing up and out (silver wigs, punk hair)
    out = []
    for x, z, lean in ((-1.0, -0.2, -0.6), (0, 0.2, 0), (1.0, -0.2, 0.6), (-0.6, -0.9, -0.3), (0.6, -0.9, 0.3), (0, -1.1, 0)):
        out.append(_e(src, [[x, 1.2, z], [x + lean, 1.2 + h, z - 0.2]], [[0.55, 0.55], [0.12, 0.12]], n=5))
    return out
def ribbons(src=band(1), y=1.25, x=1.7):            # a bow on each side of the head: two lobes
    out = []
    for s_ in (-1, 1):
        for up in (1, -1):
            out.append(_e(src, [[s_ * x, y, -0.4], [s_ * (x + 0.12), y + 0.45 * up, -0.45]], [[0.15, 0.12], [0.42, 0.15]], n=6))
    return out


SOURCES = {"hair": HAIR, "skin": {"tex": "neck"}, "shoe": {"tex": "shoe"},
           **{f"band{i}": band(i) for i in range(4)}}
PARTS = {name: f for name, f in dict(globals()).items()
         if callable(f) and not name.startswith("_") and name not in ("band", "parts")}


def parts(spec):
    """["beret", ["long_beard", {"length": 2}], ...] -> list of extras."""
    out = []
    for item in spec or ():
        name, kw = (item, {}) if isinstance(item, str) else (item[0], dict(item[1] if len(item) > 1 else {}))
        if name not in PARTS:
            raise ValueError(f"unknown part {name!r} (have {', '.join(sorted(PARTS))})")
        if isinstance(kw.get("src"), str):
            kw["src"] = SOURCES[kw["src"]]
        out += PARTS[name](**kw)
    return out
