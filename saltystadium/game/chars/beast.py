"""A new low-poly animal body on a four-legged donor's skeleton (a real dog instead of a recoloured
Pokemon).

Same idea as human.py: the donor's joints, motions, camera points and shadow stay; its textures,
vertices and display lists are replaced (body.rebuild). The body is authored in the skeleton's
bind pose (x to the animal's left, y up, z forward, model units) as tubes along the bones, each
drawn by the bone's first joint and sharing the ring of the bone above it, so limbs bend without
gaps. Ears, snout, jaw and eyes ride on the head joint (rigid: the donor's jaw joint sits
elsewhere in its poses), and the eyes blink through the donor's eye clips (texture slots).

A body plan (RIGS) names the donor's joints; a coat (spec) gives colours and proportions:
    beast: {rig: dog, coat: [r, g, b], light: [r, g, b], nose: [r, g, b],
            ears: floppy|pointed, muzzle: 1.0, legs: 1.0, tail: feathered|plain, fluff: 1.0}
"""
import numpy as np

from . import body as B
from . import human as H

X, Y, Z = np.eye(3)

# Donor joint plans. Growlithe (58): head 9 (upper snout tip 1, jaw 6 -> 5 -> 4), ears 7/8,
# neck from chest 22, spine 22 <- 23 <- pelvis 39, front legs 13 -> 12 -> 11 -> 10,
# hind legs 33 -> 32 -> 31 -> 29, tail 28 -> 27 -> 26 -> 25 -> 24. Eye clips show slots 11/12.
RIGS = {
    "dog": {
        "donor": 58, "head": 9, "snout": 1, "jaw": (6, 5, 4), "chest": 22, "spine": 23, "pelvis": 39,
        "front": ((13, 12, 11, 10), (17, 16, 15, 14)), "hind": ((33, 32, 31, 29), (38, 37, 36, 34)),
        "tail": (28, 27, 26, 24), "eyes": {"open": 11, "closed": 12}, "eye_channel": 0,
    },
}

DEFAULTS = {"coat": [214, 162, 86], "light": [238, 208, 150], "nose": [40, 30, 28], "eye": [128, 74, 34],
            "ears": "floppy", "muzzle": 1.0, "legs": 1.0, "tail": "feathered", "fluff": 1.0, "size": 1.0}

SIZES = {"coat": (32, 32), "gold": (32, 32), "light": (16, 16), "nose": (8, 8),
         "eyes_open": (16, 16), "eyes_closed": (16, 16)}


# ---------------------------------------------------------------- textures

def _fur(size, base, light, seed, belly=True, dark=0.82):
    """Low-res fur: strands down the texture, darker along the top line (u 0.5) and lighter
    toward the belly seam (u 0 / 1) when belly."""
    w, h = size
    rng = np.random.default_rng(seed)
    base, light = np.array(base, float), np.array(light, float)
    u = (np.arange(w) + 0.5) / w
    top = np.abs(u - 0.5) * 2                       # 0 on the top line, 1 at the belly seam
    mix = np.clip((top - 0.55) / 0.4, 0, 1)[None, :, None] if belly else np.zeros((1, w, 1))
    col = base * (dark + (1 - dark) * top[None, :, None]) * (1 - mix) + light * mix
    col = np.repeat(col, h, axis=0)
    strands = rng.normal(0, 1, (1, w, 1)) * 10 + rng.normal(0, 1, (h, w, 1)) * 5
    col = np.clip(col + strands, 0, 255)
    out = np.zeros((h, w, 4), np.uint8)
    out[..., :3] = col.astype(np.uint8)
    out[..., 3] = 255
    return out


def _flat(size, rgb):
    w, h = size
    out = np.zeros((h, w, 4), np.uint8)
    out[..., :3] = rgb
    out[..., 3] = 255
    return out


def _eye(size, iris, coat, closed=False):
    """A friendly eye seen straight on (planar texture on the eye disc): coat-coloured lids round
    a warm brown iris, a dark pupil and a white catchlight up and to the side; closed = the lid,
    a soft dark lash line on the coat colour."""
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w]
    cy, cx = (h - 1) / 2, (w - 1) / 2
    r = np.hypot((yy - cy) / (h / 2), (xx - cx) / (w / 2))
    out = _flat(size, coat)
    lid = np.array(coat) * 0.78
    if closed:
        out[r < 0.95, :3] = (np.array(coat) * 0.9).astype(np.uint8)
        out[(np.abs(yy - cy - 1) < 1.0) & (np.abs(xx - cx) < w * 0.36), :3] = (70, 45, 30)
        return out
    out[r < 0.98, :3] = lid.astype(np.uint8)                       # soft darker lid rim
    out[r < 0.8, :3] = (52, 30, 16)                                  # iris edge
    out[r < 0.68, :3] = iris                                         # warm brown iris
    out[np.hypot(yy - cy - h * 0.04, xx - cx) < w * 0.17, :3] = (24, 14, 8)   # pupil
    out[np.hypot(yy - cy + h * 0.17, xx - cx + w * 0.15) < w * 0.12, :3] = (255, 252, 240)  # catchlight
    out[(yy < cy - h * 0.3) & (r < 0.98), :3] = (np.array(coat) * 0.92).astype(np.uint8)   # upper lid
    return out


def textures(spec):
    s = dict(DEFAULTS, **(spec or {}))
    t = {"coat": _fur(SIZES["coat"], s["coat"], s["light"], 1),
         "gold": _fur(SIZES["gold"], s["coat"], s["light"], 2, belly=False, dark=0.9),
         "light": _fur(SIZES["light"], s["light"], s["light"], 3, belly=False, dark=0.95),
         "nose": _flat(SIZES["nose"], s["nose"]),
         "eyes_open": _eye(SIZES["eyes_open"], s["eye"], s["coat"]),
         "eyes_closed": _eye(SIZES["eyes_closed"], s["eye"], s["coat"], closed=True)}
    return t


# ---------------------------------------------------------------- geometry

def _rings(a, b, profile, frame=None):
    """profile: (t along a -> b, half width, half height, v); frame (dir, side, front)."""
    return H._limb_rings(np.asarray(a, float), np.asarray(b, float), profile, frame)


def _blob(fig, tex, joint, c, axis, length, rs, rf, n=8, share=None, steps=5, v=(0.0, 1.0)):
    """A closed rounded body (head, paw, nose) along `axis` through centre c."""
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    a, b = np.asarray(c, float) - axis * length / 2, np.asarray(c, float) + axis * length / 2
    prof = []
    for i in range(steps + 1):
        t = i / steps
        k = np.sqrt(max(1e-3, 1 - (2 * t - 1) ** 2)) ** 0.8
        prof.append((t, rs * k, rf * k, v[0] + (v[1] - v[0]) * t))
    return H.tube(fig, tex, joint, _rings(a, b, prof), SIZES[tex], n=n, caps=(True, True), share=share)


def _disc(fig, tex, joint, c, normal, rw, rh, n=10, dome=2.5):
    """A slightly domed oval facing `normal` with the texture laid on flat (eyes): the centre of
    the texture at the centre, up = the texture's top."""
    nrm = np.asarray(normal, float) / np.linalg.norm(normal)
    side = np.cross(Y, nrm)
    side /= np.linalg.norm(side)
    up = np.cross(nrm, side)
    g = fig.group(tex, joint)
    w, h = SIZES[tex]
    mid = fig.vert(g, np.asarray(c, float) + nrm * dome, nrm, (w / 2, h / 2))
    rim = []
    for k in range(n):
        t = 2 * np.pi * k / n
        p = np.asarray(c, float) + side * rw * np.cos(t) + up * rh * np.sin(t)
        rim.append(fig.vert(g, p, nrm, (w * (0.5 - 0.5 * np.cos(t)), h * (0.5 - 0.5 * np.sin(t)))))
    for k in range(n):
        fig.tri(g, mid, rim[k], rim[(k + 1) % n], nrm)


def _limb(fig, J, chain, r, tex, parent, paw=None, inset=0.0):
    """A leg down joints chain[0..3]: upper, lower, foot bones; radii r = (top, knee, ankle)."""
    a, b, c, d = (J(j) for j in chain)
    shift = -np.sign(a[0]) * inset * X
    a, b, c, d = a + shift, b + shift, c + shift, d + shift
    fr = H._frame(a, b)
    prof = [(-0.25, r[0] * 0.8, r[0] * 0.8, 0.0), (0.05, r[0], r[0] * 1.05, 0.1), (1.0, r[1], r[1], 1.0)]
    H.tube(fig, tex, chain[0], _rings(a, b, prof, fr), SIZES[tex], n=7, caps=(True, False), share=None)
    knee = _rings(a, b, prof[-1:], fr)[0]
    H.tube(fig, tex, chain[1], [dict(knee, v=0.0)] + _rings(b, c, [(1.0, r[2], r[2], 1.0)], H._frame(b, c)),
           SIZES[tex], n=7, share=chain[0])
    ankle = _rings(b, c, [(1.0, r[2], r[2], 1.0)], H._frame(b, c))[0]
    # paw: down to the ground, then a rounded pad forward
    g = np.array([c[0], min(c[1], d[1]), c[2]])
    H.tube(fig, tex, chain[2], [dict(ankle, v=0.0)] + _rings(c, g + Y * r[2], [(1.0, r[2] * 0.95, r[2] * 0.95, 1.0)]),
           SIZES[tex], n=7, share=chain[1])
    pw = paw or r[2] * 1.25
    _blob(fig, "light", chain[2], g + Y * pw * 0.55 + Z * pw * 0.45, Z, pw * 2.4, pw, pw * 0.6, n=7)


def build_figure(skel, spec):
    s = dict(DEFAULTS, **(spec or {}))
    R = RIGS[s.get("rig", "dog")]
    fig = H.Figure(skel, {"shoulders": 1.0, "depth": 1.0})
    J = fig.joint
    head, pel, spine, chest = J(R["head"]), J(R["pelvis"]), J(R["spine"]), J(R["chest"])
    fl = s["fluff"]

    # body: rump -> spine -> chest -> breast, round barrel, deeper at the chest
    back = pel + (pel - spine) / np.linalg.norm(pel - spine) * 42
    front = chest + (chest - spine) / np.linalg.norm(chest - spine) * 30
    H.tube(fig, "coat", R["pelvis"], _rings(back, spine, [(0.0, 34, 38, 0.0), (0.18, 52, 58, 0.15),
                                                          (0.6, 60, 62, 0.55), (1.0, 64, 64, 1.0)]),
           SIZES["coat"], n=8, caps=(True, False))
    mid = _rings(back, spine, [(1.0, 64, 64, 0.0)])[0]
    H.tube(fig, "coat", R["spine"], [mid] + _rings(spine, chest, [(0.55, 70, 70 * fl, 0.5), (1.0, 72, 70 * fl, 1.0)]),
           SIZES["coat"], n=8, share=R["pelvis"])
    shoulder = _rings(spine, chest, [(1.0, 72, 70 * fl, 0.0)])[0]
    H.tube(fig, "coat", R["chest"], [shoulder] + _rings(chest, front, [(0.6, 56, 58 * fl, 0.6), (1.0, 34, 40, 1.0)]),
           SIZES["coat"], n=8, share=R["spine"], caps=(False, True))
    # feathered chest ruff hanging in front of the breast
    H.tube(fig, "light", R["chest"], _rings(chest + Z * 22 + Y * 10, chest + Z * 40 - Y * 60,
                                             [(0.0, 34 * fl, 22 * fl, 0.0), (0.6, 30 * fl, 20 * fl, 0.6), (1.0, 14, 10, 1.0)]),
           SIZES["light"], n=7, caps=(True, True))

    # neck: chest up and forward to under the skull
    nb = head + Y * 8 - Z * 18
    H.tube(fig, "coat", R["head"], _rings(chest + Z * 10 - Y * 10, nb, [(0.0, 42, 48, 0.0), (0.6, 38, 42, 0.6), (1.0, 34, 36, 1.0)]),
           SIZES["coat"], n=8, share=R["chest"])

    # head: broad skull, defined stop, long straight muzzle, black nose, floppy ears
    hj = R["head"]
    skull = head + Y * 22 + Z * 10
    _blob(fig, "gold", hj, skull, Z, 92, 44, 40, n=8)
    mz = s["muzzle"]
    m0, m1 = skull + Z * 34 - Y * 12, skull + Z * (34 + 66 * mz) - Y * 16
    H.tube(fig, "gold", hj, _rings(m0, m1, [(0.0, 28, 28, 0.0), (0.5, 25, 22, 0.5), (1.0, 21, 17, 1.0)]),
           SIZES["gold"], n=8, caps=(False, True))
    _blob(fig, "nose", hj, m1 + Z * 4 + Y * 6, Z, 16, 12, 9, n=6)
    # lower jaw
    jaw = hj        # rigid: the donor's jaw joint sits elsewhere in its poses
    j0, j1 = skull + Z * 30 - Y * 34, m1 - Y * 18 - Z * 6
    H.tube(fig, "light", jaw, _rings(j0, j1, [(0.0, 20, 10, 0.0), (1.0, 13, 7, 1.0)]), SIZES["light"], n=6, caps=(True, True))
    # eyes: small caps on the front of the skull, either side of the stop
    for sx in (-1, 1):
        e = skull + X * sx * 22 + Y * 14 + Z * 36
        nrm = np.array([sx * 0.45, 0.15, 1.0])
        _disc(fig, "eyes_open", hj, e, nrm, 10.5, 9.0)
    # ears
    for sx in (-1, 1):
        top = skull + X * sx * 36 + Y * 26 - Z * 6
        if s["ears"] == "pointed":
            H.tube(fig, "gold", hj, _rings(top - Y * 6, top + Y * 44 + X * sx * 8,
                                           [(0.0, 8, 22, 0.0), (1.0, 2, 3, 1.0)]), SIZES["gold"], n=5, caps=(True, True))
        else:   # floppy: a flat leaf hanging down the side of the head, a little forward
            low = top + X * sx * 14 - Y * 72 + Z * 6
            fr = H._frame(top, low)
            H.tube(fig, "gold", hj, _rings(top, low, [(0.0, 9, 18, 0.0), (0.25, 9, 26, 0.3), (0.75, 8, 24, 0.75),
                                                      (1.0, 6, 12, 1.0)], (fr[0], X * sx, Z)),
                   SIZES["gold"], n=6, caps=(True, True))

    # legs: front straight under the shoulders, hind with the stifle bend; feathering at the back
    lk = s["legs"]
    for chain in R["front"]:
        _limb(fig, J, chain, (16 * lk, 12.5 * lk, 11 * lk), "gold", R["chest"], inset=22)
    for chain in R["hind"]:
        _limb(fig, J, chain, (30 * lk, 16 * lk, 11 * lk), "gold", R["pelvis"], inset=10)

    # tail: thick at the root, feathered (cream fringe) and tapering
    t = R["tail"]
    pts = [J(j) for j in t]
    base = pts[0] + (pel - pts[0]) * 0.3
    feather = 1.35 if s["tail"] == "feathered" else 1.0
    prev = None
    radii = ((22, 22), (22, 30 * feather), (18, 28 * feather), (6, 9))
    for i in range(len(t) - 1):
        a = base if i == 0 else pts[i]
        b = pts[i + 1]
        fr = H._frame(a, b)
        rings = _rings(a, b, [(1.0, radii[i + 1][0], radii[i + 1][1], (i + 1) / 3)], fr)
        first = prev if prev is not None else _rings(a, b, [(0.0, radii[0][0], radii[0][1], 0.0)], fr)[0]
        H.tube(fig, "coat", t[i], [first] + rings, SIZES["coat"], n=7, share=None if i == 0 else t[i - 1],
               caps=(i == 0, i == len(t) - 2))
        prev = dict(rings[-1], v=0.0)
    return fig.result()


def model_textures(spec, rig):
    tex = textures(spec)
    out = {n: B.Texture(a) for n, a in tex.items() if not n.startswith("eyes")}
    out["eyes_open"] = B.Texture(tex["eyes_open"], slot=rig["eyes"]["open"], channel=rig["eye_channel"])
    out["eyes_closed"] = B.Texture(tex["eyes_closed"], slot=rig["eyes"]["closed"])
    return out


def build_model(donor_raw: bytes, spec: dict) -> bytes:
    """The donor module rebuilt as the animal described by spec (see the module notes)."""
    from . import model as M
    s = dict(DEFAULTS, **(spec or {}))
    R = RIGS[s.get("rig", "dog")]
    m = M.Model(donor_raw, species=R["donor"])
    groups = build_figure(B.skeleton(m), s)
    k = s["size"]
    return B.rebuild(m, model_textures(s, R), groups, (k, k, k) if k != 1.0 else None)


def render(groups, tex, size=256, yaw=0.6, pitch=0.12, bg=(40, 40, 46)):
    """Software render of the authored body (bind pose) -> HxWx3 uint8."""
    from . import mesh as ME
    names = list(tex)
    me = ME.Mesh()
    for g in groups:
        for t in g.tris:
            me.pos.append([g.verts[i][0] for i in t])
            me.uv.append([g.verts[i][2] for i in t])
            me.tex.append(names.index(g.tex))
            me.tlut.append(-1)
            me.joint.append(g.joint)
    cache = dict(enumerate(tex[n] for n in names))
    return ME.render(None, me, size, yaw=yaw, pitch=pitch, bg=bg, tex_cache=cache, clamp=set(range(len(names))),
                     smooth=True, facet=0.35)


def icon(skel, spec, size=40):
    """Species icon: the animal's head and shoulders from the front-left, on transparent."""
    from PIL import Image
    s = dict(DEFAULTS, **(spec or {}))
    R = RIGS[s.get("rig", "dog")]
    groups = [g for g in build_figure(skel, s) if g.joint in (R["head"], R["jaw"][0], R["chest"])]
    img = render(groups, textures(s), size * 4, yaw=0.5, pitch=0.1, bg=(255, 0, 255))
    rgba = np.zeros(img.shape[:2] + (4,), np.uint8)
    rgba[..., :3] = img
    rgba[..., 3] = np.where((np.abs(img.astype(int) - (255, 0, 255)).sum(-1) < 40), 0, 255)
    small = Image.fromarray(rgba).resize((size, size), Image.LANCZOS)
    out = np.asarray(small).copy()
    out[..., 3] = np.where(out[..., 3] > 128, 255, 0)
    return out
