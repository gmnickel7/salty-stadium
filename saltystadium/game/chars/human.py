"""A low-poly human body on the Machoke skeleton, with a body type per person.

The figure is authored standing in the skeleton's bind pose, in "figure space": x to the
figure's left, y up, z forward, in model units (the whole model is drawn at about 0.1). The
skeleton's shoulders are far wider and its chest deeper than a person's, and the motions own the
bone lengths, so the model's root scale is made narrower in x and z (`shoulders`, `depth`) and
the figure is authored in the scaled space: parts are divided back by those factors before they
are handed to the skeleton. `height` scales everything.

Parts: pelvis, torso (front and back texture), neck and head on the head joint, upper arms and
forearms (sharing the elbow ring), hands, fingers, thighs and shins (sharing the knee ring),
feet. The head is a stack of rings as wide as the person's own head outline in their portrait
(hair included): the front half shows the portrait seen from the front in three bands (hair and
forehead, eyes, mouth and chin; the eye band blinks through the donor's eye clips), the back
half a texture made from the colours at the portrait's outline.
"""
import numpy as np

from . import body as B
from . import humanmotion as HM

DONOR = 67                  # Machoke
PELVIS, TORSO, HEAD = 33, 27, 8
# (thigh, shin, foot, toe point), (clavicle, upper arm, forearm, hand, fingers, finger tip point)
LEGS = ((32, 31, 30, 28), (4, 3, 2, 0))
ARMS = ((25, 24, 23, 22, 21), (15, 14, 13, 12, 11))
EYE_FRAMES = {"open": (11,), "half": (12,), "closed": (13, 14)}   # donor texture indices its eye clips show
EYE_CHANNEL = 0

BASE_SIZE = 0.98            # root scale against the donor's at height 1
TALLER = 1.2                # how much taller a figure of height 1 stands than the donor in its stance

X, Y, Z = np.eye(3)

DEFAULTS = {
    "height": 1.0,       # overall size
    "shoulders": 0.68,   # width of the skeleton (shoulder and hip joints) against the donor's
    "depth": 0.78,
    "chest": 1.0, "waist": 1.0, "belly": 0.0, "hips": 1.0,
    "arms": 1.0, "legs": 1.0, "neck": 1.0,
    "head": 1.0,         # head size
    "bust": 0.0,
    "tilt": 3.0,         # degrees the head is tipped back
    "lift": 0.0,         # head raised (lowered) on the neck, in model units, so this person shows a
                         # natural length of neck: set by chars.neck, never by hand
}

# head ring angles (degrees from straight ahead, positive to the figure's left)
FRONT_ANGLES = (-90, -52, -18, 18, 52, 90)
BACK_ANGLES = (90, 130, 180, 230, 270)
IPD_UNITS = 35.0            # model units per eye distance at head size 1
EYE_HEIGHT = 70.0           # eye line above the head joint
COLLAR = 0.0                # top of the collar below the head joint (13 before the necks were shortened)
BAND_LOW, BAND_HIGH = -0.45, 0.75   # eye band of the face, in eye distances from the eye line


class Figure:
    """Collects triangle groups in figure space."""

    def __init__(self, skel, spec):
        self.spec = dict(DEFAULTS, **(spec or {}))
        self.k = np.array([self.spec["shoulders"], 1.0, self.spec["depth"]])
        self.skel = skel
        self.groups = {}

    def joint(self, j):
        """Bind position of joint j in figure space."""
        return self.skel[j][0][:3, 3] * self.k

    def group(self, tex, joint):
        key = (tex, joint)
        if key not in self.groups:
            self.groups[key] = B.Group(tex, joint)
        return self.groups[key]

    def vert(self, g, p, n, uv, joint=None):
        n = np.asarray(n, np.float64) * self.k          # normals go with the inverse scale
        g.verts.append((np.asarray(p, np.float64) / self.k, n, tuple(uv), g.joint if joint is None else joint))
        return len(g.verts) - 1

    def tri(self, g, a, b, c, out=None):
        """Add a triangle, wound to face `out` (default: the way its vertex normals point)."""
        pa, pb, pc = (g.verts[i][0] * self.k for i in (a, b, c))
        n = sum(g.verts[i][1] / self.k for i in (a, b, c)) if out is None else out
        if np.dot(np.cross(pb - pa, pc - pa), n) < 0:
            b, c = c, b
        if np.linalg.norm(np.cross(pb - pa, pc - pa)) > 1e-6:
            g.tris.append((a, b, c))

    def result(self):
        return [g for g in self.groups.values() if g.tris]


def _frame(a, b):
    """Bone a -> b: (direction, side axis (the figure's left, made square to the bone), front axis)."""
    d = (b - a) / np.linalg.norm(b - a)
    side = X - np.dot(X, d) * d
    if np.linalg.norm(side) < 1e-6:      # a part running side to side (bow tie, headphones): use up
        up = np.array([0.0, 1.0, 0.0])
        side = up - np.dot(up, d) * d
    side /= np.linalg.norm(side)
    return d, side, np.cross(d, side)


def _ring(c, side, front, rs, rf, n, start=np.pi):
    """n + 1 points round an ellipse (first = last: the texture seam, at the back) and normals."""
    pts, nrm = [], []
    for k in range(n + 1):
        t = start + 2 * np.pi * k / n
        pts.append(c + rf * np.cos(t) * front + rs * np.sin(t) * side)
        v = np.cos(t) / max(rf, 1e-6) * front + np.sin(t) / max(rs, 1e-6) * side
        nrm.append(v / np.linalg.norm(v))
    return pts, nrm


def tube(fig, tex, joint, rings, size, n=6, share=None, caps=(False, False), u=None, v=None):
    """A tube through rings: dicts c (centre), side, front, rs, rf, v (0..1 down the texture).
    size: (w, h) of the texture; u runs once round it. share: joint the first ring moves with.
    caps: close the first / last ring with a fan. u, v: (start, end) fractions of the texture
    to use (default all of it), e.g. only the plain middle of head_back for hair."""
    g = fig.group(tex, joint)
    w, h = size
    u0, u1 = u or (0.0, 1.0)
    v0, v1 = v or (0.0, 1.0)
    rows = []
    for i, r in enumerate(rings):
        pts, nrm = _ring(r["c"], r["side"], r["front"], r["rs"], r["rf"], n)
        j = share if (i == 0 and share is not None) else None
        rows.append([fig.vert(g, p, nn, (w * (u0 + (u1 - u0) * k / n), h * (v0 + (v1 - v0) * r["v"])), j)
                     for k, (p, nn) in enumerate(zip(pts, nrm))])
    for a, b in zip(rows, rows[1:]):
        for k in range(n):
            fig.tri(g, a[k], a[k + 1], b[k + 1])
            fig.tri(g, a[k], b[k + 1], b[k])
    for end, on in zip((0, -1), caps):
        if not on:
            continue
        r = rings[end]
        axis = np.cross(r["side"], r["front"]) * (-1 if end == 0 else 1)
        c = fig.vert(g, r["c"], axis, (w * (u0 + u1) / 2, h * (v0 + (v1 - v0) * r["v"])))
        for k in range(n):
            fig.tri(g, c, rows[end][k], rows[end][k + 1], axis)
    return rows


def shell(fig, tex, joint, rings, size, arc, n=8, u=None, v=None):
    """Part of a tube, open at the front: arc (start, end) in degrees from straight ahead towards the
    figure's left, through the back (e.g. 60, 300). arc may be one pair per ring. Drawn on both sides."""
    g = fig.group(tex, joint)
    w, h = size
    u0, u1 = u or (0.0, 1.0)
    v0, v1 = v or (0.0, 1.0)
    arcs = arc if isinstance(arc[0], (list, tuple)) else [arc] * len(rings)
    for sign in (1, -1):
        rows = []
        for r, (a0, a1) in zip(rings, arcs):
            row = []
            for k in range(n + 1):
                t = np.radians(a0 + (a1 - a0) * k / n)
                p = r["c"] + r["rf"] * np.cos(t) * r["front"] + r["rs"] * np.sin(t) * r["side"]
                nn = np.cos(t) / max(r["rf"], 1e-6) * r["front"] + np.sin(t) / max(r["rs"], 1e-6) * r["side"]
                row.append(fig.vert(g, p, sign * nn / np.linalg.norm(nn),
                                    (w * (u0 + (u1 - u0) * k / n), h * (v0 + (v1 - v0) * r["v"]))))
            rows.append(row)
        for a, b in zip(rows, rows[1:]):
            for k in range(n):
                fig.tri(g, a[k], a[k + 1], b[k + 1])
                fig.tri(g, a[k], b[k + 1], b[k])


def _limb_rings(a, b, profile, frame=None):
    d, side, front = frame or _frame(a, b)
    return [{"c": a + t * (b - a), "side": side, "front": front, "rs": rs, "rf": rf, "v": v}
            for t, rs, rf, v in profile]


def half_shell(fig, tex, joint, rings, size, angles, flip_u=False, u_range=None):
    """Half of a body section: rings are dicts c, a (half width), f (front depth), b (back depth),
    v; angles in degrees from straight ahead towards the figure's left. u runs across the half."""
    g = fig.group(tex, joint)
    w, h = size
    u0, u1 = u_range or (0, w)
    rows = []
    for r in rings:
        row = []
        for i, ang in enumerate(angles):
            t = np.radians(ang)
            depth = r["f"] if np.cos(t) >= 0 else r["b"]
            p = r["c"] + r["a"] * np.sin(t) * X + depth * np.cos(t) * Z
            nn = np.sin(t) / max(r["a"], 1e-6) * X + np.cos(t) / max(depth, 1e-6) * Z + r.get("ny", 0.0) * Y / 40
            f = i / (len(angles) - 1)
            row.append(fig.vert(g, p, nn / np.linalg.norm(nn), (u0 + (u1 - u0) * ((1 - f) if flip_u else f), h * r["v"])))
        rows.append(row)
    for a, b in zip(rows, rows[1:]):
        for k in range(len(angles) - 1):
            fig.tri(g, a[k], a[k + 1], b[k + 1])
            fig.tri(g, a[k], b[k + 1], b[k])
    return g, rows


TORSO_FRONT = (-90, -45, 0, 45, 90)
TORSO_BACK = (90, 135, 180, 225, 270)


def build_figure(skel, spec, head_shape=None, tex_sizes=None):
    """-> (groups, root scale factors). head_shape: paint.head_shape() of the person's portrait
    (None: an average head). tex_sizes: texture name -> (w, h), default SIZES."""
    fig = Figure(skel, spec)
    s = fig.spec
    sz = dict(SIZES, **(tex_sizes or {}))
    J = fig.joint
    pel, neck = J(PELVIS), J(HEAD)
    sh = [J(a[0]) for a in ARMS]
    hip = [J(leg[0]) for leg in LEGS]
    half = abs(sh[0][0])                         # shoulder joint to centre line
    arm_r = 26 * s["arms"]

    # torso: waist to collar. Its centre line runs from the pelvis to under the neck
    def tz(y):
        f = np.clip((y - pel[1]) / (neck[1] - pel[1]), 0, 1)
        return pel[2] + (neck[2] - 14 - pel[2]) * f ** 1.5

    chest_a = (half - 18 - 4 * s["arms"]) * (0.9 + 0.1 * s["chest"])
    waist_a = 60 * s["waist"] + 14 * s["belly"]
    belly = s["belly"]
    ys = sh[0][1]
    # shoulders to collar: the two rings between them keep their share of the height whatever the
    # length of the neck (humanmotion.NECK), so the collar never folds into the shoulders
    top, rise = ys + 6, neck[1] - COLLAR - (ys + 6)
    rows = [  # y, half width, front depth, back depth, v
        (pel[1] - 26, waist_a * 1.03, 47 * s["waist"] + 70 * belly, 44 * s["waist"], 1.0),
        (pel[1] + 45, waist_a + 0.35 * (chest_a - waist_a), 46 * s["waist"] + 110 * belly, 44 * s["waist"], 0.8),
        (pel[1] + 105, waist_a + 0.8 * (chest_a - waist_a), 53 * s["chest"] + 60 * belly + 14 * s["bust"], 48 * s["chest"], 0.56),
        (ys - 22, chest_a, 56 * s["chest"] + 16 * s["bust"], 50 * s["chest"], 0.34),
        (ys + 6, chest_a * 0.93, 46 * s["chest"], 46 * s["chest"], 0.2),
        (top + 0.44 * rise, 0.5 * chest_a + 10 * s["neck"], 34, 38, 0.1),
        (top + 0.74 * rise, 30 * s["neck"], 27 * s["neck"], 30 * s["neck"], 0.05),
        (top + rise, 23.5 * s["neck"], 23.5 * s["neck"], 25 * s["neck"], 0.0),
    ]
    rings = [{"c": np.array([0, y, tz(y)]), "a": a, "f": f, "b": b, "v": v, "ny": 0.0} for y, a, f, b, v in rows]
    rings[4]["ny"], rings[5]["ny"], rings[6]["ny"] = 15.0, 40.0, 25.0
    half_shell(fig, "torso_front", TORSO, rings, sz["torso_front"], TORSO_FRONT)
    half_shell(fig, "torso_back", TORSO, rings, sz["torso_back"], TORSO_BACK)

    # pelvis: waistband to crotch, closed underneath. Its top sits well inside the hem of the
    # torso, so no gap opens when the figure leans
    hip_a = 66 * s["hips"]
    rows = [
        (pel[1] + 34, waist_a * 0.84, 35 * s["waist"] + 58 * belly, 33 * s["waist"], 0.0),
        (pel[1] - 4, waist_a * 0.9, 40 * s["waist"] + 54 * belly, 38 * s["waist"], 0.12),
        (pel[1] - 40, hip_a + 4, 48 * s["hips"] + 26 * belly, 50 * s["hips"], 0.45),
        (hip[0][1] - 4, hip_a + 2, 46 * s["hips"], 50 * s["hips"], 0.8),
        (hip[0][1] - 36, 22, 24, 26, 1.0),
    ]
    rings = [{"c": np.array([0, y, pel[2] + (0 if i < 2 else 2)]), "a": a, "f": f, "b": b, "v": v}
             for i, (y, a, f, b, v) in enumerate(rows)]
    rings[-1]["ny"] = -1.5
    w, h = sz["hips"]
    half_shell(fig, "hips", PELVIS, rings, (w, h), TORSO_FRONT, u_range=(0, w / 2))
    half_shell(fig, "hips", PELVIS, rings, (w, h), TORSO_BACK, u_range=(w / 2, w))

    for side in (0, 1):
        thigh, shin, foot, toe = LEGS[side]
        a, b, c = J(thigh), J(shin), J(foot)
        lr = 33 * s["legs"]
        fr = _frame(a, b)
        prof = [(-0.16, lr * 0.75, lr * 0.75, 0.0), (0.02, lr * 1.06, lr * 1.1, 0.1), (0.5, lr * 0.9, lr * 0.95, 0.55),
                (1.0, lr * 0.68, lr * 0.7, 1.0)]
        rows = tube(fig, "thigh", thigh, _limb_rings(a, b, prof, fr), sz["thigh"], caps=(True, False))
        knee = _limb_rings(a, b, prof[-1:], fr)[0]
        fr2 = _frame(b, c)
        prof2 = [(0.3, lr * 0.7, lr * 0.74, 0.3), (0.72, lr * 0.5, lr * 0.52, 0.72), (1.02, lr * 0.44, lr * 0.46, 1.0)]
        tube(fig, "shin", shin, [dict(knee, v=0.0)] + _limb_rings(b, c, prof2, fr2), sz["shin"], share=thigh)
        # foot: flat on the ground in the bind pose, heel to toe
        t = J(toe)
        fw = 19 * (0.7 + 0.3 * s["legs"])
        base = np.array([c[0], 0.0, c[2]])
        length = max(t[2] - c[2], 60.0)
        prof3 = [(-0.34, 0.7, 34), (-0.1, 1.0, 58), (0.45, 1.08, 38), (0.85, 1.0, 24), (1.02, 0.7, 12)]
        rings = [{"c": base + f * length * Z + (hgt / 2) * Y, "side": X, "front": Y, "rs": fw * wk, "rf": hgt / 2, "v": i / 4}
                 for i, (f, wk, hgt) in enumerate(prof3)]
        tube(fig, "shoe", foot, rings, sz["shoe"], caps=(True, True))

        # arm
        up, fore, hand, fingers, tip = ARMS[side]
        a, b, c = J(up), J(fore), J(hand)
        fr = _frame(a, b)
        # a round shoulder cap (deltoid) over the joint, then the upper arm down to the elbow
        prof = [(-0.24, arm_r * 0.4, arm_r * 0.5, 0.0), (-0.13, arm_r * 0.9, arm_r * 1.0, 0.07),
                (0.08, arm_r * 1.12, arm_r * 1.2, 0.18), (0.5, arm_r * 1.0, arm_r * 1.06, 0.52),
                (1.0, arm_r * 0.8, arm_r * 0.82, 1.0)]
        tube(fig, "upper_arm", up, _limb_rings(a, b, prof, fr), sz["upper_arm"], caps=(True, False))
        elbow = _limb_rings(a, b, prof[-1:], fr)[0]
        prof2 = [(0.3, arm_r * 0.9, arm_r * 0.94, 0.3), (1.02, arm_r * 0.58, arm_r * 0.62, 1.0)]
        tube(fig, "forearm", fore, [dict(elbow, v=0.0)] + _limb_rings(b, c, prof2, _frame(b, c)), sz["forearm"],
             share=up)
        k = J(fingers)
        d, sd, fr_ = _frame(c, k)
        hr = 12.5 * (0.75 + 0.25 * s["arms"])
        prof3 = [(-0.12, hr * 0.8, hr * 1.2, 0.0), (0.35, hr, hr * 1.9, 0.3), (1.0, hr * 0.95, hr * 1.9, 0.6)]
        tube(fig, "hand", hand, _limb_rings(c, k, prof3, (d, sd, fr_)), sz["hand"], caps=(True, True))
        e = k + d * 44
        prof4 = [(0.0, hr * 0.9, hr * 1.85, 0.6), (0.6, hr * 0.8, hr * 1.7, 0.85), (1.0, hr * 0.5, hr * 1.2, 1.0)]
        tube(fig, "hand", fingers, _limb_rings(k, e, prof4, (d, sd, fr_)), sz["hand"], caps=(True, True))

    build_head(fig, neck, head_shape or AVERAGE_HEAD, sz)
    if (head_shape or {}).get("even"):     # bare arms and hands get the face's level light too, or they look grey beside it
        for key, g in fig.groups.items():
            if str(key if isinstance(key, str) else key[0]) in ("upper_arm", "forearm", "hand"):
                for i, (p, n, uv, j) in enumerate(g.verts):
                    n = np.asarray(n, float) + 0.35 * np.linalg.norm(n) * Y
                    g.verts[i] = (p, n / np.linalg.norm(n), uv, j)
    for extra in s.get("extras") or ():
        add_extra(fig, neck, extra, sz, (head_shape or AVERAGE_HEAD)["top"], head_shape or AVERAGE_HEAD)
    size = BASE_SIZE * s["height"]
    scale = (size * s["shoulders"], size, size * s["depth"])
    return fig.result(), scale


SIZES = {"torso_front": (32, 64), "torso_back": (32, 64), "hips": (32, 32), "thigh": (16, 32), "shin": (16, 32),
         "shoe": (16, 16), "prop": (8, 8), "upper_arm": (16, 32), "forearm": (16, 32), "hand": (8, 8), "neck": (8, 8),
         "face_top": (64, 32), "eyes_open": (64, 32), "face_low": (64, 32), "head_back": (64, 32)}

# half widths of the head outline at the ring levels (eye distances), an average short-haired head
AVERAGE_HEAD = {"chin": -1.85, "top": 1.75, "span": 1.45, "long": 0.0,
                "levels": [-1.85, -1.3, BAND_LOW, BAND_HIGH, 1.35, 1.65],
                "widths": [0.45, 1.0, 1.25, 1.3, 1.05, 0.55]}


def build_head(fig, neck, shape, sz):
    """Neck and head on the head joint. shape: levels (6 ring heights in eye distances from the
    eye line: chin, jaw, the two band edges, upper head, cap), widths (half widths there), top,
    span (half width the face textures cover), long (how far long hair hangs below the chin)."""
    s = fig.spec
    k = IPD_UNITS * s["head"]
    eye = np.array([0.0, neck[1] + s["lift"] + EYE_HEIGHT * s["head"], neck[2] + 6])
    lv, wd = shape["levels"], shape["widths"]
    top, span = shape["top"], shape["span"]
    depth = 0.44 * (top - lv[0]) * k            # half depth of the head
    # (centre shift, half depth) per ring, in units of depth: the chin sits forward, the crown back
    dz = [(0.42, 0.42), (0.2, 0.74), (0.04, 0.98), (0.0, 1.0), (-0.04, 0.9), (-0.04, 0.5)]
    wtex, htex = sz["face_low"]

    def ring(i):
        cz, hd = dz[i]
        c = eye + lv[i] * k * Y + cz * depth * Z
        return {"c": c, "a": wd[i] * k, "f": hd * depth, "b": hd * depth}

    def uv_front(p, lo, hi):
        return (wtex / 2 + p[0] / (span * k) * wtex / 2, (hi - (p[1] - eye[1]) / k) / (hi - lo) * htex)

    centre = eye + 0.1 * k * Y
    first = {key: len(g.verts) for key, g in fig.groups.items()}

    def points(i, angles):
        r = ring(i)
        out = []
        for ang in angles:
            t = np.radians(ang)
            p = r["c"] + r["a"] * np.sin(t) * X + (r["f"] if np.cos(t) >= 0 else r["b"]) * np.cos(t) * Z
            n = (p - centre) / np.array([wd[3] * k, (top - lv[0]) * k / 2, depth]) ** 2
            n = n / np.linalg.norm(n)
            if shape.get("even"):      # no downward normals on the cheeks and chin: the light from above greys them
                n = np.array([n[0], np.clip(n[1], 0.2, 0.5), n[2]])
                n = n / np.linalg.norm(n)
            out.append((p, n))
        return out

    def strip(g, rows):
        for a, b in zip(rows, rows[1:]):
            for q in range(len(a) - 1):
                fig.tri(g, a[q], a[q + 1], b[q + 1])
                fig.tri(g, a[q], b[q + 1], b[q])

    crown = eye + top * k * Y - 0.04 * depth * Z
    under = ring(0)["c"] - 0.02 * k * Y
    bands = [("face_low", (0, 1, 2), lv[0] - 0.12, BAND_LOW), ("eyes_open", (2, 3), BAND_LOW, BAND_HIGH),
             ("face_top", (3, 4, 5), BAND_HIGH, top + 0.03)]
    for tex, idx, lo, hi in bands:
        g = fig.group(tex, HEAD)
        rows = [[fig.vert(g, p, n, uv_front(p, lo, hi)) for p, n in points(i, FRONT_ANGLES)] for i in idx]
        strip(g, rows)
        if tex == "face_top":
            c = fig.vert(g, crown, Y, uv_front(crown, lo, hi))
            for q in range(len(FRONT_ANGLES) - 1):
                fig.tri(g, c, rows[-1][q], rows[-1][q + 1], Y)
        if tex == "face_low":
            c = fig.vert(g, under, -Y, uv_front(under + 0.1 * k * Y, lo, hi))
            for q in range(len(FRONT_ANGLES) - 1):
                fig.tri(g, c, rows[0][q], rows[0][q + 1], -Y)
    # back of the head
    g = fig.group("head_back", HEAD)
    bw, bh = sz["head_back"]
    lo, hi = lv[0] - shape.get("long", 0.0), top

    def uv_back(q, y):
        return (bw * q / (len(BACK_ANGLES) - 1), (hi - y) / (hi - lo) * bh)

    rows = [[fig.vert(g, p, n, uv_back(q, lv[i])) for q, (p, n) in enumerate(points(i, BACK_ANGLES))] for i in range(6)]
    strip(g, rows)
    c = fig.vert(g, crown, Y, (bw / 2, 0))
    for q in range(len(BACK_ANGLES) - 1):
        fig.tri(g, c, rows[-1][q], rows[-1][q + 1], Y)
    c = fig.vert(g, under, -Y, (bw / 2, uv_back(0, lv[0])[1]))
    for q in range(len(BACK_ANGLES) - 1):
        fig.tri(g, c, rows[0][q], rows[0][q + 1], -Y)
    if shape.get("long", 0) > 0.2:
        # long hair: a curtain from the jaw ring down behind the neck and shoulders
        r1 = ring(1)
        low = []
        for q, ang in enumerate(BACK_ANGLES):
            t = np.radians(ang)
            p = (r1["c"] + (lv[0] - shape["long"] - lv[1]) * k * Y + 0.92 * wd[1] * k * np.sin(t) * X
                 + 0.8 * depth * np.cos(t) * Z - 0.5 * depth * Z)
            low.append(fig.vert(g, p, np.sin(t) * X + np.cos(t) * Z, uv_back(q, lo)))
        mid = [fig.vert(g, pn[0], np.sin(np.radians(a)) * X + np.cos(np.radians(a)) * Z, uv_back(q, lv[1]))
               for q, (pn, a) in enumerate(zip(points(1, BACK_ANGLES), BACK_ANGLES))]
        strip(g, [low, mid])
        for a, b_, c_ in ((0, 1, 2), (0, 2, 3), (0, 3, 4)):   # close it underneath, facing down
            lowc = [fig.vert(g, g.verts[i][0] * fig.k, -Y, g.verts[i][2]) for i in (low[a], low[b_], low[c_])]
            fig.tri(g, *lowc, -Y)
        # the inside of the curtain too: seen from the front when the head tips back (an attack or a
        # hit), a one-sided curtain vanishes and only its lower rim hangs there (Joan of Arc)
        def inner(row):
            return [fig.vert(g, g.verts[i][0] * fig.k, -np.asarray(g.verts[i][1], float) / fig.k, g.verts[i][2])
                    for i in row]
        strip(g, [inner(mid), inner(low)])
        for a, b_, c_ in ((0, 2, 1), (0, 3, 2), (0, 4, 3)):   # and the floor of it, facing up
            lowc = [fig.vert(g, g.verts[i][0] * fig.k, Y, g.verts[i][2]) for i in (low[a], low[b_], low[c_])]
            fig.tri(g, *lowc, Y)
    # tip the head back about the top of the neck
    t = np.radians(s["tilt"])
    rot = np.array([[1, 0, 0], [0, np.cos(t), np.sin(t)], [0, -np.sin(t), np.cos(t)]])
    pivot = neck + np.array([0, 6.0, -4.0])
    for key, g in fig.groups.items():
        if g.joint != HEAD:
            continue
        for i in range(first.get(key, 0), len(g.verts)):
            p, n, uv, j = g.verts[i]
            g.verts[i] = ((rot @ (p * fig.k - pivot) + pivot) / fig.k, (rot @ (n / fig.k)) * fig.k, uv, j)
    # neck: a short column under the head, into the collar
    nr = 22 * s["neck"]
    a, b = neck + np.array([0, -42.0, -16.0]), rot @ (eye + np.array([0, lv[1] * k, -0.1 * depth]) - pivot) + pivot
    g0 = fig.group("neck", HEAD)
    start = len(g0.verts)
    tube(fig, "neck", HEAD, _limb_rings(a, b, [(0.0, nr, nr, 1.0), (1.0, nr * 0.95, nr * 0.95, 0.0)],
                                        (Y, X, Z)), sz["neck"])
    if shape.get("even"):      # the neck gets the same level light as the face
        for i in range(start, len(g0.verts)):
            p, n, uv, j = g0.verts[i]
            n = np.asarray(n, float) + 0.35 * np.linalg.norm(n) * Y
            g0.verts[i] = (p, n / np.linalg.norm(n), uv, j)



SEAT = 0.25     # how far a hat, crown or topknot sinks into the top of the head (eye distances)


def seated(extra, top):
    """A hat, crown, cap or topknot (a head part centred over the skull: round, or the hair's own
    texture) whose lowest ring floats above the head's top is lowered onto it, keeping its shape.
    Heads differ in height per person, while library parts start at a fixed height."""
    if top is None or extra.get("at", "head") != "head" or extra.get("seat") is False:
        return extra
    path, rs = extra["path"], extra["r"]
    p0 = path[0]
    centred = abs(p0[0]) < 0.3 and abs(p0[2]) < 0.8
    wraps = max(rs[0]) >= 1.0 or (extra.get("tex") == "head_back" and min(q[1] for q in path) > 0.5)
    if not centred or not wraps or p0[1] != min(q[1] for q in path):
        return extra
    drop = p0[1] - (top - SEAT)
    if drop <= 0:
        return extra
    return dict(extra, path=[[q[0], q[1] - drop, q[2]] for q in path])


FIT_GAP = 0.08   # worn parts (bands, caps, crowns, hats) sit this far off the head (eye distances)
HEAD_DZ = ((0.42, 0.42), (0.2, 0.74), (0.04, 0.98), (0.0, 1.0), (-0.04, 0.9), (-0.04, 0.5))


def head_at(shape, y):
    """(half width, half depth, centre z) of the head outline at height y (eye distances from the
    eye line), or None above the crown / below the chin."""
    lv, wd = shape["levels"], shape["widths"]
    if y < lv[0] or y > shape["top"]:
        return None
    depth = 0.44 * (shape["top"] - lv[0])
    xs = list(lv) + [shape["top"]]
    w = float(np.interp(y, xs, list(wd) + [0.0]))
    hd = float(np.interp(y, xs, [d[1] for d in HEAD_DZ] + [0.0]))
    cz = float(np.interp(y, xs, [d[0] for d in HEAD_DZ] + [HEAD_DZ[-1][0]]))
    return w, hd * depth, cz * depth


def worn(extra):
    """A part worn round the head (band, cap, crown, hat, laurel, helmet): head-attached, centred,
    wrapping the skull, running up the head (not forward like a brim), not hanging below the jaw
    (long hair and beards are not worn parts)."""
    if extra.get("at", "head") != "head" or extra.get("fit") is False or extra.get("skirt"):
        return False
    path, rs = extra["path"], extra["r"]
    ys, zs = [q[1] for q in path], [q[2] for q in path]
    return (all(abs(q[0]) < 0.3 for q in path) and min(ys) > -0.6 and max(rs[0]) >= 0.9
            and max(zs) - min(zs) <= max(ys) - min(ys) + 0.1 and extra.get("tex") != "head_back")


LIB_HEAD = 1.7      # head half width the library parts were drawn for
OVERHANG = 1.95     # a ring drawn wider than this is a brim / bicorne wing: it keeps its overhang


def _crown_y(shape):
    return shape["top"] - 0.2


def fitted(extra, shape):
    """A worn part sized to this fighter's own head. Rings on the head (below the crown) get the
    head's half width and depth at their height plus FIT_GAP, centred on it; a ring drawn as a
    brim or wing (wider than OVERHANG) keeps its overhang past the head; rings at or above the
    crown (cap tops, hat crowns, crown points) keep their drawn shape, scaled like the last ring
    on the head and shifted with it."""
    if shape is not None and extra.get("brim"):
        return _fit_brim(extra, shape)
    if shape is None or not worn(extra) or extra.get("fit") == "done":
        return extra
    path = [list(map(float, q)) for q in extra["path"]]
    rs = [list(map(float, r)) for r in extra["r"]]
    cy = _crown_y(shape)
    if extra.get("dome"):            # snug to the head's last ring, then closed just over its own crown
        cy = shape["levels"][-1] + 0.01
        path[-1][1] = shape["top"] + FIT_GAP
    # a ring at every head level the part spans, so the head never pokes out between two rings
    lv = [y for y in shape["levels"] if y <= cy]
    ex_p, ex_r = [path[0]], [rs[0]]
    for (q0, r0), (q1, r1) in zip(zip(path, rs), zip(path[1:], rs[1:])):
        lo, hi = sorted((q0[1], q1[1]))
        for y in sorted((y for y in lv if lo + 0.05 < y < hi - 0.05), reverse=q1[1] < q0[1]):
            t = (y - q0[1]) / (q1[1] - q0[1])
            ex_p.append([q0[0] + t * (q1[0] - q0[0]), y, q0[2] + t * (q1[2] - q0[2])])
            ex_r.append([r0[0] + t * (r1[0] - r0[0]), r0[1] + t * (r1[1] - r0[1])])
        ex_p.append(q1); ex_r.append(r1)
    path, rs = ex_p, ex_r
    ratio, shift = None, 0.0
    out_p, out_r, brims = [], [], []
    for q, (a, b) in zip(path, rs):
        h = head_at(shape, q[1]) if q[1] <= cy else None
        if h is not None:
            w, d, cz = h
            if a > OVERHANG:
                na, nb = w + FIT_GAP + (a - LIB_HEAD), d + FIT_GAP + max(0.0, b - LIB_HEAD)
                brims.append(len(out_r))
            else:
                na, nb = w + FIT_GAP, d + FIT_GAP
            if ratio is None or a <= OVERHANG:
                ratio, shift = ((w + FIT_GAP) / LIB_HEAD, (d + FIT_GAP) / LIB_HEAD), cz - q[2]
            out_p.append([q[0], q[1], round(cz, 3)])
        else:
            if ratio is None:            # the part starts at the crown: size it from the head just below
                w, d, cz = head_at(shape, cy)
                ratio, shift = ((w + FIT_GAP) / LIB_HEAD, (d + FIT_GAP) / LIB_HEAD), cz - q[2]
            na, nb = a * ratio[0], b * ratio[1]
            if out_r and not extra.get("flare"):     # above the crown a part never widens again
                na, nb = min(na, out_r[-1][0]), min(nb, out_r[-1][1])
            if extra.get("dome") and q is path[-1]:
                na, nb = 0.6 * out_r[-1][0], 0.6 * out_r[-1][1]
            out_p.append([q[0], q[1], round(q[2] + shift, 3)])
        out_r.append([round(na, 3), round(nb, 3)])
    return dict(extra, path=out_p, r=out_r, brims=brims, fit="done")


def _fit_brim(extra, shape):
    """A cap brim: path z counts forward from this head's front surface at the brim's height,
    widths scale with the head's width there."""
    path = [list(map(float, q)) for q in extra["path"]]
    w, d, cz = head_at(shape, path[0][1]) or head_at(shape, _crown_y(shape))
    front = cz + d - 0.12
    return dict(extra, path=[[q[0], q[1], round(front + q[2], 3)] for q in path],
                r=[[round(a * (w + FIT_GAP) / LIB_HEAD, 3), b] for a, b in extra["r"]])


def _phones_role(extra):
    """'cup' / 'band' for the parts of props.headphones (also old copies of it in the yaml), else None."""
    if extra.get("at", "head") != "head":
        return None
    path = extra["path"]
    if len(path) == 2 and min(abs(q[0]) for q in path) > 1.4 and path[0][0] * path[1][0] > 0 and abs(path[0][1] - path[1][1]) < 0.05:
        return "cup"
    if len(path) >= 5 and path[0][0] < -1.4 and path[-1][0] > 1.4 and max(q[1] for q in path) > 1.8:
        return "band"
    return None


def fit_phones(extra, shape):
    """Headphones on this head: cups against the sides of the head at ear height, the band hugging the
    head over the top (a peaked band or cups floating wide of the head read as a separate object)."""
    role = _phones_role(extra)
    if shape is None or role is None:
        return extra
    if role == "cup":
        y = extra["path"][0][1]
        w = (head_at(shape, y) or head_at(shape, 0.0))[0] + FIT_GAP
        s = 1 if extra["path"][0][0] > 0 else -1
        x0 = min(abs(q[0]) for q in extra["path"])
        return dict(extra, path=[[s * (w + abs(q[0]) - x0), q[1], q[2]] for q in extra["path"]])
    top = shape["top"] + FIT_GAP + 0.1
    pts = []
    for k, a in enumerate(np.linspace(-90, 90, 7)):
        t = np.radians(a)
        y = -0.1 + (top + 0.1) * np.cos(t)
        h = head_at(shape, min(y, _crown_y(shape))) or head_at(shape, 0.0)
        pts.append([round(float(np.sin(t) * (h[0] + FIT_GAP + 0.12)), 3), round(float(y), 3), -0.3])
    r = extra["r"][0]
    return dict(extra, path=pts, r=[r] * len(pts))


def misfits(extra, shape, tol=0.12):
    """Rings of a worn part that stick out past the head by more than FIT_GAP + tol, or cut into it
    (brims, wings and rings at or above the crown are exempt). Empty list = fits."""
    if shape is None or not worn(extra):
        return []
    bad = []
    for i, (q, (a, b)) in enumerate(zip(extra["path"], extra["r"])):
        h = head_at(shape, q[1]) if q[1] <= _crown_y(shape) else None
        if h is None or a > OVERHANG or i in extra.get("brims", ()):
            continue
        if a > h[0] + FIT_GAP + tol or b > h[1] + FIT_GAP + tol + abs(q[2] - h[2]):
            bad.append((i, "sticks out", round(a - h[0], 2)))
        elif a < h[0] - 0.02 or b < h[1] - 0.02 - abs(q[2] - h[2]):
            bad.append((i, "cuts into the head", round(a - h[0], 2)))
    return bad


def add_extra(fig, neck, extra, sz, top=None, shape=None):
    """A drawn character's extra part (ears, tentacles, wings, a tail): a tube along `path`.
    extra: tex (an existing texture: head_back, neck, face_low, torso_back, ...), at ("head":
    points in eye distances from the eye line, x to the figure's left, y up, z forward; "torso":
    the same units from the torso joint), path (2+ points), r (per point: [side, front] half
    widths, same units), caps ([first, last]); tex "prop" is outfit "props" colour i with
    v = paint.PROP_BAND[i] (hats, crowns, helmets, horns); u / v ([start, end] fractions of the texture: a
    plain patch, e.g. u [0.3, 0.7] of head_back is hair only, for hats, beards, long hair, coats)."""
    extra = seated(fit_phones(fitted(extra, shape), shape), top)
    k = IPD_UNITS * fig.spec["head"]
    if extra.get("at", "head") == "head":
        joint, base = HEAD, np.array([0.0, neck[1] + fig.spec["lift"] + EYE_HEIGHT * fig.spec["head"], neck[2] + 6])
        if extra["tex"] == "prop" and max(q[1] for q in extra["path"]) < -1.8:
            base[1] -= fig.spec["lift"]       # a bow tie, ruff or cravat stays at the shirt
    else:
        joint, base = TORSO, fig.joint(TORSO)
    pts = [base + np.asarray(q, float) * k for q in extra["path"]]
    if joint == HEAD and shape is not None and (worn(extra) or extra.get("brim")):
        # worn parts tip back with the head (build_figure tips the head about the top of the neck)
        t = np.radians(fig.spec["tilt"])
        rot = np.array([[1, 0, 0], [0, np.cos(t), np.sin(t)], [0, -np.sin(t), np.cos(t)]])
        pivot = np.asarray(neck, float) + np.array([0, 6.0, -4.0])
        pts = [rot @ (p - pivot) + pivot for p in pts]
    rs = extra["r"]
    if extra.get("skirt"):    # a coat or robe skirt rides on the chest while the hips and legs move under
        rs = [(a * 1.06, b * 1.25) for a, b in rs]   # it: room in front and behind, or the trousers poke through
    rings = []
    for i, (p, (a, b)) in enumerate(zip(pts, rs)):
        d, side, front = _frame(pts[max(i - 1, 0)], pts[min(i + 1, len(pts) - 1)])
        rings.append({"c": p, "side": side, "front": front, "rs": a * k, "rf": b * k, "v": i / (len(pts) - 1)})
    if extra.get("arc"):      # an open shell (long hair round the back and sides), seen from both sides
        shell(fig, extra["tex"], joint, rings, sz.get(extra["tex"], (8, 8)), extra["arc"], extra.get("n", 8),
              extra.get("u"), extra.get("v"))
        return
    caps = extra.get("caps", (True, True))
    tube(fig, extra["tex"], joint, rings, sz[extra["tex"]] if extra["tex"] in sz else (8, 8), n=extra.get("n", 6),
         caps=(bool(caps[0]), bool(caps[1])), u=extra.get("u"), v=extra.get("v"))


# ---------------------------------------------------------------- model

HEAD_TEXTURES = ("face_top", "eyes_open", "eyes_half", "eyes_closed", "face_low", "head_back", "neck")


def load_skin(folder):
    """A person's head from data/skins/NAME: human.json (head shape, skin and hair colour) and
    human_<texture>.png. -> (info dict, {texture name: RGBA})."""
    import json
    import os
    from PIL import Image
    with open(os.path.join(folder, "human.json")) as f:
        info = json.load(f)
    tex = {n: np.asarray(Image.open(os.path.join(folder, f"human_{n}.png")).convert("RGBA")) for n in HEAD_TEXTURES}
    return info, tex


def save_skin(folder, info, tex):
    import json
    import os
    from PIL import Image
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "human.json"), "w") as f:
        json.dump(info, f, indent=1)
    for n in HEAD_TEXTURES:
        Image.fromarray(tex[n], "RGBA").save(os.path.join(folder, f"human_{n}.png"))


def model_textures(head_tex, body_tex):
    """All textures of the model as body.Texture, the eye frames in the donor's clip slots."""
    out = {n: B.Texture(a) for n, a in body_tex.items()}
    for n in ("face_top", "face_low", "head_back", "neck"):
        out[n] = B.Texture(head_tex[n])
    for state, slots in EYE_FRAMES.items():
        for i, slot in enumerate(slots):
            name = f"eyes_{state}" + (f"_{i}" if i else "")
            out[name] = B.Texture(head_tex[f"eyes_{state}"], slot=slot,
                                  channel=EYE_CHANNEL if name == "eyes_open" else 0xFFFF)
    return out


def icon(head_tex, size=40):
    """The person's face as a size x size RGBA picture (transparent beside the face), for the
    species icon: the three front bands of the head, one above the other."""
    from PIL import Image
    face = np.concatenate([head_tex[n][..., :3] for n in ("face_top", "eyes_open", "face_low")])
    w = int(round(size * 0.8))
    small = np.asarray(Image.fromarray(face).resize((w, size), Image.LANCZOS))
    out = np.zeros((size, size, 4), np.uint8)
    x0 = (size - w) // 2
    out[:, x0:x0 + w, :3] = small
    out[:, x0:x0 + w, 3] = 255
    return out


def build_model(donor_raw: bytes, spec: dict, folder: str) -> bytes:
    """The donor module (Machoke) rebuilt as the person described by spec:
    skin (folder under `folder`), build (body type, see DEFAULTS), outfit (see paint.body_textures)."""
    import os
    from . import model as M
    from . import paint as P
    m = M.Model(donor_raw, species=DONOR)
    info, head_tex = load_skin(os.path.join(folder, spec["skin"]))
    body_tex = P.body_textures(spec.get("outfit"), info["skin"])
    groups, scale = build_figure(B.skeleton(m, HM.STRETCH), spec.get("build"), info["shape"])
    return B.rebuild(m, model_textures(head_tex, body_tex), groups, scale, HM.STRETCH)
