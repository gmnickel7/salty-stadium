"""How much neck a person shows: measured on the finished model in the idle clip, so chin length, collar,
beard, hair and pose all count.

  bare     bare skin under the chin, down to the shirt or collar, in head heights (chin to crown), at the
           lowest point of the idle
  rise     chin above the shoulder line, in head heights: judges people whose neck is covered (a beard,
           a scarf, a collar up to the chin)
"""
import numpy as np

HEAD, TORSO = 8, 27
FACE = ("face_low", "eyes_open", "face_top")
CAMERA = 6.0        # degrees the game's cameras (Next Fight film too) look down on a fighter: the chin hides
                    # more of the neck than a level view shows


def _column(tris, xs, ys):
    """Front-most triangle at every (x, y): index into tris (n, 3, 3 posed points), -1 where empty."""
    best = np.full((len(ys), len(xs)), -np.inf); hit = np.full(best.shape, -1); w = np.zeros(best.shape + (3,))
    gx, gy = np.meshgrid(xs, ys)
    for n, (a, b, c) in enumerate(tris):
        if max(a[0], b[0], c[0]) < xs[0] or min(a[0], b[0], c[0]) > xs[-1]:
            continue
        den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if den <= 1e-6:                    # turned away from the front
            continue
        u = ((b[1] - c[1]) * (gx - c[0]) + (c[0] - b[0]) * (gy - c[1])) / den
        v = ((c[1] - a[1]) * (gx - c[0]) + (a[0] - c[0]) * (gy - c[1])) / den
        t = 1 - u - v
        z = u * a[2] + v * b[2] + t * c[2]
        m = (u >= -1e-6) & (v >= -1e-6) & (t >= -1e-6) & (z > best)
        best[m], hit[m] = z[m], n
        w[m] = np.stack([u, v, t], -1)[m]
    return hit, w


def measure(groups, scale, textures, shape, skeleton, poses):
    """groups, scale: human.build_figure's result; textures {name: RGBA}; poses: list of {joint: 4x4}.
    -> {"bare", "rise", "under": where the bare skin ends: "cloth" (the shirt) or "cover" (a beard, hair,
    scarf, tie or stand-up collar hides the rest of the neck)}."""
    inv = {j: np.linalg.inv(skeleton[j][0]) for j in skeleton}
    skin = np.asarray(textures["neck"], float)[..., :3].reshape(-1, 3).mean(0)
    out = []
    t = np.radians(CAMERA)
    view = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
    for world in poses:
        tris, info, chin, crown = [], [], [], []
        for g in groups:
            P = np.array([view @ ((world[j] @ inv[j] @ np.append(p, 1))[:3] * scale) for p, n, uv, j in g.verts])
            if g.tex in FACE:
                (chin if g.tex == "face_low" else crown).append(P)
            for a, b, c in g.tris:
                tris.append(P[[a, b, c]]); info.append((g, [g.verts[i][2] for i in (a, b, c)]))
        chin, crown = np.concatenate(chin), np.concatenate(crown)
        low, x0 = chin[:, 1].min(), chin[chin[:, 1].argmin(), 0]
        head = crown[:, 1].max() - low
        ys = np.arange(low + 0.12 * head, low - 0.9 * head, -head / 200)
        hit, w = _column(np.array(tris), x0 + np.linspace(-0.06, 0.06, 5) * head, ys)
        bare, under = [], []
        for q in range(hit.shape[1]):
            kinds = []
            for n, ww in zip(hit[:, q], w[:, q]):
                if n < 0:
                    kinds.append("gap"); continue
                g, uv = info[n]
                if g.tex in FACE and g.joint == HEAD:
                    kinds.append("face"); continue
                if g.tex == "neck" and g.joint == HEAD:
                    kinds.append("skin"); continue
                if g.joint == HEAD:
                    kinds.append("cover"); continue
                if not g.tex.startswith("torso"):      # a scarf, a stand-up collar, a bow tie
                    kinds.append("cover"); continue
                t = np.asarray(textures.get(g.tex, textures["neck"]), float); u, v = ww @ np.array(uv, float)
                c = t[int(np.clip(v, 0, t.shape[0] - 1)), int(np.clip(u, 0, t.shape[1] - 1)), :3]
                same = np.abs(c / (c.sum() + 1) - skin / (skin.sum() + 1)).max() < 0.035 and 0.75 < c.sum() / skin.sum() < 1.25
                kinds.append("skin" if same else "cloth")
            last = max((i for i, k in enumerate(kinds) if k == "face"), default=-1)
            rest = kinds[last + 1:]
            edge = next((i for i, k in enumerate(rest) if k != "cover"), len(rest))
            if edge < 5:                   # the underside of the jaw itself, a hair's breadth
                rest[:edge] = ["skin"] * edge
            run = next((i for i, k in enumerate(rest) if k not in ("skin", "gap")), len(rest))
            bare.append(run / 200); under.append(rest[run] if run < len(rest) else "skin")
        shoulder = np.mean([(view @ (world[j][:3, 3] * scale))[1] for j in (25, 15) if j in world])
        out.append((float(np.median(bare)), (low - shoulder) / head, max(set(under), key=under.count)))
    i = int(np.argmin([o[0] for o in out]))
    return {"bare": round(out[i][0], 3), "rise": round(min(o[1] for o in out), 3), "under": out[i][2]}


# What looks natural (the owner 2026-12-22: no giraffe necks, but "you can actually see a neck"): the chin
# clear of the shoulder line by RISE, and, unless something covers it, at least BARE of skin showing
# A little slack around the aim: nobody is changed for a difference no one can see.
RISE = (0.385, 0.47)
BARE = 0.15
SLACK = 0.015
NO_NECK = ("WILLIE", "CTHULHU")      # a cartoon mouse and an octopus: no human neck to judge


def problem(m, slack=SLACK):
    """What is wrong with a measured neck, or None."""
    covered = m["under"] == "cover"
    if m["rise"] < RISE[0] - slack or (not covered and m["bare"] < BARE - slack):
        return "too short"
    if m["rise"] > RISE[1] + slack and (covered or m["bare"] > BARE + slack):
        return "too long"
    return None


def fit(measure_at):
    """The smallest build.lift (whole model units) that brings a neck to the aim; 0 if it is fine as it is.
    measure_at(lift) -> measure(). -> (lift, measurement)."""
    m = measure_at(0.0)
    kind = problem(m)
    if kind is None:
        return 0.0, m
    lo, hi = 0, 40                       # every unit of lift adds the same, so halving finds it
    sign = 1 if kind == "too short" else -1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if problem(measure_at(float(sign * mid)), 0.005) == kind else (lo, mid)
    return float(sign * hi), measure_at(float(sign * hi))


FRAMES = range(0, 46, 6)            # through the whole idle breath


class Cast:
    """Measures fighters of data/characters.yaml on their real bodies. rom: the unmodified Stadium 2 ROM's path."""

    def __init__(self, rom):
        from . import apply as AP, archive as A, body as B, humanmotion as HM, model as M, motion as MO, yay0
        with open(rom, "rb") as f:
            raw = f.read()
        self.donor = M.Model(yay0.unpack(A.Archive.parse(raw, A.res_addr(raw, AP.RES_MODELS)).record(raw, 67)), species=67)
        rig = MO.Rig.of(self.donor)
        idle = HM.build(rig, MO.decode_bank(A.Archive.parse(raw, A.res_addr(raw, AP.RES_POSES)).record(raw, 67)))[0]
        self.poses = [MO.pose(rig, idle, f) for f in FRAMES]
        self.skeleton = B.skeleton(self.donor, HM.STRETCH)

    def measure(self, human, data, lift=None):
        """human: the fighter's `human` entry. lift: try this one instead of its own."""
        import os
        from . import human as H, paint as P
        info, tex = H.load_skin(os.path.join(data, human["skin"]))
        build = dict(human.get("build") or {})
        if lift is not None:
            build["lift"] = lift
        textures = {**P.body_textures(human.get("outfit"), info["skin"]), **{n: tex[n] for n in H.HEAD_TEXTURES}}
        groups, scale = H.build_figure(self.skeleton, build, info["shape"])
        return measure(groups, scale, textures, info["shape"], self.skeleton, self.poses)

    def fit(self, human, data):
        return fit(lambda lift: self.measure(human, data, lift))


def bad_necks(keys, data, rom):
    """[(skin key, what is wrong, measurement, the lift that fixes it)] of the people among the skins `keys`."""
    import os
    import yaml
    with open(os.path.join(data, "characters.yaml"), encoding="utf-8") as f:
        chars = yaml.safe_load(f)["characters"]
    cast, out = None, []
    for c in chars:
        human = c.get("human") or {}
        key = human.get("skin", "").split("/")[-1]
        if key not in keys or c["name"] in NO_NECK:
            continue
        cast = cast or Cast(rom)
        m = cast.measure(human, data)
        if problem(m):
            out.append((key, problem(m), m, cast.fit(human, data)[0]))
    return out
