"""The human pose bank: the donor's clips re-made for a person.

The donor (Machoke) stands in a wide wrestler crouch with its arms out, and every clip starts
from and returns to that stance. A person stands upright with the arms down, so each clip is
re-made joint by joint:

  stance     the donor's stance pose is replaced by REST, an upright ready pose given as the
             world direction of each bone; the small motion the donor makes around its stance
             (breathing, shifting weight) is kept on top of it
  action     where a limb moves far from the stance (a punch, a kick, a fall) the donor's own
             pose shows through, blended in and out over a few frames; the legs and spine only
             take part of it (ACTION) so the figure stays more upright than the donor
  ground     the hips are raised or lowered so the lowest sole is as high as the donor's was on
             that frame, which keeps the feet on the floor through the blend

Clip order, kinds and frame counts are the donor's, so the battle scripts (which time hits and
effects against these clips) stay in step.
"""
import numpy as np

from . import motion as MO

PELVIS, TORSO, HEAD = 33, 27, 8
LEGS = ((32, 31, 30, 28), (4, 3, 2, 0))          # thigh, shin, foot, toe point (the figure's right, left)
ARMS = ((26, 25, 24, 23), (16, 15, 14, 13))      # collar, upper arm, forearm, hand

# World direction of each bone in the rest pose (x to the figure's left, y up, z forward); the
# right side is given, the left mirrors it. A single number tips the joint back by that many
# degrees instead. Joints not listed keep their bind angle to their parent.
REST = {
    TORSO: 7.0, HEAD: -5.0,
    32: (-0.12, -1.0, 0.13), 31: (-0.04, -1.0, -0.10), 30: (-0.08, -0.38, 0.93),
    25: (0.03, -1.0, -0.08), 24: (-0.03, -1.0, 0.40), 23: (0.04, -1.0, 0.48),
}
SIDES = {4: 32, 3: 31, 2: 30, 15: 25, 14: 24, 13: 23}

# joints moved against the donor's skeleton, in their parent's space (model units; the right side
# is given, the left mirrors z): the collars sit lower and closer in than the donor's
SHIFT = {26: (-24.0, 0.0, 12.0)}
SHIFT_SIDES = {16: 26}

# bone lengths against the donor's (factor on a joint's offset from its parent): the donor has
# short legs under a long body; a person's legs are about half their height. NECK: chest to head
# joint; 1.0 (the donor's) leaves a person's head far above the shoulders
NECK = 0.87
STRETCH = {HEAD: NECK, 31: 1.24, 3: 1.24, 30: 1.3, 2: 1.3, 24: 1.06, 14: 1.06, 23: 1.06, 13: 1.06}

# how far a chain may go towards the donor's pose in an action (0 never, 1 fully)
ACTION = {"spine": 0.75, "head": 0.45, "legs": 0.85, "arm": 1.0}
# clips that take less of the donor's pose: it bends far back with its face to the sky in clip 1
# (also played as it comes out); its punch (clip 2) lifts a knee high before the blow, which
# reads as a kick on a person, and with less of it the figure steps into the punch
CLIP_ACTION = {1: {"spine": 0.5, "head": 0.3}, 2: {"legs": 0.45, "spine": 0.6}}
CHAINS = {"spine": (PELVIS, TORSO), "head": (HEAD,), "legs": LEGS[0][:3] + LEGS[1][:3],
          "arm_r": ARMS[0], "arm_l": ARMS[1]}
NEAR, FAR = 16.0, 50.0      # degrees from the stance where an action starts and is fully shown
SMOOTH = 3.0                # frames the blend is smoothed over
STRIDE = (25.0, 120.0)      # hip travel (model units) that counts as the legs acting
HEEL = 28.0                 # the heel behind the ankle (model units)


def _log(r):
    """Rotation vector of a rotation matrix."""
    c = np.clip((np.trace(r) - 1) / 2, -1, 1)
    a = np.arccos(c)
    if a < 1e-9:
        return np.zeros(3)
    v = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    if np.pi - a < 1e-5:            # half turn: take the axis from the symmetric part
        d = np.sqrt(np.maximum((np.diag(r) + 1) / 2, 0))
        k = int(np.argmax(d))
        ax = (r[:, k] + np.eye(3)[k]) / (2 * d[k])
        return ax / np.linalg.norm(ax) * a
    return v / (2 * np.sin(a)) * a


def _exp(v):
    a = np.linalg.norm(v)
    if a < 1e-12:
        return np.eye(3)
    k = v / a
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * kx + (1 - np.cos(a)) * kx @ kx


def _slerp(a, b, w):
    return a @ _exp(w * _log(a.T @ b))


def _aim(frm, to):
    """The smallest rotation that turns direction frm to direction to."""
    f, t = frm / np.linalg.norm(frm), np.asarray(to, np.float64) / np.linalg.norm(to)
    axis = np.cross(f, t)
    s, c = np.linalg.norm(axis), np.dot(f, t)
    if s < 1e-9:
        return np.eye(3)
    return _exp(axis / s * np.arctan2(s, c))


def rest_rotations(rig: MO.Rig, rest=None) -> dict:
    """joint -> local rotation matrix of the rest pose."""
    rest = REST if rest is None else rest
    bind_local = {j: MO.euler_matrix(r) for j, (t, r, s) in rig.bind.items()}
    bind_world, new_world, out = {}, {}, {}

    def world(j):
        if j not in bind_world:
            p = rig.parent[j]
            bind_world[j] = bind_local[j] if p is None else world(p) @ bind_local[j]
        return bind_world[j]

    def place(j):
        if j in new_world:
            return new_world[j]
        p = rig.parent[j]
        carried = world(j) if p is None else place(p) @ world(p).T @ world(j)
        d = rest.get(j)
        if d is None and j in SIDES and SIDES[j] in rest:
            d = np.array(rest[SIDES[j]]) * (-1, 1, 1)
        if d is None:
            new_world[j] = carried
        elif np.ndim(d) == 0:
            new_world[j] = _exp(np.radians(-d) * np.eye(3)[0]) @ carried
        else:
            new_world[j] = _aim(carried[:, 0], d) @ carried
        out[j] = new_world[j] if p is None else place(p).T @ new_world[j]
        return new_world[j]

    for j in rig.bind:
        place(j)
    return out


def _soles(rig: MO.Rig):
    """Points under each foot, in the foot joint's own space: [(foot joint, point)]."""
    bind = MO.bind_pose(rig)
    out = []
    for thigh, shin, foot, toe in LEGS:
        w = bind[foot]
        ankle, tip = w[:3, 3], bind[toe][:3, 3]
        for p in ((ankle[0], 0.0, ankle[2] - HEEL), (tip[0], 0.0, tip[2])):
            out.append((foot, np.linalg.inv(w) @ np.array([*p, 1.0])))
    return out


def _lowest(world, soles):
    return min((world[j] @ p)[1] for j, p in soles)


def _smooth(w, sigma):
    if sigma <= 0 or len(w) < 2:
        return w
    k = np.exp(-0.5 * (np.arange(-int(3 * sigma), int(3 * sigma) + 1) / sigma) ** 2)
    pad = int(3 * sigma)
    ext = np.concatenate([np.full(pad, w[0]), w, np.full(pad, w[-1])])
    return np.convolve(ext, k / k.sum(), "valid")


def _step(x, lo, hi):
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def humanize(rig: MO.Rig, clip: MO.Clip, stance: np.ndarray, rest: dict, action=None, loop=False) -> MO.Clip:
    """One clip re-made. stance: (joints, 3) clip angles of the donor's stance pose."""
    action = ACTION if action is None else action
    n = clip.frames
    idx = {j: rig.index(j) for j in rig.order}
    r0 = {j: MO.euler_matrix(stance[i]) for j, i in idx.items()}
    rot = {j: [MO.euler_matrix(clip.rot[f, i]) for f in range(n)] for j, i in idx.items()}
    away = {j: np.array([np.degrees(np.linalg.norm(_log(r0[j].T @ r))) for r in rot[j]]) for j in idx}
    hips = clip.trans[:, idx[PELVIS]].astype(np.float64)
    travel = np.linalg.norm((hips - hips[0])[:, (0, 2)], axis=1)
    weight = {}
    for name, joints in CHAINS.items():
        a = _step(np.max([away[j] for j in joints], 0), NEAR, FAR)
        if name == "legs":
            a = np.maximum(a, _step(travel, *STRIDE))
        w = _smooth(a, SMOOTH) * action["arm" if name.startswith("arm") else name]
        if not loop:
            w[0] = 0.0          # every clip leaves the stance exactly
        for j in joints:
            weight[j] = w
    out = clip.copy()
    for j, k in STRETCH.items():
        out.trans[:, idx[j]] = np.rint(out.trans[:, idx[j]] * k).astype(np.int64)
    for j, d in SHIFT.items():
        out.trans[:, idx[j]] += np.rint(d).astype(np.int64)
    for j, k in SHIFT_SIDES.items():
        out.trans[:, idx[j]] += np.rint(np.array(SHIFT[k]) * (1, 1, -1)).astype(np.int64)
    soles = _soles(rig)
    prev = {}
    for f in range(n):
        for j, i in idx.items():
            if j not in rest or j not in weight:
                continue
            small = rest[j] @ r0[j].T @ rot[j][f]        # the donor's motion about its stance, on the rest pose
            m = _slerp(small, rot[j][f], weight[j][f])
            e = MO.matrix_euler(m)
            if j in prev:                               # the nearest of the equal angle triples
                alt = np.array([e[0] + MO.TURN / 2, MO.TURN / 2 - e[1], e[2] + MO.TURN / 2])
                e = min((c - np.round((c - prev[j]) / MO.TURN) * MO.TURN for c in (e, alt)),
                        key=lambda c: np.abs(c - prev[j]).sum())
            prev[j] = e
            out.rot[f, i] = np.rint(e).astype(np.int64) % MO.TURN
        lift = _lowest(MO.pose(rig, clip, f), soles) - _lowest(MO.pose(rig, out, f), soles)
        out.trans[f, idx[PELVIS], 1] += int(round(lift))
    return out


def build(rig: MO.Rig, clips: list) -> list:
    """The donor's clips (clip 0 is its stance loop) -> the person's clips."""
    rest = rest_rotations(rig)
    stance = clips[0].rot[0]
    return [humanize(rig, c, stance, rest, dict(ACTION, **CLIP_ACTION.get(k, {})), loop=(k == 0))
            for k, c in enumerate(clips)]

