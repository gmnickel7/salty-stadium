"""Idle variants for people: a few natural ways to stand between fights, made from the human idle.

The human pose bank has one idle (clip 0: breathing, 47 frames). The overlay shows a fighter between
fights, and a single loop on every person looks mechanical, so each person gets VARIANTS loops,
picked at random per screen. Each variant keeps the idle's breathing and adds one slow, small motion
on top (world-space rotations at a few joints, an easing curve over a longer loop):

  0 breathe   the idle as it is
  1 weight    the weight moves slowly from one leg to the other: hips sway, shoulders counter-lean
  2 look      the head turns slowly to one side, holds, comes back, then glances the other way
  3 glance    the head dips a little (looking down), comes back up with a slight tilt

All are subtle on purpose (the owner: natural, nothing showy or cheesy). Only the head-to-waist crop
is shown, so the legs are free to slide a little under the hip sway.

These clips exist only in the capture ROM (chars.idle films them); the game's own bank is unchanged.
"""
import numpy as np

from . import motion as MO

PELVIS, TORSO, HEAD = 33, 27, 8
NAMES = ["breathe", "weight", "look", "glance"]
VARIANTS = len(NAMES)


def _rot(axis, deg):
    """World rotation about x (figure's left), y (up) or z (forward)."""
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _ease(t):
    return t * t * (3 - 2 * t)


def keyed(points):
    """Curve through (fraction of the loop, value) points, eased between them; loops if the last
    value equals the first."""
    xs, vs = zip(*points)

    def f(t):
        t = t % 1.0
        for i in range(len(xs) - 1):
            if xs[i] <= t <= xs[i + 1]:
                u = (t - xs[i]) / max(1e-9, xs[i + 1] - xs[i])
                return vs[i] + (vs[i + 1] - vs[i]) * _ease(u)
        return vs[-1]
    return f


def wave(amp, phase=0.0):
    return lambda t: amp * np.sin(2 * np.pi * (t + phase))


def plan(v: int):
    """(loop length as a multiple of the idle loop, {joint: [(axis, curve deg)]}, pelvis shift curves)."""
    if v == 1:      # weight shift: hips go one way, shoulders lean the other, head stays about level
        return 3, {TORSO: [("z", wave(2.4))], HEAD: [("z", wave(-1.6)), ("y", wave(3.0, 0.15))]}, \
            {0: wave(13.0)}
    if v == 2:      # look to one side, hold, back, short glance the other way
        yaw = keyed([(0, 0), (.12, 0), (.30, 14), (.47, 14), (.62, 0), (.72, 0), (.84, -8), (.92, -8), (1, 0)])   # small turns: bigger ones kink the low-poly neck
        return 4, {HEAD: [("y", yaw), ("x", lambda t: 0.12 * abs(yaw(t)))],
                   TORSO: [("y", lambda t: 0.22 * yaw(t))]}, {}
    if v == 3:      # look down a little, come back up with a slight head tilt
        nod = keyed([(0, 0), (.15, 0), (.35, 9), (.55, 9), (.72, 0), (1, 0)])
        tilt = keyed([(0, 0), (.62, 0), (.75, 4), (.9, 4), (1, 0)])
        return 3, {HEAD: [("x", nod), ("z", tilt)], TORSO: [("x", lambda t: 0.25 * nod(t))]}, {}
    return 1, {}, {}


def variant(rig: MO.Rig, idle: MO.Clip, v: int) -> MO.Clip:
    """Variant v of the human idle clip. The result keeps the idle's convention: poses 0..n-2 loop,
    pose n-1 repeats pose 0."""
    reps, joints, shift = plan(v)
    loop = idle.frames - 1
    n = loop * reps
    if v == 0:
        return idle.copy()
    turn = 65536 if idle.kind & MO.WIDE_ROT else MO.TURN
    src = [f % loop for f in range(n)] + [0]
    out = MO.Clip(idle.kind, idle.scale[src].copy(), idle.rot[src].copy(), idle.trans[src].copy())
    idx = {j: rig.index(j) for j in rig.order}
    prev = {}
    for f in range(n + 1):
        t = (f % n) / n
        world = MO.pose(rig, idle, src[f])
        for j, moves in joints.items():
            q = np.eye(3)
            for axis, curve in moves:
                q = _rot(axis, curve(t)) @ q
            p = rig.parent[j]
            pr = world[p][:3, :3] if p is not None else np.eye(3)
            pr = pr / np.linalg.norm(pr, axis=0)                # rotation part only
            i = idx[j]
            loc = MO.euler_matrix(idle.rot[src[f], i], turn)
            e = MO.matrix_euler(pr.T @ q @ pr @ loc, turn)
            if j in prev:                                       # the nearest of the equal angle triples
                alt = np.array([e[0] + turn / 2, turn / 2 - e[1], e[2] + turn / 2])
                e = min((c - np.round((c - prev[j]) / turn) * turn for c in (e, alt)),
                        key=lambda c: np.abs(c - prev[j]).sum())
            prev[j] = e
            out.rot[f, i] = np.rint(e).astype(np.int64) % turn
        for axis, curve in shift.items():
            out.trans[f, idx[PELVIS], axis] += int(round(curve(t)))
    return out


def bank(rig: MO.Rig, clips: list, v: int) -> list:
    """The person's pose bank with variant v as clip 0 and the other clips cut to one frame (the
    capture ROM plays clip 0 only, and the bank must not outgrow its place in the ROM)."""
    first = lambda c: MO.Clip(c.kind, c.scale[:1].copy(), c.rot[:1].copy(), c.trans[:1].copy())
    return [variant(rig, clips[0], v)] + [first(c) for c in clips[1:]]
