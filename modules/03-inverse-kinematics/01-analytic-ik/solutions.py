"""Lesson 3.1 reference solutions: analytic inverse kinematics of 2-link (and 3-link) arms.

Try exercises.py yourself first. These are here so you can check your work.
"""

from __future__ import annotations

import numpy as np

TOL = 1e-9


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


# --------------------------------------------------------------------------
# 1. The law of cosines
def elbow_cosine(x, y, l1, l2):
    """cos θ2 = (x² + y² − l1² − l2²) / (2 l1 l2)."""
    return (x * x + y * y - l1 * l1 - l2 * l2) / (2 * l1 * l2)


# --------------------------------------------------------------------------
# 2. One solution
def ik_2r(x, y, l1, l2, sign=1):
    """(θ1, θ2) with θ2 ≥ 0 if sign = +1, θ2 ≤ 0 if sign = −1; None if (x, y) is out of reach."""
    c2 = elbow_cosine(x, y, l1, l2)
    if c2 > 1 + TOL or c2 < -1 - TOL:
        return None
    c2 = min(1.0, max(-1.0, c2))
    s2 = sign * np.sqrt(1 - c2 * c2)
    theta2 = np.arctan2(s2, c2)
    theta1 = np.arctan2(y, x) - np.arctan2(l2 * s2, l1 + l2 * c2)
    return float(_wrap(theta1)), float(theta2)


# --------------------------------------------------------------------------
# 3. All solutions
def ik_2r_all(x, y, l1, l2):
    """Every solution: [] out of reach, one on the workspace boundary, otherwise two
    (θ2 ≥ 0 first)."""
    a = ik_2r(x, y, l1, l2, +1)
    if a is None:
        return []
    b = ik_2r(x, y, l1, l2, -1)
    if abs(a[1] - b[1]) < 1e-7:
        return [a]
    return [a, b]


# --------------------------------------------------------------------------
# 4. Position and orientation: the planar 3R arm
def ik_3r(x, y, phi, lengths, sign=1):
    """(θ1, θ2, θ3) putting the tip at (x, y) pointing along φ; None if out of reach."""
    l1, l2, l3 = lengths
    wx, wy = x - l3 * np.cos(phi), y - l3 * np.sin(phi)
    s = ik_2r(wx, wy, l1, l2, sign)
    if s is None:
        return None
    t1, t2 = s
    return t1, t2, float(_wrap(phi - t1 - t2))


# --------------------------------------------------------------------------
# 5. The SCARA of Lessons 2.2 and 2.3
def ik_scara(x, y, z, yaw, sign=1, l1=0.35, l2=0.30, h=0.40, tool=0.10):
    """[θ1, θ2, d3, θ4] for the tool at (x, y, z), its x axis at heading `yaw`.
    The tool hangs below a column of height h: z = h − d3 − tool, heading = θ1 + θ2 − θ4."""
    s = ik_2r(x, y, l1, l2, sign)
    if s is None:
        return None
    t1, t2 = s
    return np.array([t1, t2, h - tool - z, _wrap(t1 + t2 - yaw)])


# --------------------------------------------------------------------------
# 6. Picking the right turn
def wrap_to_nearest(angle, ref):
    """The angle equal to `angle` modulo 2π that is closest to `ref`."""
    return angle + 2 * np.pi * np.round((ref - angle) / (2 * np.pi))


# --------------------------------------------------------------------------
# 7. Choosing among solutions
def choose_solution(solutions, q_prev, limits=None):
    """The solution inside the joint limits ((n, 2) array of [low, high], or None) that is
    closest to q_prev, measuring each angle difference the short way round. None if none fits."""
    best, best_d = None, np.inf
    q_prev = np.asarray(q_prev, float)
    for s in solutions:
        s = np.asarray(s, float)
        if limits is not None:
            lim = np.asarray(limits, float)
            if np.any(s < lim[:, 0] - TOL) or np.any(s > lim[:, 1] + TOL):
                continue
        d = np.linalg.norm(_wrap(s - q_prev))
        if d < best_d:
            best, best_d = s, d
    return best


# --------------------------------------------------------------------------
# 8. A straight-line move
def track_line(p0, p1, l1, l2, sign=1, n=100):
    """(n, 2) joint angles putting the tip at n evenly spaced points from p0 to p1, all on
    one branch, with θ1 kept continuous (no 2π jumps). Rows out of reach are NaN."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    out = np.full((n, 2), np.nan)
    for k, s in enumerate(np.linspace(0, 1, n)):
        p = p0 + s * (p1 - p0)
        sol = ik_2r(p[0], p[1], l1, l2, sign)
        if sol is None:
            continue
        t1, t2 = sol
        if k and np.isfinite(out[k - 1, 0]):
            t1 = wrap_to_nearest(t1, out[k - 1, 0])
        out[k] = t1, t2
    return out


# --------------------------------------------------------------------------
# 9. Why the elbow spins near full reach
def radial_elbow_rate(r, rdot, l1, l2):
    """|θ2 rate| when the tip moves straight away from the base at speed rdot, at distance r:
    from r² = l1² + l2² + 2 l1 l2 cos θ2,  |θ2'| = r |r'| / (l1 l2 |sin θ2|)."""
    c2 = (r * r - l1 * l1 - l2 * l2) / (2 * l1 * l2)
    s2 = np.sqrt(max(0.0, 1 - c2 * c2))
    if s2 == 0:
        return np.inf
    return r * abs(rdot) / (l1 * l2 * s2)
