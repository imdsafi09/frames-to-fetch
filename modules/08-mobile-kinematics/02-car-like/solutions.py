"""Lesson 8.2 reference solutions: the car-like robot, Ackermann steering and the bicycle model.

Try exercises.py yourself first. These are here so you can check your work.

Conventions
-----------
* A pose is (x, y, theta): the midpoint of the REAR axle in metres, and the heading in radians
  (0 along +x, counter-clockwise positive). Lesson 8.1's unicycle model describes that point exactly.
* v is the forward speed of the rear-axle midpoint (m/s, negative when reversing). delta is the
  steering angle of the "bicycle" front wheel (rad, positive steers left).
* L is the wheelbase (rear axle to front axle), w the track width (between the two front wheels),
  l_r the distance from the rear axle to the centre of gravity, all in metres.
* Dubins paths are built from three moves at a fixed turning radius rho: L (arc to the left),
  R (arc to the right) and S (straight). Segment lengths are given in units of rho: an arc's length is
  the angle it turns, in radians.
"""

from __future__ import annotations

import numpy as np


def wrap(a):
    """Wrap an angle (or array of angles) to (−π, π]."""
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def mod2pi(a):
    """An angle in [0, 2π)."""
    return float(np.mod(a, 2 * np.pi))


def arc_step(pose, v, omega, dt, eps=1e-9):
    """Lesson 8.1's exact unicycle step: constant (v, omega) for dt is an arc (or a line)."""
    x, y, th = pose
    if abs(omega) < eps:
        return np.array([x + v * dt * np.cos(th), y + v * dt * np.sin(th), float(wrap(th))])
    th2 = th + omega * dt
    R = v / omega
    return np.array([x + R * (np.sin(th2) - np.sin(th)), y - R * (np.cos(th2) - np.cos(th)), float(wrap(th2))])


# ==========================================================================
# 1. The turning radius
def turning_radius(delta, L, eps=1e-12):
    """The signed radius of the circle the rear-axle midpoint follows at steering angle delta:
        R = L / tan(delta)      (positive: turning left).
    The centre lies on the line of the rear axle, because the rear wheels can't slide sideways.
    Straight ahead (|delta| < eps) return inf."""
    t = np.tan(delta)
    if abs(t) < eps:
        return np.inf
    return L / t


# --------------------------------------------------------------------------
# 2. Ackermann steering angles
def ackermann_angles(delta, L, w):
    """The two front-wheel angles (delta_left, delta_right) that make every wheel roll about the same
    centre as the bicycle wheel at angle delta. Each front wheel points perpendicular to the line from
    the centre to it: with R = L / tan(delta),
        tan(delta_left) = L / (R − w/2),   tan(delta_right) = L / (R + w/2).
    Write it without R so straight ahead works too: tan(delta_left) = L t / (L − (w/2) t) with
    t = tan(delta), and the same with +w/2 for the right wheel. The inner wheel steers more."""
    t = np.tan(delta)
    return float(np.arctan2(L * t, L - w / 2 * t)), float(np.arctan2(L * t, L + w / 2 * t))


# --------------------------------------------------------------------------
# 3. The kinematic bicycle model
def bicycle_step(pose, v, delta, L, dt):
    """The rear-axle pose after dt at constant speed v and steering angle delta. The rear-axle midpoint
    moves like a unicycle with turn rate
        omega = v tan(delta) / L,
    so the step is an exact arc: use arc_step. Return a float array (x', y', θ')."""
    return arc_step(pose, v, v * np.tan(delta) / L, dt)


# --------------------------------------------------------------------------
# 4. The model about the centre of gravity
def cg_rates(pose_cg, v, delta, l_r, L):
    """(xdot, ydot, thetadot) of the bicycle model written for the centre of gravity, a distance l_r
    ahead of the rear axle, where v is now the CG's speed. The CG moves at the slip angle
        beta = atan(l_r tan(delta) / L)
    to the heading, so it does NOT move straight ahead:
        xdot = v cos(θ + β),   ydot = v sin(θ + β),   thetadot = v cos(β) tan(delta) / L."""
    th = pose_cg[2]
    beta = np.arctan(l_r * np.tan(delta) / L)
    return v * np.cos(th + beta), v * np.sin(th + beta), v * np.cos(beta) * np.tan(delta) / L


# --------------------------------------------------------------------------
# 5. Steering limits at speed
def max_steer(v, L, delta_max, a_lat_max):
    """The largest steering angle allowed at speed v. Turning at radius R pushes the car sideways with
    lateral acceleration a = v² / R = v² tan(delta) / L, and the kinematic model (and the tyres' grip)
    only hold while that stays below a_lat_max:
        delta ≤ atan(L a_lat_max / v²),
    and never more than the mechanical limit delta_max. At v = 0 return delta_max."""
    if v == 0:
        return delta_max
    return min(delta_max, float(np.arctan(L * a_lat_max / v**2)))


# --------------------------------------------------------------------------
# 6. Driving with a steering rate limit
def run_bicycle(pose0, commands, L, delta_max, rate_max, dt=0.01, delta0=0.0):
    """Drive from pose0 through a list of (v, delta_cmd, duration) commands. The steering can't jump:
    each step of dt, first move delta toward clip(delta_cmd, −delta_max, delta_max) by at most
    rate_max·dt, then take bicycle_step with the new delta. Each command runs round(duration / dt) steps.
    Return (poses, deltas): arrays of shape (N, 3) and (N,), starting with pose0 and delta0."""
    P, D = [np.asarray(pose0, float)], [float(delta0)]
    d = float(delta0)
    for v, dc, T in commands:
        target = float(np.clip(dc, -delta_max, delta_max))
        for _ in range(int(round(T / dt))):
            d += float(np.clip(target - d, -rate_max * dt, rate_max * dt))
            P.append(bicycle_step(P[-1], v, d, L, dt))
            D.append(d)
    return np.array(P), np.array(D)


# --------------------------------------------------------------------------
# 7. Dubins candidate paths
def dubins_candidates(start, goal, rho):
    """All feasible Dubins paths from start to goal with turning radius rho: a dict mapping each word
    ("LSL", "RSR", "LSR", "RSL", "RLR", "LRL") that has a solution to its segment lengths (t, p, q) in
    units of rho. Turns are in radians in [0, 2π); a straight is distance / rho.

    Normalise first: with D the distance between the points and θ the direction from start to goal,
        d = D / rho,   α = mod2pi(θ_start − θ),   β = mod2pi(θ_goal − θ),
    and write sa, ca, sb, cb for the sines and cosines of α and β, and cab = cos(α − β). Every M below
    means mod2pi. A word is feasible when its square root or arccos exists:
      LSL: p² = 2 + d² − 2cab + 2d(sa − sb),  φ = atan2(cb − ca, d + sa − sb),
           (t, p, q) = (M(φ − α), p, M(β − φ))
      RSR: p² = 2 + d² − 2cab + 2d(sb − sa),  φ = atan2(ca − cb, d − sa + sb),
           (t, p, q) = (M(α − φ), p, M(φ − β))
      LSR: p² = −2 + d² + 2cab + 2d(sa + sb), φ = atan2(−ca − cb, d + sa + sb) − atan2(−2, p),
           (t, p, q) = (M(φ − α), p, M(φ − β))
      RSL: p² = −2 + d² + 2cab − 2d(sa + sb), φ = atan2(ca + cb, d − sa − sb) − atan2(2, p),
           (t, p, q) = (M(α − φ), p, M(β − φ))
      RLR: c = (6 − d² + 2cab + 2d(sa − sb)) / 8 (needs |c| ≤ 1),  φ = atan2(ca − cb, d − sa + sb),
           p = M(2π − acos c),  t = M(α − φ + p/2),  q = M(α − β − t + p)
      LRL: c = (6 − d² + 2cab + 2d(sb − sa)) / 8 (needs |c| ≤ 1),  φ = atan2(ca − cb, d + sa − sb),
           p = M(2π − acos c),  t = M(−α − φ + p/2),  q = M(β − α − t + p)
    The README explains where these come from: the tangent lines between the start's and the goal's
    turning circles."""
    dx, dy = goal[0] - start[0], goal[1] - start[1]
    d = np.hypot(dx, dy) / rho
    th = np.arctan2(dy, dx) if d > 0 else 0.0
    a, b = mod2pi(start[2] - th), mod2pi(goal[2] - th)
    sa, ca, sb, cb = np.sin(a), np.cos(a), np.sin(b), np.cos(b)
    cab = np.cos(a - b)
    out = {}
    p2 = 2 + d * d - 2 * cab + 2 * d * (sa - sb)
    if p2 >= 0:
        phi = np.arctan2(cb - ca, d + sa - sb)
        out["LSL"] = (mod2pi(phi - a), float(np.sqrt(p2)), mod2pi(b - phi))
    p2 = 2 + d * d - 2 * cab + 2 * d * (sb - sa)
    if p2 >= 0:
        phi = np.arctan2(ca - cb, d - sa + sb)
        out["RSR"] = (mod2pi(a - phi), float(np.sqrt(p2)), mod2pi(phi - b))
    p2 = -2 + d * d + 2 * cab + 2 * d * (sa + sb)
    if p2 >= 0:
        p = float(np.sqrt(p2))
        phi = np.arctan2(-ca - cb, d + sa + sb) - np.arctan2(-2.0, p)
        out["LSR"] = (mod2pi(phi - a), p, mod2pi(phi - b))
    p2 = -2 + d * d + 2 * cab - 2 * d * (sa + sb)
    if p2 >= 0:
        p = float(np.sqrt(p2))
        phi = np.arctan2(ca + cb, d - sa - sb) - np.arctan2(2.0, p)
        out["RSL"] = (mod2pi(a - phi), p, mod2pi(b - phi))
    c = (6 - d * d + 2 * cab + 2 * d * (sa - sb)) / 8
    if abs(c) <= 1:
        phi = np.arctan2(ca - cb, d - sa + sb)
        p = mod2pi(2 * np.pi - np.arccos(c))
        t = mod2pi(a - phi + p / 2)
        out["RLR"] = (t, p, mod2pi(a - b - t + p))
    c = (6 - d * d + 2 * cab + 2 * d * (sb - sa)) / 8
    if abs(c) <= 1:
        phi = np.arctan2(ca - cb, d + sa - sb)
        p = mod2pi(2 * np.pi - np.arccos(c))
        t = mod2pi(-a - phi + p / 2)
        out["LRL"] = (t, p, mod2pi(b - a - t + p))
    return out


# --------------------------------------------------------------------------
# 8. The shortest Dubins path
def dubins_shortest(start, goal, rho):
    """(length, word, (t, p, q)) of the shortest Dubins path: the candidate (exercise 7) with the least
    t + p + q, its length converted back to metres (× rho)."""
    cands = dubins_candidates(start, goal, rho)
    word = min(cands, key=lambda k: sum(cands[k]))
    return rho * sum(cands[word]), word, cands[word]


# --------------------------------------------------------------------------
# 9. Sampling a Dubins path
def dubins_sample(start, word, segs, rho, step=0.05):
    """Poses along the Dubins path `word` with segment lengths `segs` (units of rho) from start: drive
    each segment with arc_step at unit speed — turn rate +1/rho for L, −1/rho for R, 0 for S — for its
    length in metres (segs[i] · rho), in pieces no longer than `step` metres. Return an (N, 3) array
    starting at start and ending exactly at the end of the last segment."""
    P = [np.asarray(start, float)]
    for ch, s in zip(word, segs):
        om = {"L": 1 / rho, "R": -1 / rho, "S": 0.0}[ch]
        length = s * rho
        n = max(1, int(np.ceil(length / step - 1e-9)))
        for _ in range(n):
            P.append(arc_step(P[-1], 1.0, om, length / n))
    return np.array(P)
