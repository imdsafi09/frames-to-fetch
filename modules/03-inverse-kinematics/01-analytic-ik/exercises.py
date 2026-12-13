"""Lesson 3.1 exercises: analytic inverse kinematics.

Implement each function, then run:

    pytest modules/03-inverse-kinematics/01-analytic-ik

Conventions (the same as the lesson, and as Lesson 2.2):
  * The 2R arm: shoulder at the origin, links l1 and l2, RELATIVE joint angles, tip at
        x = l1 cos θ1 + l2 cos(θ1 + θ2),   y = l1 sin θ1 + l2 sin(θ1 + θ2).
  * The two solutions are told apart by the sign of θ2: sign = +1 means θ2 ≥ 0, sign = −1
    means θ2 ≤ 0. (For an arm reaching to the right, θ2 > 0 puts the elbow BELOW the line
    from shoulder to tip, "elbow down"; θ2 < 0 is "elbow up".)
  * Angles in radians. Wrap θ1 (and θ3, θ4) into (−π, π] unless told otherwise.
  * Use atan2, never atan or acos alone.

Use only NumPy.
"""

from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------
# 1. The law of cosines
def elbow_cosine(x, y, l1, l2):
    """cos θ2 = (x² + y² − l1² − l2²) / (2 l1 l2). (Outside [−1, 1] means out of reach.)"""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 2. One solution
def ik_2r(x, y, l1, l2, sign=1):
    """(θ1, θ2) putting the tip at (x, y), on the branch given by sign; None if out of reach.
    Treat cos θ2 within 1e-9 of ±1 as reachable (clip it): points exactly on the boundary
    must not be lost to rounding.
        θ2 = atan2(sign·√(1 − c2²), c2)
        θ1 = atan2(y, x) − atan2(l2 sin θ2, l1 + l2 cos θ2)"""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 3. All solutions
def ik_2r_all(x, y, l1, l2):
    """A list of every solution (θ1, θ2): empty if out of reach, ONE on the workspace boundary
    (where both branches coincide: treat θ2 values within 1e-7 as the same), otherwise TWO,
    the θ2 ≥ 0 one first."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 4. Position and orientation: the planar 3R arm
def ik_3r(x, y, phi, lengths, sign=1):
    """(θ1, θ2, θ3) for a 3R arm (lengths l1, l2, l3) with the tip at (x, y) and the last link
    pointing along φ (= θ1 + θ2 + θ3); None if out of reach.
    Hint: the wrist (joint 3) must be at (x, y) − l3 (cos φ, sin φ)."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 5. The SCARA of Lessons 2.2 and 2.3
def ik_scara(x, y, z, yaw, sign=1, l1=0.35, l2=0.30, h=0.40, tool=0.10):
    """np.array([θ1, θ2, d3, θ4]) for the SCARA of Lesson 2.3 (DH rows (q1, 0.40, 0.35, 0),
    (q2, 0, 0.30, 180°), (0, q3, 0, 0), (q4, 0.10, 0, 0)), with the tool at (x, y, z) and its
    x axis at heading `yaw`. From Lesson 2.3: the tool's z is h − d3 − tool, and its heading
    is θ1 + θ2 − θ4 (joint 4 turns about a DOWNWARD axis). None if out of reach."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 6. Picking the right turn
def wrap_to_nearest(angle, ref):
    """The angle equal to `angle` plus a whole number of turns (2π) that is closest to `ref`.
    Example: wrap_to_nearest(−3.1, 3.1) ≈ 3.18."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 7. Choosing among solutions
def choose_solution(solutions, q_prev, limits=None):
    """From a list of joint vectors, return (as an array) the one closest to q_prev, ignoring
    any outside the joint limits. limits is an (n, 2) array of [low, high] (or None: no limits).
    Measure each joint's difference the short way round the circle (wrap it into (−π, π])
    before taking the Euclidean norm. Return None if no solution is within the limits."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 8. A straight-line move
def track_line(p0, p1, l1, l2, sign=1, n=100):
    """(n, 2) array of joint angles that put the tip at n evenly spaced points from p0 to p1
    (both ends included), all on one branch (sign). Keep θ1 continuous: after the first row,
    replace each θ1 by wrap_to_nearest(θ1, previous θ1). Rows that are out of reach are NaN."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 9. Why the elbow spins near full reach
def radial_elbow_rate(r, rdot, l1, l2):
    """The elbow's speed |dθ2/dt| when the tip is at distance r from the shoulder and moving
    straight away from it at speed rdot. Differentiate r² = l1² + l2² + 2 l1 l2 cos θ2:
        |dθ2/dt| = r |rdot| / (l1 l2 |sin θ2|).
    Return np.inf where sin θ2 = 0."""
    raise NotImplementedError
