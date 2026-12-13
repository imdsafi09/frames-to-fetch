"""Lesson 7.1 exercises: point-to-point trajectories with cubic and quintic polynomials.

Fill in every function marked TODO, then run the tests:

    pytest modules/07-trajectory/01-polynomials

Later exercises use earlier ones: 6 uses the peaks from 5, 8 calls 1 and 7, and 9 calls 3.

Conventions
-----------
* A polynomial is a list of coefficients from the constant term up: c = [c0, c1, c2, ...] means
  q(t) = c0 + c1 t + c2 t² + ...  Time t runs from 0 at the start of the segment.
* Rest-to-rest means zero velocity (and, for quintics, zero acceleration) at both ends.
* Δ = q1 − q0 is the move's size; T its duration.
* Units are whatever q is in (rad for joints, m for positions); velocities are per second, etc.
"""

from __future__ import annotations

from math import factorial

import numpy as np


# ==========================================================================
# 1. The cubic
def cubic_coeffs(q0, q1, v0, v1, T):
    """[c0, c1, c2, c3] of the cubic with q(0) = q0, q(T) = q1, q̇(0) = v0, q̇(T) = v1:
        c0 = q0,  c1 = v0,
        c2 = (3 (q1 − q0) − (2 v0 + v1) T) / T²,
        c3 = (−2 (q1 − q0) + (v0 + v1) T) / T³."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 2. The quintic
def quintic_coeffs(q0, q1, v0, v1, a0, a1, T):
    """[c0, ..., c5] of the quintic with position, velocity and acceleration given at both ends:
        c0 = q0,  c1 = v0,  c2 = a0 / 2,
        c3 = (20 Δ − (8 v1 + 12 v0) T − (3 a0 − a1) T²) / (2 T³),
        c4 = (−30 Δ + (14 v1 + 16 v0) T + (3 a0 − 2 a1) T²) / (2 T⁴),
        c5 = (12 Δ − 6 (v1 + v0) T + (a1 − a0) T²) / (2 T⁵),      Δ = q1 − q0."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 3. Evaluating a polynomial and its derivatives
def poly_eval(c, t):
    """(q, q̇, q̈, jerk) of the polynomial c at time(s) t (scalar or array). Differentiate the
    coefficient list: the derivative of Σ c_k t^k is Σ k c_k t^(k−1)."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 4. Any boundary conditions
def poly_coeffs(conditions):
    """Coefficients of the lowest-degree polynomial meeting the given conditions, each a tuple
    (t, k, value) meaning "the k-th derivative at time t equals value". With n conditions the
    polynomial has degree n − 1 and the conditions form an n × n linear system A c = b, with
        A[i, j] = j! / (j − k_i)! · t_i^(j − k_i)   for j ≥ k_i,  else 0."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 5. How fast a rest-to-rest move goes
def rest_to_rest_peaks(kind, delta, T):
    """(peak |q̇|, peak |q̈|, peak |jerk|) of a rest-to-rest cubic or quintic of size delta in T:
        cubic:    1.5 |Δ|/T,   6 |Δ|/T²,           12 |Δ|/T³
        quintic:  1.875 |Δ|/T, (10/√3) |Δ|/T²,     60 |Δ|/T³
    (the quintic's acceleration peaks at s = t/T = ½ ∓ √3/6, its jerk at the ends and middle is
    60, −30, 60 times Δ/T³)."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 6. The shortest move within limits
def min_time(kind, delta, v_max, a_max):
    """The shortest duration T of a rest-to-rest cubic or quintic of size delta that keeps
    |q̇| ≤ v_max and |q̈| ≤ a_max. Each limit gives a bound (peaks from exercise 5):
        velocity:     T ≥ k_v |Δ| / v_max,        acceleration:  T ≥ sqrt(k_a |Δ| / a_max),
    and T is the larger one. delta, v_max and a_max may be arrays (one per joint): then return the
    common T that keeps every joint within its limits, so that all joints start and stop together."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 7. Velocities at via points
def via_velocities(qs, ts):
    """Velocities at each knot of a path through positions qs at times ts, by the usual heuristic:
    zero at the first and last knot; at an interior knot, the average of the slopes of the two
    neighbouring segments if they have the same sign, and zero if the path turns back there
    (the slopes have opposite signs or one is zero)."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 8. A path through via points
def piecewise_cubic(qs, ts, vs=None):
    """A list of cubic coefficient arrays, one per segment [ts[i], ts[i+1]] (each in local time from
    the segment's start), passing through qs with velocities vs at the knots (via_velocities if vs
    is None). Position and velocity are then continuous; acceleration generally isn't."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 9. What a springy payload does at the end of the move
def residual_vibration(c, T, wn, zeta, t_end, dt=1e-3):
    """A payload on a spring (natural frequency wn rad/s, damping ratio zeta) rides on a stage that
    follows the polynomial c for 0 ≤ t ≤ T and then stops. Its deflection y relative to the stage obeys
        ÿ + 2 ζ ωn ẏ + ωn² y = −ẍ_stage(t),       ẍ_stage = q̈ of c for t < T, else 0,
    starting at rest. Integrate with RK4 at step dt to t_end and return the largest |y| for t ≥ T:
    the residual vibration the move leaves behind."""
    # TODO
    raise NotImplementedError
