"""Lesson 7.1 reference solutions: point-to-point trajectories with cubic and quintic polynomials.

Try exercises.py yourself first. These are here so you can check your work.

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
    d = q1 - q0
    return np.array([q0, v0, (3 * d - (2 * v0 + v1) * T) / T**2, (-2 * d + (v0 + v1) * T) / T**3], float)


# --------------------------------------------------------------------------
# 2. The quintic
def quintic_coeffs(q0, q1, v0, v1, a0, a1, T):
    """[c0, ..., c5] of the quintic with position, velocity and acceleration given at both ends:
        c0 = q0,  c1 = v0,  c2 = a0 / 2,
        c3 = (20 Δ − (8 v1 + 12 v0) T − (3 a0 − a1) T²) / (2 T³),
        c4 = (−30 Δ + (14 v1 + 16 v0) T + (3 a0 − 2 a1) T²) / (2 T⁴),
        c5 = (12 Δ − 6 (v1 + v0) T + (a1 − a0) T²) / (2 T⁵),      Δ = q1 − q0."""
    d = q1 - q0
    return np.array([
        q0, v0, a0 / 2,
        (20 * d - (8 * v1 + 12 * v0) * T - (3 * a0 - a1) * T**2) / (2 * T**3),
        (-30 * d + (14 * v1 + 16 * v0) * T + (3 * a0 - 2 * a1) * T**2) / (2 * T**4),
        (12 * d - 6 * (v1 + v0) * T + (a1 - a0) * T**2) / (2 * T**5),
    ], float)


# --------------------------------------------------------------------------
# 3. Evaluating a polynomial and its derivatives
def poly_eval(c, t):
    """(q, q̇, q̈, jerk) of the polynomial c at time(s) t (scalar or array). Differentiate the
    coefficient list: the derivative of Σ c_k t^k is Σ k c_k t^(k−1)."""
    c = np.asarray(c, float)
    t = np.asarray(t, float)
    out = []
    for _ in range(4):
        out.append(np.polyval(c[::-1], t) if len(c) else np.zeros_like(t))
        c = c[1:] * np.arange(1, len(c))
    return tuple(out)


# --------------------------------------------------------------------------
# 4. Any boundary conditions
def poly_coeffs(conditions):
    """Coefficients of the lowest-degree polynomial meeting the given conditions, each a tuple
    (t, k, value) meaning "the k-th derivative at time t equals value". With n conditions the
    polynomial has degree n − 1 and the conditions form an n × n linear system A c = b, with
        A[i, j] = j! / (j − k_i)! · t_i^(j − k_i)   for j ≥ k_i,  else 0."""
    n = len(conditions)
    A = np.zeros((n, n))
    b = np.zeros(n)
    for i, (t, k, val) in enumerate(conditions):
        for j in range(k, n):
            A[i, j] = factorial(j) / factorial(j - k) * t ** (j - k)
        b[i] = val
    return np.linalg.solve(A, b)


# --------------------------------------------------------------------------
# 5. How fast a rest-to-rest move goes
def rest_to_rest_peaks(kind, delta, T):
    """(peak |q̇|, peak |q̈|, peak |jerk|) of a rest-to-rest cubic or quintic of size delta in T:
        cubic:    1.5 |Δ|/T,   6 |Δ|/T²,           12 |Δ|/T³
        quintic:  1.875 |Δ|/T, (10/√3) |Δ|/T²,     60 |Δ|/T³
    (the quintic's acceleration peaks at s = t/T = ½ ∓ √3/6, its jerk at the ends and middle is
    60, −30, 60 times Δ/T³)."""
    d = abs(delta)
    if kind == "cubic":
        return 1.5 * d / T, 6 * d / T**2, 12 * d / T**3
    if kind == "quintic":
        return 1.875 * d / T, 10 / np.sqrt(3) * d / T**2, 60 * d / T**3
    raise ValueError(kind)


# --------------------------------------------------------------------------
# 6. The shortest move within limits
def min_time(kind, delta, v_max, a_max):
    """The shortest duration T of a rest-to-rest cubic or quintic of size delta that keeps
    |q̇| ≤ v_max and |q̈| ≤ a_max. Each limit gives a bound (peaks from exercise 5):
        velocity:     T ≥ k_v |Δ| / v_max,        acceleration:  T ≥ sqrt(k_a |Δ| / a_max),
    and T is the larger one. delta, v_max and a_max may be arrays (one per joint): then return the
    common T that keeps every joint within its limits, so that all joints start and stop together."""
    kv, ka = {"cubic": (1.5, 6.0), "quintic": (1.875, 10 / np.sqrt(3))}[kind]
    d = np.abs(np.asarray(delta, float))
    T = np.maximum(kv * d / np.asarray(v_max, float), np.sqrt(ka * d / np.asarray(a_max, float)))
    return float(np.max(T))


# --------------------------------------------------------------------------
# 7. Velocities at via points
def via_velocities(qs, ts):
    """Velocities at each knot of a path through positions qs at times ts, by the usual heuristic:
    zero at the first and last knot; at an interior knot, the average of the slopes of the two
    neighbouring segments if they have the same sign, and zero if the path turns back there
    (the slopes have opposite signs or one is zero)."""
    qs, ts = np.asarray(qs, float), np.asarray(ts, float)
    slopes = np.diff(qs) / np.diff(ts)
    v = np.zeros(len(qs))
    for i in range(1, len(qs) - 1):
        a, b = slopes[i - 1], slopes[i]
        v[i] = 0.5 * (a + b) if a * b > 0 else 0.0
    return v


# --------------------------------------------------------------------------
# 8. A path through via points
def piecewise_cubic(qs, ts, vs=None):
    """A list of cubic coefficient arrays, one per segment [ts[i], ts[i+1]] (each in local time from
    the segment's start), passing through qs with velocities vs at the knots (via_velocities if vs
    is None). Position and velocity are then continuous; acceleration generally isn't."""
    qs, ts = np.asarray(qs, float), np.asarray(ts, float)
    vs = via_velocities(qs, ts) if vs is None else np.asarray(vs, float)
    return [cubic_coeffs(qs[i], qs[i + 1], vs[i], vs[i + 1], ts[i + 1] - ts[i]) for i in range(len(qs) - 1)]


# --------------------------------------------------------------------------
# 9. What a springy payload does at the end of the move
def residual_vibration(c, T, wn, zeta, t_end, dt=1e-3):
    """A payload on a spring (natural frequency wn rad/s, damping ratio zeta) rides on a stage that
    follows the polynomial c for 0 ≤ t ≤ T and then stops. Its deflection y relative to the stage obeys
        ÿ + 2 ζ ωn ẏ + ωn² y = −ẍ_stage(t),       ẍ_stage = q̈ of c for t < T, else 0,
    starting at rest. Integrate with RK4 at step dt to t_end and return the largest |y| for t ≥ T:
    the residual vibration the move leaves behind."""
    def acc(t):
        return poly_eval(c, t)[2] if t < T else 0.0

    def f(t, s):
        return np.array([s[1], -acc(t) - 2 * zeta * wn * s[1] - wn**2 * s[0]])

    N = int(round(t_end / dt))
    s = np.zeros(2)
    peak = 0.0
    for i in range(N):
        t = i * dt
        if t >= T - 1e-12:
            peak = max(peak, abs(s[0]))
        k1 = f(t, s)
        k2 = f(t + dt / 2, s + dt / 2 * k1)
        k3 = f(t + dt / 2, s + dt / 2 * k2)
        k4 = f(t + dt, s + dt * k3)
        s = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return max(peak, abs(s[0]))
