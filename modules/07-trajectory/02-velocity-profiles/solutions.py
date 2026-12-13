"""Lesson 7.2 reference solutions: trapezoidal and S-curve velocity profiles, and input shaping.

Try exercises.py yourself first. These are here so you can check your work.

Conventions
-----------
* Every profile moves from rest at q = 0 to rest at q = delta (delta may be negative: the profile is
  then mirrored). Limits v_max, a_max, j_max are positive magnitudes.
* Profile functions take a time t (scalar or array) and return values at t; before 0 the axis is at
  rest at 0, after the end at rest at delta.
* An input shaper is a pair (amplitudes, times): impulses that sum to 1, the first at t = 0.
"""

from __future__ import annotations

import numpy as np


# ==========================================================================
# Given: the vibration a motion leaves in a springy payload (Lesson 7.1, exercise 9)
def residual_vibration(acc, t_move, wn, zeta, t_end, dt=1e-3):
    """Largest |y| for t ≥ t_move of  ÿ + 2ζωn ẏ + ωn² y = −acc(t),  from rest; acc(t) is the stage's
    acceleration (a function of a scalar t, zero after the move). RK4 with step dt."""
    def f(t, s):
        return np.array([s[1], -acc(t) - 2 * zeta * wn * s[1] - wn**2 * s[0]])

    s, peak = np.zeros(2), 0.0
    for i in range(int(round(t_end / dt))):
        t = i * dt
        if t >= t_move - 1e-12:
            peak = max(peak, abs(s[0]))
        k1 = f(t, s); k2 = f(t + dt / 2, s + dt / 2 * k1); k3 = f(t + dt / 2, s + dt / 2 * k2); k4 = f(t + dt, s + dt * k3)
        s = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return max(peak, abs(s[0]))


# ==========================================================================
# 1. The trapezoid's phases
def trapezoid_times(delta, v_max, a_max):
    """(t_acc, t_cruise, T, v_peak) of the fastest rest-to-rest move of size |delta| with
    |v| ≤ v_max and |a| ≤ a_max: accelerate at a_max, cruise at v_max, decelerate at a_max.
        t_acc = v_max / a_max,  t_cruise = |Δ| / v_max − t_acc,  T = 2 t_acc + t_cruise.
    If the move is too short to reach v_max (|Δ| < v_max² / a_max) it is a triangle:
        t_acc = sqrt(|Δ| / a_max),  t_cruise = 0,  v_peak = a_max t_acc."""
    d = abs(delta)
    if d < v_max**2 / a_max:
        ta = np.sqrt(d / a_max)
        return ta, 0.0, 2 * ta, a_max * ta
    ta = v_max / a_max
    tc = d / v_max - ta
    return ta, tc, 2 * ta + tc, v_max


# --------------------------------------------------------------------------
# 2. Evaluating the trapezoid
def trapezoid_eval(delta, v_max, a_max, t):
    """(q, q̇, q̈) at time(s) t of the profile from exercise 1, with the sign of delta:
        accelerating (0 ≤ t < t_a):    q = ½ a t²
        cruising (t_a ≤ t < t_a + t_c): q = ½ a t_a² + v (t − t_a)
        decelerating, up to T:          q = Δ − ½ a (T − t)²,   and q = Δ after T."""
    ta, tc, T, vp = trapezoid_times(delta, v_max, a_max)
    a = vp / ta if ta > 0 else 0.0
    sgn = np.sign(delta) if delta != 0 else 1.0
    d = abs(delta)
    t = np.clip(np.asarray(t, float), 0.0, T)
    q = np.where(t < ta, 0.5 * a * t**2,
                 np.where(t < ta + tc, 0.5 * a * ta**2 + vp * (t - ta), d - 0.5 * a * (T - t) ** 2))
    v = np.where(t < ta, a * t, np.where(t < ta + tc, vp, a * (T - t)))
    acc = np.where(t < ta, a, np.where(t < ta + tc, 0.0, -a))
    acc = np.where(t >= T, 0.0, acc)
    return sgn * q, sgn * v, sgn * acc


# --------------------------------------------------------------------------
# 3. A trapezoid that takes a given time
def trapezoid_for_duration(delta, T, a_max):
    """The cruise speed v of a trapezoid with acceleration a_max that moves |delta| in exactly T:
    from |Δ| = v (T − v / a),
        v = (a T − sqrt(a² T² − 4 a |Δ|)) / 2       (the smaller root).
    Raise ValueError if T < 2 sqrt(|Δ| / a), when not even a triangle at a_max is fast enough."""
    d, a = abs(delta), a_max
    disc = a * a * T * T - 4 * a * d
    if disc < -1e-12:
        raise ValueError("move too short for this acceleration")
    return (a * T - np.sqrt(max(disc, 0.0))) / 2


# --------------------------------------------------------------------------
# 4. Synchronising axes
def sync_axes(deltas, v_max, a_max):
    """(T, v, a) to move several axes together, each within its own limits, as fast as possible.
    Every axis follows the same normalised profile s(t) from 0 to 1, scaled by its distance:
    q_i(t) = Δ_i s(t), so all axes accelerate, cruise and decelerate together (a straight line in
    joint space). Axis i's limits then bound s itself: ṡ ≤ v_i / |Δ_i| and s̈ ≤ a_i / |Δ_i|, so
        V = min_i v_max,i / |Δ_i|,   A = min_i a_max,i / |Δ_i|,
    and s is the fastest trapezoid of length 1 within V and A (exercise 1). Return its duration T and
    the arrays v_i = |Δ_i| ṡ_peak (cruise speeds) and a_i = |Δ_i| s̈_peak (accelerations).
    (Copying the slowest axis's own timing is not enough: it can push another axis past its
    acceleration limit when the axes' limits differ.)"""
    deltas = np.abs(np.asarray(deltas, float))
    vm = np.broadcast_to(np.asarray(v_max, float), deltas.shape)
    am = np.broadcast_to(np.asarray(a_max, float), deltas.shape)
    moving = deltas > 0
    V = np.min(vm[moving] / deltas[moving])
    A = np.min(am[moving] / deltas[moving])
    ta, tc, T, sp = trapezoid_times(1.0, V, A)
    return T, deltas * sp, deltas * sp / ta


# --------------------------------------------------------------------------
# 5. The S-curve's phases
def scurve_times(delta, v_max, a_max, j_max):
    """(Tj, Ta, Tv, T, v_peak, a_peak) of the fastest symmetric seven-segment ("S-curve") profile with
    |jerk| ≤ j_max, |a| ≤ a_max, |v| ≤ v_max. Tj is the duration of each jerk phase, Ta the whole
    acceleration phase (jerk up, constant a, jerk down), Tv the cruise; T = 2 Ta + Tv.
      * Reaching v_max: if v_max j_max ≥ a_max², a_max is reached: Tj = a_max/j_max, Ta = Tj + v_max/a_max;
        otherwise Tj = sqrt(v_max/j_max), Ta = 2 Tj.  Then Tv = |Δ| / v_max − Ta.
      * If Tv < 0 the move is too short to cruise: v_max isn't reached. With a_max reached,
        v_peak solves v² + v a²/j − a |Δ| = 0;  if that v is too small to reach a_max (v j < a²),
        then Tj = (|Δ| / (2 j))^(1/3), Ta = 2 Tj, v_peak = j Tj².
    The distance covered while accelerating to v_peak and back is v_peak Ta, so |Δ| = v_peak (Ta + Tv)."""
    d, v, a, j = abs(delta), v_max, a_max, j_max
    if v * j >= a * a:
        Tj, Ta = a / j, a / j + v / a
    else:
        Tj = np.sqrt(v / j)
        Ta = 2 * Tj
    Tv = d / v - Ta
    if Tv >= 0:
        return Tj, Ta, Tv, 2 * Ta + Tv, v, j * Tj
    vp = (-a * a / j + np.sqrt(a**4 / j**2 + 4 * a * d)) / 2
    if vp * j >= a * a:
        Tj, Ta = a / j, a / j + vp / a
        return Tj, Ta, 0.0, 2 * Ta, vp, a
    Tj = (d / (2 * j)) ** (1 / 3)
    return Tj, 2 * Tj, 0.0, 4 * Tj, j * Tj**2, j * Tj


# --------------------------------------------------------------------------
# 6. Evaluating the S-curve
def scurve_eval(delta, v_max, a_max, j_max, t):
    """(q, q̇, q̈, jerk) at time(s) t of the profile from exercise 5. The jerk is piecewise constant over
    seven segments with durations [Tj, Ta − 2Tj, Tj, Tv, Tj, Ta − 2Tj, Tj] and jerks
    [+j, 0, −j, 0, −j, 0, +j] (j = a_peak / Tj); integrate it exactly, segment by segment, from rest.
    Mirror for negative delta. After T the axis rests at delta."""
    Tj, Ta, Tv, T, vp, ap = scurve_times(delta, v_max, a_max, j_max)
    j = ap / Tj
    durs = [Tj, Ta - 2 * Tj, Tj, Tv, Tj, Ta - 2 * Tj, Tj]
    jerks = [j, 0.0, -j, 0.0, -j, 0.0, j]
    # state at the start of each segment
    starts, st, t0 = [], np.zeros(3), 0.0
    for du, jk in zip(durs, jerks):
        starts.append((t0, st.copy(), jk))
        q, v, a = st
        st = np.array([q + v * du + a * du**2 / 2 + jk * du**3 / 6, v + a * du + jk * du**2 / 2, a + jk * du])
        t0 += du
    sgn = np.sign(delta) if delta != 0 else 1.0
    t_arr = np.atleast_1d(np.asarray(t, float))
    out = np.zeros((4, t_arr.size))
    for i, ti in enumerate(t_arr):
        if ti >= T:
            out[:, i] = [abs(delta), 0, 0, 0]
            continue
        ti = max(ti, 0.0)
        k = max(m for m in range(7) if starts[m][0] <= ti + 1e-15)
        ts, (q, v, a), jk = starts[k]
        u = ti - ts
        out[:, i] = [q + v * u + a * u**2 / 2 + jk * u**3 / 6, v + a * u + jk * u**2 / 2, a + jk * u, jk]
    out *= sgn
    if np.ndim(t) == 0:
        return tuple(float(x[0]) for x in out)
    return tuple(out)


# --------------------------------------------------------------------------
# 7. The zero-vibration (ZV) shaper
def zv_shaper(wn, zeta):
    """Two impulses that cancel the vibration of a mode (wn, zeta): with ωd = ωn sqrt(1 − ζ²) and
    K = exp(−ζ π / sqrt(1 − ζ²)),
        amplitudes = [1, K] / (1 + K),   times = [0, π / ωd]  (half a damped period).
    The second impulse's ringing arrives exactly out of phase with the first's and cancels it."""
    wd = wn * np.sqrt(1 - zeta**2)
    K = np.exp(-zeta * np.pi / np.sqrt(1 - zeta**2))
    return np.array([1.0, K]) / (1 + K), np.array([0.0, np.pi / wd])


# --------------------------------------------------------------------------
# 8. The robust ZVD shaper
def zvd_shaper(wn, zeta):
    """Three impulses, the ZV shaper convolved with itself: insensitive to errors in wn.
        amplitudes = [1, 2K, K²] / (1 + K)²,   times = [0, π/ωd, 2π/ωd]."""
    wd = wn * np.sqrt(1 - zeta**2)
    K = np.exp(-zeta * np.pi / np.sqrt(1 - zeta**2))
    return np.array([1.0, 2 * K, K * K]) / (1 + K) ** 2, np.array([0.0, np.pi / wd, 2 * np.pi / wd])


# --------------------------------------------------------------------------
# 9. Shaping a command
def shape(f, shaper):
    """A new function g(t) = Σ A_i f(t − t_i): the command f (any function of time that is 0 before
    t = 0, such as a profile's acceleration or position) convolved with the shaper's impulses.
    Since the impulses sum to 1, a move shaped this way still ends at the same place; it takes
    the shaper's last time longer."""
    amps, times = shaper

    def g(t):
        t = np.asarray(t, float)
        return sum(A * np.where(t - ti >= 0, f(np.maximum(t - ti, 0.0)), 0.0) for A, ti in zip(amps, times))

    return g
