"""Lesson 7.3 reference solutions: cubic splines and B-splines through waypoints.

Try exercises.py yourself first. These are here so you can check your work.

Conventions
-----------
* Knot times ts are increasing, shape (n+1,). Waypoints qs are shape (n+1,) for one joint, or
  (n+1, d) for d joints (or the x, y of a path): every function works column by column.
* A cubic spline is stored by its knots and its "moments" M = q̈ at the knots, same shape as qs.
  On segment i, with h = t_{i+1} − t_i and s = t − t_i, the acceleration is linear from M_i to M_{i+1}.
"""

from __future__ import annotations

import numpy as np


# ==========================================================================
# Given: the peak velocity and acceleration of a spline (used by exercise 8)
def spline_peaks(ts, qs, M):
    """(peak |q̇|, peak |q̈|) per column of a spline (exercises 2-3), exactly: q̈ is linear on each segment, so its peak is at a
    knot; q̇ is quadratic on each segment, so its peak is at a knot or where q̈ = 0 inside."""
    ts, qs, M = (np.asarray(x, float) for x in (ts, qs, M))
    cand = list(ts)
    for i in range(len(ts) - 1):
        Mi, Mj = (M[i], M[i + 1])
        Mi, Mj = np.atleast_1d(Mi), np.atleast_1d(Mj)
        for a0, a1 in zip(Mi, Mj):
            if a0 * a1 < 0:
                cand.append(ts[i] + (ts[i + 1] - ts[i]) * a0 / (a0 - a1))
    _, qd, _ = spline_eval(ts, qs, M, np.array(cand))
    return np.max(np.abs(qd), axis=0), np.max(np.abs(M), axis=0)


# ==========================================================================
# 1. The tridiagonal solver (Thomas algorithm)
def thomas(a, b, c, d):
    """Solve the tridiagonal system  a_i x_{i-1} + b_i x_i + c_i x_{i+1} = d_i,  i = 0..n−1,
    with a_0 and c_{n−1} ignored. d may be (n,) or (n, k) (several right-hand sides).
    Forward sweep: eliminate the sub-diagonal; back substitution: solve from the end.
    O(n) work, where a general solver needs O(n³)."""
    a, b, c = (np.asarray(x, float) for x in (a, b, c))
    d = np.array(d, float)
    n = len(b)
    cp = np.zeros(n)
    dp = np.zeros_like(d)
    cp[0] = c[0] / b[0] if n > 1 else 0.0
    dp[0] = d[0] / b[0]
    for i in range(1, n):
        m = b[i] - a[i] * cp[i - 1]
        cp[i] = c[i] / m if i < n - 1 else 0.0
        dp[i] = (d[i] - a[i] * dp[i - 1]) / m
    x = np.zeros_like(d)
    x[-1] = dp[-1]
    for i in range(n - 2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i + 1]
    return x


# --------------------------------------------------------------------------
# 2. The spline's moments
def spline_moments(ts, qs, v0=None, v1=None):
    """Knot accelerations M of the C² cubic spline through (ts, qs).
    Continuity of velocity at each interior knot i gives
        h_{i−1} M_{i−1} + 2 (h_{i−1} + h_i) M_i + h_i M_{i+1} = 6 (s_i − s_{i−1}),   s_i = (q_{i+1} − q_i) / h_i.
    End conditions: natural (v0, v1 None):  M_0 = M_n = 0.
    Clamped (velocities v0, v1 given):       2 h_0 M_0 + h_0 M_1 = 6 (s_0 − v0),
                                            h_{n−1} M_{n−1} + 2 h_{n−1} M_n = 6 (v1 − s_{n−1}).
    v0 and v1 are scalars or one per column. Solve with exercise 1."""
    ts = np.asarray(ts, float)
    qs = np.asarray(qs, float)
    h = np.diff(ts)
    s = np.diff(qs, axis=0) / (h[:, None] if qs.ndim > 1 else h)
    n = len(ts)
    a, b, c = np.zeros(n), np.zeros(n), np.zeros(n)
    d = np.zeros_like(qs)
    for i in range(1, n - 1):
        a[i], b[i], c[i] = h[i - 1], 2 * (h[i - 1] + h[i]), h[i]
        d[i] = 6 * (s[i] - s[i - 1])
    if v0 is None:
        b[0], d[0] = 1.0, 0.0
    else:
        b[0], c[0], d[0] = 2 * h[0], h[0], 6 * (s[0] - np.asarray(v0, float))
    if v1 is None:
        b[-1], d[-1] = 1.0, 0.0
    else:
        a[-1], b[-1], d[-1] = h[-1], 2 * h[-1], 6 * (np.asarray(v1, float) - s[-1])
    return thomas(a, b, c, d)


# --------------------------------------------------------------------------
# 3. Evaluating the spline
def spline_eval(ts, qs, M, t):
    """(q, q̇, q̈) at time(s) t. On segment i (t_i ≤ t ≤ t_{i+1}), with u = t_{i+1} − t:
        q   = M_i u³/(6h) + M_{i+1} s³/(6h) + (q_i/h − M_i h/6) u + (q_{i+1}/h − M_{i+1} h/6) s
        q̇   = −M_i u²/(2h) + M_{i+1} s²/(2h) + (q_{i+1} − q_i)/h − (M_{i+1} − M_i) h/6
        q̈   = (M_i u + M_{i+1} s) / h.
    Times outside [t_0, t_n] are clamped to the ends. For one t and one joint return floats;
    otherwise arrays shaped (len(t),) or (len(t), d)."""
    ts, qs, M = (np.asarray(x, float) for x in (ts, qs, M))
    scalar = np.ndim(t) == 0
    t = np.clip(np.atleast_1d(np.asarray(t, float)), ts[0], ts[-1])
    i = np.clip(np.searchsorted(ts, t, side="right") - 1, 0, len(ts) - 2)
    h = ts[i + 1] - ts[i]
    s = t - ts[i]
    u = ts[i + 1] - t
    if qs.ndim > 1:
        h, s, u = h[:, None], s[:, None], u[:, None]
    q0, q1, M0, M1 = qs[i], qs[i + 1], M[i], M[i + 1]
    q = M0 * u**3 / (6 * h) + M1 * s**3 / (6 * h) + (q0 / h - M0 * h / 6) * u + (q1 / h - M1 * h / 6) * s
    qd = -M0 * u**2 / (2 * h) + M1 * s**2 / (2 * h) + (q1 - q0) / h - (M1 - M0) * h / 6
    qdd = (M0 * u + M1 * s) / h
    if scalar and qs.ndim == 1:
        return float(q[0]), float(qd[0]), float(qdd[0])
    if scalar:
        return q[0], qd[0], qdd[0]
    return q, qd, qdd


# --------------------------------------------------------------------------
# 4. Acceleration energy
def acceleration_energy(ts, M):
    """∫ q̈² dt over the whole spline. The acceleration is linear on each segment, so exactly
        Σ_i  h_i (M_i² + M_i M_{i+1} + M_{i+1}²) / 3,
    summed over columns too. Of all C² curves through the waypoints with the same end conditions,
    the cubic spline has the least of it: it is the "smoothest" interpolant."""
    ts, M = np.asarray(ts, float), np.asarray(M, float)
    h = np.diff(ts)
    if M.ndim > 1:
        h = h[:, None]
    return float(np.sum(h * (M[:-1] ** 2 + M[:-1] * M[1:] + M[1:] ** 2) / 3))


# --------------------------------------------------------------------------
# 5. Knot times from the waypoints
def knot_times(points, alpha=0.5, total=1.0):
    """Knot times for a path through points (shape (n+1,) or (n+1, d)): the gaps are
    |p_{i+1} − p_i|^alpha, then scaled so the last time is `total`.
        alpha = 0    uniform (every segment the same time)
        alpha = 0.5  centripetal (no loops or cusps)
        alpha = 1    chord length (time proportional to distance)
    Repeated points (zero distance) would give a zero-length segment: raise ValueError."""
    p = np.asarray(points, float)
    if p.ndim == 1:
        p = p[:, None]
    dist = np.linalg.norm(np.diff(p, axis=0), axis=1)
    if np.any(dist <= 0):
        raise ValueError("repeated waypoint")
    gaps = dist**alpha
    t = np.concatenate([[0.0], np.cumsum(gaps)])
    return total * t / t[-1]


# --------------------------------------------------------------------------
# 6. Uniform cubic B-splines
B_MATRIX = np.array([[1, 4, 1, 0], [-3, 0, 3, 0], [3, -6, 3, 0], [-1, 3, -3, 1]], float) / 6


def bspline_eval(P, u):
    """The uniform cubic B-spline with control points P (m+1 of them, m ≥ 3), at parameter u in
    [0, m − 2]. Segment k = floor(u) (the last segment includes its end) uses P_k .. P_{k+3}, with
    s = u − k:
        B(u) = [1, s, s², s³] · B_MATRIX · [P_k, P_{k+1}, P_{k+2}, P_{k+3}].
    Each point is a weighted average of four control points (weights ≥ 0, summing to 1), so moving
    one control point changes at most four segments: local control.
    Return shape: like one control point for scalar u, with a leading len(u) axis for arrays."""
    P = np.asarray(P, float)
    m = len(P) - 1
    scalar = np.ndim(u) == 0
    u = np.clip(np.atleast_1d(np.asarray(u, float)), 0, m - 2)
    k = np.minimum(np.floor(u).astype(int), m - 3)
    s = u - k
    S = np.stack([np.ones_like(s), s, s**2, s**3], axis=1)
    W = S @ B_MATRIX  # (N, 4) weights
    idx = k[:, None] + np.arange(4)
    if P.ndim == 1:
        out = np.sum(W * P[idx], axis=1)
    else:
        out = np.einsum("nj,njd->nd", W, P[idx])
    return out[0] if scalar else out


# --------------------------------------------------------------------------
# 7. Interpolating with a B-spline
def bspline_interpolate(Q):
    """Control points (n+3 of them) whose uniform cubic B-spline passes through Q_0 .. Q_n at
    u = 0, 1, ..., n. At a knot the B-spline is (P_{i−1} + 4 P_i + P_{i+1}) / 6, so with natural ends
    (zero second derivative: P_{−1} = 2 P_0 − P_1, which forces P_0 = Q_0, and likewise P_n = Q_n):
        P_{i−1} + 4 P_i + P_{i+1} = 6 Q_i,   i = 1 .. n−1,
    a tridiagonal system (exercise 1). Return [P_{−1}, P_0, ..., P_n, P_{n+1}].
    The result is the natural cubic spline with uniform knots: interpolation makes it global again."""
    Q = np.asarray(Q, float)
    n = len(Q) - 1
    a, b, c = np.ones(n + 1), 4 * np.ones(n + 1), np.ones(n + 1)
    d = 6 * Q.copy()
    b[0] = b[-1] = 1.0
    c[0] = a[-1] = 0.0
    d[0], d[-1] = Q[0], Q[-1]
    P = thomas(a, b, c, d)
    return np.concatenate([[2 * P[0] - P[1]], P, [2 * P[-1] - P[-2]]])


# --------------------------------------------------------------------------
# 8. Time-scaling to the limits
def time_scale_factor(ts, qs, M, v_max, a_max):
    """The factor k to multiply every knot time by so the spline just reaches its tightest limit.
    Stretching time by k divides velocities by k and accelerations by k² (the shape is unchanged):
        k = max over columns of  max( peak|q̇| / v_max,  sqrt(peak|q̈| / a_max) ).
    k > 1 means the spline as timed is too fast; k < 1 means it could go faster.
    v_max, a_max: scalars or one per column. Use spline_peaks (given at the top)."""
    pv, pa = spline_peaks(ts, qs, M)
    return float(np.max(np.maximum(pv / np.asarray(v_max, float), np.sqrt(pa / np.asarray(a_max, float)))))


# --------------------------------------------------------------------------
# 9. Planning a joint path
def plan_joint_path(Q, v_max, a_max, alpha=0.5):
    """A rest-to-rest joint trajectory through waypoints Q ((n+1, d)) as fast as the limits allow:
      1. knot times from exercise 5 with this alpha (total 1),
      2. the clamped spline (zero velocity at both ends) through Q (exercise 2),
      3. stretch the times by k from exercise 8 and recompute the spline on them.
    Return (ts, M). The new spline peaks exactly at the tightest limit."""
    Q = np.asarray(Q, float)
    zero = np.zeros(Q.shape[1:]) if Q.ndim > 1 else 0.0
    ts = knot_times(Q, alpha, 1.0)
    M = spline_moments(ts, Q, zero, zero)
    k = time_scale_factor(ts, Q, M, v_max, a_max)
    ts = ts * k
    return ts, spline_moments(ts, Q, zero, zero)
