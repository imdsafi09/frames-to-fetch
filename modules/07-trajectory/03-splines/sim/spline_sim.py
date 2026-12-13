"""Lesson 7.3 simulation: cubic splines and B-splines through waypoints.

In four acts:

  1. Lesson 7.1's eight via points again: 7.1's heuristic piecewise cubic against natural and clamped
     cubic splines: acceleration jumps, peaks, and the acceleration energy ∫q̈² dt;
  2. global or local: move one waypoint and see how far the change spreads through an interpolating
     spline, and through a B-spline that uses the waypoints as control points;
  3. a path in the plane through unevenly spaced waypoints with uniform, centripetal and chord-length
     knot times: loops, overshoot and curvature;
  4. a six-joint arm through five waypoints, timed to its velocity and acceleration limits: splines with
     each knot spacing against stopping at every waypoint.

Usage
-----
    python spline_sim.py
    python spline_sim.py --shift 60
    python spline_sim.py --save splines.gif
    python spline_sim.py --headless
"""

from __future__ import annotations

import argparse
import sys

import numpy as np


# ----------------------------------------------------------------------------- splines
def thomas(a, b, c, d):
    n = len(b)
    cp, dp = np.zeros(n), np.array(d, float)
    cp[0] = c[0] / b[0]
    dp[0] = dp[0] / b[0]
    for i in range(1, n):
        m = b[i] - a[i] * cp[i - 1]
        cp[i] = c[i] / m if i < n - 1 else 0.0
        dp[i] = (dp[i] - a[i] * dp[i - 1]) / m
    x = dp.copy()
    for i in range(n - 2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i + 1]
    return x


def moments(ts, qs, v0=None, v1=None):
    ts, qs = np.asarray(ts, float), np.asarray(qs, float)
    h = np.diff(ts)
    s = np.diff(qs, axis=0) / (h[:, None] if qs.ndim > 1 else h)
    n = len(ts)
    a, b, c, d = np.zeros(n), np.ones(n), np.zeros(n), np.zeros_like(qs)
    for i in range(1, n - 1):
        a[i], b[i], c[i], d[i] = h[i - 1], 2 * (h[i - 1] + h[i]), h[i], 6 * (s[i] - s[i - 1])
    if v0 is not None:
        b[0], c[0], d[0] = 2 * h[0], h[0], 6 * (s[0] - v0)
    if v1 is not None:
        a[-1], b[-1], d[-1] = h[-1], 2 * h[-1], 6 * (v1 - s[-1])
    return thomas(a, b, c, d)


def seval(ts, qs, M, t):
    ts, qs, M = (np.asarray(x, float) for x in (ts, qs, M))
    t = np.clip(np.asarray(t, float), ts[0], ts[-1])
    i = np.clip(np.searchsorted(ts, t, side="right") - 1, 0, len(ts) - 2)
    h, s, u = ts[i + 1] - ts[i], t - ts[i], ts[i + 1] - t
    if qs.ndim > 1:
        h, s, u = h[:, None], s[:, None], u[:, None]
    q0, q1, M0, M1 = qs[i], qs[i + 1], M[i], M[i + 1]
    q = M0 * u**3 / (6 * h) + M1 * s**3 / (6 * h) + (q0 / h - M0 * h / 6) * u + (q1 / h - M1 * h / 6) * s
    qd = -M0 * u**2 / (2 * h) + M1 * s**2 / (2 * h) + (q1 - q0) / h - (M1 - M0) * h / 6
    return q, qd, (M0 * u + M1 * s) / h


def energy(ts, M):
    h = np.diff(ts)
    if M.ndim > 1:
        h = h[:, None]
    return float(np.sum(h * (M[:-1] ** 2 + M[:-1] * M[1:] + M[1:] ** 2) / 3))


def knot_times(P, alpha, total=1.0):
    P = np.asarray(P, float)
    P = P[:, None] if P.ndim == 1 else P
    t = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1) ** alpha)])
    return total * t / t[-1]


BM = np.array([[1, 4, 1, 0], [-3, 0, 3, 0], [3, -6, 3, 0], [-1, 3, -3, 1]], float) / 6


def bspline(P, u):
    P = np.asarray(P, float)
    m = len(P) - 1
    u = np.clip(np.asarray(u, float), 0, m - 2)
    k = np.minimum(np.floor(u).astype(int), m - 3)
    s = u - k
    W = np.stack([np.ones_like(s), s, s**2, s**3], axis=1) @ BM
    idx = k[:, None] + np.arange(4)
    return np.sum(W * P[idx], axis=1) if P.ndim == 1 else np.einsum("nj,njd->nd", W, P[idx])


def binterp(Q):
    Q = np.asarray(Q, float)
    n = len(Q) - 1
    a, b, c, d = np.ones(n + 1), 4 * np.ones(n + 1), np.ones(n + 1), 6 * Q.copy()
    b[0] = b[-1] = 1.0
    c[0] = a[-1] = 0.0
    d[0], d[-1] = Q[0], Q[-1]
    P = thomas(a, b, c, d)
    return np.concatenate([[2 * P[0] - P[1]], P, [2 * P[-1] - P[-2]]])


def peaks(ts, qs, M):
    t = np.linspace(ts[0], ts[-1], 20001)
    _, v, a = seval(ts, qs, M, t)
    return np.abs(v).max(axis=0), np.abs(a).max(axis=0)


def time_scaled(Q, vmax, amax, alpha):
    zero = np.zeros(Q.shape[1])
    ts = knot_times(Q, alpha)
    M = moments(ts, Q, zero, zero)
    pv, pa = peaks(ts, Q, M)
    k = np.max(np.maximum(pv / vmax, np.sqrt(pa / amax)))
    ts = ts * k
    return ts, moments(ts, Q, zero, zero)


def segment_usage(ts, Q, vmax, amax):
    """For each segment, the time-scaling factor it alone would need: max(|q̇|/v, sqrt(|q̈|/a))."""
    z = np.zeros(Q.shape[1])
    M = moments(ts, Q, z, z)
    out = []
    for i in range(len(ts) - 1):
        _, v, a = seval(ts, Q, M, np.linspace(ts[i], ts[i + 1], 300))
        out.append(max(np.max(np.abs(v) / vmax), np.sqrt(np.max(np.abs(a) / amax))))
    return np.array(out)


def equalise(Q, vmax, amax, ts, iters=150):
    """Stretch slow-to-use segments and squeeze the others until every segment just reaches a limit."""
    h = np.diff(ts)
    for _ in range(iters):
        h = h * segment_usage(np.concatenate([[0], np.cumsum(h)]), Q, vmax, amax) ** 0.3
    ts = np.concatenate([[0], np.cumsum(h)])
    ts = ts * segment_usage(ts, Q, vmax, amax).max()
    z = np.zeros(Q.shape[1])
    return ts, moments(ts, Q, z, z)


def trap_T(d, v, a):
    d = abs(d)
    return 2 * np.sqrt(d / a) if d < v * v / a else d / v + v / a


def sync_trap_T(D, vmax, amax):
    """Lesson 7.2: one shared unit trapezoid within V = min v/|Δ|, A = min a/|Δ|."""
    D = np.abs(D)
    m = D > 0
    return trap_T(1.0, np.min(vmax[m] / D[m]), np.min(amax[m] / D[m]))


def via_vel(qs, ts):
    s = np.diff(qs) / np.diff(ts)
    v = np.zeros(len(qs))
    for i in range(1, len(qs) - 1):
        v[i] = 0.5 * (s[i - 1] + s[i]) if s[i - 1] * s[i] > 0 else 0.0
    return v


def hermite(ts, qs, vs, t):
    """7.1's piecewise cubic with given knot velocities: (q, q̇, q̈)."""
    i = np.clip(np.searchsorted(ts, t, side="right") - 1, 0, len(ts) - 2)
    h = ts[i + 1] - ts[i]
    s = t - ts[i]
    d = qs[i + 1] - qs[i]
    c2 = (3 * d - (2 * vs[i] + vs[i + 1]) * h) / h**2
    c3 = (-2 * d + (vs[i] + vs[i + 1]) * h) / h**3
    return qs[i] + vs[i] * s + c2 * s**2 + c3 * s**3, vs[i] + 2 * c2 * s + 3 * c3 * s**2, 2 * c2 + 6 * c3 * s


def poly_dist(P, W):
    out = np.full(len(P), np.inf)
    for a, b in zip(W[:-1], W[1:]):
        d = b - a
        t = np.clip(((P - a) @ d) / (d @ d), 0, 1)
        out = np.minimum(out, np.linalg.norm(P - (a + t[:, None] * d), axis=1))
    return out


def self_crossings(C):
    n = 0
    for i in range(len(C) - 1):
        p, r = C[i], C[i + 1] - C[i]
        for j in range(i + 2, len(C) - 1):
            q, s = C[j], C[j + 1] - C[j]
            den = r[0] * s[1] - r[1] * s[0]
            if abs(den) < 1e-15:
                continue
            t = ((q - p)[0] * s[1] - (q - p)[1] * s[0]) / den
            u = ((q - p)[0] * r[1] - (q - p)[1] * r[0]) / den
            n += 0 < t < 1 and 0 < u < 1
    return n


PATH = np.array([[0, 0], [1.0, 0], [1.1, 0.15], [2.2, 1.2], [2.0, 2.5], [0.4, 2.4]])
KINDS = (("uniform", 0.0), ("centripetal", 0.5), ("chord length", 1.0))


# ----------------------------------------------------------------------------- the acts
def run(args):
    default = args.shift == 30.0
    R = np.radians
    print("Lesson 7.3: cubic splines and B-splines through waypoints")

    # 1. through 7.1's via points
    qs = R([0, 40, 100, 70, 120, 110, 60, 90])
    ts = np.arange(8.0)
    t = np.linspace(0, 7, 70001)
    vs = via_vel(qs, ts)
    curves = {"7.1 heuristic piecewise cubic": hermite(ts, qs, vs, t)}
    Mn, Mc = moments(ts, qs), moments(ts, qs, 0.0, 0.0)
    curves["natural spline"] = seval(ts, qs, Mn, t)
    curves["clamped spline (rest to rest)"] = seval(ts, qs, Mc, t)
    print("\n1. through 0°, 40°, 100°, 70°, 120°, 110°, 60°, 90° at t = 0, 1, ..., 7 s")
    print("   trajectory                        peak speed   peak accel    largest jump in q̈   ∫q̈² dt       end velocities")
    act1 = {}
    for name, (q, v, a) in curves.items():
        jumps = [abs(a[np.searchsorted(t, k) - 1] - a[np.searchsorted(t, k) + 1]) for k in ts[1:-1]]
        E = np.trapezoid(a**2, t)
        act1[name] = (np.abs(v).max(), np.abs(a).max(), max(jumps), E, v[0], v[-1])
        print(f"   {name:32s}  {np.degrees(np.abs(v).max()):6.1f}°/s   {np.degrees(np.abs(a).max()):6.1f}°/s²   "
              f"{np.degrees(max(jumps)):8.1f}°/s²       {E:6.3f} rad²/s³   {np.degrees(v[0]):5.1f}, {np.degrees(v[-1]):5.1f} °/s")
    print(f"   exact energy from the moments: natural {energy(ts, Mn):.3f}, clamped {energy(ts, Mc):.3f} rad²/s³")

    # 2. global vs local
    k_move = 4
    qs2 = qs.copy()
    qs2[k_move] += R(args.shift)
    u = np.linspace(0, 7, 7001)
    Mc2 = moments(ts, qs2, 0.0, 0.0)
    dsp = np.abs(seval(ts, qs2, Mc2, u)[0] - seval(ts, qs, Mc, u)[0])
    Pc = np.concatenate([[qs[0], qs[0]], qs, [qs[-1], qs[-1]]])  # control points, ends repeated to reach the end waypoints
    Pc2 = np.concatenate([[qs2[0], qs2[0]], qs2, [qs2[-1], qs2[-1]]])
    ub = np.linspace(0, len(Pc) - 3, 9001)
    db = np.abs(bspline(Pc2, ub) - bspline(Pc, ub))
    seg_s = [np.degrees(dsp[(u >= i) & (u <= i + 1)].max()) for i in range(7)]
    dM = np.abs(moments(ts, qs2) - Mn)  # natural spline: the change in the knot accelerations
    seg_b = [np.degrees(db[(ub >= i) & (ub <= i + 1)].max()) for i in range(len(Pc) - 3)]
    miss = np.degrees(np.abs(bspline(Pc, np.arange(2.0, 8.0)) - qs[1:-1]).max())  # waypoint i sits under u = i + 1
    Pi = binterp(qs)
    same = np.abs(bspline(Pi, u) - seval(ts, qs, Mn, u)[0]).max()
    print(f"\n2. move waypoint {k_move} (t = {k_move} s) by {args.shift:g}°: the largest change on each segment (°)")
    print("   segment                    " + "  ".join(f"{i}–{i + 1}" for i in range(7)))
    print("   clamped spline             " + "  ".join(f"{x:4.1f}" if x >= 0.05 else "  0 " for x in seg_s))
    print(f"   a B-spline with the waypoints as control points ({len(seg_b)} segments, the end points repeated):")
    print("   its segments               " + "  ".join(f"{x:4.1f}" if x >= 1e-9 else "  0 " for x in seg_b))
    ratios = dM[1:k_move] / dM[2:k_move + 1]
    print(f"   past the neighbouring knot, the change in the knot accelerations shrinks by ×{ratios[1]:.3f}, then ×{ratios[0]:.3f} (near the end) per knot;")
    print(f"   on an endless row of equal segments the factor is exactly 2 − √3 = {2 - np.sqrt(3):.3f}")
    print(f"   the B-spline changes only segments near the point, but it misses interior waypoints by up to {miss:.1f}°;")
    print(f"   a B-spline made to interpolate (exercise 7) is the natural spline again (largest difference {same:.1e} rad)")

    # 3. a planar path
    print("\n3. a path in the plane through six waypoints, one pair only 0.18 m apart")
    print("   knot times     path length   off the polyline   self-crossings   peak curvature")
    act3 = {}
    tt = np.linspace(0, 1, 6001)
    for name, al in KINDS:
        tk = knot_times(PATH, al)
        M = moments(tk, PATH)
        P, V, A = seval(tk, PATH, M, tt)
        L = np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1))
        sp = np.linalg.norm(V, axis=1)
        curv = np.abs(V[:, 0] * A[:, 1] - V[:, 1] * A[:, 0]) / np.maximum(sp, 1e-12) ** 3
        cr = self_crossings(P[::5])
        act3[name] = (P, L, poly_dist(P, PATH).max(), cr, curv.max(), tk)
        print(f"   {name:13s}  {L:6.3f} m      {1000 * poly_dist(P, PATH).max():5.0f} mm          {cr}                {curv.max():8.1f} 1/m")

    # 4. a six-joint arm through five waypoints
    Q = R([[0, 0, 0, 0, 0, 0], [40, -30, 20, 90, 10, 0], [50, -20, 30, 100, 20, 10], [120, 10, 80, 30, -40, 90], [100, -45, 80, 170, -30, 200]])
    vmax = R([180, 180, 180, 360, 360, 360])
    amax = R([400, 400, 400, 800, 800, 800])
    stop_T = sum(sync_trap_T(Q[i + 1] - Q[i], vmax, amax) for i in range(len(Q) - 1))
    print("\n4. a six-joint arm through five waypoints, as fast as its limits allow (7.1's limits)")
    print("   trajectory                              duration   binding joint")
    act4 = {}
    for name, al in KINDS:
        tk, M = time_scaled(Q, vmax, amax, al)
        pv, pa = peaks(tk, Q, M)
        r = np.maximum(pv / vmax, pa / amax)
        act4[name] = (tk, M, r)
        print(f"   spline, {name:13s} knot times      {tk[-1]:.3f} s    joint {int(np.argmax(r)) + 1} ({'speed' if pv[np.argmax(r)] / vmax[np.argmax(r)] > pa[np.argmax(r)] / amax[np.argmax(r)] - 1e-9 else 'accel'})")
    te, Me = equalise(Q, vmax, amax, act4["centripetal"][0])
    ue = segment_usage(te, Q, vmax, amax)
    print(f"   spline, each segment's duration tuned    {te[-1]:.3f} s    every segment at a limit ({ue.min():.3f}–{ue.max():.3f})")
    print(f"   stop at every waypoint (7.2's synchronised trapezoids)  {stop_T:.3f} s  (four full stops, steps in acceleration)")
    rng = np.random.default_rng(0)
    wins = np.zeros(3, int)
    for _ in range(100):
        Qr = np.cumsum(rng.normal(size=(6, 3)) * rng.uniform(0.1, 1.5, size=(6, 1)), axis=0)
        wins[np.argmin([time_scaled(Qr, np.ones(3), 2 * np.ones(3), al)[0][-1] for _, al in KINDS])] += 1
    print(f"   over 100 random sets of six waypoints the fastest was: uniform {wins[0]}, centripetal {wins[1]}, chord length {wins[2]} times")

    if args.headless:
        h, n_, c_ = (act1[k] for k in act1)
        assert h[2] > R(50) and n_[2] < R(0.5) and c_[2] < R(0.5)  # the splines' acceleration is continuous
        assert n_[3] < h[3] and np.isclose(n_[3], energy(ts, Mn), rtol=1e-3)
        assert abs(c_[4]) < 1e-9 and abs(c_[5]) < 1e-9 and abs(n_[4]) > 0.1
        assert all(x > 0.01 for x in seg_s)  # every segment of the spline moves
        assert abs(ratios[1] - (2 - np.sqrt(3))) < 0.01
        assert sum(x > 1e-9 for x in seg_b) == 4 and same < 1e-9 and miss > 1.0
        assert act3["uniform"][3] >= 1 and act3["centripetal"][3] == 0 and act3["chord length"][3] == 0
        assert act3["centripetal"][4] < 0.01 * act3["uniform"][4]
        for name in act4:
            assert np.isclose(act4[name][2].max(), 1.0, atol=2e-3)
        assert act4["centripetal"][0][-1] < act4["uniform"][0][-1] and te[-1] < act4["centripetal"][0][-1]
        assert np.allclose(ue, 1, atol=0.01) and te[-1] < 1.02 * stop_T
        if default:
            assert wins[1] > wins[0] and wins[1] > 40
        print("\nheadless checks passed")
        return 0

    animate(dict(te=te, Me=Me, ts=ts, qs=qs, t=t, curves=curves, qs2=qs2, Mc=Mc, Mc2=Mc2, Pc=Pc, Pc2=Pc2, act3=act3, act4=act4, Q=Q, vmax=vmax, amax=amax, stop_T=stop_T, shift=args.shift), args)
    return 0


# ----------------------------------------------------------------------------
def animate(d, args):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    plt.rcParams.update({"font.size": 9})
    fig = plt.figure(figsize=(13.5, 7.4))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.22, left=0.06, right=0.97, top=0.9, bottom=0.08)
    axA, axB, axC, axD = (fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2))
    fig.suptitle("Lesson 7.3: splines through waypoints", fontsize=12, fontweight="bold")
    cols = {"uniform": "#d9822b", "centripetal": "#2a9d6f", "chord length": "#2457d6"}

    # A: planar path with three parameterisations, a dot moving along each
    axA.plot(PATH[:, 0], PATH[:, 1], "o--", color="#9aa2ad", lw=1, ms=6, mfc="white", mec="#1b1f24")
    dots = {}
    for name, (P, L, dev, cr, cm, tk) in d["act3"].items():
        axA.plot(P[:, 0], P[:, 1], color=cols[name], lw=1.6, label=f"{name}{' (loops)' if cr else ''}")
        dots[name], = axA.plot([], [], "o", color=cols[name], ms=7, mec="#1b1f24")
    axA.set_aspect("equal"); axA.grid(alpha=0.3); axA.legend(fontsize=7, loc="upper left")
    axA.set_title("a path through waypoints: knot times change the shape")
    ins = axA.inset_axes([1.12, 0.05, 0.85, 0.85])
    for name, (P, *_r) in d["act3"].items():
        ins.plot(P[:, 0], P[:, 1], color=cols[name], lw=1.4)
    ins.plot(PATH[:, 0], PATH[:, 1], "o--", color="#9aa2ad", lw=1, ms=5, mfc="white", mec="#1b1f24")
    ins.set_xlim(0.85, 1.3); ins.set_ylim(-0.12, 0.3); ins.set_xticks([]); ins.set_yticks([]); ins.set_title("zoom: uniform knot times loop", fontsize=8); ins.set_aspect("equal")

    # B: acceleration through 7.1's via points
    t = d["t"]
    for (name, (q, v, a)), c in zip(d["curves"].items(), ["#d9822b", "#2457d6", "#7a4cc2"]):
        axB.plot(t, np.degrees(a), color=c, lw=1.3, label=name)
    for k in d["ts"]:
        axB.axvline(k, color="#e2e5ea", lw=0.8)
    axB.set_xlabel("time (s)"); axB.set_ylabel("acceleration (°/s²)"); axB.legend(fontsize=7, loc="upper right"); axB.grid(alpha=0.3)
    axB.set_title("7.1's piecewise cubic jumps at every knot; splines don't")
    curB = axB.axvline(0, color="#1b1f24", lw=0.8)

    # C: global vs local
    u = np.linspace(0, 7, 1401)
    axC.plot(u, np.degrees(seval(d["ts"], d["qs"], d["Mc"], u)[0]), color="#2457d6", lw=1, alpha=0.4)
    axC.plot(u, np.degrees(seval(d["ts"], d["qs2"], d["Mc2"], u)[0]), color="#2457d6", lw=1.6, label="interpolating spline (all segments move)")
    ub = np.linspace(0, len(d["Pc"]) - 3, 1401)
    sc = 7 / (len(d["Pc"]) - 3)
    axC.plot(ub * sc, np.degrees(bspline(d["Pc"], ub)), color="#c94f7c", lw=1, alpha=0.4)
    axC.plot(ub * sc, np.degrees(bspline(d["Pc2"], ub)), color="#c94f7c", lw=1.6, label="B-spline (only 4 segments move)")
    axC.plot(d["ts"], np.degrees(d["qs2"]), "ko", ms=4, mfc="white")
    axC.set_xlabel("time (s)"); axC.set_ylabel("q (°)"); axC.legend(fontsize=7, loc="lower right"); axC.grid(alpha=0.3)
    axC.set_title(f"waypoint 4 moved by {d['shift']:g}° (faint: before)")

    # D: joint velocities of the time-scaled path
    tk, M = d["te"], d["Me"]
    td = np.linspace(0, tk[-1], 800)
    _, _, Acc = seval(tk, d["Q"], M, td)
    for j in range(6):
        axD.plot(td, Acc[:, j] / d["amax"][j], lw=1.2, label=f"joint {j + 1}")
    for k in tk:
        axD.axvline(k, color="#e2e5ea", lw=0.8)
    axD.axhline(1, color="#d1242f", lw=0.8, ls="--"); axD.axhline(-1, color="#d1242f", lw=0.8, ls="--")
    axD.set_xlabel("time (s)"); axD.set_ylabel("acceleration / limit"); axD.legend(fontsize=7, ncol=3, loc="lower left"); axD.grid(alpha=0.3)
    axD.set_title(f"six joints, segment durations tuned: {tk[-1]:.2f} s (stopping at each: {d['stop_T']:.2f} s)")
    curD = axD.axvline(0, color="#1b1f24", lw=0.8)

    N = 160

    def update(i):
        f = i / (N - 1)
        for name, (P, *_rest) in d["act3"].items():
            k = int(f * (len(P) - 1))
            dots[name].set_data([P[k, 0]], [P[k, 1]])
        curB.set_xdata([7 * f, 7 * f]); curD.set_xdata([tk[-1] * f, tk[-1] * f])
        return []

    anim = FuncAnimation(fig, update, frames=N, interval=40, blit=False, repeat=not args.save)
    if args.save:
        print(f"saving {args.save} ...")
        anim.save(args.save, writer=PillowWriter(fps=25))
        print("done")
    else:
        plt.show()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shift", type=float, default=30.0, help="how far to move waypoint 4 in act 2 (degrees)")
    p.add_argument("--save", metavar="FILE.gif")
    p.add_argument("--headless", action="store_true")
    return run(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
