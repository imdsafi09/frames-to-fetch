"""Lesson 7.1 simulation: point-to-point trajectories with cubic and quintic polynomials.

In six acts:

  1. a 90° joint move in T seconds as a cubic and as a quintic: peak velocity, acceleration and jerk,
     from the formulas and from sampling;
  2. a six-joint arm moving within each joint's speed and acceleration limits: the slowest joint sets
     the time, and every joint is stretched to finish with it;
  3. a path through eight via points: piecewise cubics with heuristic velocities against stopping at
     every point, and one degree-9 polynomial through all of them;
  4. joint space or task space: the two-link arm's hand from A to B by a joint-space quintic and by a
     straight line with quintic timing, and what the line costs near full reach;
  5. a springy payload: the vibration a move leaves behind, for cubics and quintics of every duration.

Usage
-----
    python trajectory_sim.py
    python trajectory_sim.py --T 0.6
    python trajectory_sim.py --fn 2
    python trajectory_sim.py --save trajectory.gif
    python trajectory_sim.py --headless
"""

from __future__ import annotations

import argparse
import sys
from math import factorial

import numpy as np


# ----------------------------------------------------------------------------- polynomials
def cubic(q0, q1, v0, v1, T):
    d = q1 - q0
    return np.array([q0, v0, (3 * d - (2 * v0 + v1) * T) / T**2, (-2 * d + (v0 + v1) * T) / T**3], float)


def quintic(q0, q1, T, v0=0.0, v1=0.0, a0=0.0, a1=0.0):
    d = q1 - q0
    return np.array([q0, v0, a0 / 2, (20 * d - (8 * v1 + 12 * v0) * T - (3 * a0 - a1) * T**2) / (2 * T**3),
                     (-30 * d + (14 * v1 + 16 * v0) * T + (3 * a0 - 2 * a1) * T**2) / (2 * T**4),
                     (12 * d - 6 * (v1 + v0) * T + (a1 - a0) * T**2) / (2 * T**5)], float)


def deriv(c, k):
    c = np.asarray(c, float)
    for _ in range(k):
        c = c[1:] * np.arange(1, len(c))
    return c


def ev(c, t, k=0):
    return np.polyval(deriv(c, k)[::-1], t)


def poly_through(conds):
    n = len(conds)
    A, b = np.zeros((n, n)), np.zeros(n)
    for i, (t, k, v) in enumerate(conds):
        for j in range(k, n):
            A[i, j] = factorial(j) / factorial(j - k) * t ** (j - k)
        b[i] = v
    return np.linalg.solve(A, b)


def via_velocities(qs, ts):
    s = np.diff(qs) / np.diff(ts)
    v = np.zeros(len(qs))
    for i in range(1, len(qs) - 1):
        v[i] = 0.5 * (s[i - 1] + s[i]) if s[i - 1] * s[i] > 0 else 0.0
    return v


def sample_pieces(segs, ts, t):
    """Evaluate a list of local-time polynomials (one per knot interval) at times t, derivative k."""
    def at(k):
        out = np.empty_like(t)
        for i, ti in enumerate(t):
            j = min(np.searchsorted(ts, ti, side="right") - 1, len(segs) - 1)
            out[i] = ev(segs[j], ti - ts[j], k)
        return out
    return at


def residual(c, T, wn, zeta, t_end, dt=1e-3):
    def f(t, s):
        a = ev(c, t, 2) if t < T else 0.0
        return np.array([s[1], -a - 2 * zeta * wn * s[1] - wn**2 * s[0]])
    s, peak, ys, ts = np.zeros(2), 0.0, [], []
    for i in range(int(round(t_end / dt))):
        t = i * dt
        if t >= T - 1e-12:
            peak = max(peak, abs(s[0]))
        ys.append(s[0]); ts.append(t)
        k1 = f(t, s); k2 = f(t + dt / 2, s + dt / 2 * k1); k3 = f(t + dt / 2, s + dt / 2 * k2); k4 = f(t + dt, s + dt * k3)
        s = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return peak, np.array(ts), np.array(ys)


# ----------------------------------------------------------------------------- the 2R arm (Lesson 6.3's)
L1, L2 = 0.4, 0.3


def fk(q):
    return np.array([L1 * np.cos(q[0]) + L2 * np.cos(q[0] + q[1]), L1 * np.sin(q[0]) + L2 * np.sin(q[0] + q[1])])


def ik(x):
    c2 = np.clip((x[0] ** 2 + x[1] ** 2 - L1**2 - L2**2) / (2 * L1 * L2), -1, 1)
    q2 = np.arccos(c2)
    return np.array([np.arctan2(x[1], x[0]) - np.arctan2(L2 * np.sin(q2), L1 + L2 * np.cos(q2)), q2])


def line_dev(P, a, b):
    d = (b - a) / np.linalg.norm(b - a)
    return np.abs((P - a) @ np.array([-d[1], d[0]])).max()


# ----------------------------------------------------------------------------- the acts
def run(args):
    default = args.T == 1.0 and args.fn == 5.0
    T, D = args.T, np.radians(90)
    print("Lesson 7.1: point-to-point trajectories with cubic and quintic polynomials")

    # 1. cubic vs quintic
    cc, cq = cubic(0, D, 0, 0, T), quintic(0, D, T)
    t = np.linspace(0, T, 20001)
    formula = {"cubic": (1.5, 6.0, 12.0), "quintic": (1.875, 10 / np.sqrt(3), 60.0)}
    print(f"\n1. a 90° move in {T:g} s, rest to rest (deg/s, deg/s², deg/s³)")
    print("   profile   peak velocity      peak acceleration      peak jerk          acceleration at the ends")
    peaks = {}
    for name, c in (("cubic", cc), ("quintic", cq)):
        p = [np.degrees(np.abs(ev(c, t, k)).max()) for k in (1, 2, 3)]
        f = [k * 90 / T**n for k, n in zip(formula[name], (1, 2, 3))]
        peaks[name] = (p, f)
        print(f"   {name:8s}  {p[0]:7.1f} ({f[0]:6.1f})   {p[1]:8.1f} ({f[1]:7.1f})      {p[2]:8.0f} ({f[2]:6.0f})     "
              f"{np.degrees(ev(c, 0, 2)):7.1f} → {np.degrees(ev(c, T, 2)):7.1f}")
    print("   (in brackets: the formulas k·Δ/T, k·Δ/T², k·Δ/T³; the cubic jumps from 0 to its peak acceleration at the start)")

    # 2. six joints within limits
    deltas = np.radians([120, -45, 80, 170, -30, 200])
    vmax = np.radians([180, 180, 180, 360, 360, 360])
    amax = np.radians([400, 400, 400, 800, 800, 800])
    Tv = 1.875 * np.abs(deltas) / vmax
    Ta = np.sqrt(10 / np.sqrt(3) * np.abs(deltas) / amax)
    Tj = np.maximum(Tv, Ta)
    Tsync = Tj.max()
    print("\n2. a six-joint move with quintics, each joint within its own speed and acceleration limits")
    print("   joint   move     v_max     a_max      its own T   limited by    at the common T: peak v, peak a (% of limits)")
    sync = []
    for i in range(6):
        pv, pa = 1.875 * abs(deltas[i]) / Tsync, 10 / np.sqrt(3) * abs(deltas[i]) / Tsync**2
        sync.append((pv / vmax[i], pa / amax[i]))
        print(f"   {i + 1}      {np.degrees(deltas[i]):5.0f}°   {np.degrees(vmax[i]):4.0f}°/s   {np.degrees(amax[i]):4.0f}°/s²   "
              f"{Tj[i]:.3f} s     {'speed' if Tv[i] > Ta[i] else 'accel':8s}      {100 * pv / vmax[i]:5.1f} %, {100 * pa / amax[i]:5.1f} %")
    print(f"   common duration {Tsync:.3f} s, set by joint {int(np.argmax(Tj)) + 1}")

    # 3. via points
    qs = np.radians([0, 40, 100, 70, 120, 110, 60, 90])
    ts = np.arange(8.0)
    n = len(qs) - 1
    vs = via_velocities(qs, ts)
    segs_c = [cubic(qs[i], qs[i + 1], vs[i], vs[i + 1], ts[i + 1] - ts[i]) for i in range(n)]
    segs_s = [quintic(qs[i], qs[i + 1], ts[i + 1] - ts[i]) for i in range(n)]
    big = poly_through([(ti, 0, qi) for ti, qi in zip(ts, qs)] + [(0, 1, 0), (ts[-1], 1, 0)])
    tt = np.linspace(0, ts[-1], 7001)
    via = {}
    for name, f in (("piecewise cubic, heuristic velocities", sample_pieces(segs_c, ts, tt)),
                    ("stop at every point (quintics)", sample_pieces(segs_s, ts, tt))):
        via[name] = (f(0), f(1), f(2))
    via["one degree-9 polynomial"] = (ev(big, tt), ev(big, tt, 1), ev(big, tt, 2))
    print("\n3. through 0°, 40°, 100°, 70°, 120°, 110°, 60°, 90° at t = 0, 1, ..., 7 s (the knots span 0° to 120°)")
    print(f"   heuristic knot velocities: {', '.join(f'{np.degrees(v):.0f}' for v in vs)} °/s")
    print("   trajectory                               peak speed   peak accel    range of q (overshoot past 0–120°)")
    for name, (q, v, a) in via.items():
        print(f"   {name:40s} {np.degrees(np.abs(v).max()):6.1f}°/s   {np.degrees(np.abs(a).max()):6.1f}°/s²   "
              f"{np.degrees(q.min()):6.1f}° to {np.degrees(q.max()):6.1f}°")
    jumps = [abs(ev(segs_c[i], 1.0, 2) - ev(segs_c[i + 1], 0, 2)) for i in range(n - 1)]
    print(f"   the piecewise cubic's acceleration jumps at the knots by {', '.join(f'{np.degrees(j):.0f}' for j in jumps)} °/s²")

    # 4. joint vs task space
    print("\n4. the two-link arm's hand from A to B in 1 s: a joint-space quintic, or a straight line with quintic timing")
    print("   move                         hand path off the line    peak joint speeds (°/s)")
    space = {}
    for label, A, B in (("A (0.2, 0.3) → B (0.55, −0.1)", np.array([0.2, 0.3]), np.array([0.55, -0.1])),
                        ("A (−0.3, 0.12) → B (0.3, 0.12)", np.array([-0.3, 0.12]), np.array([0.3, 0.12]))):
        qa, qb = ik(A), ik(B)
        tt = np.linspace(0, 1, 2001)
        s = ev(quintic(0, 1, 1.0), tt)
        Qj = qa + s[:, None] * (qb - qa)
        Pj = np.array([fk(q) for q in Qj])
        Qc = np.array([ik(A + si * (B - A)) for si in s])
        dQc = np.gradient(Qc, tt, axis=0)
        dQj = np.gradient(Qj, tt, axis=0)
        space[label] = (A, B, Pj, Qj, Qc)
        print(f"   {label}   joint quintic {1000 * line_dev(Pj, A, B):6.1f} mm      joint: ({np.degrees(np.abs(dQj).max(0))[0]:5.0f}, {np.degrees(np.abs(dQj).max(0))[1]:5.0f})"
              f"   line: ({np.degrees(np.abs(dQc).max(0))[0]:5.0f}, {np.degrees(np.abs(dQc).max(0))[1]:5.0f})")

    # 5. residual vibration
    wn, z, d = 2 * np.pi * args.fn, 0.02, 0.2
    period = 1 / args.fn
    print(f"\n5. a {d:g} m move carrying a payload on a spring ({args.fn:g} Hz, ζ = {z}): the vibration left after the move")
    print("   T (s)    T/period   cubic        quintic")
    Ts = [0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.5]
    vib = {}
    for Tm in sorted(set(Ts + [T])):
        rc = residual(cubic(0, d, 0, 0, Tm), Tm, wn, z, Tm + 1.0)[0]
        rq = residual(quintic(0, d, Tm), Tm, wn, z, Tm + 1.0)[0]
        vib[Tm] = (rc, rq)
        print(f"   {Tm:4.2f}     {Tm / period:5.2f}     {1000 * rc:7.3f} mm   {1000 * rq:7.3f} mm")
    sweepT = np.linspace(0.1, 1.5, 141)
    sweep = np.array([[residual(cubic(0, d, 0, 0, x), x, wn, z, x + 0.6, dt=2e-3)[0], residual(quintic(0, d, x), x, wn, z, x + 0.6, dt=2e-3)[0]] for x in sweepT])

    if args.headless:
        for name, (p, f) in peaks.items():
            assert np.allclose(p, f, rtol=1e-3), (name, p, f)
        assert np.isclose(np.degrees(ev(cc, 0, 2)), 6 * 90 / T**2) and abs(ev(cq, 0, 2)) < 1e-12
        assert all(v <= 1 + 1e-9 and a <= 1 + 1e-9 for v, a in sync) and np.isclose(max(max(v, a) for v, a in sync), 1)
        qc, vc, ac = via["piecewise cubic, heuristic velocities"]
        assert np.all(np.abs(np.diff(vc)) < np.radians(1))  # continuous velocity
        assert np.abs(via["stop at every point (quintics)"][1]).max() > np.abs(vc).max()
        qb_ = via["one degree-9 polynomial"][0]
        assert qb_.max() > qc.max() + np.radians(5) or qb_.min() < qc.min() - np.radians(5)  # overshoot
        labels = list(space)
        A, B, Pj, _, Qc = space[labels[0]]
        assert line_dev(Pj, A, B) > 0.02
        _, _, _, Qj2, Qc2 = space[labels[1]]  # the line skims the inner edge of the workspace
        assert np.abs(np.gradient(Qc2, axis=0)).max() > 2 * np.abs(np.gradient(Qj2, axis=0)).max()
        slow = sweepT >= 3 * period  # moves at least three payload periods long: compare the envelopes
        if slow.sum() > 5:
            assert sweep[slow, 1].max() < 0.5 * sweep[slow, 0].max()
        if default:
            assert np.isclose(vib[1.0][0], 1.863e-3, rtol=0.02) and np.isclose(vib[1.0][1], 2.0e-4, rtol=0.03)
            assert np.isclose(Tsync, Tj[0]) and vib[1.0][0] > 5 * vib[1.0][1]
        print("\nheadless checks passed")
        return 0

    animate(dict(T=T, cc=cc, cq=cq, sweepT=sweepT, sweep=sweep, space=space, wn=wn, z=z, fn=args.fn), args)
    return 0


# ----------------------------------------------------------------------------
def animate(d, args):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    plt.rcParams.update({"font.size": 9})
    fig = plt.figure(figsize=(13.5, 7.4))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.22, left=0.06, right=0.97, top=0.9, bottom=0.08)
    axA, axB, axC, axD = (fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2))
    T = d["T"]
    fig.suptitle(f"Lesson 7.1: cubic and quintic trajectories ({T:g} s moves, payload {d['fn']:g} Hz)", fontsize=12, fontweight="bold")

    # A: the stage carrying springy payloads (0.2 m move), deflection exaggerated 20×
    tend = T + 1.0
    sims = {}
    for name, c in (("cubic", cubic(0, 0.2, 0, 0, T)), ("quintic", quintic(0, 0.2, T))):
        _, ts, ys = residual(c, T, d["wn"], d["z"], tend)
        sims[name] = (c, ts, ys)
    axA.set_xlim(-0.05, 0.3); axA.set_ylim(-0.1, 0.5); axA.set_aspect("equal"); axA.grid(alpha=0.3)
    axA.set_title("a payload on a spring, carried 0.2 m (deflection × 20)")
    rows = {"cubic": 0.3, "quintic": 0.05}
    cols = {"cubic": "#d9822b", "quintic": "#2457d6"}
    art = {}
    for n, y0 in rows.items():
        axA.plot([-0.05, 0.3], [y0 - 0.01, y0 - 0.01], color="#8a7a62", lw=1)
        stage, = axA.plot([], [], "s", ms=14, color=cols[n])
        spring, = axA.plot([], [], "-", color="#4a525c", lw=1.2)
        mass, = axA.plot([], [], "o", ms=10, color=cols[n], mec="#1b1f24")
        axA.text(-0.04, y0 + 0.13, n, color=cols[n], fontweight="bold")
        art[n] = (stage, spring, mass, y0)
    tlabel = axA.text(0.18, 0.45, "", fontsize=9)

    # B: velocity and acceleration, normalised
    t = np.linspace(0, T, 400)
    for n, c in (("cubic", d["cc"]), ("quintic", d["cq"])):
        axB.plot(t, ev(c, t, 1) / np.abs(ev(c, t, 1)).max(), color=cols[n], lw=1.5, label=f"{n}: velocity")
        axB.plot(t, ev(c, t, 2) / np.abs(ev(d["cq"], t, 2)).max(), color=cols[n], lw=1.2, ls="--", label=f"{n}: acceleration")
    axB.axhline(0, color="#9aa2ad", lw=0.8); axB.set_xlabel("time (s)"); axB.set_ylabel("scaled"); axB.legend(fontsize=7, loc="lower left")
    axB.set_title("the cubic's acceleration jumps at the ends; the quintic's starts at zero"); axB.grid(alpha=0.3)

    # C: residual vs T
    axC.semilogy(d["sweepT"], 1000 * np.maximum(d["sweep"][:, 0], 1e-6), color=cols["cubic"], lw=1.4, label="cubic")
    axC.semilogy(d["sweepT"], 1000 * np.maximum(d["sweep"][:, 1], 1e-6), color=cols["quintic"], lw=1.4, label="quintic")
    axC.set_xlabel("move duration T (s)"); axC.set_ylabel("residual vibration (mm)"); axC.legend(fontsize=7)
    axC.set_title("vibration left behind: ~1/T² for cubics, ~1/T³ for quintics"); axC.grid(alpha=0.3, which="both")

    # D: joint vs task space
    lab = list(d["space"])[0]
    A, B, Pj, Qj, Qc = d["space"][lab]
    axD.set_aspect("equal"); axD.set_xlim(-0.1, 0.75); axD.set_ylim(-0.3, 0.45); axD.grid(alpha=0.3)
    axD.plot(Pj[:, 0], Pj[:, 1], color="#d9822b", lw=1.4, label="joint-space quintic")
    axD.plot([A[0], B[0]], [A[1], B[1]], color="#2457d6", lw=1.4, label="straight line, quintic timing")
    armj, = axD.plot([], [], "-o", color="#d9822b", lw=2.5, ms=3)
    armc, = axD.plot([], [], "-o", color="#2457d6", lw=2.5, ms=3)
    axD.plot([0], [0], "ks", ms=8); axD.legend(fontsize=7, loc="lower left"); axD.set_title("hand from A to B: the joint-space path curves")

    frames = list(range(0, len(sims["cubic"][1]), 30))

    def arm(q):
        e = L1 * np.array([np.cos(q[0]), np.sin(q[0])])
        h = fk(q)
        return [0, e[0], h[0]], [0, e[1], h[1]]

    def update(i):
        k = frames[i]
        tk = sims["cubic"][1][k]
        for n, (stage, spring, mass, y0) in art.items():
            c, ts, ys = sims[n]
            xs = ev(c, min(tk, T))
            xm = xs + 20 * ys[k]
            stage.set_data([xs], [y0]); mass.set_data([xm], [y0 + 0.12]); spring.set_data([xs, xm], [y0, y0 + 0.12])
        j = min(int(min(tk, 1.0) / 1.0 * (len(Qj) - 1)), len(Qj) - 1)
        armj.set_data(*arm(Qj[j])); armc.set_data(*arm(Qc[j]))
        tlabel.set_text(f"t = {tk:.2f} s")
        return []

    anim = FuncAnimation(fig, update, frames=len(frames), interval=40, blit=False, repeat=not args.save)
    if args.save:
        print(f"saving {args.save} ...")
        anim.save(args.save, writer=PillowWriter(fps=25))
        print("done")
    else:
        plt.show()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--T", type=float, default=1.0, help="move duration for acts 1 and 5 (s)")
    p.add_argument("--fn", type=float, default=5.0, help="the payload's natural frequency in act 5 (Hz)")
    p.add_argument("--save", metavar="FILE.gif")
    p.add_argument("--headless", action="store_true")
    return run(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
