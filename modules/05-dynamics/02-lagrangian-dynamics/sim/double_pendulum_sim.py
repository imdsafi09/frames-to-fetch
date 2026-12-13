"""Lesson 5.2 simulation: Lagrange's equations for a pendulum, a two-link arm and a double pendulum.

Lagrangian dynamics in three acts:

  1. a pendulum swung to larger and larger amplitudes: Lagrange's equation is θ̈ = −(g/ℓ) sin θ,
     not −(g/ℓ) θ, so big swings take longer. The period measured from the simulation is checked
     against the exact answer (an elliptic integral, computed with the arithmetic–geometric mean);
  2. the two-link arm of Lesson 5.1: the closed-form M(q), C(q, q̇) and g(q) from Lagrange's
     equations agree with recursive Newton–Euler at a thousand random states, ½ q̇ᵀ M q̇ is the
     kinetic energy of the links, and Ṁ − 2C is skew-symmetric;
  3. the same equations with no motors and point masses: a double pendulum. Pairs of
     releases one billionth of a radian apart stay together when the swing is small and part
     company within seconds when it's large. That is chaos. Total energy stays constant
     the whole time, while it sloshes back and forth between the two links.

Usage
-----
    python double_pendulum_sim.py
    python double_pendulum_sim.py --angle 150
    python double_pendulum_sim.py --delta 1e-6
    python double_pendulum_sim.py --save double_pendulum.gif
    python double_pendulum_sim.py --headless
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

D = np.deg2rad
G = 9.81

# the two-link arm of Lesson 5.1, and a double pendulum of two 1 kg point masses on 1 m light rods
ARM = dict(L=[0.4, 0.3], m=[3.0, 2.0], lc=[0.18, 0.14], Ic=[0.05, 0.02])
DP = dict(L=[1.0, 1.0], m=[1.0, 1.0], lc=[1.0, 1.0], Ic=[0.0, 0.0])


# ----------------------------------------------------------------------------- Lagrangian model
def M_of(q, L, m, lc, Ic):
    """Mass matrix; q may be a batch, shape (..., 2). Returns (m11, m12, m22) arrays."""
    c2 = np.cos(q[..., 1])
    m22 = Ic[1] + m[1] * lc[1] ** 2 + 0 * c2
    m12 = Ic[1] + m[1] * (lc[1] ** 2 + L[0] * lc[1] * c2)
    m11 = Ic[0] + m[0] * lc[0] ** 2 + Ic[1] + m[1] * (L[0] ** 2 + lc[1] ** 2 + 2 * L[0] * lc[1] * c2)
    return m11, m12, m22


def Cqd_of(q, qd, L, m, lc, Ic):
    h = -m[1] * L[0] * lc[1] * np.sin(q[..., 1])
    return np.stack([h * qd[..., 1] * (2 * qd[..., 0] + qd[..., 1]), -h * qd[..., 0] ** 2], -1)


def C_of(q, qd, L, m, lc, Ic):
    h = -m[1] * L[0] * lc[1] * np.sin(q[1])
    return np.array([[h * qd[1], h * (qd[0] + qd[1])], [-h * qd[0], 0.0]])


def g_of(q, L, m, lc, Ic, g=G):
    c1, c12 = np.cos(q[..., 0]), np.cos(q[..., 0] + q[..., 1])
    g2 = m[1] * lc[1] * g * c12
    return np.stack([(m[0] * lc[0] + m[1] * L[0]) * g * c1 + g2, g2], -1)


def accel(q, qd, tau, p):
    m11, m12, m22 = M_of(q, **p)
    r = tau - Cqd_of(q, qd, **p) - g_of(q, **p)
    det = m11 * m22 - m12 * m12
    return np.stack([(m22 * r[..., 0] - m12 * r[..., 1]) / det, (m11 * r[..., 1] - m12 * r[..., 0]) / det], -1)


def link_energies(q, qd, p, g=G):
    """Kinetic + potential energy of each link separately, from the link motion (not from M)."""
    L, m, lc, Ic = p["L"], p["m"], p["lc"], p["Ic"]
    t1, t12 = q[..., 0], q[..., 0] + q[..., 1]
    w1, w2 = qd[..., 0], qd[..., 0] + qd[..., 1]
    v1sq = (w1 * lc[0]) ** 2
    vx2 = -w1 * L[0] * np.sin(t1) - w2 * lc[1] * np.sin(t12)
    vy2 = w1 * L[0] * np.cos(t1) + w2 * lc[1] * np.cos(t12)
    E1 = 0.5 * m[0] * v1sq + 0.5 * Ic[0] * w1**2 + m[0] * g * lc[0] * np.sin(t1)
    E2 = 0.5 * m[1] * (vx2**2 + vy2**2) + 0.5 * Ic[1] * w2**2 + m[1] * g * (L[0] * np.sin(t1) + lc[1] * np.sin(t12))
    return E1, E2


def simulate(q0, qd0, t_end, dt, p):
    """RK4 for a batch of passive (τ = 0) two-link systems. q0, qd0: (K, 2). Returns t, Q, QD (N+1, K, 2)."""
    N = int(round(t_end / dt))
    x = np.concatenate([np.atleast_2d(q0), np.atleast_2d(qd0)], -1).astype(float)
    f = lambda x: np.concatenate([x[..., 2:], accel(x[..., :2], x[..., 2:], 0.0, p)], -1)
    X = np.empty((N + 1,) + x.shape)
    X[0] = x
    for i in range(N):
        k1 = f(x)
        k2 = f(x + dt / 2 * k1)
        k3 = f(x + dt / 2 * k2)
        k4 = f(x + dt * k3)
        x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        X[i + 1] = x
    return np.arange(N + 1) * dt, X[..., :2], X[..., 2:]


# ----------------------------------------------------------------------------- Newton–Euler, for comparison
def rne(q, qd, qdd, L, m, lc, Ic, g=G):
    th, w, al = np.cumsum(q), np.cumsum(qd), np.cumsum(qdd)
    cr = lambda a, b: a[0] * b[1] - a[1] * b[0]
    aj, ac, rc, rn = np.zeros(2), [], [], []
    for i in range(len(q)):
        u = np.array([np.cos(th[i]), np.sin(th[i])])
        r_c, r_n = lc[i] * u, L[i] * u
        ac.append(aj + al[i] * np.array([-r_c[1], r_c[0]]) - w[i] ** 2 * r_c)
        aj = aj + al[i] * np.array([-r_n[1], r_n[0]]) - w[i] ** 2 * r_n
        rc.append(r_c)
        rn.append(r_n)
    tau, fN, nN = np.zeros(len(q)), np.zeros(2), 0.0
    for i in reversed(range(len(q))):
        F = m[i] * (ac[i] + np.array([0.0, g]))
        nN = Ic[i] * al[i] + cr(rc[i], F) + nN + cr(rn[i], fN)
        fN = F + fN
        tau[i] = nN
    return tau


# ----------------------------------------------------------------------------- the single pendulum
def pendulum_period(theta0, ell=1.0, dt=1e-4):
    """Release from rest at θ0 and time the swing until θ̇ changes sign twice (a full period)."""
    th, w, t = theta0, 0.0, 0.0
    f = lambda th, w: (w, -G / ell * np.sin(th))
    crossings = []
    while len(crossings) < 2 and t < 60:
        k1 = f(th, w)
        k2 = f(th + dt / 2 * k1[0], w + dt / 2 * k1[1])
        k3 = f(th + dt / 2 * k2[0], w + dt / 2 * k2[1])
        k4 = f(th + dt * k3[0], w + dt * k3[1])
        th_n = th + dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        w_n = w + dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        if t > 0 and np.sign(w_n) != np.sign(w) and w != 0:
            crossings.append(t + dt * w / (w - w_n))  # linear interpolation of θ̇ = 0
        th, w, t = th_n, w_n, t + dt
    return crossings[1]


def exact_period(theta0, ell=1.0):
    """T = 2π √(ℓ/g) / AGM(1, cos(θ0/2)), the complete elliptic integral via the arithmetic–geometric mean."""
    a, b = 1.0, np.cos(theta0 / 2)
    for _ in range(30):
        a, b = (a + b) / 2, np.sqrt(a * b)
    return 2 * np.pi * np.sqrt(ell / G) / a


# ----------------------------------------------------------------------------
def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def run(args):
    print("Lesson 5.2: Lagrangian dynamics\n")

    # 1. the pendulum's period grows with amplitude --------------------------------------------
    T0 = 2 * np.pi * np.sqrt(1.0 / G)
    print(f"1. a 1 m pendulum: small-angle period 2π√(ℓ/g) = {T0:.3f} s")
    print(f"   {'release':>8s} {'simulated':>10s} {'exact':>8s} {'× small-angle':>14s}")
    periods = {}
    for a in [10, 45, 90, 135, 170]:
        Ts, Te = pendulum_period(D(a)), exact_period(D(a))
        periods[a] = (Ts, Te)
        print(f"   {a:6d}°  {Ts:8.4f} s {Te:7.4f} s {Te / T0:12.3f}")
    print("   sin θ ≈ θ only for small swings; the period doubles near the top (it is infinite at 180°)")

    # 2. Lagrange agrees with Newton–Euler ------------------------------------------------------
    rng = np.random.default_rng(5)
    errM = errC = errg = errT = skew = 0.0
    for _ in range(1000):
        q, qd, qdd = rng.uniform(-np.pi, np.pi, 2), rng.normal(0, 3, 2), rng.normal(0, 10, 2)
        m11, m12, m22 = M_of(q, **ARM)
        M = np.array([[m11, m12], [m12, m22]])
        C = C_of(q, qd, **ARM)
        lag = M @ qdd + C @ qd + g_of(q, **ARM)
        errM = max(errM, np.abs(lag - rne(q, qd, qdd, **ARM)).max())
        errC = max(errC, np.abs(C @ qd - rne(q, qd, np.zeros(2), **ARM, g=0)).max())
        errg = max(errg, np.abs(g_of(q, **ARM) - rne(q, np.zeros(2), np.zeros(2), **ARM)).max())
        E1, E2 = link_energies(q, qd, ARM)
        E1g, E2g = link_energies(q, np.zeros(2), ARM)
        errT = max(errT, abs((E1 - E1g + E2 - E2g) - 0.5 * qd @ M @ qd))
        h = 1e-6
        Mp, Mm = [np.array([[a, b], [b, c]]) for a, b, c in (M_of(q + h * qd, **ARM), M_of(q - h * qd, **ARM))]
        S = (Mp - Mm) / (2 * h) - 2 * C
        skew = max(skew, np.abs(S + S.T).max())
    print("\n2. the two-link arm (0.4 m, 3 kg + 0.3 m, 2 kg), Lagrange against Newton–Euler at 1000 random states:")
    print(f"   M q̈ + C q̇ + g vs RNE: {errM:.1e} N·m   (C q̇: {errC:.1e}, g: {errg:.1e})")
    print(f"   ½ q̇ᵀ M q̇ vs the links' kinetic energy: {errT:.1e} J;   Ṁ − 2C skew-symmetric to {skew:.1e}")
    q = np.array([0.0, 0.0])
    m11s, _, _ = M_of(q, **ARM)
    m11b, _, _ = M_of(np.array([0.0, np.pi * 0.9]), **ARM)
    print(f"   the shoulder's inertia M11 is {m11s:.3f} kg·m² with the arm straight, {m11b:.3f} folded to 162°: {m11s / m11b:.1f}×")

    # 3. a double pendulum: chaos ---------------------------------------------------------------
    print(f"\n3. a double pendulum (two 1 kg masses on 1 m rods), released from rest with both rods at an angle,")
    print(f"   twice: the second release {args.delta:.0e} rad further at the elbow. RK4, dt = 1 ms, {args.time:.0f} s:")
    angles = sorted(set([10, 30, 60, 90, 120, 150] + [int(args.angle)]))
    q0 = np.array([[D(a) - np.pi / 2, 0.0] for a in angles for _ in (0, 1)])
    q0[1::2, 1] += args.delta
    t, Q, QD = simulate(q0, np.zeros_like(q0), args.time, 1e-3, DP)
    E1, E2 = link_energies(Q, QD, DP)
    # measure each rod's energy from where it is when hanging straight down
    E1, E2 = E1 + G * DP["m"][0] * DP["lc"][0], E2 + G * DP["m"][1] * (DP["L"][0] + DP["lc"][1])
    E = E1 + E2
    E_low = 0.0
    print(f"   {'release':>8s} {'energy':>9s} {'drift':>8s} {'separation':>11s} {'apart (0.1 rad)':>16s} {'doubles every':>14s} {'elbow flips':>12s}")
    chaos = {}
    for j, a in enumerate(angles):
        A, B = 2 * j, 2 * j + 1
        sep = np.linalg.norm(wrap(Q[:, A] - Q[:, B]), axis=1)
        drift = np.ptp(E[:, A]) / abs(E[0, A] - E_low)
        apart = t[np.argmax(sep > 0.1)] if np.any(sep > 0.1) else None
        # growth rate from the separation's climb, fitted between 100 δ and 0.01 rad (or over the whole run)
        k = (sep > 100 * args.delta) & (sep < 0.01)
        if sep.max() > 1e3 * args.delta and k.sum() > 10:
            lam = np.polyfit(t[k], np.log(sep[k]), 1)[0]
        else:
            lam = None
        flips = int(np.sum(np.abs(np.diff(np.floor((Q[:, A, 1] + np.pi) / (2 * np.pi)))) > 0))
        chaos[a] = dict(sep=sep, E=E[0, A] - E_low, drift=drift, apart=apart, lam=lam, flips=flips, A=A)
        ap = f"{apart:6.2f} s" if apart is not None else "never"
        dbl = f"{np.log(2) / lam:.2f} s" if lam and lam > 0 else "–"
        print(f"   {a:6d}°  {E[0, A] - E_low:6.1f} J {drift:8.0e} {sep.max():9.1e}   {ap:>14s} {dbl:>14s} {flips:10d}")
    print("   (energy measured from the hanging position; flips = times the lower rod goes over the top)")

    # where the energy goes in the chosen swing
    c = chaos[int(args.angle)]
    A = c["A"]
    print(f"\n   released at {int(args.angle)}°: the lower rod's energy swings between {E2[:, A].min():.1f} and {E2[:, A].max():.1f} J, "
          f"the upper rod's between {E1[:, A].min():.1f} and {E1[:, A].max():.1f} J; the total stays at {E[0, A]:.6f} J (the potential energies of both are measured from hanging)")

    if args.headless:
        for a, (Ts, Te) in periods.items():
            assert abs(Ts - Te) < 1e-3 * Te
        assert periods[170][1] / T0 > 2.0 and periods[10][1] / T0 < 1.01
        assert errM < 1e-10 and errC < 1e-10 and errg < 1e-10 and errT < 1e-10 and skew < 1e-6
        assert m11s / m11b > 2.0
        assert chaos[10]["apart"] is None and chaos[10]["sep"].max() < 100 * args.delta, "small swings stay together"
        assert chaos[150]["apart"] is not None and chaos[150]["apart"] < args.time, "big swings part company"
        assert all(v["drift"] < 1e-5 for v in chaos.values()), "RK4 at 1 ms keeps energy"
        assert np.ptp(E2[:, A]) > 1.0
        return 0

    animate(dict(t=t, Q=Q, QD=QD, E1=E1, E2=E2, chaos=chaos, angle=int(args.angle), angles=angles), args)
    return 0


# ----------------------------------------------------------------------------


def animate(d, args):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    plt.rcParams.update({"font.size": 9})
    fig = plt.figure(figsize=(13.5, 7.4))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.18, left=0.04, right=0.97, top=0.9, bottom=0.08, width_ratios=[1, 1.2])
    axA = fig.add_subplot(gs[:, 0])
    axB = fig.add_subplot(gs[0, 1])
    axC = fig.add_subplot(gs[1, 1])
    fig.suptitle("Lesson 5.2: a double pendulum, from Lagrange's equations", fontsize=12, fontweight="bold")

    t, Q = d["t"], d["Q"]
    c = d["chaos"][d["angle"]]
    A = c["A"]
    pts = lambda q: (np.array([0, np.cos(q[0]), np.cos(q[0]) + np.cos(q[0] + q[1])]),
                     np.array([0, np.sin(q[0]), np.sin(q[0]) + np.sin(q[0] + q[1])]))
    axA.set_xlim(-2.2, 2.2); axA.set_ylim(-2.2, 2.2); axA.set_aspect("equal"); axA.grid(alpha=0.3)
    axA.set_title(f"released at {d['angle']}°, twice, {args.delta:.0e} rad apart")
    arms = [axA.plot([], [], "o-", color=col, lw=2.5, ms=7, alpha=al)[0] for col, al in [("#2457d6", 1.0), ("#d1242f", 0.8)]]
    trails = [axA.plot([], [], color=col, lw=0.8, alpha=0.5)[0] for col in ["#2457d6", "#d1242f"]]
    info = axA.text(0.02, 0.96, "", transform=axA.transAxes, family="monospace", va="top")

    E1, E2 = d["E1"][:, A], d["E2"][:, A]
    axB.plot(t, E1, color="#2e9d4a", lw=1, label="upper rod")
    axB.plot(t, E2, color="#d9822b", lw=1, label="lower rod")
    axB.plot(t, E1 + E2, color="#4a525c", lw=2, label="total")
    mB = axB.axvline(0, color="#4a525c", lw=0.8)
    axB.set_ylabel("energy (J)"); axB.set_xlabel("time (s)"); axB.legend(fontsize=8, loc="upper right"); axB.grid(alpha=0.3)
    axB.set_title("energy sloshes between the rods; the total doesn't move")

    cmap = plt.get_cmap("viridis")
    for i, a in enumerate(d["angles"]):
        axC.semilogy(t, np.maximum(d["chaos"][a]["sep"], 1e-12), color=cmap(i / max(1, len(d["angles"]) - 1)), lw=1.1, label=f"{a}°")
    mC = axC.axvline(0, color="#4a525c", lw=0.8)
    axC.set_ylim(1e-11, 10); axC.set_ylabel("separation (rad)"); axC.set_xlabel("time (s)")
    axC.set_title("how far apart the two releases get"); axC.legend(fontsize=7.5, ncol=3, loc="upper left"); axC.grid(alpha=0.3)

    step = 25
    frames = list(range(0, len(t), step))

    def update(i):
        k = frames[i]
        for j, (arm, tr) in enumerate(zip(arms, trails)):
            x, y = pts(Q[k, A + j])
            arm.set_data(x, y)
            lo = max(0, k - 1500)
            q = Q[lo:k + 1:5, A + j]
            tr.set_data(np.cos(q[:, 0]) + np.cos(q[:, 0] + q[:, 1]), np.sin(q[:, 0]) + np.sin(q[:, 0] + q[:, 1]))
        mB.set_xdata([t[k], t[k]]); mC.set_xdata([t[k], t[k]])
        info.set_text(f"t = {t[k]:5.2f} s\nseparation {c['sep'][k]:.1e} rad")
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
    p.add_argument("--angle", type=float, default=120.0, help="release angle of the animated double pendulum (degrees from down)")
    p.add_argument("--delta", type=float, default=1e-9, help="how far apart the two releases start (rad)")
    p.add_argument("--time", type=float, default=20.0, help="how long to simulate (s)")
    p.add_argument("--save", metavar="FILE.gif")
    p.add_argument("--headless", action="store_true")
    return run(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
