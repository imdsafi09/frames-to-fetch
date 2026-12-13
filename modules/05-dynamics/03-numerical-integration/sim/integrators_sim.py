"""Lesson 5.3 simulation: six integrators race on a pendulum, a double pendulum and a bouncing ball.

Numerical integration in four acts:

  1. a pendulum released at 90°, integrated for 20 s with a coarse step by explicit Euler,
     semi-implicit Euler, the midpoint method, velocity Verlet, RK4 and implicit Euler: who keeps
     the energy, who gains it, who loses it, and how far each is from the true motion;
  2. the same pendulum at ten step sizes: the measured order of each method (error ∝ h^p) and the
     work, in evaluations of the dynamics, each needs to reach a given accuracy;
  3. the chaotic double pendulum of Lesson 5.2 for 60 s: energy drift over a long run;
  4. a ball dropped on stiff ground, modelled as a spring and damper (the way physics engines
     model contact): each method's largest stable step, the bounce it predicts, and an
     adaptive RK4 that takes long steps in flight and short ones during the contact.

Usage
-----
    python integrators_sim.py
    python integrators_sim.py --h 0.02
    python integrators_sim.py --stiffness 1e6
    python integrators_sim.py --save integrators.gif
    python integrators_sim.py --headless
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

G = 9.81


# ----------------------------------------------------------------------------- the integrators
# Each method advances (t, x) for ẋ = f(t, x), x = (q, v) stacked, and reports how many times it
# evaluated f. The mechanical methods use the split x = (q, v) with q̇ = v.
def euler(f, t, x, h, jac=None):
    return x + h * f(t, x), 1


def semi_implicit(f, t, x, h, jac=None):
    n = len(x) // 2
    v = x[n:] + h * f(t, x)[n:]
    return np.concatenate([x[:n] + h * v, v]), 1


def midpoint(f, t, x, h, jac=None):
    k1 = f(t, x)
    return x + h * f(t + h / 2, x + h / 2 * k1), 2


def verlet(f, t, x, h, jac=None, cache={}):
    """Velocity Verlet: needs v̇ to depend on q only; reuses the last acceleration (1 evaluation per step)."""
    n = len(x) // 2
    key = (id(f), x.tobytes())
    a = cache.pop(key, None)
    if a is None:
        a = f(t, x)[n:]
    q = x[:n] + h * x[n:] + 0.5 * h * h * a
    a_new = f(t + h, np.concatenate([q, x[n:]]))[n:]
    xn = np.concatenate([q, x[n:] + 0.5 * h * (a + a_new)])
    cache.clear()
    cache[(id(f), xn.tobytes())] = a_new
    return xn, 1


def rk4(f, t, x, h, jac=None):
    k1 = f(t, x)
    k2 = f(t + h / 2, x + h / 2 * k1)
    k3 = f(t + h / 2, x + h / 2 * k2)
    k4 = f(t + h, x + h * k3)
    return x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4), 4


def implicit_euler(f, t, x, h, jac=None):
    y, evals = x.copy(), 0
    I = np.eye(len(x))
    for _ in range(30):
        r = y - x - h * f(t + h, y)
        dy = np.linalg.solve(I - h * jac(t + h, y), r)
        evals += 1
        y = y - dy
        if np.max(np.abs(dy)) < 1e-12:
            break
    return y, evals


METHODS = {
    "explicit Euler": euler,
    "semi-implicit Euler": semi_implicit,
    "midpoint (RK2)": midpoint,
    "velocity Verlet": verlet,
    "RK4": rk4,
    "implicit Euler": implicit_euler,
}


def integrate(method, f, x0, t_end, h, jac=None, every=1):
    n = int(round(t_end / h))
    x, t, evals = np.asarray(x0, float), 0.0, 0
    ts, xs = [0.0], [x.copy()]
    for k in range(n):
        x, e = method(f, t, x, h, jac)
        evals += e
        t = (k + 1) * h
        if (k + 1) % every == 0 or k == n - 1:
            ts.append(t)
            xs.append(x.copy())
    return np.array(ts), np.array(xs), evals


# ----------------------------------------------------------------------------- the systems
def pend_f(t, x):
    return np.array([x[1], -G * np.sin(x[0])])


def pend_jac(t, x):
    return np.array([[0.0, 1.0], [-G * np.cos(x[0]), 0.0]])


def pend_E(x):
    x = np.atleast_2d(x)
    return 0.5 * x[:, 1] ** 2 + G * (1 - np.cos(x[:, 0]))


DP = dict(L=[1.0, 1.0], m=[1.0, 1.0], lc=[1.0, 1.0], Ic=[0.0, 0.0])


def dp_f(t, x):
    L, m, lc, Ic = DP["L"], DP["m"], DP["lc"], DP["Ic"]
    q, qd = x[:2], x[2:]
    c2 = np.cos(q[1])
    m22 = Ic[1] + m[1] * lc[1] ** 2
    m12 = m22 + m[1] * L[0] * lc[1] * c2
    m11 = Ic[0] + m[0] * lc[0] ** 2 + Ic[1] + m[1] * (L[0] ** 2 + lc[1] ** 2 + 2 * L[0] * lc[1] * c2)
    h = -m[1] * L[0] * lc[1] * np.sin(q[1])
    c = np.array([h * qd[1] * (2 * qd[0] + qd[1]), -h * qd[0] ** 2])
    g2 = m[1] * lc[1] * G * np.cos(q[0] + q[1])
    g = np.array([(m[0] * lc[0] + m[1] * L[0]) * G * np.cos(q[0]) + g2, g2])
    r = -c - g
    det = m11 * m22 - m12 * m12
    return np.array([qd[0], qd[1], (m22 * r[0] - m12 * r[1]) / det, (m11 * r[1] - m12 * r[0]) / det])


def dp_E(x):
    q1, q2, w1, wr = x[..., 0], x[..., 1], x[..., 2], x[..., 2] + x[..., 3]
    vx = -w1 * np.sin(q1) - wr * np.sin(q1 + q2)
    vy = w1 * np.cos(q1) + wr * np.cos(q1 + q2)
    return 0.5 * w1**2 + 0.5 * (vx**2 + vy**2) + G * (np.sin(q1) + 1) + G * (np.sin(q1) + np.sin(q1 + q2) + 2)


def ball(k, c):
    """A 1 kg ball over ground modelled as a spring k and damper c that act only while it's below y = 0."""
    def f(t, x):
        y, v = x
        F = -k * y - c * v if y < 0 else 0.0
        return np.array([v, -G + F])

    def jac(t, x):
        return np.array([[0.0, 1.0], [-k, -c]]) if x[0] < 0 else np.array([[0.0, 1.0], [0.0, 0.0]])

    return f, jac


def first_bounce(ts, xs):
    """Height of the first bounce: the highest point after the ball first leaves the ground going up."""
    y, v = xs[:, 0], xs[:, 1]
    touched = np.argmax(y < 0)
    if touched == 0:
        return np.nan
    after = np.where((np.arange(len(y)) > touched) & (y >= 0) & (v > 0))[0]
    if len(after) == 0:
        return 0.0
    start = after[0]
    nxt = np.where((np.arange(len(y)) > start) & (y < 0))[0]
    end = nxt[0] if len(nxt) else len(y)
    return float(y[start:end].max())


def stability_limit(method, k, c, h_max=1.0):
    """Largest step for which the method doesn't amplify the free spring–damper motion: the spectral
    radius of its one-step matrix (columns = one step from each unit vector) stays ≤ 1. Bisection."""
    A = np.array([[0.0, 1.0], [-k, -c]])
    f, jac = (lambda t, x: A @ x), (lambda t, x: A)

    def rho(h):
        S = np.column_stack([method(f, 0.0, e, h, jac)[0] for e in np.eye(2)])
        return np.abs(np.linalg.eigvals(S)).max()

    if rho(h_max) <= 1 + 1e-12:
        return np.inf
    lo, hi = 0.0, h_max
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if rho(mid) <= 1 + 1e-12 else (lo, mid)
    return lo


def adaptive_rk4(f, x0, t_end, h0, tol):
    t, x, h = 0.0, np.asarray(x0, float), h0
    ts, xs, hs = [0.0], [x.copy()], []
    evals = 0
    while t < t_end - 1e-12:
        h = min(h, t_end - t)
        x1, _ = rk4(f, t, x, h)
        xm, _ = rk4(f, t, x, h / 2)
        x2, _ = rk4(f, t + h / 2, xm, h / 2)
        evals += 12
        err = np.max(np.abs(x2 - x1)) / 15
        h_next = h * (4.0 if err == 0 else min(4.0, max(0.1, 0.9 * (tol / err) ** 0.2)))
        if err <= tol:
            x, t = x2 + (x2 - x1) / 15, t + h
            ts.append(t); xs.append(x.copy()); hs.append(h)
        h = h_next
    return np.array(ts), np.array(xs), np.array(hs), evals


# ----------------------------------------------------------------------------
def run(args):
    print("Lesson 5.3: numerical integration\n")
    x0 = np.array([np.pi / 2, 0.0])
    E0 = pend_E(x0)[0]

    # a very accurate reference for the pendulum
    tr, xr, _ = integrate(rk4, pend_f, x0, 20.0, 1e-4, every=10)

    # 1. the race ------------------------------------------------------------------------------
    h = args.h
    print(f"1. a 1 m pendulum released at 90°, 20 s with a step of {h * 1000:.0f} ms ({2.3678 / h:.0f} steps per swing):")
    print(f"   {'method':>20s} {'energy at 20 s':>15s} {'worst energy error':>19s} {'angle error at 20 s':>20s} {'f evals':>8s}")
    race = {}
    for name, m in METHODS.items():
        ts, xs, ev = integrate(m, pend_f, x0, 20.0, h, pend_jac)
        E = pend_E(xs)
        err_q = abs(np.angle(np.exp(1j * (xs[-1, 0] - xr[-1, 0]))))
        race[name] = dict(ts=ts, xs=xs, E=E, evals=ev, final=E[-1] / E0, worst=np.abs(E - E0).max() / E0, err_q=err_q)
        fin = f"{100 * (E[-1] / E0 - 1):+8.1f}%" if np.isfinite(E[-1]) and E[-1] < 1e6 else "  blew up"
        print(f"   {name:>20s} {fin:>15s} {100 * race[name]['worst']:17.2f}% {np.degrees(err_q):17.1f}° {ev:8d}")
    print("   explicit Euler pumps energy in, implicit Euler drains it; the symplectic methods (semi-implicit, Verlet)")
    print("   wobble but don't drift; RK4 is the most accurate per step but slowly loses energy")

    # 2. order and cost ------------------------------------------------------------------------
    hs = np.array([0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001])
    xT = xr[np.searchsorted(tr, 2.0 - 1e-9)]
    print("\n2. the error at t = 2 s against the step size (the slope of log error against log h is the order);\n   error = distance from the true state, with θ̇ scaled by 1/√(g/ℓ) so both parts are in radians:")
    print(f"   {'method':>20s} {'order':>6s}   {'error at h = 10 ms':>18s}   {'f evals for 1e-6 error':>23s}")
    conv = {}
    for name, m in METHODS.items():
        errs, evs = [], []
        for hh in hs:
            ts, xs, ev = integrate(m, pend_f, x0, 2.0, hh, pend_jac, every=10**9)
            errs.append(np.hypot(xs[-1, 0] - xT[0], (xs[-1, 1] - xT[1]) / np.sqrt(G)) + 1e-16)  # state error, both parts in rad
            evs.append(ev)
        errs, evs = np.array(errs), np.array(evs)
        k = (errs > 1e-12) & (errs < 1e-1) & (hs <= 0.02)
        p = np.polyfit(np.log(hs[k]), np.log(errs[k]), 1)[0]
        # evaluations needed for 1e-6 rad, from the fitted power law
        C = np.exp(np.mean(np.log(errs[k]) - p * np.log(hs[k])))
        h_need = (1e-6 / C) ** (1 / p)
        per_step = evs[-1] / (2.0 / hs[-1])
        need = per_step * 2.0 / h_need
        conv[name] = dict(errs=errs, p=p, need=need)
        print(f"   {name:>20s} {p:6.2f}   {errs[3]:18.1e}   {need:23,.0f}")
    print("   halve the step and Euler's error halves, RK4's falls 16×: for any real accuracy RK4 costs least")

    # 3. a long, chaotic run -------------------------------------------------------------------
    q0 = np.array([np.radians(120) - np.pi / 2, 0.0, 0.0, 0.0])
    Edp = dp_E(q0)
    print(f"\n3. the double pendulum of Lesson 5.2 released at 120° ({Edp:.1f} J), 60 s; relative energy drift:")
    print(f"   {'method':>20s} {'h = 1 ms':>10s} {'h = 5 ms':>10s}")
    drift = {}
    for name in ["explicit Euler", "semi-implicit Euler", "midpoint (RK2)", "RK4"]:
        row = []
        for hh in [0.001, 0.005]:
            ts, xs, _ = integrate(METHODS[name], dp_f, q0, 60.0, hh, every=50)
            E = dp_E(xs)
            row.append(np.nanmax(np.abs(E - Edp)) / Edp if np.all(np.isfinite(E)) else np.inf)
        drift[name] = row
        fmt = lambda d: f"{d:10.1e}" if np.isfinite(d) and d < 10 else "  blew up"
        print(f"   {name:>20s} {fmt(row[0])} {fmt(row[1])}")
    print("   (velocity Verlet needs accelerations that depend on position only, which a double pendulum's don't)")

    # 4. stiff contact --------------------------------------------------------------------------
    k, c = args.stiffness, 2 * 0.05 * np.sqrt(args.stiffness)  # 5% of critical damping
    w = np.sqrt(k)
    zeta = c / (2 * w)
    e = np.exp(-zeta * np.pi / np.sqrt(1 - zeta**2))
    f_b, j_b = ball(k, c)
    xb = np.array([0.5, 0.0])
    t_ref, x_ref, _ = integrate(rk4, f_b, xb, 1.2, 1e-5, every=1)
    h_true = first_bounce(t_ref, x_ref)
    print(f"\n4. a 1 kg ball dropped from 0.5 m onto ground modelled as a spring (k = {k:.0e} N/m, ω = {w:.0f} rad/s)")
    print(f"   and damper (5% of critical): the true first bounce reaches {h_true:.3f} m (restitution {e:.3f})")
    steps = [0.0001, 0.001, 0.003, 0.006, 0.01]
    print(f"   {'method':>20s} " + " ".join(f"{s * 1000:>8.1f} ms" for s in steps) + "   stability limit on the spring")
    limits = {n: stability_limit(METHODS[n], k, c) for n in ["explicit Euler", "semi-implicit Euler", "midpoint (RK2)", "RK4", "implicit Euler"]}
    bounce = {}
    for name in ["explicit Euler", "semi-implicit Euler", "midpoint (RK2)", "RK4", "implicit Euler"]:
        row = []
        for hh in steps:
            ts, xs, _ = integrate(METHODS[name], f_b, xb, 1.2, hh, j_b)
            hb = first_bounce(ts, xs) if np.all(np.isfinite(xs)) and np.abs(xs).max() < 1e3 else np.inf
            row.append(hb)
        bounce[name] = row
        cell = lambda b: f"{b:9.3f} m" if np.isfinite(b) and b < 5 else "  blows up"
        lim = limits[name]
        print(f"   {name:>20s} " + " ".join(cell(b) for b in row) + (f"   h < {lim * 1000:.2f} ms" if np.isfinite(lim) else "   none"))
    print("   explicit methods need a step well below 1/ω during contact; implicit Euler never blows up but its numerical")
    print("   damping eats the bounce. Physics engines use semi-implicit or implicit steps for exactly this reason (Lesson 5.4)")

    ta, xa, ha, ev_a = adaptive_rk4(f_b, xb, 1.2, 0.01, 1e-7)
    in_contact = xa[1:, 0] < 0
    hb_a = first_bounce(ta, xa)
    print(f"\n   adaptive RK4 (tolerance 1e-7): {len(ha)} steps in 1.2 s, up to {ha.max() * 1000:.0f} ms long in flight and about "
          f"{np.median(ha[in_contact]) * 1000:.1f} ms in contact;")
    print(f"   {in_contact.mean():.0%} of the steps go to the {np.sum(ha[in_contact]) / 1.2:.0%} of the time spent touching the ground. "
          f"First bounce {hb_a:.3f} m." + (" Fixed-step RK4 needs 1200 steps of 1 ms for the same answer" if k == 1e5 else ""))

    if args.headless:
        # the checks below are for the default settings; other settings just print their numbers
        default_h, default_k = np.isclose(args.h, 0.05), np.isclose(args.stiffness, 1e5)
        r = race
        if default_h:
            assert r["explicit Euler"]["final"] > 1.2, "Euler gains energy"
            assert r["implicit Euler"]["final"] < 0.8, "implicit Euler loses energy"
            assert r["semi-implicit Euler"]["worst"] < 0.25 and abs(r["semi-implicit Euler"]["final"] - 1) < 0.2
            assert r["velocity Verlet"]["worst"] < 0.05 and r["RK4"]["worst"] < 0.05
            assert r["RK4"]["err_q"] < r["velocity Verlet"]["err_q"] < r["explicit Euler"]["err_q"]
        orders = {n: v["p"] for n, v in conv.items()}
        for n, p in [("explicit Euler", 1), ("semi-implicit Euler", 1), ("midpoint (RK2)", 2), ("velocity Verlet", 2), ("RK4", 4), ("implicit Euler", 1)]:
            assert abs(orders[n] - p) < 0.25, (n, orders[n])
        assert conv["RK4"]["need"] < conv["midpoint (RK2)"]["need"] < conv["explicit Euler"]["need"]
        assert not np.isfinite(drift["explicit Euler"][1]) or drift["explicit Euler"][1] > 0.5
        assert drift["RK4"][0] < 1e-6
        assert all(np.isfinite(b) for b in bounce["implicit Euler"])
        if default_k:
            assert abs(bounce["RK4"][0] - h_true) < 0.01 and abs(bounce["semi-implicit Euler"][0] - h_true) < 0.02
            assert not (bounce["explicit Euler"][3] < 5) and bounce["RK4"][4] > 2 * h_true
            assert bounce["implicit Euler"][3] < 0.5 * h_true
            assert abs(hb_a - h_true) < 0.005 and ha.max() > 100 * np.median(ha[in_contact]) and len(ha) < 300
        return 0

    animate(dict(race=race, conv=conv, hs=hs, bounce=bounce, ta=ta, xa=xa, ha=ha, t_ref=t_ref[::20], y_ref=x_ref[::20, 0], h=h, f_b=f_b, j_b=j_b, steps=steps, h_true=h_true), args)
    return 0


# ----------------------------------------------------------------------------

COLORS = {"explicit Euler": "#d1242f", "semi-implicit Euler": "#2e9d4a", "midpoint (RK2)": "#d9822b",
          "velocity Verlet": "#8b3fd1", "RK4": "#2457d6", "implicit Euler": "#6e7781"}


def animate(d, args):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    plt.rcParams.update({"font.size": 9})
    fig = plt.figure(figsize=(13.5, 7.4))
    gs = fig.add_gridspec(2, 2, hspace=0.4, wspace=0.22, left=0.06, right=0.97, top=0.9, bottom=0.08)
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])
    axC = fig.add_subplot(gs[1, 0])
    axD = fig.add_subplot(gs[1, 1])
    fig.suptitle(f"Lesson 5.3: the same pendulum, six integrators, a {d['h'] * 1000:.0f} ms step", fontsize=12, fontweight="bold")

    th = np.linspace(-np.pi, np.pi, 200)
    axA.plot(np.degrees(th), np.sqrt(np.maximum(0, 2 * G * np.cos(th))), color="#c4c9d0", lw=1)
    axA.plot(np.degrees(th), -np.sqrt(np.maximum(0, 2 * G * np.cos(th))), color="#c4c9d0", lw=1)
    lines, dots = {}, {}
    for name, r in d["race"].items():
        lines[name], = axA.plot([], [], color=COLORS[name], lw=1.2, label=name)
        dots[name], = axA.plot([], [], "o", color=COLORS[name], ms=5)
    axA.set_xlim(-180, 180); axA.set_ylim(-7, 7); axA.set_xlabel("θ (°)"); axA.set_ylabel("θ̇ (rad/s)")
    axA.set_title("phase portrait (grey: the true orbit)"); axA.legend(fontsize=7, loc="upper right", ncol=2); axA.grid(alpha=0.3)

    E0 = G
    for name, r in d["race"].items():
        axB.plot(r["ts"], np.clip(r["E"] / E0, 0, 3), color=COLORS[name], lw=1.2)
    mB = axB.axvline(0, color="#4a525c", lw=0.8)
    axB.set_ylim(0, 2.5); axB.set_xlabel("time (s)"); axB.set_ylabel("energy ÷ starting energy")
    axB.set_title("energy: Euler gains, implicit Euler loses, symplectic methods wobble"); axB.grid(alpha=0.3)

    for name, cv in d["conv"].items():
        axC.loglog(d["hs"], np.maximum(cv["errs"], 1e-15), "o-", color=COLORS[name], lw=1.2, ms=3, label=f"{name}: order {cv['p']:.1f}")
    axC.set_xlabel("step h (s)"); axC.set_ylabel("error at 2 s (rad)"); axC.set_title("convergence: the slope is the order")
    axC.legend(fontsize=7); axC.grid(alpha=0.3, which="both")

    ta, xa, ha = d["ta"], d["xa"], d["ha"]
    axD.plot(d["t_ref"], d["y_ref"], color="#c4c9d0", lw=2.5)
    axD2 = axD.twinx()
    axD2.semilogy(ta[1:], ha * 1000, ".", color="#d9822b", ms=2.5, label="step size")
    axD2.set_ylabel("step (ms)", color="#d9822b")
    axD.axhline(0, color="#4a525c", lw=0.8)
    axD.set_xlabel("time (s)"); axD.set_ylabel("height (m)"); axD.set_title("a bouncing ball: the adaptive step shrinks in contact")
    axD.grid(alpha=0.3)

    T = d["race"]["RK4"]["ts"]
    frames = list(range(1, len(T), max(1, len(T) // 300)))

    def update(i):
        k = frames[i]
        for name, r in d["race"].items():
            xs = r["xs"][: k + 1]
            ok = np.all(np.isfinite(xs), axis=1)
            q = np.degrees(np.angle(np.exp(1j * xs[ok, 0])))
            v = xs[ok, 1]
            br = np.where(np.abs(np.diff(q)) > 180)[0] + 1
            qq, vv = np.insert(q, br, np.nan), np.insert(v, br, np.nan)
            lines[name].set_data(qq[-400:], vv[-400:])
            if len(q):
                dots[name].set_data([q[-1]], [v[-1]])
        mB.set_xdata([T[k], T[k]])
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
    p.add_argument("--h", type=float, default=0.05, help="step size for the pendulum race (s)")
    p.add_argument("--stiffness", type=float, default=1e5, help="ground stiffness for the bouncing ball (N/m)")
    p.add_argument("--save", metavar="FILE.gif")
    p.add_argument("--headless", action="store_true")
    return run(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
