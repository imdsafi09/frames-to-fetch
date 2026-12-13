"""Lesson 6.2 simulation: balancing an inverted pendulum on a cart with state feedback and LQR.

The cart-pole (a 1 kg cart, a 0.2 kg pole mass 0.5 m above the pivot) in six acts:

  1. the model: the nonlinear equations, their linearisation about upright (by hand and
     numerically), and the open-loop eigenvalues: one of them is unstable;
  2. controllability: the rank test, and two poles on one cart, which can be balanced together
     only if their lengths differ;
  3. pole placement with Ackermann's formula: faster poles, bigger forces;
  4. LQR: the weights Q and R as the knob between effort and performance;
  5. the nonlinear plant and a force limit: from how far over can LQR still catch the pole?
  6. a digital controller: continuous-time gains sampled slowly, against a discrete-time LQR.

Usage
-----
    python cartpole_lqr_sim.py
    python cartpole_lqr_sim.py --R 1
    python cartpole_lqr_sim.py --tilt 30 --umax 10
    python cartpole_lqr_sim.py --save cartpole.gif
    python cartpole_lqr_sim.py --headless
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

G = 9.81
M, MP, L, BF = 1.0, 0.2, 0.5, 0.1  # cart mass, pole mass, pivot-to-mass length, cart friction


def f(s, u):
    """Nonlinear cart-pole: s = (x, ẋ, θ, θ̇), θ from upright."""
    x, xd, th, thd = s
    c, sn = np.cos(th), np.sin(th)
    r1 = u - BF * xd + MP * L * thd * thd * sn
    r2 = MP * G * L * sn
    det = (M + MP) * MP * L * L - (MP * L * c) ** 2
    xdd = (MP * L * L * r1 - MP * L * c * r2) / det
    thdd = ((M + MP) * r2 - MP * L * c * r1) / det
    return np.array([xd, xdd, thd, thdd])


def AB():
    A = np.array([[0, 1, 0, 0], [0, -BF / M, -MP * G / M, 0], [0, 0, 0, 1], [0, BF / (M * L), (M + MP) * G / (M * L), 0]])
    B = np.array([[0], [1 / M], [0], [-1 / (M * L)]])
    return A, B


def jacobians(fun, x0, u0, eps=1e-6):
    n = len(x0)
    A = np.column_stack([(fun(x0 + eps * e, u0) - fun(x0 - eps * e, u0)) / (2 * eps) for e in np.eye(n)])
    Bc = (fun(x0, u0 + eps) - fun(x0, u0 - eps)) / (2 * eps)
    return A, Bc.reshape(n, 1)


def ctrb(A, B):
    return np.hstack([np.linalg.matrix_power(A, k) @ B for k in range(len(A))])


def acker(A, B, poles):
    n = len(A)
    phi = np.zeros((n, n))
    for c in np.real(np.poly(poles)):
        phi = phi @ A + c * np.eye(n)
    e = np.zeros((1, n)); e[0, -1] = 1
    return e @ np.linalg.solve(ctrb(A, B), phi)


def lqr(A, B, Q, R):
    n = len(A)
    Ri = np.linalg.inv(np.atleast_2d(R))
    H = np.block([[A, -B @ Ri @ B.T], [-Q, -A.T]])
    lam, V = np.linalg.eig(H)
    Vs = V[:, lam.real < 0]
    P = np.real(Vs[n:] @ np.linalg.inv(Vs[:n]))
    P = (P + P.T) / 2
    return Ri @ B.T @ P, P


def c2d(A, B, dt):
    n = len(A)
    Mx = np.zeros((n + 1, n + 1)); Mx[:n, :n] = A * dt; Mx[:n, n:] = B * dt
    lam, V = np.linalg.eig(Mx)
    if np.linalg.cond(V) < 1e8:
        E = np.real(V @ np.diag(np.exp(lam)) @ np.linalg.inv(V))
    else:  # fall back to a Taylor series with scaling and squaring
        s = max(0, int(np.ceil(np.log2(np.linalg.norm(Mx, np.inf) + 1e-300))) + 1)
        X, E, T = Mx / 2**s, np.eye(n + 1), np.eye(n + 1)
        for j in range(1, 14):
            T = T @ X / j; E = E + T
        for _ in range(s):
            E = E @ E
    return E[:n, :n], E[:n, n:]


def dlqr(Ad, Bd, Q, R):
    P = Q.copy()
    for _ in range(100000):
        K = np.linalg.solve(R + Bd.T @ P @ Bd, Bd.T @ P @ Ad)
        Pn = Q + Ad.T @ P @ (Ad - Bd @ K)
        if np.max(np.abs(Pn - P)) < 1e-11 * max(1, np.max(np.abs(Pn))):
            P = Pn
            break
        P = Pn
    return np.linalg.solve(R + Bd.T @ P @ Bd, Bd.T @ P @ Ad), P


def simulate(K, s0, T=6.0, dt=0.002, umax=np.inf, Ts=None, push=None):
    """Nonlinear cart-pole under u = −K s (clipped to ±umax), RK4 at dt; the controller samples
    every Ts (default: every step) and holds u. push = (time, Δẋ) kicks the cart.
    Returns t, states, forces, and whether the pole stayed within 90° of upright."""
    s = np.array(s0, float)
    n, every = int(round(T / dt)), 1 if Ts is None else max(1, int(round(Ts / dt)))
    ts, ss, us = [0.0], [s.copy()], []
    u = 0.0
    for k in range(n):
        if k % every == 0:
            u = float(np.clip(-(K @ s).item(), -umax, umax))
        if push and abs(k * dt - push[0]) < dt / 2:
            s[1] += push[1]
        us.append(u)
        k1 = f(s, u); k2 = f(s + dt / 2 * k1, u); k3 = f(s + dt / 2 * k2, u); k4 = f(s + dt * k3, u)
        s = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        ts.append((k + 1) * dt); ss.append(s.copy())
        if abs(s[2]) > np.pi / 2 or not np.isfinite(s).all():
            us.append(u)
            return np.array(ts), np.array(ss), np.array(us), False
    us.append(u)
    return np.array(ts), np.array(ss), np.array(us), True


def settle_time(t, ss, th_tol=np.radians(0.5), x_tol=0.01):
    bad = (np.abs(ss[:, 2]) > th_tol) | (np.abs(ss[:, 0]) > x_tol)
    if bad[-1]:
        return np.inf
    return float(t[np.nonzero(bad)[0][-1] + 1]) if bad.any() else 0.0


def fmt_t(x):
    return f"{x:5.2f} s" if np.isfinite(x) else "  never"


# ----------------------------------------------------------------------------
def run(args):
    A, B = AB()
    print("Lesson 6.2: balancing an inverted pendulum on a cart\n")
    print(f"cart {M} kg, pole mass {MP} kg at {L} m, cart friction {BF} N·s/m; state s = (x, ẋ, θ, θ̇), θ from upright\n")

    # 1. the model ---------------------------------------------------------------------------
    An, Bn = jacobians(f, np.zeros(4), 0.0)
    lam = np.linalg.eigvals(A)
    print("1. linearised about upright:  ṡ = A s + B u")
    print("   A = " + np.array2string(A, precision=3, suppress_small=True, prefix="       "))
    print(f"   B = {B.ravel().round(3)}")
    print(f"   numerical Jacobian vs hand-derived A, B: {max(np.abs(A - An).max(), np.abs(B - Bn).max()):.1e}")
    lam_s = sorted(lam.real)
    print(f"   open-loop eigenvalues: {', '.join(f'{v:+.3f}' for v in lam_s)}  →  unstable (one is positive)")
    lu = max(lam.real)
    t, ss, _, _ = simulate(np.zeros((1, 4)), [0, 0, np.radians(1), 0], T=3)
    i45 = np.argmax(np.abs(ss[:, 2]) > np.radians(45))
    print(f"   released 1° from upright with no control it passes 45° after {t[i45]:.2f} s;")
    print(f"   the linear model's e^({lu:.2f} t) growth predicts {np.log(np.radians(45) / np.radians(1)) / lu:.2f} s (it ignores the nonlinear terms)")

    # 2. controllability ------------------------------------------------------------------------
    C = ctrb(A, B)
    rank = np.linalg.matrix_rank(C)
    print(f"\n2. controllability matrix [B, AB, A²B, A³B]: rank {rank} of 4  →  controllable with one force on the cart")

    def two_poles(l1, l2, m1=0.2, m2=0.2):
        A2 = np.zeros((6, 6)); B2 = np.zeros((6, 1))
        A2[0, 1] = A2[2, 3] = A2[4, 5] = 1
        A2[1, 1], A2[1, 2], A2[1, 4] = -BF / M, -m1 * G / M, -m2 * G / M
        for i, l in [(3, l1), (5, l2)]:  # θ̈_i = (g θ_i − ẍ) / l_i
            A2[i, :] = -A2[1, :] / l
            A2[i, i - 1] += G / l
        B2[1, 0] = 1 / M
        B2[3, 0], B2[5, 0] = -1 / (M * l1), -1 / (M * l2)
        return A2, B2

    r_eq = np.linalg.matrix_rank(ctrb(*two_poles(0.5, 0.5)), tol=1e-9)
    r_ne = np.linalg.matrix_rank(ctrb(*two_poles(0.5, 0.3)), tol=1e-9)
    print(f"   two poles on one cart: lengths 0.5 m and 0.5 m → rank {r_eq} of 6 (not controllable: the cart can't")
    print(f"   tell them apart, so it can't fix their difference); 0.5 m and 0.3 m → rank {r_ne} of 6 (controllable)")

    # 3. pole placement ------------------------------------------------------------------------
    tilt = np.radians(args.tilt)
    print(f"\n3. pole placement (Ackermann), recovering from a {args.tilt:g}° tilt (no force limit):")
    print(f"   {'closed-loop poles':>24s} {'gains K':>40s} {'peak force':>11s} {'cart travel':>12s}")
    place = {}
    for sc in [1, 2, 3]:
        poles = sc * np.array([-2.0, -3.0, -4.0, -5.0])
        K = acker(A, B, poles)
        t, ss, us, ok = simulate(K, [0, 0, tilt, 0])
        place[sc] = (K, np.abs(us).max(), np.ptp(ss[:, 0]), ok, np.sort(np.linalg.eigvals(A - B @ K).real))
        print(f"   {', '.join(f'{p:g}' for p in poles):>24s} {np.array2string(K.ravel(), precision=1, floatmode='fixed'):>40s} {np.abs(us).max():8.1f} N {np.ptp(ss[:, 0]):9.3f} m")
    print("   twice as fast takes about 4× the force, three times as fast about 11×: speed is bought with effort")

    # 4. LQR -----------------------------------------------------------------------------------
    Q = np.diag([1.0, 0.0, 10.0, 0.0])
    print(f"\n4. LQR with Q = diag(1, 0, 10, 0) (cart position and pole angle) and four effort weights R:")
    print(f"   {'R':>6s} {'gains K':>40s} {'slowest pole':>13s} {'peak force':>11s} {'cart travel':>12s} {'settles':>8s}")
    lq = {}
    for Rv in [0.01, 0.1, 1.0, 10.0]:
        K, P = lqr(A, B, Q, np.array([[Rv]]))
        res = np.abs(A.T @ P + P @ A - P @ B @ B.T @ P / Rv + Q).max()
        cl = np.linalg.eigvals(A - B @ K)
        t, ss, us, ok = simulate(K, [0, 0, tilt, 0], T=8)
        lq[Rv] = dict(K=K, res=res, slow=max(cl.real), peak=np.abs(us).max(), travel=np.ptp(ss[:, 0]), settle=settle_time(t, ss), ok=ok, cl=cl)
        print(f"   {Rv:6g} {np.array2string(K.ravel(), precision=1, floatmode='fixed'):>40s} {max(cl.real):10.2f}    {np.abs(us).max():8.1f} N {np.ptp(ss[:, 0]):9.3f} m {fmt_t(lq[Rv]['settle'])}")
    print(f"   (every P solves the Riccati equation to {max(v['res'] for v in lq.values()):.0e})")
    print("   a small R makes force cheap: big gains, fast recovery, a short trip for the cart; a large R saves force")
    print("   and pays with a slower, wider recovery. Every LQR gain is stable, whatever the weights")
    print(f"   chosen for the rest of the lesson: R = {args.R:g}")

    # 5. nonlinear plant, force limit -----------------------------------------------------------
    K, _ = lqr(A, B, Q, np.array([[args.R]]))
    print(f"\n5. the nonlinear cart-pole under that LQR, with the force limited: the largest tilt it recovers from")
    roa = {}
    for umax in [5.0, 10.0, 20.0, 50.0]:
        lo, hi = 0.0, 89.0
        for _ in range(14):
            mid = (lo + hi) / 2
            t, ss, _, ok = simulate(K, [0, 0, np.radians(mid), 0], T=6, umax=umax, dt=0.004)
            ok = ok and abs(ss[-1, 2]) < np.radians(1)
            lo, hi = (mid, hi) if ok else (lo, mid)
        roa[umax] = lo
        print(f"   force limit ±{umax:4.0f} N: recovers from up to {lo:4.1f}°")
    print("   the linear design knows nothing of the limit or of the large-angle physics; near upright it works,")
    print("   far from it the pole needs more push than the motor has, or than the linear gains ask for")
    t, ss, us, ok = simulate(K, [0, 0, tilt, 0], T=8, umax=args.umax, push=(4.0, 0.5))
    print(f"   from {args.tilt:g}° with ±{args.umax:g} N, then a 0.5 m/s kick to the cart at t = 4 s: "
          + ("recovers both times" if ok and abs(ss[-1, 2]) < np.radians(1) else "falls"))
    demo = dict(t=t, ss=ss, us=us, ok=ok)

    # 6. sampling -------------------------------------------------------------------------------
    print(f"\n6. a digital controller sampling every Ts (u held in between), from a 5° tilt:")
    print(f"   {'Ts':>7s} {'continuous K, sampled':>24s} {'discrete LQR (dlqr)':>22s}")
    samp = {}
    for Tsv in [0.01, 0.05, 0.1, 0.15, 0.2, 0.3]:
        Ad, Bd = c2d(A, B, Tsv)
        Kd, _ = dlqr(Ad, Bd, Q * Tsv, np.array([[args.R]]) * Tsv)
        rc, rd = max(abs(np.linalg.eigvals(Ad - Bd @ K))), max(abs(np.linalg.eigvals(Ad - Bd @ Kd)))
        _, ssc, _, okc = simulate(K, [0, 0, np.radians(5), 0], T=8, Ts=Tsv)
        _, ssd, _, okd = simulate(Kd, [0, 0, np.radians(5), 0], T=8, Ts=Tsv)
        okc = okc and abs(ssc[-1, 2]) < np.radians(1)
        okd = okd and abs(ssd[-1, 2]) < np.radians(1)
        samp[Tsv] = (rc, rd, okc, okd)
        cell = lambda r, ok: f"|λ|max {r:5.3f}, " + ("balances" if ok else "falls   ")
        print(f"   {Tsv * 1000:4.0f} ms {cell(rc, okc):>24s} {cell(rd, okd):>22s}")
    print("   the continuous gains assume the force changes instantly; held for a long sample they overshoot and the")
    print("   loop goes unstable (an eigenvalue of A_d − B_d K outside the unit circle). dlqr designs for the hold")

    if args.headless:
        default = np.isclose(args.R, 0.1) and np.isclose(args.tilt, 10) and np.isclose(args.umax, 20)
        assert np.abs(A - An).max() < 1e-6 and rank == 4 and r_eq < 6 and r_ne == 6
        assert sum(v > 0 for v in lam.real) == 1
        for sc, (Kp, peak, travel, ok, cl) in place.items():
            assert np.allclose(cl, sorted(sc * np.array([-5.0, -4.0, -3.0, -2.0])), atol=1e-6) and (ok or not default)
        assert place[1][1] < place[2][1] < place[3][1]
        assert all(v["res"] < 1e-8 and v["slow"] < 0 and (v["ok"] or not default) for v in lq.values())
        assert lq[0.01]["peak"] > lq[0.1]["peak"] > lq[1.0]["peak"] > lq[10.0]["peak"]
        assert lq[0.01]["travel"] < lq[10.0]["travel"]
        assert roa[5.0] < roa[20.0]
        assert all(v[1] < 1 and v[3] for v in samp.values()), "dlqr should balance at every rate"
        if default:
            assert samp[0.01][2] and not samp[0.3][2] and samp[0.3][0] > 1
            assert demo["ok"] and roa[5.0] < roa[10.0] < roa[20.0] < roa[50.0]
        return 0

    animate(dict(demo=demo, lq=lq, lam=lam, R=args.R, tilt=args.tilt, umax=args.umax), args)
    return 0


# ----------------------------------------------------------------------------
def animate(d, args):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.patches import Rectangle

    plt.rcParams.update({"font.size": 9})
    fig = plt.figure(figsize=(13.5, 7.4))
    gs = fig.add_gridspec(2, 2, hspace=0.4, wspace=0.22, left=0.06, right=0.97, top=0.9, bottom=0.08)
    axA, axB, axC, axD = (fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2))
    fig.suptitle(f"Lesson 6.2: LQR balancing a cart-pole (R = {d['R']:g}, start {d['tilt']:g}° over, a kick at t = 4 s)", fontsize=12, fontweight="bold")

    t, ss, us = d["demo"]["t"], d["demo"]["ss"], d["demo"]["us"]
    axA.set_aspect("equal"); axA.set_xlim(-1.2, 1.2); axA.set_ylim(-0.3, 0.8); axA.grid(alpha=0.3)
    axA.axhline(-0.05, color="#8a7a62", lw=2)
    cart = Rectangle((-0.15, -0.05), 0.3, 0.12, fc="#a9c1ef", ec="#1b4fb8")
    axA.add_patch(cart)
    pole, = axA.plot([], [], "-", color="#1b1f24", lw=3)
    bob, = axA.plot([], [], "o", color="#d1242f", ms=10)
    farrow = axA.annotate("", xy=(0, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="#d9822b", lw=2))
    lab = axA.text(-1.15, 0.72, "", fontsize=9)
    axA.set_title("the cart-pole (orange: the force on the cart)")

    axB.plot(t, np.degrees(ss[:, 2]), color="#d1242f", lw=1.3, label="pole angle (°)")
    axB2 = axB.twinx()
    axB2.plot(t, ss[:, 0], color="#2457d6", lw=1.3, label="cart position (m)")
    axB2.set_ylabel("cart position (m)", color="#2457d6"); axB.set_ylabel("pole angle (°)", color="#d1242f")
    mB = axB.axvline(0, color="#4a525c", lw=0.8)
    axB.set_xlabel("time (s)"); axB.set_title("recovery: angle and cart position"); axB.grid(alpha=0.3)

    axC.plot(t, us, color="#d9822b", lw=1.2)
    axC.axhline(d["umax"], color="#d1242f", ls="--", lw=0.8); axC.axhline(-d["umax"], color="#d1242f", ls="--", lw=0.8)
    mC = axC.axvline(0, color="#4a525c", lw=0.8)
    axC.set_xlabel("time (s)"); axC.set_ylabel("force (N)"); axC.set_title("the force (limit dashed)"); axC.grid(alpha=0.3)

    axD.plot(d["lam"].real, d["lam"].imag, "x", color="#d1242f", ms=9, mew=2, label="open loop")
    cols = {0.01: "#2457d6", 0.1: "#2e9d4a", 1.0: "#d9822b", 10.0: "#8b3fd1"}
    for Rv, v in d["lq"].items():
        axD.plot(v["cl"].real, v["cl"].imag, "o", color=cols[Rv], ms=6, mfc="none", mew=1.6, label=f"LQR, R = {Rv:g}")
    axD.axvline(0, color="#4a525c", lw=1)
    axD.set_xlabel("Re s"); axD.set_ylabel("Im s"); axD.legend(fontsize=7); axD.grid(alpha=0.3)
    axD.set_title("poles: LQR moves the unstable one into the left half-plane")

    frames = list(range(0, len(t), 10))

    def update(i):
        k = frames[i]
        x, th = ss[k, 0], ss[k, 2]
        cart.set_x(x - 0.15)
        tip = (x + 2 * L * np.sin(th) * 0.6, 0.07 + 2 * L * np.cos(th) * 0.6)
        pole.set_data([x, tip[0]], [0.07, tip[1]]); bob.set_data([tip[0]], [tip[1]])
        u = us[min(k, len(us) - 1)]
        farrow.set_position((x, -0.15)); farrow.xy = (x + 0.02 * u, -0.15)
        lab.set_text(f"t = {t[k]:.2f} s   θ = {np.degrees(th):+.1f}°   F = {u:+.1f} N")
        mB.set_xdata([t[k], t[k]]); mC.set_xdata([t[k], t[k]])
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
    p.add_argument("--R", type=float, default=0.1, help="LQR effort weight for acts 5-6 and the animation")
    p.add_argument("--tilt", type=float, default=10.0, help="starting tilt for acts 3-4 and the animation (degrees)")
    p.add_argument("--umax", type=float, default=20.0, help="force limit in the animation (N)")
    p.add_argument("--save", metavar="FILE.gif")
    p.add_argument("--headless", action="store_true")
    return run(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
