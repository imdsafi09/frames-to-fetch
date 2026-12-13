"""Lesson 9.4 simulation: the extended and unscented Kalman filters.

In five acts:

  1. the banana: a range-bearing reading turned into x-y, by linearisation (EKF) and by the unscented
     transform (UKF), against the exact mean and covariance;
  2. EKF and UKF localisation: a robot circling among five landmarks with noisy odometry and range-bearing
     readings, against dead reckoning;
  3. heading alignment from GPS alone: when the heading starts unknown, the EKF's linearisation makes it
     overconfident; the UKF less so; neither handles every case;
  4. the classic bugs: an unwrapped bearing innovation and a wrong sign in a Jacobian;
  5. what each costs per step.

Usage
-----
    python ekf_ukf_sim.py
    python ekf_ukf_sim.py --seed 3
    python ekf_ukf_sim.py --save ekf.gif
    python ekf_ukf_sim.py --headless
"""

from __future__ import annotations

import argparse
import math
import sys
import time

import numpy as np


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def motion(x, u, dt):
    return np.array([x[0] + u[0] * dt * math.cos(x[2]), x[1] + u[0] * dt * math.sin(x[2]), float(wrap(x[2] + u[1] * dt))])


def jac_motion(x, u, dt):
    th, v = x[2], u[0]
    return (np.array([[1, 0, -v * dt * math.sin(th)], [0, 1, v * dt * math.cos(th)], [0, 0, 1.0]]),
            np.array([[dt * math.cos(th), 0], [dt * math.sin(th), 0], [0, dt]]))


def measure(x, lm):
    dx, dy = lm[0] - x[0], lm[1] - x[1]
    return np.array([math.hypot(dx, dy), float(wrap(math.atan2(dy, dx) - x[2]))])


def jac_measure(x, lm, sign=-1.0):
    dx, dy = lm[0] - x[0], lm[1] - x[1]
    q = dx * dx + dy * dy
    r = math.sqrt(q)
    return np.array([[-dx / r, -dy / r, 0.0], [dy / q, -dx / q, sign]])


def sigma(x, P, alpha=1.0, beta=2.0, kappa=0.0):
    n = len(x)
    lam = alpha**2 * (n + kappa) - n
    L = np.linalg.cholesky((n + lam) * P)
    X = np.vstack([x, x + L.T, x - L.T])
    Wm = np.full(2 * n + 1, 1 / (2 * (n + lam))); Wc = Wm.copy()
    Wm[0] = lam / (n + lam); Wc[0] = Wm[0] + 1 - alpha**2 + beta
    return X, Wm, Wc


def ut(X, Wm, Wc, fn, angles=()):
    Y = np.array([fn(s) for s in X])
    m = Wm @ Y
    for k in angles:
        m[k] = math.atan2(Wm @ np.sin(Y[:, k]), Wm @ np.cos(Y[:, k]))
    D = Y - m
    for k in angles:
        D[:, k] = wrap(D[:, k])
    return m, (Wc[:, None] * D).T @ D, Y, D


class EKF:
    def __init__(self, x, P, M, R, wrap_innov=True, sign=-1.0):
        self.x, self.P, self.M, self.R, self.wi, self.sign = np.array(x, float), np.array(P, float), M, R, wrap_innov, sign

    def predict(self, u, dt):
        Fx, Fu = jac_motion(self.x, u, dt)
        self.x = motion(self.x, u, dt)
        self.P = Fx @ self.P @ Fx.T + Fu @ self.M @ Fu.T

    def update(self, z, lm):
        H = jac_measure(self.x, lm, self.sign)
        y = z - measure(self.x, lm)
        if self.wi:
            y[1] = wrap(y[1])
        self._apply(H, y, self.R)

    def update_pos(self, z, R):
        H = np.array([[1.0, 0, 0], [0, 1.0, 0]])
        self._apply(H, z - self.x[:2], R)

    def _apply(self, H, y, R):
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.x[2] = wrap(self.x[2])
        I = np.eye(3) - K @ H
        self.P = I @ self.P @ I.T + K @ R @ K.T


class UKF(EKF):
    def predict(self, u, dt):
        X, Wm, Wc = sigma(self.x, self.P)
        m, C, _, _ = ut(X, Wm, Wc, lambda s: motion(s, u, dt), angles=(2,))
        _, Fu = jac_motion(self.x, u, dt)
        self.x, self.P = m, C + Fu @ self.M @ Fu.T

    def update(self, z, lm):
        X, Wm, Wc = sigma(self.x, self.P)
        zh, Szz, Z, DZ = ut(X, Wm, Wc, lambda s: measure(s, lm), angles=(1,))
        DX = X - self.x
        DX[:, 2] = wrap(DX[:, 2])
        S = Szz + self.R
        K = ((Wc[:, None] * DX).T @ DZ) @ np.linalg.inv(S)
        y = z - zh
        y[1] = wrap(y[1])
        self.x = self.x + K @ y
        self.x[2] = wrap(self.x[2])
        self.P = self.P - K @ S @ K.T


LMS = np.array([[-8, -8], [8, -8], [8, 8], [-8, 8], [0, 0]], float)


def localise(kind, seed, T=60.0, dt=0.1, **kw):
    """The robot circles (radius 6 m, 1 m/s) among the landmarks; odometry every 0.1 s, readings of the
    landmarks within 12 m every 0.5 s."""
    g = np.random.default_rng(seed)
    M = np.diag([0.1**2, 0.05**2]); R = np.diag([0.1**2, math.radians(2) ** 2])
    xt = np.array([6.0, 0.0, math.pi / 2])
    f = (EKF if kind == "ekf" else UKF)(xt + [0.1, -0.1, 0.05], np.diag([0.1**2, 0.1**2, 0.05**2]), M, R, **kw)
    dr = xt + [0.1, -0.1, 0.05]
    X, E, Pd, DR, NE = [], [], [], [], []
    for k in range(int(T / dt)):
        u = np.array([1.0, 1 / 6])
        xt = motion(xt, u + g.multivariate_normal([0, 0], M), dt)
        f.predict(u, dt)
        dr = motion(dr, u, dt)
        if k % 5 == 4:
            for lm in LMS:
                if np.hypot(*(lm - xt[:2])) < 12:
                    z = measure(xt, lm) + g.multivariate_normal([0, 0], R)
                    z[1] = wrap(z[1])
                    f.update(z, lm)
        e = xt - f.x
        e[2] = wrap(e[2])
        X.append(xt.copy()); E.append(f.x.copy()); Pd.append(f.P.copy()); DR.append(dr.copy())
        NE.append(float(e @ np.linalg.solve(f.P, e)))
    return np.array(X), np.array(E), np.array(Pd), np.array(DR), np.array(NE)


def align(kind, sth, seed, T=30.0, dt=0.1):
    """Heading unknown (σ sth), position fixes (σ 0.5 m) at 1 Hz, driving at 2 m/s on a gentle wiggle."""
    g = np.random.default_rng(seed)
    M = np.diag([0.05**2, 0.02**2]); Rg = np.diag([0.25, 0.25])
    xt = np.array([0.0, 0.0, g.uniform(-math.pi, math.pi)])
    x0 = xt + np.array([g.normal(0, 0.5), g.normal(0, 0.5), g.normal(0, sth)])
    x0[2] = wrap(x0[2])
    f = (EKF if kind == "ekf" else UKF)(x0, np.diag([0.25, 0.25, sth**2]), M, Rg)
    NE, HE = [], []
    for k in range(int(T / dt)):
        u = np.array([2.0, 0.1 * math.sin(0.2 * k * dt)])
        xt = motion(xt, u + g.multivariate_normal([0, 0], M), dt)
        f.predict(u, dt)
        if k % 10 == 9:
            f.update_pos(xt[:2] + g.normal(0, 0.5, 2), Rg)
        e = xt - f.x
        e[2] = wrap(e[2])
        NE.append(float(e @ np.linalg.solve(f.P, e))); HE.append(abs(e[2]))
    return np.array(NE), np.degrees(HE)


# ----------------------------------------------------------------------------- the acts
def run_all(args):
    default = args.seed == 1
    print("Lesson 9.4: the extended and unscented Kalman filters")

    # 1. the banana
    print("\n1. a reading at range 10 m (σ 0.1 m), bearing 0 (σ given), turned into x-y: three answers for its mean and covariance")
    print("   bearing σ   exact mean x   linearised: mean error  σ_x ratio  points in its 2σ ellipse   unscented: mean error  σ_x ratio  in 2σ")
    rng = np.random.default_rng(0)
    act1 = {}
    for sbd in (5, 15, 30, 45):
        sb, sr, r0 = math.radians(sbd), 0.1, 10.0
        e1, e2 = math.exp(-sb**2 / 2), math.exp(-2 * sb**2)
        mt = np.array([r0 * e1, 0.0])
        r2 = r0**2 + sr**2
        Ct = np.diag([r2 * 0.5 * (1 + e2) - mt[0] ** 2, r2 * 0.5 * (1 - e2)])
        ml, Cl = np.array([r0, 0.0]), np.diag([sr**2, (r0 * sb) ** 2])
        X, Wm, Wc = sigma(np.array([r0, 0.0]), np.diag([sr**2, sb**2]), 1.0, 2.0, 1.0)
        mu, Cu, _, _ = ut(X, Wm, Wc, lambda v: np.array([v[0] * math.cos(v[1]), v[0] * math.sin(v[1])]))
        r = r0 + sr * rng.standard_normal(200000); b = sb * rng.standard_normal(200000)
        pts = np.c_[r * np.cos(b), r * np.sin(b)]
        inside = lambda m, C: float(np.mean(np.einsum("ij,jk,ik->i", pts - m, np.linalg.inv(C), pts - m) < 4.0))   # Mahalanobis² < 4: the 2σ ellipse
        act1[sbd] = dict(mt=mt, Ct=Ct, ml=ml, Cl=Cl, mu=mu, Cu=Cu, pts=pts[:3000],
                         el=ml[0] - mt[0], rl=math.sqrt(Cl[0, 0] / Ct[0, 0]), il=inside(ml, Cl),
                         eu=mu[0] - mt[0], ru=math.sqrt(Cu[0, 0] / Ct[0, 0]), iu=inside(mu, Cu))
        a = act1[sbd]
        print(f"   {sbd:3d}°        {mt[0]:7.3f} m      {a['el']:+7.3f} m        {a['rl']:5.2f}       {100 * a['il']:5.1f} %"
              f"                  {a['eu']:+7.3f} m        {a['ru']:5.2f}     {100 * a['iu']:5.1f} %")
    print("   (a correct Gaussian's 2σ ellipse holds 86.5 % of the points)")

    # 2. localisation
    print("\n2. localisation: a robot circling 6 m from the centre among five landmarks for 60 s;"
          "\n   odometry σ 0.1 m/s and 0.05 rad/s at 10 Hz, range-bearing readings (σ 0.1 m, 2°) within 12 m at 2 Hz; 20 runs")
    print("   estimator           RMS position   RMS heading   mean NEES (3 states)")
    act2 = {}
    keep = None
    for kind in ("dead reckoning", "ekf", "ukf"):
        sq_p, sq_h, ne = [], [], []
        for s in range(20):
            X, E, Pd, DR, NE = localise("ekf" if kind == "dead reckoning" else kind, 100 + s + 1000 * (args.seed - 1))
            est = DR if kind == "dead reckoning" else E
            sq_p.append(np.mean(np.sum((X[:, :2] - est[:, :2]) ** 2, axis=1)))
            sq_h.append(np.mean(wrap(X[:, 2] - est[:, 2]) ** 2))
            ne.append(np.mean(NE))
            if kind == "ekf" and s == 0:
                keep = (X, E, Pd, DR)
        act2[kind] = (math.sqrt(np.mean(sq_p)), math.degrees(math.sqrt(np.mean(sq_h))), float(np.mean(ne)))
        nes = "" if kind == "dead reckoning" else f"{act2[kind][2]:8.2f}"
        print(f"   {kind:18s}  {act2[kind][0]:8.3f} m     {act2[kind][1]:7.2f}°      {nes}")

    # 3. alignment
    runs = 40
    print(f"\n3. heading alignment from GPS alone (σ 0.5 m at 1 Hz), driving at 2 m/s; the initial heading is uncertain; {runs} runs")
    print("   heading σ   filter   median NEES, first 10 s   median NEES, 10-30 s   mean heading error 5-15 s   runs > 5° off at 30 s")
    act3 = {}
    for sd in (10, 60, 120):
        for kind in ("ekf", "ukf"):
            res = [align(kind, math.radians(sd), 300 + s) for s in range(runs)]
            NE = np.array([r[0] for r in res]); HE = np.array([r[1] for r in res])
            act3[(sd, kind)] = (float(np.median(NE[:, :100])), float(np.median(NE[:, 100:])), float(np.mean(HE[:, 50:150])),
                                float(np.mean(HE[:, -1] > 5)), np.median(NE, axis=0))
            a = act3[(sd, kind)]
            print(f"   {sd:4d}°       {kind.upper()}          {a[0]:6.1f}                    {a[1]:6.1f}                  {a[2]:6.1f}°                    {100 * a[3]:4.0f} %")
    print("   (a consistent 3-state filter has NEES 3 on average)")

    # 4. bugs
    print("\n4. the classic bugs, in act 2's localisation (10 runs)")
    print("   EKF                                          RMS position   mean NEES   runs lost (> 1 m off at the end)")
    act4 = {}
    for name, kw in (("correct", {}), ("bearing innovation not wrapped", {"wrap_innov": False}), ("∂bearing/∂θ = +1 instead of −1", {"sign": 1.0})):
        sq, ne, lost, keepE = [], [], 0, None
        for s in range(10):
            X, E, Pd, DR, NE = localise("ekf", 500 + s, **kw)
            err = np.sqrt(np.sum((X[:, :2] - E[:, :2]) ** 2, axis=1))
            sq.append(np.mean(err**2)); ne.append(np.median(NE)); lost += err[-1] > 1.0
            if s == 0:
                keepE = err
        act4[name] = (math.sqrt(np.mean(sq)), float(np.mean(ne)), lost, keepE)
        print(f"   {name:42s}   {act4[name][0]:8.3f} m    {act4[name][1]:9.1f}     {lost} of 10")
    xs, lm = np.array([1.0, 2.0, 0.7]), np.array([4.0, -1.0])
    num = np.array([(measure(xs + d, lm) - measure(xs - d, lm)) / 2e-6 for d in np.eye(3) * 1e-6]).T
    print(f"   a numerical Jacobian check catches the sign error at once: |H − H_numerical| max {np.abs(jac_measure(xs, lm) - num).max():.1e}"
          f" correct, {np.abs(jac_measure(xs, lm, 1.0) - num).max():.2f} with the bug")

    # 5. cost
    f1, f2 = EKF(np.zeros(3), np.eye(3) * 0.1, np.eye(2) * 0.01, np.eye(2) * 0.01), UKF(np.zeros(3), np.eye(3) * 0.1, np.eye(2) * 0.01, np.eye(2) * 0.01)
    cost = {}
    for name, f in (("EKF", f1), ("UKF", f2)):
        t0 = time.perf_counter()
        for k in range(2000):
            f.predict(np.array([1.0, 0.1]), 0.1); f.update(measure(f.x, LMS[k % 5]) + 0.01, LMS[k % 5])
        cost[name] = (time.perf_counter() - t0) / 2000 * 1e6
    print(f"\n5. cost of one predict + update here (Python): EKF {cost['EKF']:.0f} µs, UKF {cost['UKF']:.0f} µs"
          f" ({cost['UKF'] / cost['EKF']:.1f}×); the UKF needs no Jacobians of h, only 2n+1 = 7 calls to it")

    if args.headless:
        a = act1
        assert abs(a[45]["eu"]) < 0.3 * abs(a[45]["el"]) and a[45]["il"] < 0.8 and abs(a[45]["iu"] - 0.865) < abs(a[45]["il"] - 0.865)
        assert abs(a[5]["el"]) < 0.05
        assert act2["ekf"][0] < act2["dead reckoning"][0] / 5 and abs(act2["ekf"][0] - act2["ukf"][0]) < 0.02
        assert 2.0 < act2["ekf"][2] < 4.5
        assert act3[(120, "ukf")][0] < act3[(120, "ekf")][0] and act3[(10, "ekf")][0] < 4.5
        assert act4["correct"][2] == 0 and act4["∂bearing/∂θ = +1 instead of −1"][1] > 3 * act4["correct"][1]
        assert act4["bearing innovation not wrapped"][0] > 3 * act4["correct"][0]
        print("\nheadless checks passed")
        return 0

    animate(dict(act1=act1, keep=keep, act3=act3, act4=act4), args)
    return 0


# ----------------------------------------------------------------------------
def ellipse(m, C, k=2.0, n=60):
    w, V = np.linalg.eigh(C[:2, :2])
    t = np.linspace(0, 2 * np.pi, n)
    return m[:2, None] + V @ (k * np.sqrt(np.maximum(w, 0))[:, None] * np.vstack([np.cos(t), np.sin(t)]))


def animate(d, args):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    plt.rcParams.update({"font.size": 9})
    fig = plt.figure(figsize=(13.5, 7.6))
    gs = fig.add_gridspec(2, 2, hspace=0.34, wspace=0.18, left=0.06, right=0.97, top=0.9, bottom=0.07)
    axA, axB, axC, axD = (fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2))
    fig.suptitle("Lesson 9.4: the extended and unscented Kalman filters", fontsize=12, fontweight="bold")

    a = d["act1"][45]
    axA.plot(a["pts"][:, 0], a["pts"][:, 1], ".", color="#9aa2ad", ms=1.5, alpha=0.6, label="samples")
    for m, C, col, lab in ((a["mt"], a["Ct"], "#2a9d6f", "exact mean and 2σ"), (a["ml"], a["Cl"], "#d1242f", "linearised (EKF)"), (a["mu"], a["Cu"], "#2457d6", "unscented (UKF)")):
        e = ellipse(m, C)
        axA.plot(e[0], e[1], color=col, lw=1.6, ls="--" if col == "#2a9d6f" else "-", label=lab)
        axA.plot(*m, "o", color=col, ms=5)
    axA.set_aspect("equal"); axA.grid(alpha=0.3); axA.legend(fontsize=7, loc="upper left")
    axA.set_title("range 10 m, bearing σ 45°: the banana")
    axA.set_xlim(-2, 14); axA.set_ylim(-10, 10)

    X, E, Pd, DR = d["keep"]
    axB.plot(LMS[:, 0], LMS[:, 1], "k*", ms=11, label="landmarks")
    axB.plot(X[:, 0], X[:, 1], color="#1b1f24", lw=1, alpha=0.4, label="truth")
    lDR, = axB.plot([], [], color="#d9822b", lw=1.2, label="dead reckoning")
    lE, = axB.plot([], [], color="#2457d6", lw=1.4, label="EKF")
    ell, = axB.plot([], [], color="#2457d6", lw=1)
    axB.set_aspect("equal"); axB.set_xlim(-10, 10); axB.set_ylim(-10, 10); axB.grid(alpha=0.3); axB.legend(fontsize=7, loc="upper right")
    axB.set_title("EKF localisation among landmarks (2σ ellipse ×10)")

    t = np.arange(1, 301) * 0.1
    for kind, col in (("ekf", "#d1242f"), ("ukf", "#2457d6")):
        axC.semilogy(t, d["act3"][(120, kind)][4], color=col, lw=1.4, label=f"{kind.upper()}: median NEES")
    axC.axhline(3, color="#2a9d6f", ls="--", lw=1, label="consistent: 3")
    axC.set_xlabel("time (s)"); axC.set_ylabel("NEES"); axC.grid(alpha=0.3, which="both"); axC.legend(fontsize=7)
    axC.set_title("aligning heading from GPS, starting with heading σ 120°")

    tt = np.arange(1, 601) * 0.1
    for (name, v), col in zip(d["act4"].items(), ("#2a9d6f", "#d1242f", "#d9822b")):
        axD.semilogy(tt, np.maximum(v[3], 1e-3), color=col, lw=1.2, label=name)
    axD.set_xlabel("time (s)"); axD.set_ylabel("position error (m)"); axD.grid(alpha=0.3, which="both"); axD.legend(fontsize=7)
    axD.set_title("the classic bugs")

    Nf = 150

    def update(i):
        k = int((i + 1) / Nf * len(X))
        lDR.set_data(DR[:k, 0], DR[:k, 1]); lE.set_data(E[:k, 0], E[:k, 1])
        e = ellipse(E[k - 1], Pd[k - 1], k=20.0)
        ell.set_data(e[0], e[1])
        return []

    anim = FuncAnimation(fig, update, frames=Nf, interval=40, blit=False, repeat=not args.save)
    if args.save:
        print(f"saving {args.save} ...")
        anim.save(args.save, writer=PillowWriter(fps=25))
        print("done")
    else:
        plt.show()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=1, help="random seed for act 2")
    p.add_argument("--save", metavar="FILE.gif")
    p.add_argument("--headless", action="store_true")
    return run_all(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
