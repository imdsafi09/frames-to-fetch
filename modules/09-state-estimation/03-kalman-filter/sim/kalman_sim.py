"""Lesson 9.3 simulation: the Kalman filter.

In five acts:

  1. tracking a cart along a track from noisy position fixes (10 Hz, σ 0.5 m) with a constant-velocity
     Kalman filter: smoother positions, and a velocity it never measures;
  2. tuning the process noise q: lag through manoeuvres against noise;
  3. consistency: NEES and NIS over 100 runs, and what a wrong R or correlated noise does to them;
  4. fusion: an accelerometer (100 Hz, biased) and GPS (1 Hz, σ 1.5 m) with a 20 s GPS outage, with and
     without the bias in the state (10 runs);
  5. smoothing: the Rauch-Tung-Striebel smoother on act 4's data.

Usage
-----
    python kalman_sim.py
    python kalman_sim.py --seed 3
    python kalman_sim.py --save kalman.gif
    python kalman_sim.py --headless
"""

from __future__ import annotations

import argparse
import math
import sys

import numpy as np


def cv(dt, q):
    return np.array([[1, dt], [0, 1.0]]), q * np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]])


def chi2_interval(dof, z=1.959964):
    c = 2 / (9 * dof)
    return dof * (1 - c - z * math.sqrt(c)) ** 3, dof * (1 - c + z * math.sqrt(c)) ** 3


def kf_run(zs, F, Q, H, R, x0, P0, B=None, us=None, every=1):
    """Predict every step (with input us[k] if B is given); update with zs[k] when k % every == 0 and zs[k]
    is not NaN. Returns filtered xs, Ps and predicted xps, Pps (for smoothing), innovations and S."""
    n = len(x0)
    x, P = np.array(x0, float), np.array(P0, float)
    xs, Ps, xps, Pps, ys, Ss = [], [], [], [], [], []
    I = np.eye(n)
    for k in range(len(zs)):
        x = F @ x + (B @ np.atleast_1d(us[k]) if B is not None else 0)
        P = F @ P @ F.T + Q
        xps.append(x.copy()); Pps.append(P.copy())
        z = np.atleast_1d(zs[k])
        if k % every == 0 and not np.isnan(z).any():
            y = z - H @ x
            S = H @ P @ H.T + R
            K = P @ H.T @ np.linalg.inv(S)
            x = x + K @ y
            IKH = I - K @ H
            P = IKH @ P @ IKH.T + K @ R @ K.T
            ys.append(y); Ss.append(S)
        xs.append(x.copy()); Ps.append(P.copy())
    return np.array(xs), np.array(Ps), np.array(xps), np.array(Pps), ys, Ss


def rts(xs, Ps, xps, Pps, F):
    xss, Pss = xs.copy(), Ps.copy()
    for k in range(len(xs) - 2, -1, -1):
        C = Ps[k] @ F.T @ np.linalg.inv(Pps[k + 1])
        xss[k] = xs[k] + C @ (xss[k + 1] - xps[k + 1])
        Pss[k] = Ps[k] + C @ (Pss[k + 1] - Pps[k + 1]) @ C.T
    return xss, Pss


def cart_truth(dt=0.1, T=60.0):
    """A cart that cruises, speeds up, brakes, stops, reverses: piecewise-constant acceleration."""
    t = np.arange(0, T, dt)
    acc = np.zeros_like(t)
    for a, b, val in ((10, 12, 1.0), (25, 28, -1.0), (35, 36, -1.5), (45, 47, 1.0)):
        acc[(t >= a) & (t < b)] = val
    v = 1.0 + np.cumsum(acc) * dt
    p = np.cumsum(v) * dt
    return t, np.c_[p, v]


# ----------------------------------------------------------------------------- the acts
def run_all(args):
    rng = np.random.default_rng(args.seed)
    default = args.seed == 1
    H = np.array([[1.0, 0.0]])
    print("Lesson 9.3: the Kalman filter")

    # 1. tracking
    dt, r = 0.1, 0.5
    t, xt = cart_truth(dt)
    zs = xt[:, 0] + r * rng.standard_normal(len(t))
    F, Q = cv(dt, 1.0)
    xs, Ps, *_ = kf_run(zs, F, Q, H, np.array([[r**2]]), [zs[0], 0.0], np.diag([r**2, 4.0]))
    rms = lambda e: float(np.sqrt(np.mean(e**2)))
    fd = np.r_[np.nan, np.diff(zs) / dt]
    act1 = dict(raw=rms(zs - xt[:, 0]), kf=rms(xs[20:, 0] - xt[20:, 0]), vfd=rms(fd[20:] - xt[20:, 1]), vkf=rms(xs[20:, 1] - xt[20:, 1]))
    K_hist = []
    P = np.diag([r**2, 4.0])
    for _ in range(100):
        Pm = F @ P @ F.T + Q
        K = Pm @ H.T / (Pm[0, 0] + r**2)
        P = (np.eye(2) - K @ H) @ Pm
        K_hist.append(K.ravel())
    K_hist = np.array(K_hist)
    settle = int(np.argmax(np.all(np.abs(K_hist - K_hist[-1]) < 0.01 * np.abs(K_hist[-1]), axis=1)))
    print(f"\n1. a cart on a track, position fixes at 10 Hz with σ {r} m; a constant-velocity filter with q = 1 m²/s³")
    print(f"   position:  raw fixes RMS {act1['raw']:.3f} m     filtered RMS {act1['kf']:.3f} m")
    print(f"   velocity:  differencing the fixes RMS {act1['vfd']:.2f} m/s     filter (never measures it) RMS {act1['vkf']:.3f} m/s")
    print(f"   the gain settles to K = ({K_hist[-1][0]:.3f}, {K_hist[-1][1]:.3f} /s) within 1 % after {settle + 1} steps"
          f" ({(settle + 1) * dt:.1f} s); steady σ_position {math.sqrt(P[0, 0]):.3f} m, σ_velocity {math.sqrt(P[1, 1]):.3f} m/s")

    # 2. tuning q
    print("\n2. tuning the process noise q (the cart's manoeuvres are not in the model)")
    print("   q (m²/s³)    RMS position   worst position   RMS velocity   mean NEES (consistent: 2)")
    act2 = {}
    for q in (0.001, 0.01, 0.1, 1.0, 10.0, 100.0):
        F2, Q2 = cv(dt, q)
        e_runs, n_runs, w_runs, v_runs = [], [], [], []
        for k in range(30):
            z2 = xt[:, 0] + r * np.random.default_rng(100 + k).standard_normal(len(t))
            x2, P2, *_ = kf_run(z2, F2, Q2, H, np.array([[r**2]]), [z2[0], 0.0], np.diag([r**2, 4.0]))
            e = xt[50:] - x2[50:]
            e_runs.append(np.mean(e[:, 0] ** 2)); v_runs.append(np.mean(e[:, 1] ** 2)); w_runs.append(np.max(np.abs(e[:, 0])))
            n_runs.append(np.mean([ee @ np.linalg.solve(PP, ee) for ee, PP in zip(e, P2[50:])]))
        act2[q] = (math.sqrt(np.mean(e_runs)), float(np.mean(w_runs)), math.sqrt(np.mean(v_runs)), float(np.mean(n_runs)))
        print(f"   {q:8g}      {act2[q][0]:6.3f} m       {act2[q][1]:6.3f} m        {act2[q][2]:6.3f} m/s      {act2[q][3]:8.1f}")

    # 3. consistency
    runs, T3, qt = 100, 300, 0.5
    F3, Q3 = cv(dt, qt)
    Lq = np.linalg.cholesky(Q3)
    lo, hi = (b / runs for b in chi2_interval(2 * runs))
    lo1, hi1 = (b / runs for b in chi2_interval(runs))
    print(f"\n3. consistency: {runs} runs of {T3} steps of a true constant-velocity target (q = {qt}), position σ {r} m.")
    print(f"   95 % bounds for the average over {runs} runs: NEES [{lo:.2f}, {hi:.2f}] (n = 2), NIS [{lo1:.2f}, {hi1:.2f}] (m = 1)")
    print("   filter                                       mean NEES   steps inside   mean NIS   steps inside   RMS position")
    truth, meas_w, meas_c = [], [], []
    for k in range(runs):
        g = np.random.default_rng(2000 + k)
        x, X = np.array([0.0, 1.0]), []
        for _ in range(T3):
            x = F3 @ x + Lq @ g.standard_normal(2)
            X.append(x)
        X = np.array(X)
        truth.append(X)
        meas_w.append(X[:, 0] + r * g.standard_normal(T3))
        phi = math.exp(-dt / 2.0)
        c = np.empty(T3); c[0] = r * g.standard_normal()
        for i in range(1, T3):
            c[i] = phi * c[i - 1] + r * math.sqrt(1 - phi**2) * g.standard_normal()
        meas_c.append(X[:, 0] + c)
    act3 = {}
    for name, R3, meas in (("correct model", r**2, meas_w), ("R too small (σ assumed 0.25 m)", 0.25**2, meas_w),
                           ("R too large (σ assumed 1 m)", 1.0, meas_w), ("correlated noise (τ 2 s), R correct", r**2, meas_c)):
        NE, NI, E = np.zeros(T3), np.zeros(T3), []
        for X, Z in zip(truth, meas):
            x3, P3, _, _, ys, Ss = kf_run(Z, F3, Q3, H, np.array([[R3]]), X[0], np.eye(2) * 1e-4)
            e = X - x3
            NE += [ee @ np.linalg.solve(PP, ee) for ee, PP in zip(e, P3)]
            NI += [float(y @ np.linalg.solve(S, y)) for y, S in zip(ys, Ss)]
            E.append(np.mean(e[:, 0] ** 2))
        NE /= runs; NI /= runs
        act3[name] = (NE.mean(), np.mean((NE > lo) & (NE < hi)), NI.mean(), np.mean((NI > lo1) & (NI < hi1)), math.sqrt(np.mean(E)), NE, NI)
        a = act3[name]
        print(f"   {name:42s}   {a[0]:7.2f}     {100 * a[1]:5.1f} %       {a[2]:6.2f}     {100 * a[3]:5.1f} %       {a[4]:.3f} m")

    # 4. fusion
    d4, T4, runs4 = 0.01, 120.0, 10
    t4 = np.arange(0, T4, d4)
    a_true = 0.6 * np.sin(2 * np.pi * t4 / 23) + 0.4 * np.sin(2 * np.pi * t4 / 7.3)
    v_true = 2.0 + np.cumsum(a_true) * d4
    p_true = np.cumsum(v_true) * d4
    bias, s_acc, s_gps = 0.05, 0.1, 1.5
    every = int(1 / d4)
    outage = (t4 >= 60) & (t4 < 80)
    after = t4 >= 20
    F4 = np.array([[1, d4], [0, 1.0]]); B4 = np.array([[d4**2 / 2], [d4]])
    Q4 = (s_acc**2) * B4 @ B4.T + np.diag([0, 1e-6])
    H4 = np.array([[1.0, 0.0]]); R4 = np.array([[s_gps**2]])
    F5 = np.array([[1, d4, -d4**2 / 2], [0, 1, -d4], [0, 0, 1.0]]); B5 = np.array([[d4**2 / 2], [d4], [0.0]])
    Q5 = (s_acc**2) * B5 @ B5.T + np.diag([0, 1e-6, (1e-4) ** 2 * d4])
    H5 = np.array([[1.0, 0, 0]])
    names = ("accelerometer alone (dead reckoning)", "GPS alone (last fix held)", "Kalman: accelerometer input, no bias state",
             "Kalman: with the bias in the state", "RTS smoother on the same data (act 5)")
    sq = {n: [[], [], [], []] for n in names}
    keep, bias_rows, cover = None, [], []
    for run in range(runs4):
        g = rng if run == 0 else np.random.default_rng(700 + run)
        a_meas = a_true + bias + s_acc * g.standard_normal(len(t4))
        gps = np.full(len(t4), np.nan)
        idx = np.arange(0, len(t4), every)
        gps[idx] = p_true[idx] + s_gps * g.standard_normal(len(idx))
        gps_used = np.where(outage, np.nan, gps)
        p_dr = np.cumsum(2.0 + np.cumsum(a_meas) * d4) * d4
        last, p_gps = np.nan, np.empty(len(t4))
        for k in range(len(t4)):
            if not np.isnan(gps_used[k]):
                last = gps_used[k]
            p_gps[k] = last
        xa, Pa, *_ = kf_run(gps_used, F4, Q4, H4, R4, [p_true[0], 2.0], np.diag([1.0, 0.1]), B4, a_meas)
        xb, Pb, xpb, Ppb, _, _ = kf_run(gps_used, F5, Q5, H5, R4, [p_true[0], 2.0, 0.0], np.diag([1.0, 0.1, 0.1**2]), B5, a_meas)
        xsm, Psm = rts(xb, Pb, xpb, Ppb, F5)
        for n, p in zip(names, (p_dr, p_gps, xa[:, 0], xb[:, 0], xsm[:, 0])):
            e = p - p_true
            sq[n][0].append(np.mean(e[after] ** 2)); sq[n][1].append(np.mean(e[outage] ** 2))
            sq[n][2].append(np.max(np.abs(e[outage]))); sq[n][3].append(abs(e[-1]))
        bias_rows.append((xb[int(30 / d4), 2], xb[int(60 / d4) - 1, 2], math.sqrt(Pb[int(60 / d4) - 1, 2, 2])))
        k80 = int(80 / d4) - 1
        cover.append(abs(xb[k80, 0] - p_true[k80]) < 2 * math.sqrt(Pb[k80, 0, 0]))
        if run == 0:
            keep = dict(gps_used=gps_used, xa=xa, xb=xb, Pb=Pb, xsm=xsm, Psm=Psm, p_dr=p_dr)
    act4 = {n: (math.sqrt(np.mean(v[0])), math.sqrt(np.mean(v[1])), float(np.mean(v[2])), float(np.mean(v[3]))) for n, v in sq.items()}
    print(f"\n4. fusion: accelerometer at 100 Hz (bias {bias} m/s², noise σ {s_acc} m/s²) and GPS at 1 Hz (σ {s_gps} m), 120 s,"
          f"\n   GPS lost from 60 s to 80 s; {runs4} runs")
    print("   estimator                                  RMS (20-120 s)   RMS in the outage   worst in the outage   error at 120 s")
    for n in names:
        a = act4[n]
        print(f"   {n:42s}  {a[0]:8.2f} m       {a[1]:8.2f} m          {a[2]:8.2f} m         {a[3]:7.2f} m")
    br = np.array(bias_rows)
    Pb, xsm, Psm = keep["Pb"], keep["xsm"], keep["Psm"]
    print(f"   the bias state (mean of runs): {br[:, 0].mean():.4f} m/s² at 30 s, {br[:, 1].mean():.4f} at 60 s (true {bias});"
          f" the filter's σ then {br[:, 2].mean():.4f}")
    print(f"   at the end of the outage the filter's 2σ is {2 * math.sqrt(Pb[int(80 / d4) - 1, 0, 0]):.2f} m;"
          f" the true error was inside it in {sum(cover)} of {runs4} runs")

    # 5. smoother
    print("\n5. smoothing: the RTS smoother runs backwards over the whole record, so the outage is bridged from both ends:")
    ff, ss = act4[names[3]], act4[names[4]]
    print(f"   RMS in the outage: filtered {ff[1]:.2f} m, smoothed {ss[1]:.2f} m;  over 20-120 s: {ff[0]:.2f} m against {ss[0]:.2f} m")
    print(f"   σ at the middle of the outage: smoothed {math.sqrt(Psm[int(70 / d4), 0, 0]):.2f} m, filtered {math.sqrt(Pb[int(70 / d4), 0, 0]):.2f} m")

    if args.headless:
        assert act1["kf"] < 0.6 * act1["raw"] and act1["vkf"] < 0.1 * act1["vfd"]
        q = act2
        best = min(q, key=lambda k: q[k][0])
        assert best in (0.1, 1.0) and q[0.001][1] > 3 * q[best][1] and q[100.0][0] > 1.5 * q[best][0]
        c, sm, lg, co = (act3[k] for k in act3)
        assert lo < c[0] < hi and lo1 < c[2] < hi1 and c[1] > 0.85
        assert sm[0] > hi and sm[2] > hi1 and lg[2] < lo1                 # NIS catches a wrong R
        assert co[0] > hi and co[2] < lo1                                 # correlated noise: real errors large, innovations small
        dr, go, na, wb, sm5 = (act4[k] for k in names)
        assert dr[3] > 100 and wb[0] < na[0] / 3 and wb[1] < na[1] / 3 and wb[0] < go[0]
        assert sm5[1] < wb[1] and sm5[0] < wb[0]
        assert abs(br[:, 1].mean() - bias) < 0.01 and sum(cover) >= 8
        print("\nheadless checks passed")
        return 0

    animate(dict(t=t, xt=xt, zs=zs, xs=xs, Ps=Ps, act2=act2, act3=act3, bounds=(lo, hi), t4=t4, p_true=p_true, gps=keep["gps_used"],
                 xa=keep["xa"], xb=keep["xb"], Pb=Pb, xsm=xsm, p_dr=keep["p_dr"]), args)
    return 0


# ----------------------------------------------------------------------------
def animate(d, args):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    plt.rcParams.update({"font.size": 9})
    fig = plt.figure(figsize=(13.5, 7.6))
    gs = fig.add_gridspec(2, 2, hspace=0.34, wspace=0.18, left=0.06, right=0.97, top=0.9, bottom=0.07)
    axA, axB, axC, axD = (fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2))
    fig.suptitle("Lesson 9.3: the Kalman filter", fontsize=12, fontweight="bold")

    t, xt, zs, xs, Ps = d["t"], d["xt"], d["zs"], d["xs"], d["Ps"]
    axA.plot(t, xt[:, 1], color="#1b1f24", lw=1.5, label="true velocity")
    fdv = np.r_[np.nan, np.diff(zs) / (t[1] - t[0])]
    axA.plot(t, fdv, color="#9aa2ad", lw=0.4, alpha=0.3, label="differenced fixes")
    lv, = axA.plot([], [], color="#2457d6", lw=1.6, label="Kalman estimate ± 2σ")
    band = [None]
    axA.set_xlim(0, t[-1]); axA.set_ylim(-3, 6); axA.grid(alpha=0.3); axA.legend(fontsize=7, loc="upper right")
    axA.set_xlabel("time (s)"); axA.set_ylabel("velocity (m/s)"); axA.set_title("velocity from position fixes alone (σ 0.5 m at 10 Hz)")

    qs = sorted(d["act2"])
    axB.semilogx(qs, [d["act2"][q][0] for q in qs], "o-", color="#2457d6", label="RMS position")
    axB.semilogx(qs, [d["act2"][q][1] for q in qs], "s--", color="#d1242f", label="worst position (lag in manoeuvres)")
    axB.axhline(0.5, color="#9aa2ad", ls=":", lw=1, label="raw fix σ")
    axB.set_xlabel("process noise q (m²/s³)"); axB.set_ylabel("error (m)"); axB.grid(alpha=0.3, which="both"); axB.legend(fontsize=7)
    axB.set_ylim(0, 2.0); axB.set_title("tuning q: too small lags, too large is noisy")

    lo, hi = d["bounds"]
    cols = ["#2a9d6f", "#d1242f", "#2457d6", "#d9822b"]
    for (name, a), col in zip(d["act3"].items(), cols):
        axC.semilogy(np.arange(1, len(a[5]) + 1), a[5], color=col, lw=1.2, label=name)
    axC.axhspan(lo, hi, color="#2a9d6f", alpha=0.12, label="95 % bounds")
    axC.set_xlabel("step"); axC.set_ylabel("NEES averaged over 100 runs"); axC.grid(alpha=0.3, which="both"); axC.legend(fontsize=7, loc="upper right")
    axC.set_ylim(0.3, 50); axC.set_title("consistency: does the filter's P match its real errors?")

    t4, pt = d["t4"], d["p_true"]
    axD.axvspan(60, 80, color="#9aa2ad", alpha=0.2, label="GPS outage")
    lg, = axD.plot([], [], ".", color="#9aa2ad", ms=3, label="GPS fixes (error)")
    la, = axD.plot([], [], color="#d9822b", lw=1.2, label="Kalman, no bias state")
    lb, = axD.plot([], [], color="#2457d6", lw=1.4, label="Kalman, with bias state")
    ls, = axD.plot([], [], color="#2a9d6f", lw=1.4, label="RTS smoother")
    axD.set_xlim(0, 120); axD.set_ylim(-12, 12); axD.grid(alpha=0.3); axD.legend(fontsize=7, loc="lower left", ncol=2)
    axD.set_xlabel("time (s)"); axD.set_ylabel("position error (m)"); axD.set_title("accelerometer + GPS, with a 20 s outage")

    Nf = 150

    def update(i):
        k = int((i + 1) / Nf * len(t))
        lv.set_data(t[:k], xs[:k, 1])
        if band[0] is not None:
            band[0].remove()
        sd = 2 * np.sqrt(Ps[:k, 1, 1])
        band[0] = axA.fill_between(t[:k], xs[:k, 1] - sd, xs[:k, 1] + sd, color="#2457d6", alpha=0.18, lw=0)
        m = int((i + 1) / Nf * len(t4))
        g = ~np.isnan(d["gps"][:m])
        lg.set_data(t4[:m][g], (d["gps"][:m] - pt[:m])[g])
        la.set_data(t4[:m], d["xa"][:m, 0] - pt[:m]); lb.set_data(t4[:m], d["xb"][:m, 0] - pt[:m])
        if i == Nf - 1:
            ls.set_data(t4, d["xsm"][:, 0] - pt)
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
    p.add_argument("--seed", type=int, default=1, help="random seed for acts 1 and 4")
    p.add_argument("--save", metavar="FILE.gif")
    p.add_argument("--headless", action="store_true")
    return run_all(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
