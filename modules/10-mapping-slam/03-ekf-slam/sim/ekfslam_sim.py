"""Lesson 10.3 simulation: EKF-SLAM.

A robot drives two laps of a loop through a field of 24 point landmarks (poles), measuring range and bearing
to every landmark within 3 m. One extended Kalman filter estimates the robot's pose and every landmark's
position together. In six acts:

  1. SLAM against dead reckoning, and what happens when the loop closes;
  2. correlations: the map knows itself far better than it knows where it is;
  3. consistency: does the filter's covariance match its real error? (Monte Carlo NEES)
  4. unknown data association: Euclidean against Mahalanobis nearest neighbour, in a sparse and a dense field;
  5. the cost: time and memory against the number of landmarks;
  6. landmark initialisation and the first observation.

Usage
-----
    python ekfslam_sim.py
    python ekfslam_sim.py --seed 3
    python ekfslam_sim.py --save ekfslam.gif
    python ekfslam_sim.py --headless
"""

from __future__ import annotations

import argparse
import math
import sys
import time

import numpy as np

DT = 0.1
R_MAX = 3.0
FOV = math.radians(360)                                  # sensor field of view, centred on the heading
Q = np.diag([0.10 ** 2, math.radians(2) ** 2])
M = np.diag([0.10 ** 2, math.radians(5) ** 2])          # noise on (v, ω)
WP = [(4, 3), (16, 3), (17.5, 5), (17.5, 9), (16, 11), (4, 11), (2.5, 9), (2.5, 5)]
CHI2_99 = 9.21


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def landmarks(dense=False, seed=7):
    """24 poles scattered over 20 × 14 m, at least 0.8 m from the route; dense: each pole gets a twin 0.6 m away."""
    g = np.random.default_rng(seed)
    route = np.array(WP + [WP[0]], float)

    def far_from_route(p):
        for a, b in zip(route, route[1:]):
            t = np.clip(np.dot(p - a, b - a) / np.dot(b - a, b - a), 0, 1)
            if np.linalg.norm(p - (a + t * (b - a))) < 0.8:
                return False
        return True

    pts = []
    while len(pts) < 24:
        p = g.uniform([0.5, 0.5], [19.5, 13.5])
        if far_from_route(p) and all(np.linalg.norm(p - q) > 1.5 for q in pts):
            pts.append(p)
    pts = np.array(pts)
    if dense:
        a = g.uniform(0, 2 * np.pi, len(pts))
        pts = np.vstack([pts, pts + 0.6 * np.c_[np.cos(a), np.sin(a)]])
    return pts


# ----------------------------------------------------------------------------- the filter
def motion(p, u):
    return np.array([p[0] + u[0] * DT * math.cos(p[2]), p[1] + u[0] * DT * math.sin(p[2]), float(wrap(p[2] + u[1] * DT))])


def predict(mu, S, u):
    th, v = mu[2], u[0]
    G = np.array([[1, 0, -v * DT * math.sin(th)], [0, 1, v * DT * math.cos(th)], [0, 0, 1.0]])
    V = np.array([[DT * math.cos(th), 0], [DT * math.sin(th), 0], [0, DT]])
    mu = mu.copy()
    mu[:3] = motion(mu[:3], u)
    S = S.copy()
    S[:3, :] = G @ S[:3, :]
    S[:, :3] = S[:, :3] @ G.T
    S[:3, :3] += V @ M @ V.T
    return mu, S


def h_and_H(mu, j):
    dx, dy = mu[3 + 2 * j] - mu[0], mu[4 + 2 * j] - mu[1]
    q = dx * dx + dy * dy
    s = math.sqrt(q)
    H = np.zeros((2, len(mu)))
    H[:, :3] = [[-dx / s, -dy / s, 0], [dy / q, -dx / q, -1]]
    H[:, 3 + 2 * j:5 + 2 * j] = [[dx / s, dy / s], [-dy / q, dx / q]]
    return np.array([s, float(wrap(math.atan2(dy, dx) - mu[2]))]), H


def update(mu, S, z, j):
    zh, H = h_and_H(mu, j)
    nu = z - zh
    nu[1] = wrap(nu[1])
    PHt = S @ H.T
    K = PHt @ np.linalg.inv(H @ PHt + Q)
    mu = mu + K @ nu
    mu[2] = wrap(mu[2])
    S = S - K @ PHt.T
    return mu, 0.5 * (S + S.T)


def add(mu, S, z):
    x, y, th = mu[:3]
    a = th + z[1]
    c, s = math.cos(a), math.sin(a)
    Gr = np.array([[1, 0, -z[0] * s], [0, 1, z[0] * c]])
    Gz = np.array([[c, -z[0] * s], [s, z[0] * c]])
    n = len(mu)
    out = np.zeros((n + 2, n + 2))
    out[:n, :n] = S
    cr = Gr @ S[:3, :]
    out[n:, :n], out[:n, n:] = cr, cr.T
    out[n:, n:] = Gr @ S[:3, :3] @ Gr.T + Gz @ Q @ Gz.T
    return np.r_[mu, x + z[0] * c, y + z[0] * s], out


def mahal(mu, S, z):
    n = (len(mu) - 3) // 2
    d2 = np.full(n, np.inf)
    for j in range(n):
        zh, H = h_and_H(mu, j)
        nu = z - zh
        nu[1] = wrap(nu[1])
        d2[j] = nu @ np.linalg.solve(H @ S @ H.T + Q, nu)
    return d2


# ----------------------------------------------------------------------------- one run
def controls(T):
    """The true path and the commanded (v, ω) for T seconds of the loop."""
    x = np.array([4.0, 3.0, 0.0])
    wi = 1
    xs, us = [], []
    for _ in range(int(round(T / DT))):
        tgt = np.array(WP[wi])
        if np.hypot(*(tgt - x[:2])) < 0.5:
            wi = (wi + 1) % len(WP)
            tgt = np.array(WP[wi])
        he = float(wrap(math.atan2(tgt[1] - x[1], tgt[0] - x[0]) - x[2]))
        u = np.array([0.6, float(np.clip(1.5 * he, -0.8, 0.8))])
        x = motion(x, u)
        xs.append(x)
        us.append(u)
    return np.array(xs), np.array(us)


def run(lms, seed, T=170.0, assoc="known", snap_every=None, Mtrue=M):
    """EKF-SLAM along the loop. assoc: 'known', 'mahal' or 'euclid'. Returns a dict of histories."""
    g = np.random.default_rng(seed)
    xs, us = controls(T)
    mu, S = np.array([4.0, 3.0, 0.0]), np.zeros((3, 3))
    dr = mu.copy()
    ids = []                       # true landmark index of each state landmark (for scoring)
    seen_at = {}
    hist = dict(t=[], err=[], sig=[], dr_err=[], nees=[], snaps=[], wrong=0, made=0, closure=None)
    Lsq = np.linalg.cholesky(Mtrue)
    first_lap = set()
    for k in range(len(xs)):
        un = us[k] + Lsq @ g.standard_normal(2)       # the odometry the robot measures
        mu, S = predict(mu, S, un)
        dr = motion(dr, un)
        x = xs[k]
        t = (k + 1) * DT
        d = lms - x[:2]
        r = np.hypot(d[:, 0], d[:, 1])
        brg = wrap(np.arctan2(d[:, 1], d[:, 0]) - x[2])
        vis = np.flatnonzero((r < R_MAX) & (np.abs(brg) <= FOV / 2))
        sig_before = math.sqrt(S[0, 0] + S[1, 1])
        closed_now = False
        for i in vis:
            z = np.array([r[i] + 0.1 * g.standard_normal(), float(wrap(math.atan2(d[i, 1], d[i, 0]) - x[2] + math.radians(2) * g.standard_normal()))])
            if assoc == "known":
                j = ids.index(i) if i in ids else -1
            elif assoc == "mahal":
                d2 = mahal(mu, S, z)
                if len(d2) and d2.min() < CHI2_99:
                    j = int(d2.argmin())
                elif len(d2) and d2.min() < 25.0:
                    continue                                   # ambiguous: neither match nor new
                else:
                    j = -1
            else:                                              # euclid: nearest estimated landmark within 1 m
                p = mu[:2] + z[0] * np.array([math.cos(mu[2] + z[1]), math.sin(mu[2] + z[1])])
                L = mu[3:].reshape(-1, 2)
                dd = np.hypot(*(L - p).T) if len(L) else np.array([])
                j = int(dd.argmin()) if len(dd) and dd.min() < 1.0 else -1
            if j < 0:
                mu, S = add(mu, S, z)
                ids.append(i)
                hist["made"] += 1
                if t < 30:
                    first_lap.add(i)
                seen_at[i] = t
            else:
                if ids[j] != i:
                    hist["wrong"] += 1
                if hist["closure"] is None and t > 60 and ids[j] in first_lap and t - seen_at.get(ids[j], t) > 30:
                    closed_now = True
                seen_at[ids[j]] = t
                mu, S = update(mu, S, z, j)
        if closed_now:
            hist["closure"] = (t, sig_before, math.sqrt(S[0, 0] + S[1, 1]), math.degrees(math.sqrt(S[2, 2])))
        e = np.array([x[0] - mu[0], x[1] - mu[1], float(wrap(x[2] - mu[2]))])
        hist["t"].append(t)
        hist["err"].append(e)
        hist["sig"].append(np.sqrt(np.diag(S[:3, :3])))
        hist["dr_err"].append(math.hypot(x[0] - dr[0], x[1] - dr[1]))
        hist["nees"].append(float(e @ np.linalg.solve(S[:3, :3] + 1e-12 * np.eye(3), e)))
        if snap_every and k % snap_every == 0:
            hist["snaps"].append((t, x.copy(), mu.copy(), S.copy(), dr.copy(), list(ids)))
    for key in ("t", "err", "sig", "dr_err", "nees"):
        hist[key] = np.array(hist[key])
    hist.update(mu=mu, S=S, ids=ids, xs=xs, dr=dr)
    return hist


def lm_errors(h, lms):
    L = h["mu"][3:].reshape(-1, 2)
    return np.hypot(*(L - lms[h["ids"]]).T)


def chi2_ppf(p, k):
    z = {0.025: -1.959964, 0.975: 1.959964}[p]
    return k * (1 - 2 / (9 * k) + z * math.sqrt(2 / (9 * k))) ** 3


# ----------------------------------------------------------------------------- the acts
def run_all(args):
    default = args.seed == 1
    lms = landmarks()
    print("Lesson 10.3: EKF-SLAM")
    print(f"{len(lms)} landmarks in 20 × 14 m; range-bearing sensor, {R_MAX:.0f} m, σ 0.10 m and 2°; odometry noise σ 0.10 m/s"
          " and 5°/s; two laps of a 37 m loop at 0.6 m/s (170 s)")

    # 1. SLAM vs dead reckoning, loop closure
    h = run(lms, args.seed, snap_every=10)
    print("\n1. SLAM against dead reckoning (known data association)")
    print("   time    dead-reckoning error   SLAM error   SLAM σ (position, heading)")
    for tt in (20, 40, 60, 80, 120, 170):
        k = int(round(tt / DT)) - 1
        e, sg = h["err"][k], h["sig"][k]
        print(f"   {tt:4.0f} s       {h['dr_err'][k]:6.2f} m         {math.hypot(e[0], e[1]):5.2f} m     "
              f"{math.hypot(sg[0], sg[1]):5.2f} m, {math.degrees(sg[2]):4.1f}°")
    slam_mean = float(np.mean(np.hypot(h["err"][:, 0], h["err"][:, 1])))
    print(f"   mean over the run: dead reckoning {h['dr_err'].mean():.2f} m, SLAM {slam_mean:.2f} m;"
          f" SLAM within its own 2σ {100 * np.mean(np.hypot(h['err'][:, 0], h['err'][:, 1]) < 2 * np.hypot(h['sig'][:, 0], h['sig'][:, 1])):.0f} % of the time")
    le = lm_errors(h, lms)
    print(f"   landmarks mapped: {len(h['ids'])} of {len(lms)}; their error: RMS {np.sqrt(np.mean(le ** 2)):.3f} m, worst {le.max():.3f} m")
    if h["closure"]:
        t, a, b, c = h["closure"]
        print(f"   loop closure at t = {t:.1f} s (a landmark from the start seen again): position σ {a:.3f} m → {b:.3f} m in one step, heading σ now {c:.2f}°")
    sig_lm = [math.sqrt(h["S"][3 + 2 * j, 3 + 2 * j] + h["S"][4 + 2 * j, 4 + 2 * j]) for j in range(len(h["ids"]))]
    print(f"   landmark σ at the end: {min(sig_lm):.3f} to {max(sig_lm):.3f} m")

    # 2. correlations
    print("\n2. correlations: how sure the map is of each landmark's position, and of the vector between two of them")
    print("   time    mean |correlation| of landmark x's   σ of a landmark (mean)   σ of the vector to its nearest neighbour (mean)")
    act2 = []
    for t, x, mu, S, dr, ids in h["snaps"]:
        if round(t) not in (30, 60, 100, 170) and abs(t - h["snaps"][-1][0]) > 1e-9:
            continue
        n = len(ids)
        if n < 2:
            continue
        sd = np.sqrt(np.diag(S))
        C = S / np.outer(sd, sd)
        xi = 3 + 2 * np.arange(n)
        cc = np.abs(C[np.ix_(xi, xi)])[~np.eye(n, dtype=bool)].mean()
        absig = np.mean([math.sqrt(S[a, a] + S[a + 1, a + 1]) for a in xi])
        L = mu[3:].reshape(-1, 2)
        D = np.hypot(*(L[:, None] - L[None]).transpose(2, 0, 1)) + np.diag(np.full(n, np.inf))
        rel = []
        for i in range(n):
            j = int(D[i].argmin())
            a, b = 3 + 2 * i, 3 + 2 * j
            Dc = S[a:a + 2, a:a + 2] + S[b:b + 2, b:b + 2] - S[a:a + 2, b:b + 2] - S[b:b + 2, a:a + 2]
            rel.append(math.sqrt(np.trace(Dc)))
        act2.append((t, cc, absig, float(np.mean(rel))))
        print(f"   {t:5.0f} s          {cc:5.3f}                          {absig:5.3f} m                {np.mean(rel):5.3f} m")

    # 3. consistency
    N = 24 if not args.headless else 16
    print(f"\n3. consistency: the robot pose's NEES averaged over {N} runs (a consistent filter averages 3)")
    lo, hi = chi2_ppf(0.025, 3 * N) / N, chi2_ppf(0.975, 3 * N) / N
    act3 = {}
    for name, Mt in (("odometry noise as modelled", M), ("heading noise 2× the model", np.diag([M[0, 0], 4 * M[1, 1]]))):
        NE = np.mean([run(lms, 100 + s, Mtrue=Mt)["nees"] for s in range(N)], axis=0)
        w = [NE[(h["t"] > a) & (h["t"] <= b)].mean() for a, b in ((0, 60), (60, 120), (120, 170))]
        inside = np.mean((NE > lo) & (NE < hi))
        act3[name] = (w, inside)
        print(f"   {name:28s} mean NEES  0–60 s {w[0]:5.1f}   60–120 s {w[1]:5.1f}   120–170 s {w[2]:5.1f}"
              f"   inside the 95 % band [{lo:.2f}, {hi:.2f}]: {100 * inside:3.0f} % of the time")

    # 4. data association
    print("\n4. unknown data association (one run each)")
    print("   field                   association           wrong matches   landmarks made   final pose error   landmark RMS")
    act4 = {}
    for field, L in (("24 poles", lms), ("24 pairs, 0.6 m apart", landmarks(dense=True))):
        for name in ("known", "euclid", "mahal"):
            hh = run(L, args.seed, assoc=name)
            fe = float(np.hypot(*hh["err"][-1][:2]))
            lerr = float(np.sqrt(np.mean(lm_errors(hh, L) ** 2)))
            act4[(field, name)] = (hh["wrong"], hh["made"], fe, lerr)
            label = {"known": "known (oracle)", "euclid": "Euclidean NN, 1 m", "mahal": "Mahalanobis NN, gated"}[name]
            print(f"   {field:22s}  {label:22s}  {hh['wrong']:5d}           {hh['made']:4d} of {len(L)}       {fe:6.2f} m          {lerr:6.2f} m")

    # 5. cost
    print("\n5. the cost of one update, against the number of landmarks")
    print("   landmarks   state size   covariance memory   time per update")
    act5 = []
    g = np.random.default_rng(0)
    for n in (25, 50, 100, 200, 400, 800):
        m = 3 + 2 * n
        A = g.standard_normal((m, m)) / m
        S = A @ A.T + np.eye(m)
        mu = np.r_[0.0, 0.0, 0.0, g.uniform(-10, 10, 2 * n)]
        reps = max(3, int(2000 / n))
        t0 = time.perf_counter()
        for _ in range(reps):
            update(mu, S, np.array([5.0, 0.1]), 0)
        el = (time.perf_counter() - t0) / reps * 1000
        act5.append((n, el))
        print(f"   {n:6d}      {m:6d}        {m * m * 8 / 2 ** 20:8.2f} MiB        {el:7.3f} ms")

    # 6. initialisation
    print("\n6. a new landmark's first estimate: its σ comes from the robot's σ and the sensor's, and it is correlated with the robot")
    mu0, S0 = np.array([0.0, 0.0, 0.0]), np.diag([0.2 ** 2, 0.2 ** 2, math.radians(5) ** 2])
    for r in (1.0, 2.0, 3.0):
        m2, S2 = add(mu0, S0, np.array([r, 0.0]))
        c = S2[4, 2] / math.sqrt(S2[4, 4] * S2[2, 2])
        print(f"   at {r:.0f} m: σ along the beam {math.sqrt(S2[3, 3]):.3f} m, across it {math.sqrt(S2[4, 4]):.3f} m;"
              f" correlation of its across-beam position with the robot's heading {c:.2f}")

    if args.headless:
        k = len(h["t"]) - 1
        assert h["dr_err"].mean() > 2 * slam_mean
        assert h["closure"] is not None and h["closure"][2] < 0.75 * h["closure"][1]
        assert len(h["ids"]) >= 20 and np.sqrt(np.mean(le ** 2)) < 0.8
        assert act2[-1][1] > act2[0][1] and act2[-1][3] < act2[-1][2]
        good, bad = act3["odometry noise as modelled"][0], act3["heading noise 2× the model"][0]
        assert good[0] < 4.5 and good[2] > good[0] and bad[2] > 2 * good[2]
        assert act4[("24 pairs, 0.6 m apart", "euclid")][0] > act4[("24 pairs, 0.6 m apart", "mahal")][0]
        assert act4[("24 poles", "mahal")][1] <= act4[("24 poles", "known")][1] + 2
        assert act5[-1][1] > 20 * act5[0][1]
        print("\nheadless checks passed")
        return 0

    animate(h, lms, args)
    return 0


# ----------------------------------------------------------------------------
def animate(h, lms, args):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    plt.rcParams.update({"font.size": 9})
    fig = plt.figure(figsize=(13.5, 7.4))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.45, 1, 1], hspace=0.35, wspace=0.3, left=0.04, right=0.98, top=0.9, bottom=0.08)
    axM = fig.add_subplot(gs[:, 0])
    axC = fig.add_subplot(gs[0, 1])
    axN = fig.add_subplot(gs[0, 2])
    axS = fig.add_subplot(gs[1, 1:])
    fig.suptitle("Lesson 10.3: EKF-SLAM", fontsize=12, fontweight="bold")
    axM.plot(lms[:, 0], lms[:, 1], "k+", ms=8, label="true landmarks")
    axM.plot(h["xs"][:, 0], h["xs"][:, 1], color="#9aa2ad", lw=1, label="true path")
    est, = axM.plot([], [], color="#2457d6", lw=1.4, label="SLAM estimate")
    drl, = axM.plot([], [], color="#d9822b", lw=1.2, label="dead reckoning")
    lmd, = axM.plot([], [], "o", color="#2457d6", ms=4)
    ell = [axM.plot([], [], color="#2457d6", lw=0.8)[0] for _ in range(len(lms) + 1)]
    rob, = axM.plot([], [], "o", color="#d1242f", ms=7)
    axM.set_aspect("equal"); axM.set_xlim(-1, 21); axM.set_ylim(-2, 16); axM.legend(fontsize=7, loc="upper right")
    ttl = axM.set_title("")
    img = axC.imshow(np.zeros((3 + 2 * len(lms), 3 + 2 * len(lms))), cmap="RdBu_r", vmin=-1, vmax=1)
    axC.set_title("correlations: robot, then landmarks", fontsize=9)
    axC.set_xticks([]); axC.set_yticks([])
    fig.colorbar(img, ax=axC, fraction=0.03)
    t = h["t"]
    axS.plot(t, np.hypot(h["err"][:, 0], h["err"][:, 1]), color="#2457d6", lw=1, label="SLAM position error")
    axS.plot(t, 2 * np.hypot(h["sig"][:, 0], h["sig"][:, 1]), color="#2457d6", ls="--", lw=1, label="2σ")
    axS.plot(t, h["dr_err"], color="#d9822b", lw=1, label="dead reckoning error")
    if h["closure"]:
        axS.axvline(h["closure"][0], color="k", lw=0.8, ls=":")
        axS.text(h["closure"][0] + 1.5, 0.05, "loop closed", fontsize=7)
    axS.set_xlabel("t (s)"); axS.set_ylabel("m"); axS.legend(fontsize=7, loc="upper right"); axS.set_ylim(0, max(2, 1.1 * h["dr_err"].max()))
    curS = axS.axvline(0, color="#d1242f", lw=0.8)
    axN.plot(t, np.degrees(np.abs(h["err"][:, 2])), color="#2457d6", lw=1, label="|heading error|")
    axN.plot(t, 2 * np.degrees(h["sig"][:, 2]), color="#2457d6", ls="--", lw=1, label="2σ")
    axN.set_xlabel("t (s)"); axN.set_ylabel("degrees"); axN.legend(fontsize=7)
    curN = axN.axvline(0, color="#d1242f", lw=0.8)
    ts = np.linspace(0, 2 * np.pi, 40)
    circ = np.c_[np.cos(ts), np.sin(ts)]

    def update_fr(f):
        tt, x, mu, S, dr, ids = h["snaps"][f]
        k = int(round(tt / DT))
        est.set_data([s[2][0] for s in h["snaps"][:f + 1]], [s[2][1] for s in h["snaps"][:f + 1]])
        drl.set_data([s[4][0] for s in h["snaps"][:f + 1]], [s[4][1] for s in h["snaps"][:f + 1]])
        L = mu[3:].reshape(-1, 2)
        lmd.set_data(L[:, 0], L[:, 1])
        rob.set_data([mu[0]], [mu[1]])
        for i, e in enumerate(ell):
            if i <= len(ids):
                a = 0 if i == 0 else 3 + 2 * (i - 1)
                C = S[a:a + 2, a:a + 2]
                w, V = np.linalg.eigh(C + 1e-12 * np.eye(2))
                P = (circ * 2 * np.sqrt(np.maximum(w, 0))) @ V.T + mu[a:a + 2]
                e.set_data(P[:, 0], P[:, 1])
                e.set_color("#d1242f" if i == 0 else "#2457d6")
            else:
                e.set_data([], [])
        sd = np.sqrt(np.diag(S)) + 1e-12
        C = np.full((3 + 2 * len(lms),) * 2, np.nan)
        C[:len(mu), :len(mu)] = S / np.outer(sd, sd)
        img.set_data(C)
        ttl.set_text(f"t = {tt:.0f} s: {len(ids)} landmarks; ellipses are 2σ")
        curS.set_xdata([tt, tt]); curN.set_xdata([tt, tt])
        return []

    anim = FuncAnimation(fig, update_fr, frames=len(h["snaps"]), interval=60, blit=False, repeat=not args.save)
    if args.save:
        print(f"saving {args.save} ...")
        anim.save(args.save, writer=PillowWriter(fps=15))
        print("done")
    else:
        plt.show()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=1, help="random seed for the noise")
    p.add_argument("--save", metavar="FILE.gif")
    p.add_argument("--headless", action="store_true")
    return run_all(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
