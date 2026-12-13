"""Lesson 9.5 simulation: particle filters and Monte Carlo localisation.

A robot with a 36-beam lidar drives through a known two-room map (14 × 9 m). In five acts:

  1. global localisation: 3000 particles spread over the whole map collapse onto the robot;
  2. how many particles: success rate against N;
  3. the sensor model: 36 beams treated as independent are overconfident; tempering the likelihood helps;
     and when to resample;
  4. the kidnapped robot: plain MCL against augmented MCL (random particles injected when the fit drops);
  5. KLD-sampling: as many particles as the belief needs, from 10 000 down to a few hundred.

Usage
-----
    python mcl_sim.py
    python mcl_sim.py --seed 3
    python mcl_sim.py --save mcl.gif
    python mcl_sim.py --headless
"""

from __future__ import annotations

import argparse
import math
import sys
import time

import numpy as np

# ----------------------------------------------------------------------------- the map
RES, W, H = 0.1, 14.0, 9.0
GRID = np.zeros((int(H / RES), int(W / RES)), bool)
BOXES = [(0, 0, W, 0.2), (0, H - 0.2, W, H), (0, 0, 0.2, H), (W - 0.2, 0, W, H),     # outer walls
         (6, 0, 6.2, 3.5), (6, 5.5, 6.2, H), (9, 5, W, 5.2),                         # inner walls
         (1.5, 6, 3, 7.5), (3.5, 1, 4.2, 2.2), (10, 1.5, 11, 2.5), (12, 6.5, 13.2, 7), (8, 7, 8.4, 7.4)]
for x0, y0, x1, y1 in BOXES:
    GRID[int(round(y0 / RES)):int(round(y1 / RES)), int(round(x0 / RES)):int(round(x1 / RES))] = True
WP = [(2, 3), (4.5, 4.5), (7.5, 4.5), (7.5, 8), (11.3, 8), (11.3, 6), (13.1, 5.9), (9, 6), (7.5, 6), (7.5, 3), (8.5, 1),
      (12.8, 1), (12.8, 3.8), (9, 3.8), (7.5, 4.5), (4.5, 4.5), (4.5, 8.2), (1, 8.2), (1, 4)]
ANG = np.linspace(-math.pi, math.pi, 36, endpoint=False)
ZMAX, SIG_HIT, P_RAND = 8.0, 0.3, 0.1
DT, EVERY = 0.1, 5                       # odometry at 10 Hz, a scan every 0.5 s
SIG_ODO = (0.2, 0.2)                     # the filter's motion noise (the truth's is 0.05, 0.05)


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def distance_field(grid, res):
    rows, cols = grid.shape
    occ = np.argwhere(grid).astype(float) * res
    ii, jj = np.mgrid[0:rows, 0:cols]
    pts = np.c_[ii.ravel(), jj.ravel()].astype(float) * res
    out = np.empty(len(pts))
    for a in range(0, len(pts), 4096):
        d = pts[a:a + 4096, None, :] - occ[None, :, :]
        out[a:a + 4096] = np.sqrt((d * d).sum(axis=2).min(axis=1))
    return out.reshape(rows, cols)


DF = distance_field(GRID, RES)
FREE = np.argwhere(DF > 0.25)


def raycast(x, y, th, max_range=ZMAX):
    c, s, r = math.cos(th), math.sin(th), 0.0
    while r < max_range:
        j, i = int(math.floor((x + r * c) / RES)), int(math.floor((y + r * s) / RES))
        if i < 0 or j < 0 or i >= GRID.shape[0] or j >= GRID.shape[1] or GRID[i, j]:
            return r
        r += RES / 4
    return max_range


def propagate(P, u, sig, eps):
    v = u[0] + sig[0] * eps[:, 0]
    w = u[1] + sig[1] * eps[:, 1]
    out = P.copy()
    out[:, 0] += v * DT * np.cos(P[:, 2])
    out[:, 1] += v * DT * np.sin(P[:, 2])
    out[:, 2] = wrap(P[:, 2] + w * DT)
    return out


def loglik(P, z):
    keep = z < ZMAX
    r, a = z[keep], ANG[keep]
    ex = P[:, 0:1] + r * np.cos(P[:, 2:3] + a)
    ey = P[:, 1:2] + r * np.sin(P[:, 2:3] + a)
    j, i = np.floor(ex / RES).astype(int), np.floor(ey / RES).astype(int)
    ok = (i >= 0) & (j >= 0) & (i < DF.shape[0]) & (j < DF.shape[1])
    d = np.full(ex.shape, DF.max())
    d[ok] = DF[i[ok], j[ok]]
    p = (1 - P_RAND) * np.exp(-0.5 * (d / SIG_HIT) ** 2) / (math.sqrt(2 * math.pi) * SIG_HIT) + P_RAND / ZMAX
    ll = np.log(p).sum(axis=1)
    # the map prior: a particle inside a wall or off the map is (almost) impossible
    jp, ip = np.floor(P[:, 0] / RES).astype(int), np.floor(P[:, 1] / RES).astype(int)
    okp = (ip >= 0) & (jp >= 0) & (ip < GRID.shape[0]) & (jp < GRID.shape[1])
    free = np.zeros(len(P), bool)
    free[okp] = ~GRID[ip[okp], jp[okp]]
    return np.where(free, ll, ll - 1000.0)


def normalize(logw):
    w = np.exp(logw - logw.max())
    return w / w.sum()


def systematic(w, u0, n=None):
    n = len(w) if n is None else n
    c = np.cumsum(w / w.sum())
    c[-1] = 1.0
    return np.minimum(np.searchsorted(c, (u0 + np.arange(n)) / n, side="right"), len(w) - 1)


def multinomial(w, g):
    return np.minimum(np.searchsorted(np.cumsum(w / w.sum()), g.random(len(w)), side="right"), len(w) - 1)


def estimate(P, w):
    w = w / w.sum()
    m = np.array([w @ P[:, 0], w @ P[:, 1], math.atan2(w @ np.sin(P[:, 2]), w @ np.cos(P[:, 2]))])
    d = P[:, :2] - m[:2]
    return m, (w[:, None] * d).T @ d


def uniform(g, n):
    c = FREE[g.integers(0, len(FREE), n)]
    return np.c_[(c[:, 1] + g.random(n)) * RES, (c[:, 0] + g.random(n)) * RES, g.uniform(-math.pi, math.pi, n)]


def kld_count(k, eps=0.05, z=2.326):
    if k <= 1:
        return 1
    a = 2 / (9 * (k - 1))
    return int(math.ceil((k - 1) / (2 * eps) * (1 - a + math.sqrt(a) * z) ** 3))


# ----------------------------------------------------------------------------- the truth
def drive(seed, T, start=0, kidnap=None):
    """The true robot following the waypoints from WP[start], with noisy wheels. Returns poses, the
    commanded controls (the odometry) and the scans (None between scans). kidnap = (t, j): at time t the
    robot is carried to WP[j]."""
    g = np.random.default_rng(seed)
    x = np.array([*WP[start], g.uniform(-math.pi, math.pi)])
    wi = (start + 1) % len(WP)
    xs, us, zs = [], [], []
    for k in range(int(round(T / DT))):
        if kidnap and k == int(round(kidnap[0] / DT)):
            j = kidnap[1]
            nx = WP[(j + 1) % len(WP)]
            x = np.array([*WP[j], math.atan2(nx[1] - WP[j][1], nx[0] - WP[j][0])])
            wi = (j + 1) % len(WP)
        tgt = np.array(WP[wi])
        if np.hypot(*(tgt - x[:2])) < 0.3:
            wi = (wi + 1) % len(WP)
            tgt = np.array(WP[wi])
        he = float(wrap(math.atan2(tgt[1] - x[1], tgt[0] - x[0]) - x[2]))
        u = np.array([0.5 if abs(he) < 0.8 else 0.1, float(np.clip(2 * he, -1, 1))])
        x = propagate(x[None], u, (0.05, 0.05), g.standard_normal((1, 2)))[0]
        xs.append(x.copy())
        us.append(u)
        if k % EVERY == EVERY - 1:
            z = np.array([raycast(x[0], x[1], x[2] + a) for a in ANG])
            z = np.where(z < ZMAX, z + g.normal(0, 0.03, len(z)), z)
            out = g.random(len(z)) < 0.05
            z[out] = g.uniform(0, ZMAX, out.sum())
            zs.append(np.clip(z, 0, ZMAX))
        else:
            zs.append(None)
    return np.array(xs), np.array(us), zs


# ----------------------------------------------------------------------------- the filter
def mcl(run, N, seed, gamma=0.1, resample="ess", scheme="systematic", augmented=False,
        a_slow=0.02, a_fast=0.3, kld=None, keep=False):
    """Monte Carlo localisation over a recorded run. kld = (n_min, n_max) switches on KLD-sampling.
    Returns per-step position error and particle count (and snapshots if keep)."""
    xs, us, zs = run
    g = np.random.default_rng(seed)
    n = kld[1] if kld else N
    P, w = uniform(g, n), np.full(n, 1 / n)
    ws = wf = None
    fresh = np.zeros(n, bool)           # injected particles not yet scored by a scan: they don't vote in the estimate
    err, cnt, snaps, inj, spread, near = [], [], [], [], [], []
    for k in range(len(xs)):
        P = propagate(P, us[k], SIG_ODO, g.standard_normal((len(P), 2)))
        if zs[k] is not None:
            raw = loglik(P, zs[k])
            wavg = float(w @ np.exp(raw / len(ANG)))          # per-beam fit, for augmented MCL
            ws = wavg if ws is None else ws + a_slow * (wavg - ws)
            wf = wavg if wf is None else wf + a_fast * (wavg - wf)
            w = normalize(np.log(np.maximum(w, 1e-300)) + gamma * raw)
            p_new = max(0.0, 1 - wf / ws) if augmented else 0.0
            inj.append(p_new)
            m_now, _ = estimate(P, w)
            fresh = np.zeros(len(P), bool)
            if kld:
                idx = systematic(w, g.random(), kld[1])
                g.shuffle(idx)
                bins = set()
                need = kld[0]
                for c, i in enumerate(idx, 1):
                    p = P[i]
                    bins.add((int(p[0] // 0.5), int(p[1] // 0.5), int((p[2] + math.pi) // (math.pi / 18))))
                    need = max(kld[0], kld_count(len(bins)))
                    if c >= need:
                        break
                P, w = P[idx[:c]], np.full(c, 1 / c)
                fresh = np.zeros(c, bool)
            elif resample == "always" or (resample == "ess" and 1 / np.sum(w * w) < len(w) / 2) or p_new > 0:
                idx = systematic(w, g.random()) if scheme == "systematic" else multinomial(w, g)
                P, w = P[idx], np.full(len(w), 1.0)
                m_new = int(round(p_new * len(w)))
                if m_new:
                    sel = g.choice(len(w), m_new, replace=False)
                    P[sel] = uniform(g, m_new)
                    fresh[sel] = True
                w /= w.sum()
            if keep:
                snaps.append((k, P.copy(), w.copy(), m_now))
        wv = np.where(fresh, 0.0, w)
        m, C = estimate(P, wv)
        err.append(float(np.hypot(*(m[:2] - xs[k, :2]))))
        spread.append(math.sqrt(max(np.trace(C), 0)))
        near.append(float(wv[np.hypot(P[:, 0] - xs[k, 0], P[:, 1] - xs[k, 1]) < 1.0].sum() / wv.sum()))
        cnt.append(len(P))
    out = dict(err=np.array(err), cnt=np.array(cnt), spread=np.array(spread), near=np.array(near), inj=np.array(inj))
    if keep:
        out["snaps"] = snaps
    return out


def converged_at(err, hold=10.0):
    """The first time after which the error stays below 0.5 m for `hold` seconds (or to the end)."""
    ok = err < 0.5
    h = int(hold / DT)
    for k in range(len(ok)):
        if ok[k:k + h].all():
            return k * DT
    return float("nan")


# ----------------------------------------------------------------------------- the acts
def run_all(args):
    default = args.seed == 1
    off = 1000 * (args.seed - 1)
    print("Lesson 9.5: particle filters and Monte Carlo localisation")
    print(f"map {W:.0f} × {H:.0f} m, {GRID.sum()} occupied cells of {RES} m; lidar: {len(ANG)} beams, range {ZMAX:.0f} m, σ 0.03 m, 5 % outliers")

    # 1. global localisation
    run1 = drive(7 + off, 60.0, start=0)
    t0 = time.perf_counter()
    r1 = mcl(run1, 3000, 11 + off, keep=True)
    dt1 = (time.perf_counter() - t0) / (len(run1[0]) / EVERY)
    tc = converged_at(r1["err"])
    print("\n1. global localisation: 3000 particles, uniform over the free space and all headings")
    print("   time    weight within 1 m of the truth   particle spread   error of the mean")
    for t in (0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 30.0):
        k = int(round(t / DT)) - 1
        print(f"   {t:4.1f} s          {r1['near'][k]:6.3f}                  {r1['spread'][k]:5.2f} m          {r1['err'][k]:6.2f} m")
    after = r1["err"][int(round(tc / DT)):] if tc == tc else r1["err"][-1:]
    print(f"   localised (error < 0.5 m from then on) after {tc:.1f} s; RMS error afterwards {math.sqrt(np.mean(after ** 2)):.3f} m;"
          f" one update of 3000 particles takes {1000 * dt1:.1f} ms here")

    # 2. how many particles
    runs = [drive(100 + s + off, 30.0, start=s % len(WP)) for s in range(16)]
    print(f"\n2. how many particles? {len(runs)} runs of 30 s from different starts; success = error < 0.5 m for the last 5 s")
    print("   N        success   median time to localise   time per update")
    act2 = {}
    for N in (300, 1000, 3000):
        t0 = time.perf_counter()
        rs = [mcl(r, N, 200 + s + off) for s, r in enumerate(runs)]
        el = (time.perf_counter() - t0) / (len(runs) * len(runs[0][0]) / EVERY)
        succ = np.mean([np.all(r["err"][-50:] < 0.5) for r in rs])
        tcs = [converged_at(r["err"], 5.0) for r in rs]
        act2[N] = (succ, float(np.nanmedian(tcs)) if np.any(np.isfinite(tcs)) else float("nan"), el)
        print(f"   {N:5d}    {100 * succ:5.0f} %         {act2[N][1]:5.1f} s                {1000 * el:6.1f} ms")

    # 3. sensor model and resampling
    print(f"\n3. the sensor model and resampling, with 1000 particles (the same {len(runs)} runs)")
    print("   variant                                              success   median time to localise")
    act3 = {}
    for name, kw in (("likelihood^1 (36 beams treated as independent)", dict(gamma=1.0)),
                     ("likelihood^0.3", dict(gamma=0.3)),
                     ("likelihood^0.1 (the default)", dict(gamma=0.1)),
                     ("likelihood^0.03", dict(gamma=0.03)),
                     ("resample after every scan", dict(resample="always")),
                     ("resample after every scan, multinomial", dict(resample="always", scheme="multinomial"))):
        rs = [mcl(r, 1000, 200 + s + off, **kw) for s, r in enumerate(runs)]
        succ = np.mean([np.all(r["err"][-50:] < 0.5) for r in rs])
        tcs = [converged_at(r["err"], 5.0) for r in rs]
        act3[name] = (succ, float(np.nanmedian(tcs)) if np.any(np.isfinite(tcs)) else float("nan"))
        print(f"   {name:52s} {100 * succ:5.0f} %       {act3[name][1]:5.1f} s")

    # 4. the kidnapped robot
    print("\n4. the kidnapped robot: at t = 30 s the robot is carried to the far side of the map; 2000 particles, 8 runs of 70 s")
    print("   filter          error before   recovered by 70 s   median time to recover")
    act4 = {}
    kid_runs = []
    for s in range(8):
        st = (2 * s) % len(WP)
        tmp = drive(300 + s + off, 30.0, start=st)
        far = int(np.argmax([np.hypot(p[0] - tmp[0][-1][0], p[1] - tmp[0][-1][1]) for p in WP]))
        kid_runs.append(drive(300 + s + off, 70.0, start=st, kidnap=(30.0, far)))
    keep4 = {}
    for name, aug in (("plain MCL", False), ("augmented MCL", True)):
        rs = [mcl(r, 2000, 400 + s + off, augmented=aug) for s, r in enumerate(kid_runs)]
        k0 = int(30.0 / DT)
        before = float(np.median([np.sqrt(np.mean(r["err"][150:k0] ** 2)) for r in rs]))
        rec = [converged_at(r["err"][k0:], 5.0) for r in rs]
        ok = np.array([np.all(r["err"][-50:] < 0.5) for r in rs])
        act4[name] = (before, float(ok.mean()), float(np.nanmedian(rec)) if np.any(np.isfinite(rec)) else float("nan"),
                      float(np.mean([r["inj"][:int(28 / (DT * EVERY))].mean() for r in rs])))
        keep4[name] = rs[0]
        rt = f"{act4[name][2]:5.1f} s" if act4[name][2] == act4[name][2] else "    —"
        print(f"   {name:15s}   {act4[name][0]:6.3f} m          {100 * act4[name][1]:5.0f} %             {rt}")
    print(f"   augmented MCL injected {100 * act4['augmented MCL'][3]:.2f} % random particles per scan on average while tracking normally")

    # 5. KLD-sampling
    print(f"\n5. KLD-sampling (ε = 0.05, 99 %, bins 0.5 m × 0.5 m × 10°), between 300 and 10 000 particles (the {len(runs)} runs of act 2)")
    rs = [mcl(r, 0, 200 + s + off, kld=(300, 10000)) for s, r in enumerate(runs)]
    succ = np.mean([np.all(r["err"][-50:] < 0.5) for r in rs])
    cnts = np.array([r["cnt"] for r in rs])
    print("   time        0.5 s    1 s    2 s    5 s    10 s    20 s    30 s")
    print("   particles " + "".join(f"{int(np.median(cnts[:, int(round(t / DT)) - 1])):7d}" for t in (0.5, 1, 2, 5, 10, 20, 30)) + "   (median)")
    print(f"   success {100 * succ:.0f} %, on {np.mean(cnts):.0f} particles per step on average (fixed 3000: {100 * act2[3000][0]:.0f} %)")
    act5 = (succ, cnts)

    if args.headless:
        assert tc == tc and tc < 15 and math.sqrt(np.mean(after ** 2)) < 0.1
        assert r1["near"][4] < 0.5 and r1["near"][-1] > 0.95
        assert act2[300][0] < act2[3000][0] and act2[3000][0] >= 0.8
        if default:
            assert act3["likelihood^0.03"][0] > act3["likelihood^1 (36 beams treated as independent)"][0]
            assert act4["plain MCL"][1] < 0.5 and act4["augmented MCL"][1] >= 0.8
        assert act4["augmented MCL"][0] < 0.1 and act4["plain MCL"][0] < 0.1
        assert act5[0] >= 0.8 and np.median(act5[1][:, -1]) <= 400 and np.median(act5[1][:, 0]) > 5000
        print("\nheadless checks passed")
        return 0

    animate(dict(run1=run1, r1=r1, kid=kid_runs[0], k4=keep4, cnts=cnts), args)
    return 0


# ----------------------------------------------------------------------------
def animate(d, args):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.patches import Rectangle

    plt.rcParams.update({"font.size": 9})
    fig = plt.figure(figsize=(13.5, 7.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.35, 1], hspace=0.32, wspace=0.22, left=0.05, right=0.98, top=0.9, bottom=0.07)
    axM = fig.add_subplot(gs[0, :2])
    axN = fig.add_subplot(gs[0, 2])
    axK = fig.add_subplot(gs[1, :2])
    axC = fig.add_subplot(gs[1, 2])
    fig.suptitle("Lesson 9.5: Monte Carlo localisation", fontsize=12, fontweight="bold")

    for x0, y0, x1, y1 in BOXES:
        axM.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, color="#4a525c"))
    axM.set_xlim(-0.2, W + 0.2); axM.set_ylim(-0.2, H + 0.2); axM.set_aspect("equal")
    xs = d["run1"][0]
    snaps = d["r1"]["snaps"]
    cloud = axM.scatter([], [], s=2, c="#2457d6", alpha=0.35)
    beams, = axM.plot([], [], color="#d1242f", lw=0.6, alpha=0.6)
    truth, = axM.plot([], [], "o", color="#1b1f24", ms=7)
    est, = axM.plot([], [], "x", color="#d9822b", ms=10, mew=2.5)
    trail, = axM.plot([], [], color="#1b1f24", lw=1, alpha=0.4)
    title = axM.set_title("")

    t = np.arange(1, len(xs) + 1) * DT
    axN.semilogy(t, np.maximum(1e-4, 1 - d["r1"]["near"]), color="#7a4cc2", lw=1.5, label="weight NOT within 1 m of truth")
    axN.semilogy(t, d["r1"]["err"], color="#d9822b", lw=1.2, label="error of the mean (m)")
    axN.semilogy(t, d["r1"]["spread"], color="#2457d6", lw=1.2, label="particle spread (m)")
    axN.set_xlim(0, 15); axN.set_xlabel("time (s)"); axN.grid(alpha=0.3, which="both"); axN.legend(fontsize=7)
    axN.set_title("global localisation")
    vline = axN.axvline(0, color="k", lw=0.8)

    tk = np.arange(1, 701) * DT
    for (name, r), col in zip(d["k4"].items(), ("#d1242f", "#2a9d6f")):
        axK.semilogy(tk, np.maximum(r["err"], 1e-3), color=col, lw=1.3, label=name)
    axK.axvline(30, color="k", ls="--", lw=1)
    axK.text(30.5, 3, "kidnapped", fontsize=8)
    axK.set_xlabel("time (s)"); axK.set_ylabel("position error (m)"); axK.grid(alpha=0.3, which="both"); axK.legend(fontsize=7, loc="lower right")
    axK.set_title("the kidnapped robot")

    tc = np.arange(1, d["cnts"].shape[1] + 1) * DT
    for c in d["cnts"]:
        axC.semilogy(tc, c, color="#2457d6", lw=0.8, alpha=0.5)
    axC.axhline(3000, color="#9aa2ad", ls="--", lw=1, label="fixed N = 3000")
    axC.set_xlim(0, 8); axC.set_xlabel("time (s)"); axC.set_ylabel("particles"); axC.grid(alpha=0.3, which="both"); axC.legend(fontsize=7)
    axC.set_title("KLD-sampling: particles over time")

    Nf = min(len(snaps), 120)

    def update(i):
        k, P, w, m = snaps[i]
        sel = np.random.default_rng(i).choice(len(P), min(1500, len(P)), replace=False)
        cloud.set_offsets(P[sel, :2])
        x = xs[k]
        z = d["run1"][2][k]
        bx, by = [], []
        for r, a in zip(z, ANG):
            if r < ZMAX:
                bx += [x[0], x[0] + r * math.cos(x[2] + a), np.nan]
                by += [x[1], x[1] + r * math.sin(x[2] + a), np.nan]
        beams.set_data(bx, by)
        truth.set_data([x[0]], [x[1]]); est.set_data([m[0]], [m[1]])
        trail.set_data(xs[:k + 1, 0], xs[:k + 1, 1])
        title.set_text(f"t = {(k + 1) * DT:4.1f} s: {len(P)} particles (1500 shown), truth ●, estimate ×, lidar beams")
        vline.set_xdata([(k + 1) * DT])
        return []

    anim = FuncAnimation(fig, update, frames=Nf, interval=80, blit=False, repeat=not args.save)
    if args.save:
        print(f"saving {args.save} ...")
        anim.save(args.save, writer=PillowWriter(fps=12))
        print("done")
    else:
        plt.show()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=1, help="shifts every random seed")
    p.add_argument("--save", metavar="FILE.gif")
    p.add_argument("--headless", action="store_true")
    return run_all(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
