"""Lesson 10.2 simulation: scan matching with ICP.

Scans of Lesson 10.1's building (180 beams, σ 0.02 m), matched with the Iterative Closest Point algorithm.
In five acts:

  1. one pair of scans: point-to-point against point-to-plane ICP, iteration by iteration;
  2. the basin of convergence: how wrong can the initial guess be?
  3. outliers and partial overlap: a person in one scan, and robust rejection of bad pairs;
  4. degeneracy: a featureless corridor, and what the alignment Hessian says about it;
  5. scan-matching odometry: chaining ICP along the whole drive, against wheel odometry, and the map it gives.

Usage
-----
    python icp_sim.py
    python icp_sim.py --seed 3
    python icp_sim.py --save icp.gif
    python icp_sim.py --headless
"""

from __future__ import annotations

import argparse
import math
import sys
import time

import numpy as np

# ----------------------------------------------------------------------------- the world (Lesson 10.1)
W, H = 14.0, 9.0
BOXES = np.array([(0, 0, W, 0.2), (0, H - 0.2, W, H), (0, 0, 0.2, H), (W - 0.2, 0, W, H),
                  (6, 0, 6.2, 3.5), (6, 5.5, 6.2, H), (9, 5, W, 5.2),
                  (1.5, 6, 3, 7.5), (3.5, 1, 4.2, 2.2), (10, 1.5, 11, 2.5), (12, 6.5, 13.2, 7), (8, 7, 8.4, 7.4),
                  (9.6, 3.4, 9.7, 3.5)], float)
WP = [(2, 3), (4.5, 4.5), (7.5, 4.5), (7.5, 8), (11.3, 8), (11.3, 6), (13.1, 5.9), (9, 6), (7.5, 6), (7.5, 3), (8.5, 1),
      (12.8, 1), (12.8, 3.8), (9, 3.8), (7.5, 4.5), (4.5, 4.5), (4.5, 8.2), (1, 8.2), (1, 4)]
NB, ZMAX, DT = 180, 8.0, 0.1
ANG = np.linspace(-math.pi, math.pi, NB, endpoint=False)


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def cast(x, y, th, boxes, z_max=ZMAX):
    a = th + ANG
    dx, dy = np.cos(a)[:, None], np.sin(a)[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        tx1, tx2 = (boxes[:, 0] - x) / dx, (boxes[:, 2] - x) / dx
        ty1, ty2 = (boxes[:, 1] - y) / dy, (boxes[:, 3] - y) / dy
    tmin = np.maximum(np.minimum(tx1, tx2), np.minimum(ty1, ty2))
    tmax = np.minimum(np.maximum(tx1, tx2), np.maximum(ty1, ty2))
    t = np.where((tmax >= tmin) & (tmin > 0), tmin, np.inf)
    return np.minimum(t.min(axis=1), z_max)


def scan_points(g, pose, boxes=BOXES, sigma=0.02):
    """A scan as points in the ROBOT's frame (no-return beams dropped)."""
    r = cast(pose[0], pose[1], pose[2], boxes)
    k = r < ZMAX
    r = r[k] + sigma * g.standard_normal(k.sum())
    return np.c_[r * np.cos(ANG[k]), r * np.sin(ANG[k])]


# ----------------------------------------------------------------------------- SE(2)
def tf(P, p):
    c, s = math.cos(p[2]), math.sin(p[2])
    return np.c_[c * P[:, 0] - s * P[:, 1] + p[0], s * P[:, 0] + c * P[:, 1] + p[1]]


def compose(a, b):
    c, s = math.cos(a[2]), math.sin(a[2])
    return np.array([a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], float(wrap(a[2] + b[2]))])


def inverse(p):
    c, s = math.cos(p[2]), math.sin(p[2])
    return np.array([-(c * p[0] + s * p[1]), s * p[0] - c * p[1], -p[2]])


def pose_err(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1]), abs(float(wrap(a[2] - b[2])))


# ----------------------------------------------------------------------------- ICP
def nn(A, B):
    d2 = ((A[:, None, :] - B[None, :, :]) ** 2).sum(axis=2)
    i = d2.argmin(axis=1)
    return i, np.sqrt(d2[np.arange(len(A)), i])


def best_fit(A, B):
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    t = cb - R @ ca
    return np.array([t[0], t[1], math.atan2(R[1, 0], R[0, 0])])


def normals(P, k=5):
    d2 = ((P[:, None, :] - P[None, :, :]) ** 2).sum(axis=2)
    nb = np.argpartition(d2, k, axis=1)[:, :k]
    Q = P[nb] - P[nb].mean(axis=1, keepdims=True)
    C = np.einsum("nki,nkj->nij", Q, Q)
    w, V = np.linalg.eigh(C)
    return V[:, :, 0]


def hessian(P, N):
    J = np.c_[N[:, 0], N[:, 1], -N[:, 0] * P[:, 1] + N[:, 1] * P[:, 0]]
    return J.T @ J


def icp(src, dst, init, method="plane", reject="none", max_dist=0.5, keep=0.8, max_iter=60, tol=1e-4, Nd=None, trace=False):
    """ICP of src onto dst. method 'point' or 'plane'; reject 'none', 'dist' (pairs over max_dist) or 'trim'
    (keep the best fraction). Returns (pose, iterations, rms of the last pairs, [poses] if trace)."""
    pose = np.array(init, float)
    if method == "plane" and Nd is None:
        Nd = normals(dst)
    hist = [pose.copy()]
    e = np.nan
    for it in range(1, max_iter + 1):
        P = tf(src, pose)
        idx, d = nn(P, dst)
        if reject == "dist":
            m = d < max_dist
        elif reject == "trim":
            m = np.zeros(len(d), bool)
            m[np.argsort(d)[:max(3, int(keep * len(d)))]] = True
        else:
            m = np.ones(len(d), bool)
        if m.sum() < 6:
            break
        if method == "point":
            inc = best_fit(P[m], dst[idx[m]])
            e = float(np.sqrt(np.mean(d[m] ** 2)))
        else:
            Pm, Q, N = P[m], dst[idx[m]], Nd[idx[m]]
            r = np.sum(N * (Pm - Q), axis=1)
            J = np.c_[N[:, 0], N[:, 1], -N[:, 0] * Pm[:, 1] + N[:, 1] * Pm[:, 0]]
            inc = np.linalg.solve(J.T @ J + 1e-9 * np.eye(3), -J.T @ r)
            e = float(np.sqrt(np.mean(r ** 2)))
        pose = compose(inc, pose)
        hist.append(pose.copy())
        if math.hypot(inc[0], inc[1]) < tol and abs(inc[2]) < tol:
            break
        if len(hist) > 2:                          # trimming can flip the kept pairs back and forth: a 2-cycle
            ct, cr = pose_err(hist[-1], hist[-3])
            if ct < tol and cr < tol:
                break
    return (pose, it, e, hist) if trace else (pose, it, e)


# ----------------------------------------------------------------------------- the drive
def drive(seed, T=150.0, odo_noise=(0.03, 0.02), gyro_bias=math.radians(0.5)):
    g = np.random.default_rng(seed)
    x = np.array([2.0, 3.0, math.atan2(1.5, 2.5)])
    wi = 1
    xs, us = [], []
    for _ in range(int(round(T / DT))):
        tgt = np.array(WP[wi])
        if np.hypot(*(tgt - x[:2])) < 0.3:
            wi = (wi + 1) % len(WP)
            tgt = np.array(WP[wi])
        he = float(wrap(math.atan2(tgt[1] - x[1], tgt[0] - x[0]) - x[2]))
        v, w = (0.5 if abs(he) < 0.8 else 0.1), float(np.clip(2 * he, -1, 1))
        x = np.array([x[0] + v * DT * math.cos(x[2]), x[1] + v * DT * math.sin(x[2]), float(wrap(x[2] + w * DT))])
        xs.append(x.copy())
        us.append((v + odo_noise[0] * g.standard_normal(), w + gyro_bias + odo_noise[1] * g.standard_normal()))
    return np.array(xs), np.array(us)


def dead_reckon(x0, us, a, b):
    """Odometry pose increment from step a to step b, as a relative transform."""
    p = np.zeros(3)
    for v, w in us[a + 1:b + 1]:
        p = np.array([p[0] + v * DT * math.cos(p[2]), p[1] + v * DT * math.sin(p[2]), float(wrap(p[2] + w * DT))])
    return p


# ----------------------------------------------------------------------------- 10.1's grid, for act 5's map
ORIGIN, EXT, RES = (-0.512, -0.523), (15.0, 10.0), 0.1


def grid_map(poses, true_poses, seed):
    g = np.random.default_rng(seed)
    rows, cols = int(EXT[1] / RES), int(EXT[0] / RES)
    L = np.zeros((rows, cols))
    lf, lo_ = math.log(0.4 / 0.6), math.log(0.7 / 0.3)
    for p, q in zip(poses, true_poses):
        r = cast(q[0], q[1], q[2], BOXES)
        hit = r < ZMAX
        r = np.where(hit, r + 0.02 * g.standard_normal(NB), r)
        step = RES / 3
        n = np.ceil(r / step).astype(int)
        tt = np.concatenate([np.arange(k) * step for k in n])
        aa, rr = np.repeat(p[2] + ANG, n), np.repeat(r, n)
        kk = tt < rr - 0.5 * RES
        fi = np.floor((p[1] + tt[kk] * np.sin(aa[kk]) - ORIGIN[1]) / RES).astype(int)
        fj = np.floor((p[0] + tt[kk] * np.cos(aa[kk]) - ORIGIN[0]) / RES).astype(int)
        ok = (fi >= 0) & (fj >= 0) & (fi < rows) & (fj < cols)
        free = np.unique(fi[ok] * cols + fj[ok])
        hi = np.floor((p[1] + r[hit] * np.sin(p[2] + ANG[hit]) - ORIGIN[1]) / RES).astype(int)
        hj = np.floor((p[0] + r[hit] * np.cos(p[2] + ANG[hit]) - ORIGIN[0]) / RES).astype(int)
        ok = (hi >= 0) & (hj >= 0) & (hi < rows) & (hj < cols)
        occ = np.unique(hi[ok] * cols + hj[ok])
        free = np.setdiff1d(free, occ)
        L.flat[free] += lf
        L.flat[occ] += lo_
        np.clip(L, -2, 3.5, out=L)
    truth = np.zeros_like(L, bool)
    for x0, y0, x1, y1 in BOXES:
        truth[max(0, int(math.floor((y0 - ORIGIN[1]) / RES))):int(math.ceil((y1 - ORIGIN[1]) / RES)),
              max(0, int(math.floor((x0 - ORIGIN[0]) / RES))):int(math.ceil((x1 - ORIGIN[0]) / RES))] = True
    yc = ORIGIN[1] + (np.arange(rows) + 0.5) * RES
    xc = ORIGIN[0] + (np.arange(cols) + 0.5) * RES
    mask = ((yc > 0) & (yc < H))[:, None] & ((xc > 0) & (xc < W))[None, :]
    p = 0.5 * (1 + np.tanh(L / 2))
    occ, free = (p > 0.65) & mask, (p < 0.35) & mask
    acc = ((occ & truth).sum() + (free & ~truth).sum()) / max((occ | free).sum(), 1)
    return L, float(acc)


# ----------------------------------------------------------------------------- the acts
def run_all(args):
    default = args.seed == 1
    g = np.random.default_rng(args.seed)
    print("Lesson 10.2: scan matching with ICP")
    print(f"scans of Lesson 10.1's building: {NB} beams, σ 0.02 m; ICP matches the new scan (source) onto the previous (destination)")
    xs, us = drive(args.seed)

    # 1. one pair
    kA, kB = 300, 310
    A, B = xs[kA], xs[kB]
    rel = compose(inverse(A), B)
    dst, src = scan_points(g, A), scan_points(g, B)
    init = np.zeros(3)
    print(f"\n1. one pair: the robot moved {math.hypot(rel[0], rel[1]):.2f} m and turned {math.degrees(rel[2]):.1f}° between scans;"
          " initial guess: no motion; the worst 10 % of pairs dropped (section 3 shows why)")
    print("   method            iterations   translation error   rotation error   time")
    act1 = {}
    for name in ("point", "plane"):
        t0 = time.perf_counter()
        pose, it, e, hist = icp(src, dst, init, method=name, reject="trim", keep=0.9, trace=True, max_iter=100)
        el = 1000 * (time.perf_counter() - t0)
        et, er = pose_err(pose, rel)
        act1[name] = (it, et, er, el, hist)
        print(f"   point-to-{name:5s}       {it:4d}          {1000 * et:7.1f} mm          {math.degrees(er):6.3f}°      {el:5.1f} ms")
    print("   error after each iteration (translation mm / rotation °):")
    for name in ("point", "plane"):
        hh = act1[name][4]
        s = "  ".join(f"{1000 * pose_err(p, rel)[0]:.0f}/{math.degrees(pose_err(p, rel)[1]):.2f}" for p in hh[:8])
        print(f"     point-to-{name:5s}: {s}")

    # 2. basin of convergence
    print("\n2. the basin of convergence: 40 random scan pairs 1 s apart, the initial guess off by the amount shown"
          "\n   (success: within 5 cm and 1°)")
    print("   initial error       point-to-point   point-to-plane   median iterations (point / plane)")
    pairs = []
    for s in range(40):
        k = int(g.integers(0, len(xs) - 11))
        pairs.append((compose(inverse(xs[k]), xs[k + 10]), scan_points(g, xs[k]), scan_points(g, xs[k + 10])))
    act2 = {}
    for mt, mr in ((0.1, 2), (0.3, 5), (0.6, 10), (1.0, 20), (1.5, 30)):
        res = {"point": [], "plane": []}
        its = {"point": [], "plane": []}
        for rel2, d2, s2 in pairs:
            a = g.uniform(0, 2 * math.pi)
            init2 = rel2 + np.array([mt * math.cos(a), mt * math.sin(a), math.radians(mr) * g.choice([-1, 1])])
            for name in res:
                p, it, _ = icp(s2, d2, init2, method=name, reject="trim", keep=0.9, max_iter=100)
                et, er = pose_err(p, rel2)
                res[name].append(et < 0.05 and er < math.radians(1))
                its[name].append(it)
        act2[(mt, mr)] = (np.mean(res["point"]), np.mean(res["plane"]))
        print(f"   {100 * mt:3.0f} cm, {mr:2d}°          {100 * act2[(mt, mr)][0]:5.0f} %          {100 * act2[(mt, mr)][1]:5.0f} %"
              f"              {int(np.median(its['point']))} / {int(np.median(its['plane']))}")

    # 3. outliers
    print("\n3. outliers and partial overlap: pairs 2 s apart (about 1 m), with a 0.4 m 'person' standing 1 m"
          " in front of the robot in the new scan only; point-to-plane, initial guess off by 10 cm and 2°")
    print("   rejection                           success   mean translation error")
    act3 = {}
    cases = []
    for s in range(40):
        k = int(g.integers(0, len(xs) - 21))
        Bp = xs[k + 20]
        px, py = Bp[0] + 1.0 * math.cos(Bp[2]), Bp[1] + 1.0 * math.sin(Bp[2])
        person = np.array([[px - 0.2, py - 0.2, px + 0.2, py + 0.2]])
        cases.append((compose(inverse(xs[k]), Bp), scan_points(g, xs[k]), scan_points(g, Bp, boxes=np.vstack([BOXES, person]))))
    for name, kw in (("none", dict(reject="none")), ("distance > 0.3 m", dict(reject="dist", max_dist=0.3)),
                     ("trimmed, keep 80 %", dict(reject="trim", keep=0.8))):
        ok, errs = [], []
        for rel3, d3, s3 in cases:
            a = g.uniform(0, 2 * math.pi)
            init3 = rel3 + np.array([0.1 * math.cos(a), 0.1 * math.sin(a), math.radians(2) * g.choice([-1, 1])])
            p, _, _ = icp(s3, d3, init3, **kw)
            et, er = pose_err(p, rel3)
            ok.append(et < 0.05 and er < math.radians(1))
            errs.append(et)
        act3[name] = (float(np.mean(ok)), float(np.mean(errs)))
        print(f"   {name:34s}  {100 * act3[name][0]:5.0f} %     {100 * act3[name][1]:6.1f} cm")

    # 4. degeneracy
    print("\n4. degeneracy: the robot moves 0.50 m along +x between two scans; ICP starts from \"no motion\"."
          "\n   Eigenvalues of the alignment Hessian JᵀJ: the smallest belongs to the direction the scans pin down least")
    corridor = np.array([(-15, -1.2, 15, -1.0), (-15, 1.0, 15, 1.2)], float)
    niche = np.vstack([corridor[:1], [(-15, 1.0, 0.5, 1.2), (1.5, 1.0, 15, 1.2), (0.5, 1.0, 0.6, 2.0), (1.4, 1.0, 1.5, 2.0), (0.5, 2.0, 1.5, 2.1)]])
    act4 = {}
    print("   scene                         eigenvalues of JᵀJ         ICP motion found (point / plane)")
    for name, boxes, pose0 in (("a featureless corridor", corridor, np.array([0.0, 0.0, 0.0])),
                               ("the corridor with a doorway", niche, np.array([0.0, 0.0, 0.0])),
                               ("a room of the building", BOXES, np.array([3.0, 4.0, 0.0]))):
        pose1 = pose0 + np.array([0.5, 0.0, 0.0])
        d4 = scan_points(g, pose0, boxes=boxes)
        s4 = scan_points(g, pose1, boxes=boxes)
        w = np.linalg.eigvalsh(hessian(d4, normals(d4)))
        found = {m: icp(s4, d4, np.zeros(3), method=m, reject="trim", keep=0.9, max_iter=100)[0] for m in ("point", "plane")}
        act4[name] = (w, found)
        print(f"   {name:28s}  {w[0]:6.1f} {w[1]:6.1f} {w[2]:6.1f}       x = {found['point'][0]:+.2f} m / {found['plane'][0]:+.2f} m")

    # 5. scan-matching odometry
    every = 4
    print(f"\n5. scan-matching odometry: the 150 s drive, a scan every {every * DT:.1f} s, each matched onto the previous with"
          " point-to-plane ICP\n   (initial guess from wheel odometry, which has a 0.5°/s gyro bias)")
    ks = list(range(0, len(xs), every))
    wheel, icpp = [xs[0].copy()], [xs[0].copy()]
    prev = scan_points(g, xs[0])
    Nprev = normals(prev)
    t0 = time.perf_counter()
    iters = []
    for a, b in zip(ks, ks[1:]):
        od = dead_reckon(None, us, a, b)
        cur = scan_points(g, xs[b])
        p, it, _ = icp(cur, prev, od, method="plane", reject="trim", keep=0.9, Nd=Nprev)
        iters.append(it)
        wheel.append(compose(wheel[-1], od))
        icpp.append(compose(icpp[-1], p))
        prev, Nprev = cur, normals(cur)
    el = 1000 * (time.perf_counter() - t0) / (len(ks) - 1)
    truth = xs[ks]
    wheel, icpp = np.array(wheel), np.array(icpp)
    print("   poses                       final error         RMS position error   map accuracy (Lesson 10.1)")
    act5 = {}
    for name, P in (("true", truth), ("wheel odometry", wheel), ("ICP odometry", icpp)):
        fe, fr = pose_err(P[-1], truth[-1])
        rms = float(np.sqrt(np.mean(np.sum((P[:, :2] - truth[:, :2]) ** 2, axis=1))))
        _, acc = grid_map(P[::2], truth[::2], 60 + args.seed)
        act5[name] = (fe, math.degrees(fr), rms, acc)
        print(f"   {name:24s}   {fe:5.2f} m, {math.degrees(fr):5.1f}°      {rms:6.3f} m           {100 * acc:6.2f} %")
    print(f"   ICP took {el:.1f} ms and a median of {int(np.median(iters))} iterations per scan; its drift is small but grows without bound:"
          " nothing ties the end of the loop back to its start")

    if args.headless:
        assert act1["plane"][1] < 0.01 and act1["plane"][2] < math.radians(0.1) and act1["plane"][2] < act1["point"][2] / 5
        assert act2[(0.1, 2)][1] >= 0.95 and act2[(0.6, 10)][1] >= act2[(0.6, 10)][0] and act2[(1.5, 30)][1] < act2[(0.1, 2)][1]
        assert act3["trimmed, keep 80 %"][0] > act3["none"][0]
        w_c, f_c = act4["a featureless corridor"]
        w_n, f_n = act4["the corridor with a doorway"]
        w_r, f_r = act4["a room of the building"]
        assert w_c[0] < w_n[0] < w_r[0] and abs(f_c["plane"][0] - 0.5) > 0.3 and abs(f_c["point"][0] - 0.5) > 0.3
        assert abs(f_n["plane"][0] - 0.5) < 0.05 and abs(f_r["plane"][0] - 0.5) < 0.05
        assert act5["ICP odometry"][2] < act5["wheel odometry"][2] / 3 and act5["ICP odometry"][3] > act5["wheel odometry"][3]
        print("\nheadless checks passed")
        return 0

    animate(dict(src=src, dst=dst, rel=rel, hist=act1["point"][4], hist2=act1["plane"][4], truth=truth, wheel=wheel, icpp=icpp,
                 act2=act2, act4=act4, corridor=corridor), args)
    return 0


# ----------------------------------------------------------------------------
def animate(d, args):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.patches import Rectangle

    plt.rcParams.update({"font.size": 9})
    fig = plt.figure(figsize=(13.5, 7.6))
    gs = fig.add_gridspec(2, 3, hspace=0.32, wspace=0.25, left=0.07, right=0.98, top=0.9, bottom=0.1)
    axA, axB = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    axT = fig.add_subplot(gs[:, 2])
    axC, axD = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    fig.suptitle("Lesson 10.2: scan matching with ICP", fontsize=12, fontweight="bold")
    arts = []
    for ax, hist, name in ((axA, d["hist"], "point-to-point"), (axB, d["hist2"], "point-to-plane")):
        ax.plot(d["dst"][:, 0], d["dst"][:, 1], ".", color="#1b1f24", ms=3, label="previous scan")
        P = tf(d["src"], hist[0])
        sc, = ax.plot(P[:, 0], P[:, 1], ".", color="#d1242f", ms=3, label="new scan, moved by the estimate")
        ln = ax.plot([], [], color="#9aa2ad", lw=0.5)[0]
        ttl = ax.set_title("")
        ax.set_aspect("equal"); ax.grid(alpha=0.3); ax.legend(fontsize=7, loc="lower left")
        arts.append((sc, ln, ttl, hist, name, ax))
    for x0, y0, x1, y1 in BOXES:
        axT.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, color="#d7dbe0"))
    axT.plot(d["truth"][:, 0], d["truth"][:, 1], color="#1b1f24", lw=1.5, label="truth")
    axT.plot(d["wheel"][:, 0], d["wheel"][:, 1], color="#d9822b", lw=1.2, label="wheel odometry")
    axT.plot(d["icpp"][:, 0], d["icpp"][:, 1], color="#2457d6", lw=1.2, label="ICP odometry")
    axT.set_aspect("equal"); axT.legend(fontsize=7, loc="upper right"); axT.set_title("scan-matching odometry over 150 s")
    axT.set_xlim(-2, 16); axT.set_ylim(-2.5, 11.5)
    labels = [f"{int(100 * a)} cm\n{b}°" for a, b in d["act2"]]
    xx = np.arange(len(labels))
    axC.bar(xx - 0.2, [100 * v[0] for v in d["act2"].values()], 0.4, color="#d1242f", label="point-to-point")
    axC.bar(xx + 0.2, [100 * v[1] for v in d["act2"].values()], 0.4, color="#2457d6", label="point-to-plane")
    axC.set_xticks(xx, labels); axC.set_ylabel("success (%)"); axC.legend(fontsize=7); axC.set_title("basin of convergence")
    axC.set_xlabel("initial error")
    names = list(d["act4"])
    yy = np.arange(3)
    axD.barh(yy - 0.2, [d["act4"][n][1]["point"][0] for n in names], 0.4, color="#d1242f", label="point-to-point")
    axD.barh(yy + 0.2, [d["act4"][n][1]["plane"][0] for n in names], 0.4, color="#2457d6", label="point-to-plane")
    axD.axvline(0.5, color="k", ls="--", lw=1, label="true motion")
    axD.set_yticks(yy, ["featureless\ncorridor", "corridor with\na doorway", "room of the\nbuilding"]); axD.set_xlabel("motion along x found by ICP (m)"); axD.legend(fontsize=7, loc="lower right")
    axD.set_title("degeneracy: the robot moved 0.5 m along x")

    nmax = max(len(a[3]) for a in arts)

    def update(i):
        for sc, ln, ttl, hist, name, ax in arts:
            k = min(i, len(hist) - 1)
            P = tf(d["src"], hist[k])
            sc.set_data(P[:, 0], P[:, 1])
            idx, _ = nn(P, d["dst"])
            xs_, ys_ = [], []
            for p, q in zip(P[::3], d["dst"][idx[::3]]):
                xs_ += [p[0], q[0], np.nan]; ys_ += [p[1], q[1], np.nan]
            ln.set_data(xs_, ys_)
            et, er = pose_err(hist[k], d["rel"])
            ttl.set_text(f"{name}, iteration {k}: {100 * et:.1f} cm, {math.degrees(er):.2f}° off")
        return []

    anim = FuncAnimation(fig, update, frames=min(nmax, 40), interval=350, blit=False, repeat=not args.save)
    if args.save:
        print(f"saving {args.save} ...")
        anim.save(args.save, writer=PillowWriter(fps=3))
        print("done")
    else:
        plt.show()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=1, help="random seed for the drive, the pairs and the noise")
    p.add_argument("--save", metavar="FILE.gif")
    p.add_argument("--headless", action="store_true")
    return run_all(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
