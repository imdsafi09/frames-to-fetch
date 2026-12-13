"""Lesson 10.4 simulation: pose-graph SLAM.

The robot drives 300 s through Lesson 10.1's building. Every second it adds a node (a pose) to a graph:
an odometry edge from the previous node, and a loop-closure edge to any earlier node it is back next to
(as scan matching, Lesson 10.2, would find). Gauss-Newton optimises all the poses at once. In six acts:

  1. odometry against the optimised graph, iteration by iteration;
  2. the graph growing over time: what each new set of loop closures does;
  3. false loop closures: plain least squares against a robust (Cauchy) kernel;
  4. the map: Lesson 10.1's occupancy grid drawn from odometry, from the graph, and from the truth;
  5. uncertainty: marginal covariances with and without loop closures;
  6. sparsity and cost: the information matrix against EKF-SLAM's dense covariance.

Usage
-----
    python posegraph_sim.py
    python posegraph_sim.py --seed 3
    python posegraph_sim.py --save posegraph.gif
    python posegraph_sim.py --headless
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
DT, NODE_EVERY, T_DRIVE = 0.1, 10, 300.0
NB, ZMAX = 180, 8.0
ANG = np.linspace(-math.pi, math.pi, NB, endpoint=False)
SIG_ODO = np.array([0.02, 0.02, math.radians(0.8)])      # per edge (one second of driving, ICP-grade odometry)
SIG_LC = np.array([0.05, 0.05, math.radians(1.0)])       # a scan-matching loop closure
OM_ODO = np.diag(1 / SIG_ODO ** 2)
OM_LC = np.diag(1 / SIG_LC ** 2)


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def v2t(p):
    c, s = math.cos(p[2]), math.sin(p[2])
    return np.array([[c, -s, p[0]], [s, c, p[1]], [0, 0, 1.0]])


def t2v(T):
    return np.array([T[0, 2], T[1, 2], math.atan2(T[1, 0], T[0, 0])])


def rel(a, b):
    return t2v(np.linalg.inv(v2t(a)) @ v2t(b))


# ----------------------------------------------------------------------------- the graph and its optimiser
def edge_err_jac(xi, xj, z):
    ci, si = math.cos(xi[2]), math.sin(xi[2])
    cz, sz = math.cos(z[2]), math.sin(z[2])
    RiT = np.array([[ci, si], [-si, ci]])
    RzT = np.array([[cz, sz], [-sz, cz]])
    dRiT = np.array([[-si, ci], [-ci, -si]])
    dt = xj[:2] - xi[:2]
    e = np.r_[RzT @ (RiT @ dt - z[:2]), float(wrap(xj[2] - xi[2] - z[2]))]
    A = np.zeros((3, 3))
    A[:2, :2] = -RzT @ RiT
    A[:2, 2] = RzT @ dRiT @ dt
    A[2, 2] = -1
    B = np.zeros((3, 3))
    B[:2, :2] = RzT @ RiT
    B[2, 2] = 1
    return e, A, B


def build(poses, edges, w=None):
    n = 3 * len(poses)
    Hm, b, chi = np.zeros((n, n)), np.zeros(n), np.zeros(len(edges))
    for k, (i, j, z, Om) in enumerate(edges):
        e, A, B = edge_err_jac(poses[i], poses[j], z)
        chi[k] = e @ Om @ e
        Ow = Om * (1.0 if w is None else w[k])
        si, sj = slice(3 * i, 3 * i + 3), slice(3 * j, 3 * j + 3)
        AtO, BtO = A.T @ Ow, B.T @ Ow
        Hm[si, si] += AtO @ A
        Hm[si, sj] += AtO @ B
        Hm[sj, si] += BtO @ A
        Hm[sj, sj] += BtO @ B
        b[si] += AtO @ e
        b[sj] += BtO @ e
    return Hm, b, chi


def optimize(poses, edges, iters=15, robust_c=None, trace=False, tol=1e-6):
    """Gauss-Newton (with Cauchy IRLS weights if robust_c). Returns (poses, χ² history, weights, [poses])."""
    poses = np.array(poses, float)
    hist, snaps, w = [], [poses.copy()], None
    for _ in range(iters):
        if robust_c is not None:
            chi = build(poses, edges)[2]
            w = 1 / (1 + chi / robust_c ** 2)
        Hm, b, chi = build(poses, edges, w)
        hist.append(float(chi.sum()))
        Hm[:3, :3] += np.eye(3)
        dx = np.linalg.solve(Hm, -b).reshape(-1, 3)
        dx[0] = 0
        poses = poses + dx
        poses[:, 2] = wrap(poses[:, 2])
        snaps.append(poses.copy())
        if np.abs(dx).max() < tol:
            break
    hist.append(float(build(poses, edges)[2].sum()))
    if robust_c is not None:
        w = 1 / (1 + build(poses, edges)[2] / robust_c ** 2)
    return (poses, hist, w, snaps) if trace else (poses, hist, w)


def align(P, T):
    """The rigid transform (rotation + translation) that best fits P's positions onto T's, applied to P."""
    a, b = P[:, :2].mean(0), T[:, :2].mean(0)
    U, _, Vt = np.linalg.svd((P[:, :2] - a).T @ (T[:, :2] - b))
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    out = P.copy()
    out[:, :2] = (P[:, :2] - a) @ R.T + b
    out[:, 2] = wrap(P[:, 2] + math.atan2(R[1, 0], R[0, 0]))
    return out


def ate(P, T):
    """Absolute trajectory error after the best rigid alignment: how wrong the SHAPE of the trajectory is."""
    A = align(P, T)
    return float(np.sqrt(np.mean(np.sum((A[:, :2] - T[:, :2]) ** 2, axis=1))))


def raw_err(P, T):
    return float(np.sqrt(np.mean(np.sum((P[:, :2] - T[:, :2]) ** 2, axis=1))))


# ----------------------------------------------------------------------------- the drive and the graph
def drive(T=T_DRIVE):
    x = np.array([2.0, 3.0, math.atan2(1.5, 2.5)])
    wi, xs = 1, []
    for _ in range(int(round(T / DT))):
        tgt = np.array(WP[wi])
        if np.hypot(*(tgt - x[:2])) < 0.3:
            wi = (wi + 1) % len(WP)
            tgt = np.array(WP[wi])
        he = float(wrap(math.atan2(tgt[1] - x[1], tgt[0] - x[0]) - x[2]))
        v, w = (0.5 if abs(he) < 0.8 else 0.1), float(np.clip(2 * he, -1, 1))
        x = np.array([x[0] + v * DT * math.cos(x[2]), x[1] + v * DT * math.sin(x[2]), float(wrap(x[2] + w * DT))])
        xs.append(x)
    return np.array(xs)


def make_graph(truth, g, false_closures=0):
    """Odometry edges between consecutive nodes, true loop closures between revisited places (within 0.8 m and
    60°, at least 20 nodes apart, one per node), and optionally false closures (wrong pairs claimed to coincide)."""
    edges, odo = [], []
    for k in range(len(truth) - 1):
        z = rel(truth[k], truth[k + 1]) + SIG_ODO * g.standard_normal(3)
        edges.append((k, k + 1, z, OM_ODO))
        odo.append(z)
    lc = []
    for j in range(len(truth)):
        best = None
        for i in range(j - 20):
            d = math.hypot(*(truth[i, :2] - truth[j, :2]))
            if d < 0.8 and abs(wrap(truth[i, 2] - truth[j, 2])) < math.radians(60) and (best is None or d < best[1]):
                best = (i, d)
        if best is not None and j % 2 == 0:
            i = best[0]
            lc.append((i, j, rel(truth[i], truth[j]) + SIG_LC * g.standard_normal(3), OM_LC, True))
    bad = []
    while len(bad) < false_closures:
        i, j = sorted(g.integers(0, len(truth), 2))
        if j - i > 20 and math.hypot(*(truth[i, :2] - truth[j, :2])) > 3:
            bad.append((int(i), int(j), np.array([0.3 * g.standard_normal(), 0.3 * g.standard_normal(), 0.0]), OM_LC, False))
    init = [truth[0].copy()]
    for z in odo:
        init.append(t2v(v2t(init[-1]) @ v2t(z)))
    return edges, lc, bad, np.array(init)


# ----------------------------------------------------------------------------- occupancy grid (Lesson 10.1)
ORIGIN, EXT, RES = (-0.512, -0.523), (15.0, 10.0), 0.1


def cast(x, y, th, boxes=BOXES):
    a = th + ANG
    dx, dy = np.cos(a)[:, None], np.sin(a)[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        tx1, tx2 = (boxes[:, 0] - x) / dx, (boxes[:, 2] - x) / dx
        ty1, ty2 = (boxes[:, 1] - y) / dy, (boxes[:, 3] - y) / dy
    tmin = np.maximum(np.minimum(tx1, tx2), np.minimum(ty1, ty2))
    tmax = np.minimum(np.maximum(tx1, tx2), np.maximum(ty1, ty2))
    t = np.where((tmax >= tmin) & (tmin > 0), tmin, np.inf)
    return np.minimum(t.min(axis=1), ZMAX)


def grid_map(poses, true_poses, seed):
    g = np.random.default_rng(seed)
    rows, cols = int(EXT[1] / RES), int(EXT[0] / RES)
    L = np.zeros((rows, cols))
    lf, lo_ = math.log(0.4 / 0.6), math.log(0.7 / 0.3)
    for p, q in zip(poses, true_poses):
        r = cast(q[0], q[1], q[2])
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
    ghosts = int((occ & ~truth).sum())
    return L, float(acc), ghosts


# ----------------------------------------------------------------------------- the acts
def run_all(args):
    g = np.random.default_rng(args.seed)
    xs = drive()
    truth = xs[NODE_EVERY - 1::NODE_EVERY]
    truth = np.vstack([[2.0, 3.0, math.atan2(1.5, 2.5)], truth])
    edges, lc, bad, init = make_graph(truth, g, false_closures=10)
    print("Lesson 10.4: pose-graph SLAM")
    print(f"{len(truth)} nodes (one a second over a {T_DRIVE:.0f} s drive through Lesson 10.1's building), "
          f"{len(edges)} odometry edges (σ 2 cm, 0.8°), {len(lc)} loop closures (σ 5 cm, 1°)")
    graph = edges + [e[:4] for e in lc]

    # 1. optimisation
    t0 = time.perf_counter()
    opt, hist, _, snaps = optimize(init, graph, trace=True)
    el = time.perf_counter() - t0
    print("\n1. Gauss-Newton on the whole graph, starting from odometry")
    print("   (errors after the best rigid alignment with the truth: the anchor fixes node 0, but not what drifted before the first loop closure)")
    print("   iteration      χ²         position error (RMS)   worst")
    for k, P in enumerate(snaps[:8]):
        e = np.hypot(*(align(P, truth)[:, :2] - truth[:, :2]).T)
        print(f"   {k:5d}   {hist[k]:12.1f}       {ate(P, truth):6.3f} m           {e.max():6.3f} m")
    n_dof = 3 * len(graph) - 3 * (len(truth) - 1)
    print(f"   converged in {len(snaps) - 1} iterations, {1000 * el / (len(snaps) - 1):.0f} ms each (dense NumPy);"
          f" final χ² {hist[-1]:.1f} for {n_dof} degrees of freedom (expected about {n_dof})")
    print(f"   without alignment (relative to node 0): odometry {raw_err(init, truth):.2f} m RMS, optimised {raw_err(opt, truth):.2f} m RMS")

    # 2. growing
    print("\n2. the graph growing: optimising everything seen up to time t")
    print("   time   nodes   loop closures   odometry error (RMS, aligned)   optimised error (RMS, aligned)")
    act2 = []
    for tt in (60, 120, 180, 240, 300):
        n = tt + 1
        sub = edges[:n - 1] + [e[:4] for e in lc if e[1] < n]
        P, _, _ = optimize(init[:n], sub)
        act2.append((tt, ate(init[:n], truth[:n]), ate(P, truth[:n])))
        nl = sum(1 for e in lc if e[1] < n)
        print(f"   {tt:4d} s  {n:4d}       {nl:4d}               {ate(init[:n], truth[:n]):6.2f} m                     {ate(P, truth[:n]):6.3f} m")

    # 3. false closures
    print(f"\n3. false loop closures: {len(bad)} wrong edges (places > 3 m apart claimed to coincide) added to the {len(lc)} true ones")
    print("   optimiser                          RMS error   worst    weight of false closures   weight of true closures (min)")
    gb = graph + [e[:4] for e in bad]
    act3 = {}
    for name, c in (("least squares", None), ("Cauchy kernel, c = 3", 3.0)):
        P, hh, w = optimize(init, gb, iters=30, robust_c=c)
        e = np.hypot(*(align(P, truth)[:, :2] - truth[:, :2]).T)
        act3[name] = (ate(P, truth), e.max())
        if w is None:
            print(f"   {name:34s}  {ate(P, truth):6.3f} m  {e.max():5.2f} m          (all 1)")
        else:
            wf, wt = w[len(graph):], w[len(edges):len(graph)]
            act3[name] += (float(wf.max()), float(wt.min()))
            print(f"   {name:34s}  {ate(P, truth):6.3f} m  {e.max():5.2f} m          max {wf.max():.4f}                  {wt.min():.3f}")
    print(f"   without the false closures: {ate(opt, truth):.3f} m")

    # 4. maps
    print("\n4. the map: Lesson 10.1's occupancy grid (10 cm), from each set of poses, aligned (the scans are the same)")
    print("   poses               position error (RMS)   map accuracy   wrongly occupied cells")
    act4 = {}
    for name, P in (("odometry", init), ("pose graph", opt), ("truth", truth)):
        _, acc, gh = grid_map(align(P, truth), truth, 60 + args.seed)
        act4[name] = (acc, gh)
        print(f"   {name:18s}       {ate(P, truth):6.3f} m           {100 * acc:6.2f} %        {gh:5d}")

    # 5. uncertainty
    Hm = build(opt, graph)[0]
    Hm[:3, :3] += 1e8 * np.eye(3)
    C = np.linalg.inv(Hm)
    s_lc = np.array([math.sqrt(C[3 * i, 3 * i] + C[3 * i + 1, 3 * i + 1]) for i in range(len(truth))])
    Ho = build(opt, edges)[0]
    Ho[:3, :3] += 1e8 * np.eye(3)
    Co = np.linalg.inv(Ho)
    s_odo = np.array([math.sqrt(Co[3 * i, 3 * i] + Co[3 * i + 1, 3 * i + 1]) for i in range(len(truth))])
    err = np.hypot(*(opt[:, :2] - truth[:, :2]).T)                  # relative to node 0, like the covariance
    print("\n5. uncertainty: each node's position σ from the inverse of the information matrix")
    print(f"   odometry edges only:   σ grows to {s_odo.max():.2f} m at the last node")
    print(f"   with loop closures:    σ at most {s_lc.max():.3f} m (mean {s_lc.mean():.3f} m); the actual error is within 2σ at"
          f" {100 * np.mean(err < 2 * s_lc):.0f} % of the nodes")

    # 6. sparsity and cost
    nnz = np.count_nonzero(np.abs(build(opt, graph)[0]) > 0)
    nz = 3 * len(truth)
    print("\n6. sparsity: the information matrix H has a block for each node and each edge, nothing else")
    print(f"   this graph: H is {nz} × {nz}, {nnz} non-zeros ({100 * nnz / nz ** 2:.1f} %); an EKF over the same"
          f" {len(truth)} poses would carry a dense covariance of {nz ** 2} numbers")
    print("   nodes    H size     non-zeros   (fraction)   dense solve")
    act6 = []
    for n in (100, 200, 400, 800):
        chain = [(k, k + 1, np.array([1.0, 0, 0.05]), OM_ODO) for k in range(n - 1)] + \
                [(k, k + 50, np.array([0.5, 0, 0]), OM_LC) for k in range(0, n - 50, 10)]
        P0 = np.zeros((n, 3))
        P0[:, 0] = np.arange(n)
        Hc, bc, _ = build(P0, chain)
        Hc[:3, :3] += np.eye(3)
        t0 = time.perf_counter()
        np.linalg.solve(Hc, -bc)
        el2 = 1000 * (time.perf_counter() - t0)
        nn = np.count_nonzero(Hc)
        act6.append((n, nn, el2))
        print(f"   {n:5d}   {3 * n:5d}²     {nn:8d}      {100 * nn / (3 * n) ** 2:6.2f} %     {el2:8.1f} ms")

    if args.headless:
        assert ate(opt, truth) < ate(init, truth) / 3 and len(snaps) - 1 <= 10
        assert 0.5 * n_dof < hist[-1] < 2 * n_dof
        assert act2[-1][2] < act2[-1][1] / 3
        assert act3["Cauchy kernel, c = 3"][0] < act3["least squares"][0] / 3 and act3["Cauchy kernel, c = 3"][2] < 0.05
        assert act4["pose graph"][0] > act4["odometry"][0] + 0.03 and act4["pose graph"][1] < act4["odometry"][1] / 1.8
        assert s_odo.max() > 3 * s_lc.max()
        assert act6[-1][1] / (3 * 800) ** 2 < 0.02
        print("\nheadless checks passed")
        return 0

    animate(dict(truth=truth, init=init, opt=opt, snaps=snaps, hist=hist, lc=lc, graph=graph, seed=args.seed), args)
    return 0


# ----------------------------------------------------------------------------
def animate(d, args):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.patches import Rectangle

    plt.rcParams.update({"font.size": 9})
    fig = plt.figure(figsize=(13.5, 7.4))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.45, 1, 1], hspace=0.3, wspace=0.25, left=0.04, right=0.98, top=0.9, bottom=0.07)
    axG = fig.add_subplot(gs[:, 0])
    axX, axS = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])
    axO, axP = fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[1, 2])
    fig.suptitle("Lesson 10.4: pose-graph SLAM", fontsize=12, fontweight="bold")
    for x0, y0, x1, y1 in BOXES:
        axG.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, color="#e4e7eb"))
    T, I = d["truth"], d["init"]
    axG.plot(T[:, 0], T[:, 1], color="#9aa2ad", lw=1, label="truth")
    axG.plot(I[:, 0], I[:, 1], color="#d9822b", lw=1, label="odometry (the initial guess)")
    cur, = axG.plot([], [], ".-", color="#2457d6", lw=1.2, ms=3, label="graph estimate")
    lcl = [axG.plot([], [], color="#2a9d6f", lw=0.6)[0] for _ in d["lc"]]
    axG.set_aspect("equal"); axG.set_xlim(-3, 17); axG.set_ylim(-4, 12); axG.legend(fontsize=7, loc="lower right")
    ttl = axG.set_title("")
    axX.semilogy(range(len(d["hist"])), d["hist"], "o-", color="#2457d6")
    axX.set_xlabel("iteration"); axX.set_title("χ² (log scale)")
    curX = axX.axvline(0, color="#d1242f", lw=0.8)
    Hm = build(d["opt"], d["graph"])[0]
    axS.spy(np.abs(Hm) > 0, markersize=0.4, color="#1b1f24")
    axS.set_title("information matrix H: non-zeros"); axS.set_xticks([]); axS.set_yticks([])
    for ax, P, name in ((axO, d["init"], "odometry"), (axP, d["opt"], "pose graph")):
        L, acc, _ = grid_map(align(P, d["truth"]), d["truth"], 60 + d["seed"])
        ax.imshow(1 - 0.5 * (1 + np.tanh(L / 2)), cmap="gray", origin="lower", vmin=0, vmax=1,
                  extent=(ORIGIN[0], ORIGIN[0] + EXT[0], ORIGIN[1], ORIGIN[1] + EXT[1]))
        ax.set_title(f"map from {name} poses: {100 * acc:.1f} % accurate"); ax.set_xticks([]); ax.set_yticks([])

    frames = len(d["snaps"]) + 6

    def update(f):
        k = min(f, len(d["snaps"]) - 1)
        P = d["snaps"][k]
        cur.set_data(P[:, 0], P[:, 1])
        for l, (i, j, *_) in zip(lcl, d["lc"]):
            l.set_data([P[i, 0], P[j, 0]], [P[i, 1], P[j, 1]])
        ttl.set_text(f"iteration {k}: RMS error {ate(P, d['truth']):.2f} m; green = loop closures")
        curX.set_xdata([k, k])
        return []

    anim = FuncAnimation(fig, update, frames=frames, interval=600, blit=False, repeat=not args.save)
    if args.save:
        print(f"saving {args.save} ...")
        anim.save(args.save, writer=PillowWriter(fps=2))
        print("done")
    else:
        plt.show()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=1, help="random seed for the edge noise and the false closures")
    p.add_argument("--save", metavar="FILE.gif")
    p.add_argument("--headless", action="store_true")
    return run_all(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
