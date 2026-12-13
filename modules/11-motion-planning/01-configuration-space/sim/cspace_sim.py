"""Lesson 11.1 simulation: configuration space.

A planar 2-link arm (links 1.0 m and 0.8 m, 5 cm half-width) reaches among four round obstacles. Every
configuration (θ1, θ2) is one point of the arm's configuration space, a torus; the obstacles become
C-obstacles, the set of configurations where the arm touches something. In six acts:

  1. the C-space of the arm, cell by cell, and what each obstacle contributes;
  2. resolution: what a coarse grid gets wrong;
  3. topology: the torus, the free components, and a path that only exists because angles wrap;
  4. checking a motion, not just its ends: how fine the collision checks along an edge must be;
  5. mobile robots: a disk's C-obstacles are the obstacles grown by its radius; a translating polygon's are
     Minkowski sums; a rotating one needs a third dimension;
  6. the curse of dimensionality: why nobody grids the C-space of a 7-joint arm.

Usage
-----
    python cspace_sim.py
    python cspace_sim.py --save cspace.gif
    python cspace_sim.py --headless
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from collections import deque

import numpy as np

L1, L2, WID = 1.0, 0.8, 0.05
CIRCLES = [(1.1, 0.75, 0.28), (-0.9, 1.0, 0.32), (0.35, -1.35, 0.3), (-1.25, -0.55, 0.22)]
Q_START, Q_GOAL = (2.48, 1.92), (-2.20, 0.10)
N_PLAN = 90                                     # 4° cells for the path


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def angles(n):
    return -np.pi + (np.arange(n) + 0.5) * 2 * np.pi / n


# ----------------------------------------------------------------------------- the arm, vectorised
def seg_dist(p0, p1, c):
    d = p1 - p0
    t = np.clip(((c - p0) * d).sum(-1) / np.maximum((d * d).sum(-1), 1e-12), 0, 1)
    return np.linalg.norm(p0 + t[..., None] * d - c, axis=-1)


def fk(T1, T2):
    E = np.stack([L1 * np.cos(T1), L1 * np.sin(T1)], -1)
    return E, E + np.stack([L2 * np.cos(T1 + T2), L2 * np.sin(T1 + T2)], -1)


def collides(T1, T2, circles=CIRCLES):
    T1, T2 = np.asarray(T1, float), np.asarray(T2, float)
    E, T = fk(T1, T2)
    O = np.zeros_like(E)
    hit = np.zeros(T1.shape, bool)
    for cx, cy, r in circles:
        c = np.array([cx, cy])
        hit |= (seg_dist(O, E, c) < r + WID) | (seg_dist(E, T, c) < r + WID)
    return hit


def cspace(n, circles=CIRCLES):
    a = angles(n)
    T1, T2 = np.meshgrid(a, a, indexing="ij")
    return collides(T1, T2, circles)


def components(G, wrap_=True):
    n, m = G.shape
    lab = np.full((n, m), -1, int)
    k = 0
    for i0, j0 in zip(*np.nonzero(~G)):
        if lab[i0, j0] >= 0:
            continue
        lab[i0, j0] = k
        dq = deque([(i0, j0)])
        while dq:
            i, j = dq.popleft()
            for a, b in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                if wrap_:
                    a, b = a % n, b % m
                elif not (0 <= a < n and 0 <= b < m):
                    continue
                if not G[a, b] and lab[a, b] < 0:
                    lab[a, b] = k
                    dq.append((a, b))
        k += 1
    return lab, k


def cell_of(q, n):
    return tuple(int(((x + np.pi) % (2 * np.pi)) / (2 * np.pi / n)) % n for x in q)


def bfs(G, s, g, wrap_=True):
    """8-connected breadth-first search on the grid (Lesson 11.2 does this properly: Dijkstra and A*)."""
    n = G.shape[0]
    prev = {s: None}
    dq = deque([s])
    while dq:
        u = dq.popleft()
        if u == g:
            break
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di == dj == 0:
                    continue
                a, b = u[0] + di, u[1] + dj
                if wrap_:
                    a, b = a % n, b % n
                elif not (0 <= a < n and 0 <= b < n):
                    continue
                if not G[a, b] and (a, b) not in prev:
                    prev[(a, b)] = u
                    dq.append((a, b))
    if g not in prev:
        return None
    p = [g]
    while prev[p[-1]] is not None:
        p.append(prev[p[-1]])
    return p[::-1]


def path_q(p, n):
    a = angles(n)
    return np.array([(a[i], a[j]) for i, j in p])


def torus_len(Q):
    return float(sum(np.linalg.norm(wrap(b - a)) for a, b in zip(Q, Q[1:])))


def interp(qa, qb, k, short=True):
    qa, qb = np.asarray(qa, float), np.asarray(qb, float)
    d = wrap(qb - qa) if short else qb - qa
    return qa + np.linspace(0, 1, k)[:, None] * d


# ----------------------------------------------------------------------------- polygons (act 5)
def hull(P):
    P = sorted(set(map(tuple, np.round(np.asarray(P, float), 12))))
    if len(P) <= 2:
        return np.array(P)
    cr = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for p in P:
        while len(lo) >= 2 and cr(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(P):
        while len(up) >= 2 and cr(up[-2], up[-1], p) <= 0:
            up.pop()
        up.append(p)
    return np.array(lo[:-1] + up[:-1])


def minkowski(O, R):
    O, R = np.asarray(O, float), np.asarray(R, float)
    return hull((O[:, None, :] - R[None, :, :]).reshape(-1, 2))


def area(P):
    x, y = P[:, 0], P[:, 1]
    return 0.5 * abs(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def inside_convex(P, pts):
    """Points strictly inside a counter-clockwise convex polygon."""
    ok = np.ones(len(pts), bool)
    for a, b in zip(P, np.roll(P, -1, axis=0)):
        ok &= (b[0] - a[0]) * (pts[:, 1] - a[1]) - (b[1] - a[1]) * (pts[:, 0] - a[0]) > 0
    return ok


def sat_overlap(A, B):
    """Separating-axis test for two convex polygons."""
    for P in (A, B):
        for a, b in zip(P, np.roll(P, -1, axis=0)):
            nrm = np.array([a[1] - b[1], b[0] - a[0]])
            pa, pb = A @ nrm, B @ nrm
            if pa.max() <= pb.min() or pb.max() <= pa.min():
                return False
    return True


def rot(P, th):
    c, s = math.cos(th), math.sin(th)
    return np.asarray(P, float) @ np.array([[c, s], [-s, c]])


SQUARE = np.array([(-0.7, -0.2), (0.7, -0.2), (0.7, 0.2), (-0.7, 0.2)])            # the obstacle: a 1.4 × 0.4 m bar
TRI = np.array([(-0.35, -0.15), (0.55, 0.0), (-0.35, 0.15)])            # the robot, around its reference point            # the robot, around its reference point
ROOM = [(0, 0, 6, 0.1), (0, 3.9, 6, 4), (0, 0, 0.1, 4), (5.9, 0, 6, 4), (2, 0, 2.2, 2.6), (3.8, 1.4, 4, 4), (4.6, 0.8, 5.2, 1.4)]


def rect_dist(P, r):
    x0, y0, x1, y1 = r
    return np.hypot(np.maximum(np.maximum(x0 - P[:, 0], 0), P[:, 0] - x1), np.maximum(np.maximum(y0 - P[:, 1], 0), P[:, 1] - y1))


# ----------------------------------------------------------------------------
def run_all(args):
    out = {}
    head = args.headless

    # 1 ------------------------------------------------------------------
    print("A planar 2-link arm: links 1.0 m and 0.8 m, 5 cm half-width; four round obstacles. C-space = (θ1, θ2) ∈ torus.")
    print("\n1. the C-space, cell by cell (2° cells: 180 × 180 configurations)")
    t0 = time.perf_counter()
    G = cspace(180)
    dt = time.perf_counter() - t0
    print(f"   {G.size} collision checks in {1000 * dt:.0f} ms (vectorised NumPy): {100 * G.mean():.1f} % of configurations collide")
    print("   obstacle (centre, radius)       its share of C-space   its share of the workspace disk (radius 1.8 m)")
    for c in CIRCLES:
        g = cspace(180, [c])
        print(f"   ({c[0]:5.2f}, {c[1]:5.2f}), {c[2]:.2f} m             {100 * g.mean():5.1f} %              {100 * (c[2] + WID) ** 2 / 1.8 ** 2:5.1f} %")
    print("   the same obstacle (radius 0.15 m) at different distances from the base:")
    print("   distance    share of C-space")
    for dist in (0.4, 0.8, 1.2, 1.6):
        print(f"    {dist:.1f} m        {100 * cspace(180, [(dist, 0.0, 0.15)]).mean():5.1f} %")
    print("   near the base, link 1 hits it whatever θ2 is: it blocks a full band of θ1. Far out, only some elbow angles reach it")
    out["frac"] = G.mean()

    # 2 ------------------------------------------------------------------
    print("\n2. resolution: each cell is tested only at its centre")
    print("   cells   cell size   in collision   free components   start → goal   cells marked free that are partly in collision")
    res = []
    for n in (12, 24, 45, 90, 180, 360):
        Gn = cspace(n)
        _, k = components(Gn)
        s, g = cell_of(Q_START, n), cell_of(Q_GOAL, n)
        ok = not Gn[s] and not Gn[g] and bfs(Gn, s, g) is not None
        # sub-sample every free cell 6 × 6
        a, h = angles(n), 2 * np.pi / n
        sub = (np.arange(6) + 0.5) / 6 - 0.5
        fi, fj = np.nonzero(~Gn)
        T1 = a[fi][:, None, None] + h * sub[None, :, None]
        T2 = a[fj][:, None, None] + h * sub[None, None, :]
        partly = collides(np.broadcast_to(T1, (len(fi), 6, 6)), np.broadcast_to(T2, (len(fi), 6, 6))).any(axis=(1, 2)).mean()
        res.append((n, Gn.mean(), k, ok, partly))
        print(f"   {n:4d}²     {360 / n:5.1f}°        {100 * Gn.mean():5.1f} %           {k:3d}           {'path' if ok else 'NONE':5s}          {100 * partly:5.1f} %")
    print(f"   a free cell is a claim about every configuration in it, checked at one: at 30° cells {100 * res[0][4]:.0f} % of those claims are wrong somewhere")
    print("   in the cell. Coarse cells also close real passages: at 30° the start and goal are no longer connected")
    out["res"] = res

    # 3 ------------------------------------------------------------------
    print(f"\n3. topology: start {Q_START}, goal {Q_GOAL} (radians), on a {N_PLAN} × {N_PLAN} grid")
    Gp = cspace(N_PLAN)
    _, kw = components(Gp, True)
    _, kn = components(Gp, False)
    print(f"   free components: {kw} on the torus, {kn} if the grid's edges are treated as walls")
    long_way = interp(Q_START, Q_GOAL, 400, short=False)
    short_way = interp(Q_START, Q_GOAL, 400, short=True)
    hl, hs = collides(long_way[:, 0], long_way[:, 1]), collides(short_way[:, 0], short_way[:, 1])
    print(f"   straight line in joint space, the long way (θ1 through 0):    {torus_len(long_way):.2f} rad, collides over {100 * hl.mean():.0f} % of it")
    print(f"   straight line in joint space, the short way (θ1 through ±π):  {torus_len(short_way):.2f} rad, collides over {100 * hs.mean():.0f} % of it")
    s, g = cell_of(Q_START, N_PLAN), cell_of(Q_GOAL, N_PLAN)
    pw, pn = bfs(Gp, s, g, True), bfs(Gp, s, g, False)
    Qw = path_q(pw, N_PLAN)
    Qw[0], Qw[-1] = Q_START, Q_GOAL
    print(f"   grid search on the torus:                                     {torus_len(Qw):.2f} rad, {len(pw)} cells, free")
    print(f"   grid search with walls at ±π:                                 {'no path' if pn is None else f'{torus_len(path_q(pn, N_PLAN)):.2f} rad'}")
    fine = np.concatenate([interp(a, b, 12) for a, b in zip(Qw, Qw[1:])])
    print(f"   the planned path re-checked at 0.3° steps: {int(collides(fine[:, 0], fine[:, 1]).sum())} collisions")
    out.update(G=Gp, path=Qw, kw=kw, kn=kn, hl=hl.any(), hs=hs.any(), pn=pn, fine_hits=int(collides(fine[:, 0], fine[:, 1]).sum()))

    # 4 ------------------------------------------------------------------
    print("\n4. checking a motion: 3000 random pairs of free configurations, up to 0.8 rad apart, joined by a straight segment")
    rng = np.random.default_rng(args.seed)
    A = rng.uniform(-np.pi, np.pi, (20000, 2))
    A = A[~collides(A[:, 0], A[:, 1])][:3000]
    B = A + rng.uniform(-0.8, 0.8, A.shape) * 0.71
    keep = ~collides(B[:, 0], B[:, 1])
    A, B = A[keep], B[keep]

    def bad(step):
        D = B - A
        k = np.maximum(1, np.ceil(np.linalg.norm(D, axis=1) / step)).astype(int)
        res_ = np.zeros(len(A), bool)
        for kk in np.unique(k):
            m = k == kk
            t = np.linspace(0, 1, kk + 1)
            P = A[m][:, None, :] + t[None, :, None] * D[m][:, None, :]
            res_[m] = collides(P[..., 0], P[..., 1]).any(axis=1)
        return res_

    truth = bad(0.001)
    print(f"   {len(A)} pairs with both ends free; {truth.sum()} of the segments actually pass through an obstacle")
    print("   check spacing      checks per segment (mean)    colliding segments missed")
    act4 = []
    for step in (np.inf, 0.4, 0.15, 0.05, 0.02, 0.005):
        b = bad(step)
        miss = int((truth & ~b).sum())
        npts = 2 if step == np.inf else float(np.mean(np.ceil(np.linalg.norm(B - A, axis=1) / step) + 1))
        act4.append((step, miss))
        print(f"   {'ends only' if step == np.inf else f'{step:5.3f} rad':12s}         {npts:6.1f}                     {miss:4d} of {truth.sum()}  ({100 * miss / max(truth.sum(), 1):4.1f} %)")
    print(f"   a check spacing of δ rad moves no point of the arm more than (l1 + l2)·δ = {L1 + L2:.1f}·δ m: to be sure, keep that below the clearance")
    out["act4"] = act4
    out["n_bad"] = int(truth.sum())

    # 5 ------------------------------------------------------------------
    print("\n5. mobile robots")
    rng = np.random.default_rng(10 + args.seed)
    P = rng.uniform((0, 0), (6, 4), (200000, 2))
    r = 0.3
    exact = np.zeros(len(P), bool)
    boxed = np.zeros(len(P), bool)
    for R in ROOM:
        exact |= rect_dist(P, R) < r
        boxed |= (P[:, 0] > R[0] - r) & (P[:, 0] < R[2] + r) & (P[:, 1] > R[1] - r) & (P[:, 1] < R[3] + r)
    print(f"   a disk robot (radius {r} m) in a 6 × 4 m room: its C-space is the room with every wall grown by {r} m")
    print(f"     grown with rounded corners (the exact Minkowski sum): {100 * (1 - exact.mean()):.1f} % of the room is free for its centre")
    print(f"     grown as boxes (a common shortcut):                   {100 * (1 - boxed.mean()):.1f} %, a little lost at every corner, never unsafe")
    C = minkowski(SQUARE, TRI)
    pts = rng.uniform(-1.4, 1.4, (8000, 2))
    sat = np.array([sat_overlap(SQUARE, TRI + p) for p in pts])
    ins = inside_convex(C, pts)
    print(f"   a triangle that only translates, against a 1.4 × 0.4 m bar: C-obstacle = bar ⊕ (−triangle), {len(C)} vertices, {area(C):.3f} m²")
    print(f"     8000 random positions, polygon-polygon test against point-in-C-obstacle: they agree at {100 * np.mean(sat == ins):.2f} %")
    print("   a triangle that also rotates: C-space is (x, y, θ); each θ has its own slice:")
    print("      θ       C-obstacle area")
    sl = []
    for deg in (0, 30, 60, 90, 120, 150, 180):
        a_ = area(minkowski(SQUARE, rot(TRI, math.radians(deg))))
        sl.append(a_)
        print(f"     {deg:4d}°      {a_:.3f} m²")
    print("   the slices differ: the C-obstacle is a twisted 3D solid, and a 2D map of grown obstacles is no longer enough")
    out.update(free_exact=1 - exact.mean(), free_box=1 - boxed.mean(), agree=np.mean(sat == ins), slices=sl)

    # 6 ------------------------------------------------------------------
    print("\n6. the curse of dimensionality: a grid of 64 cells per joint")
    qs = rng.uniform(-np.pi, np.pi, (200, 2))
    t0 = time.perf_counter()
    for q in qs:
        collides(np.array(q[0]), np.array(q[1]))
    per = (time.perf_counter() - t0) / len(qs)
    print(f"   one collision check, one configuration at a time: {1e6 * per:.0f} µs here (a real arm against a real mesh: 10–100 µs)")
    print("   joints      cells            time to fill the grid at 10 µs per check")
    for d in (2, 3, 4, 6, 7):
        cells = 64 ** d
        sec = cells * 1e-5
        if sec < 120:
            ts = f"{sec:.2f} s"
        elif sec < 7200:
            ts = f"{sec / 60:.0f} minutes"
        elif sec < 86400 * 365:
            ts = f"{sec / 86400:.1f} days"
        else:
            ts = f"{sec / (86400 * 365):,.1f} years"
        print(f"     {d}      {cells:16,d}     {ts}")
    print("   grids are for 2 or 3 dimensions (Lesson 11.2); arms need sampling-based planners that never build the C-space (Lesson 11.3)")

    if head:
        (n0, f0, k0, ok0, p0), (n4, f4, k4, ok4, p4) = res[0], res[4]
        assert 0.1 < out["frac"] < 0.5
        assert p4 < p0 / 3
        assert out["kw"] == 1 and out["kn"] > 1 and out["pn"] is None
        assert out["hl"] and out["hs"] and out["fine_hits"] == 0
        assert out["n_bad"] > 30 and out["act4"][0][1] == out["n_bad"] and out["act4"][-1][1] <= out["n_bad"] // 50
        assert out["free_box"] < out["free_exact"] and out["agree"] > 0.998
        assert max(sl) > 1.2 * min(sl) and abs(sl[0] - sl[-1]) < 1e-9
        print("\nheadless checks passed")
        return 0
    animate(out, args)
    return 0


# ----------------------------------------------------------------------------
def animate(d, args):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.patches import Circle, Polygon

    plt.rcParams.update({"font.size": 9})
    fig = plt.figure(figsize=(13.5, 5.2))
    gs = fig.add_gridspec(1, 3, wspace=0.28, left=0.04, right=0.98, top=0.84, bottom=0.1)
    axW, axC, axM = (fig.add_subplot(gs[0, k]) for k in range(3))
    fig.suptitle("Lesson 11.1: configuration space", fontsize=12, fontweight="bold")

    # workspace
    for cx, cy, r in CIRCLES:
        axW.add_patch(Circle((cx, cy), r, color="#c9ced6"))
    axW.add_patch(Circle((0, 0), L1 + L2, fill=False, ls=":", color="#9aa2ad"))
    for q, col in ((Q_START, "#2a9d6f"), (Q_GOAL, "#d1242f")):
        E, T = fk(np.array(q[0]), np.array(q[1]))
        axW.plot([0, E[0], T[0]], [0, E[1], T[1]], color=col, lw=2, alpha=0.35)
    arm, = axW.plot([], [], "-o", color="#2457d6", lw=4, ms=5, solid_capstyle="round")
    trace, = axW.plot([], [], color="#2457d6", lw=0.8, alpha=0.6)
    axW.set_aspect("equal"); axW.set_xlim(-2, 2); axW.set_ylim(-2, 2)
    axW.set_title("workspace: start (green) → goal (red)")

    # C-space
    G = d["G"]
    axC.imshow(G.T, origin="lower", extent=(-np.pi, np.pi, -np.pi, np.pi), cmap="Greys", vmin=0, vmax=1.6, interpolation="nearest")
    Q = d["path"]

    def broken(Q):
        Q = np.asarray(Q, float)
        out = [Q[0]]
        for a, b in zip(Q, Q[1:]):
            if np.any(np.abs(b - a) > np.pi):
                out.append([np.nan, np.nan])
            out.append(b)
        return np.array(out)

    BQ = broken(Q)
    sw = interp(Q_START, Q_GOAL, 200)
    SW = broken(wrap(sw))
    axC.plot(SW[:, 0], SW[:, 1], "--", color="#d1242f", lw=1, label="straight line (short way): collides")
    axC.plot(BQ[:, 0], BQ[:, 1], color="#2457d6", lw=1.6, label="grid search on the torus")
    axC.plot(*Q_START, "o", color="#2a9d6f"); axC.plot(*Q_GOAL, "o", color="#d1242f")
    cur, = axC.plot([], [], "o", color="#2457d6", ms=8)
    axC.set_xlabel("θ1 (rad)"); axC.set_ylabel("θ2 (rad)")
    axC.set_title("C-space: grey = C-obstacles; edges wrap")
    axC.legend(fontsize=7, loc="lower left")

    # Minkowski
    C = minkowski(SQUARE, TRI)
    axM.add_patch(Polygon(C, closed=True, color="#f3d2b3", label="C-obstacle = bar ⊕ (−triangle)"))
    axM.add_patch(Polygon(SQUARE, closed=True, color="#9aa2ad", label="obstacle"))
    rob = Polygon(TRI, closed=True, color="#2457d6", alpha=0.8, label="robot (translates only)")
    axM.add_patch(rob)
    ref, = axM.plot([], [], "o", color="#1b1f24", ms=4)
    axM.set_aspect("equal"); axM.set_xlim(-1.6, 1.6); axM.set_ylim(-1.6, 1.6)
    axM.set_title("a translating robot slides around an obstacle;\nits reference point traces the C-obstacle")
    axM.legend(fontsize=7, loc="lower left")
    # boundary walk
    per = np.concatenate([np.linspace(a, b, 12, endpoint=False) for a, b in zip(C, np.roll(C, -1, axis=0))])
    fine = np.concatenate([interp(a, b, 6) for a, b in zip(Q, Q[1:])])
    frames = len(fine) // 2 + 10

    def update(f):
        k = min(2 * f, len(fine) - 1)
        q = fine[k]
        E, T = fk(np.array(q[0]), np.array(q[1]))
        arm.set_data([0, E[0], T[0]], [0, E[1], T[1]])
        Ts = fk(fine[:k + 1, 0], fine[:k + 1, 1])[1]
        trace.set_data(Ts[:, 0], Ts[:, 1])
        qq = wrap(q)
        cur.set_data([qq[0]], [qq[1]])
        p = per[f % len(per)]
        rob.set_xy(TRI + p)
        ref.set_data([p[0]], [p[1]])
        return []

    anim = FuncAnimation(fig, update, frames=frames, interval=60, blit=False, repeat=not args.save)
    if args.save:
        print(f"saving {args.save} ...")
        anim.save(args.save, writer=PillowWriter(fps=15))
        print("done")
    else:
        plt.show()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=1, help="random seed for the sampled motions and positions")
    p.add_argument("--save", metavar="FILE.gif")
    p.add_argument("--headless", action="store_true")
    return run_all(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
