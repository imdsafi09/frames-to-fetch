"""Lesson 11.2 simulation: graph search on a grid map.

A round robot (radius 0.25 m) plans across Lesson 10.1's building, mapped as a 10 cm occupancy grid and
inflated by its radius (Lesson 11.1's C-space for a disk). In six acts:

  1. BFS, Dijkstra, A* with four heuristics, and greedy best-first: path length against work done;
  2. weighted A*: trading optimality for speed, with a guaranteed bound;
  3. admissibility: which heuristics overestimate the true cost-to-go, and what that costs;
  4. moves and smoothing: 4- against 8-connected grids, and shortcutting the path by line of sight;
  5. costmaps: inflation alone hugs the walls; a soft cost near them buys clearance;
  6. resolution: how the work grows as the cells shrink.

Usage
-----
    python search_sim.py
    python search_sim.py --save search.gif
    python search_sim.py --headless
"""

from __future__ import annotations

import argparse
import heapq
import math
import sys
import time
from collections import deque

import numpy as np

# ----------------------------------------------------------------------------- the world (Lesson 10.1)
W, H = 14.0, 9.0
BOXES = np.array([(0, 0, W, 0.2), (0, H - 0.2, W, H), (0, 0, 0.2, H), (W - 0.2, 0, W, H),
                  (6, 0, 6.2, 3.5), (6, 5.5, 6.2, H), (9, 5, W, 5.2),
                  (1.5, 6, 3, 7.5), (3.5, 1, 4.2, 2.2), (10, 1.5, 11, 2.5), (12, 6.5, 13.2, 7), (8, 7, 8.4, 7.4),
                  (9.6, 3.4, 9.7, 3.5)], float)
START, GOAL = (1.0, 8.2), (12.8, 6.0)          # metres
ROBOT_R = 0.25
SQ2 = math.sqrt(2.0)


def occupancy(res):
    nx, ny = int(round(W / res)), int(round(H / res))
    xs, ys = (np.arange(nx) + 0.5) * res, (np.arange(ny) + 0.5) * res
    X, Y = np.meshgrid(xs, ys)
    G = np.zeros((ny, nx), bool)
    for x0, y0, x1, y1 in BOXES:
        G |= (X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)
    return G


def obstacle_distance(G):
    """Euclidean-ish (8-connected chamfer) distance in cells to the nearest blocked cell."""
    n, m = G.shape
    D = np.full(G.shape, np.inf)
    heap = [(0.0, int(r), int(c)) for r, c in zip(*np.nonzero(G))]
    for _, r, c in heap:
        D[r, c] = 0.0
    heapq.heapify(heap)
    while heap:
        d, r, c = heapq.heappop(heap)
        if d > D[r, c]:
            continue
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr or dc:
                    a, b = r + dr, c + dc
                    if 0 <= a < n and 0 <= b < m:
                        nd = d + (SQ2 if dr and dc else 1.0)
                        if nd < D[a, b]:
                            D[a, b] = nd
                            heapq.heappush(heap, (nd, a, b))
    return D


def cell(p, res):
    return (int(p[1] / res), int(p[0] / res))


# ----------------------------------------------------------------------------- search
def nbrs(G, r, c, conn):
    n, m = G.shape
    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        a, b = r + dr, c + dc
        if 0 <= a < n and 0 <= b < m and not G[a, b]:
            yield a, b, 1.0
    if conn == 8:
        for dr, dc in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            a, b = r + dr, c + dc
            if 0 <= a < n and 0 <= b < m and not G[a, b] and not G[r + dr, c] and not G[r, c + dc]:
                yield a, b, SQ2


def h_fn(kind):
    if kind == "zero":
        return lambda a, b: 0.0
    if kind == "manhattan":
        return lambda a, b: abs(a[0] - b[0]) + abs(a[1] - b[1])
    if kind == "euclidean":
        return lambda a, b: math.hypot(a[0] - b[0], a[1] - b[1])
    if kind == "octile":
        return lambda a, b: max(abs(a[0] - b[0]), abs(a[1] - b[1])) + (SQ2 - 1) * min(abs(a[0] - b[0]), abs(a[1] - b[1]))
    raise ValueError(kind)


def search(G, s, g, kind="octile", weight=1.0, cost=None, conn=8, greedy=False, record=False):
    """A* family. greedy=True orders the frontier by h alone (greedy best-first)."""
    h = h_fn(kind)
    gs = {s: 0.0}
    came = {s: None}
    closed = set()
    order = []
    heap = [(weight * h(s, g), 0.0, s)]
    while heap:
        _, gu, u = heapq.heappop(heap)
        if u in closed:
            continue
        closed.add(u)
        if record:
            order.append(u)
        if u == g:
            break
        for a, b, L in nbrs(G, u[0], u[1], conn):
            v = (a, b)
            gv = gu + L * (1.0 if cost is None else cost[a, b])
            if gv < gs.get(v, math.inf):
                gs[v] = gv
                came[v] = u
                pri = h(v, g) if greedy else gv + weight * h(v, g)
                heapq.heappush(heap, (pri, gv, v))
    if g not in came:
        return None, math.inf, len(closed), order
    p = [g]
    while came[p[-1]] is not None:
        p.append(came[p[-1]])
    return p[::-1], gs[g], len(closed), order


def bfs(G, s, g, conn=8):
    came = {s: None}
    q = deque([s])
    n = 0
    while q:
        u = q.popleft()
        n += 1
        if u == g:
            break
        for a, b, _ in nbrs(G, u[0], u[1], conn):
            if (a, b) not in came:
                came[(a, b)] = u
                q.append((a, b))
    p = [g]
    while came[p[-1]] is not None:
        p.append(came[p[-1]])
    return p[::-1], n


def length(p):
    return float(sum(math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(p, p[1:])))


def cost_to_go(G, g):
    Hs = np.full(G.shape, np.inf)
    Hs[g] = 0.0
    heap = [(0.0, g)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > Hs[u]:
            continue
        for a, b, L in nbrs(G, u[0], u[1], 8):
            if d + L < Hs[a, b]:
                Hs[a, b] = d + L
                heapq.heappush(heap, (d + L, (a, b)))
    return Hs


def visible(G, a, b):
    k = int(math.ceil(4 * max(abs(a[0] - b[0]), abs(a[1] - b[1])))) + 1
    for t in np.linspace(0, 1, k + 1):
        r, c = a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])
        if G[int(round(r)), int(round(c))]:
            return False
    return True


def shortcut(G, p):
    """Line-of-sight smoothing: from each kept point, jump to the farthest later point in plain view."""
    out = [p[0]]
    i = 0
    while i < len(p) - 1:
        j = len(p) - 1
        while j > i + 1 and not visible(G, p[i], p[j]):
            j -= 1
        out.append(p[j])
        i = j
    return out


def turns(p, tol=1e-9):
    k = 0
    for a, b, c in zip(p, p[1:], p[2:]):
        d1, d2 = (b[0] - a[0], b[1] - a[1]), (c[0] - b[0], c[1] - b[1])
        if abs(d1[0] * d2[1] - d1[1] * d2[0]) > tol or d1[0] * d2[0] + d1[1] * d2[1] < 0:
            k += 1
    return k


# ----------------------------------------------------------------------------
def run_all(args):
    out = {}
    res = 0.1
    occ = occupancy(res)
    D = obstacle_distance(occ)
    Rc = ROBOT_R / res
    G = D <= Rc
    s, g = cell(START, res), cell(GOAL, res)
    free = int((~G).sum())
    print(f"Lesson 10.1's building, 14 × 9 m, as a {occ.shape[1]} × {occ.shape[0]} grid of 10 cm cells; inflated by the robot's "
          f"radius ({ROBOT_R} m): {free} free cells")
    print(f"start {START} m, goal {GOAL} m; 8-connected moves (1 and √2 cells), no cutting corners")

    # 1 ------------------------------------------------------------------
    print("\n1. the search algorithms (path length in metres; 'expanded' = cells taken off the frontier)")
    print("   algorithm                     length     expanded   (of free)   time")
    rows = {}
    t0 = time.perf_counter(); pb, nb = bfs(G, s, g); tb = time.perf_counter() - t0
    rows["BFS"] = (length(pb) * res, nb, tb, pb)
    for name, kw in (("Dijkstra", dict(kind="zero")), ("A*, Manhattan", dict(kind="manhattan")),
                     ("A*, Euclidean", dict(kind="euclidean")), ("A*, octile", dict(kind="octile")),
                     ("greedy best-first (octile)", dict(kind="octile", greedy=True))):
        t0 = time.perf_counter()
        p, c, n, _ = search(G, s, g, **kw)
        rows[name] = (length(p) * res, n, time.perf_counter() - t0, p)
    best = rows["Dijkstra"][0]
    for name, (L, n, t, _) in rows.items():
        tag = "optimal" if abs(L - best) < 1e-6 else f"+{100 * (L / best - 1):.1f} %"
        print(f"   {name:28s} {L:6.2f} m    {n:6d}      {100 * n / free:5.1f} %    {1000 * t:6.1f} ms   {tag}")
    print("   BFS counts moves, not metres: it is guaranteed the fewest moves, and only sometimes the shortest path (act 3)")
    out["rows"] = {k: v[:3] for k, v in rows.items()}
    out["best"] = best

    # 2 ------------------------------------------------------------------
    print("\n2. weighted A*: f = g + w·h (octile)")
    print("    w       length    (vs optimal)   expanded   bound w × optimal")
    act2 = []
    for w in (1.0, 1.2, 1.5, 2.0, 3.0, 5.0):
        p, c, n, _ = search(G, s, g, "octile", w)
        L = length(p) * res
        act2.append((w, L, n))
        print(f"   {w:4.1f}    {L:6.2f} m    +{100 * (L / best - 1):5.2f} %      {n:6d}       {w * best:6.2f} m")
    print("   with an admissible h, the path is never worse than w times the optimum; usually far better than the bound")
    out["act2"] = act2

    # 3 ------------------------------------------------------------------
    print("\n3. admissibility: h against the true cost-to-go h* (Dijkstra backwards from the goal), over every free cell")
    Hs = cost_to_go(G, g)
    fin = np.isfinite(Hs)
    rr, cc = np.nonzero(fin)
    dr, dc = np.abs(rr - g[0]), np.abs(cc - g[1])
    hs = {"zero": 0 * dr, "Euclidean": np.hypot(dr, dc), "octile": np.maximum(dr, dc) + (SQ2 - 1) * np.minimum(dr, dc), "Manhattan": dr + dc}
    hst = Hs[fin]
    print("   heuristic     cells where h > h*   largest overestimate   mean h / h*")
    act3 = {}
    for name, hv in hs.items():
        over = hv - hst
        bad = float(np.mean(over > 1e-9))
        mean_ratio = float(np.mean(hv[hst > 0] / hst[hst > 0]))
        act3[name] = (bad, float(over.max()))
        print(f"   {name:10s}       {100 * bad:5.1f} %            {max(0.0, over.max()) * res:5.2f} m            {mean_ratio:.3f}")
    print("   octile is the largest admissible estimate (it is exact in open space); Manhattan overestimates every diagonal")
    out["act3"] = act3
    rng = np.random.default_rng(args.seed)
    fr, fc = np.nonzero(~G)
    pairs = []
    while len(pairs) < 100:
        i, j = rng.integers(len(fr), size=2)
        if math.hypot(fr[i] - fr[j], fc[i] - fc[j]) * res > 3:
            pairs.append(((int(fr[i]), int(fc[i])), (int(fr[j]), int(fc[j]))))
    stats = {k: [0, 0.0, 0] for k in ("BFS", "A*, Manhattan", "A*, octile", "weighted A*, w = 2", "greedy best-first")}
    for a, b in pairs:
        opt, _, n_opt, _ = search(G, a, b, "octile")
        Lo = length(opt)
        for name in stats:
            if name == "BFS":
                pth, n = bfs(G, a, b)
            elif name == "A*, octile":
                pth, n = opt, n_opt
            else:
                kw = {"A*, Manhattan": dict(kind="manhattan"), "weighted A*, w = 2": dict(kind="octile", weight=2.0),
                      "greedy best-first": dict(kind="octile", greedy=True)}[name]
                pth, _, n, _ = search(G, a, b, **kw)
            ex = length(pth) / Lo - 1
            stats[name][0] += ex > 1e-9
            stats[name][1] = max(stats[name][1], ex)
            stats[name][2] += n
    print("   100 random queries (start and goal more than 3 m apart):")
    print("   method                 longer than optimal   worst excess   mean expanded")
    for name, (k, worst, nsum) in stats.items():
        print(f"   {name:22s}      {k:3d} of 100          +{100 * worst:5.1f} %        {nsum / 100:6.0f}")
    print("   only the admissible heuristic guarantees the optimum; the others trade it for less work. BFS guarantees only the")
    print("   fewest moves: whether that is also the shortest path depends on the query (try --seed 2)")
    out["stats"] = stats

    # 4 ------------------------------------------------------------------
    print("\n4. moves and smoothing")
    p4, c4, n4, _ = search(G, s, g, "manhattan", conn=4)
    p8 = rows["A*, octile"][3]
    ps = shortcut(G, p8)
    print("   path                                length     turns   waypoints")
    act4 = {}
    for name, p in (("4-connected (A*, Manhattan)", p4), ("8-connected (A*, octile)", p8), ("8-connected, then line-of-sight shortcuts", ps)):
        act4[name] = length(p) * res
        print(f"   {name:41s} {length(p) * res:6.2f} m    {turns(p):4d}     {len(p):4d}")
    print(f"   4-connected paths are up to √2 longer than the straight line, 8-connected up to 8 % longer; shortcutting removes the grid's zigzags")
    out["act4"] = act4
    out["smooth"] = ps

    # 5 ------------------------------------------------------------------
    print(f"\n5. costmaps: clearance from the walls along the path (the robot's edge is {ROBOT_R} m inside the centre's clearance)")
    p_point, _, _, _ = search(occ, s, g, "octile")
    hits = int(sum(D[q] <= Rc for q in p_point))
    print("   planner                                        length    min clearance   mean clearance   cells where the robot hits a wall")
    act5 = {}
    for name, Gm, cost in (("point robot, no inflation", occ, None),
                           ("inflated by the radius (Lesson 11.1)", G, None),
                           ("inflated + soft cost near walls", G, 1.0 + 10.0 * np.exp(-np.maximum(D - Rc, 0) / (0.3 / res)))):
        p, c, n, _ = search(Gm, s, g, "octile", cost=cost)
        clr = np.array([D[q] for q in p]) * res
        nh = int(sum(D[q] <= Rc for q in p))
        act5[name] = (length(p) * res, clr.min(), clr.mean(), nh)
        print(f"   {name:44s} {length(p) * res:6.2f} m    {clr.min():5.2f} m          {clr.mean():5.2f} m           {nh}")
    extra = 100 * (list(act5.values())[2][0] / list(act5.values())[1][0] - 1)
    print(f"   the soft cost (1 + 10·exp(−d / 0.3 m) beyond the radius) keeps the robot away from walls for {extra:.0f} % more length;")
    print("   octile is still admissible because every cell costs at least 1")
    out["act5"] = act5
    out["pt_hits"] = hits

    # 6 ------------------------------------------------------------------
    print("\n6. resolution")
    print("   cell     grid        free cells   Dijkstra expanded   time     A* expanded   time      path length")
    act6 = []
    for r6 in (0.2, 0.1, 0.05):
        o6 = occupancy(r6)
        G6 = obstacle_distance(o6) <= ROBOT_R / r6
        s6, g6 = cell(START, r6), cell(GOAL, r6)
        t0 = time.perf_counter(); pd, cd, nd, _ = search(G6, s6, g6, "zero"); td = time.perf_counter() - t0
        t0 = time.perf_counter(); pa, ca, na, _ = search(G6, s6, g6, "octile"); ta = time.perf_counter() - t0
        act6.append((r6, nd, na, length(pa) * r6))
        print(f"   {100 * r6:3.0f} cm   {o6.shape[1]:4d} × {o6.shape[0]:3d}    {int((~G6).sum()):7d}       {nd:7d}          {1000 * td:6.0f} ms   {na:7d}     {1000 * ta:6.0f} ms   {length(pa) * r6:6.2f} m")
    print("   halving the cell size quadruples the cells (in 2D); A*'s advantage holds at every resolution")
    out["act6"] = act6

    if args.headless:
        r = out["rows"]
        assert abs(r["A*, octile"][0] - best) < 1e-6 and abs(r["A*, Euclidean"][0] - best) < 1e-6
        assert r["A*, octile"][1] < r["A*, Euclidean"][1] < r["Dijkstra"][1]
        assert r["greedy best-first (octile)"][1] < r["A*, octile"][1]
        assert r["BFS"][0] >= best - 1e-9
        for w, L, n in act2:
            assert L <= w * best + 1e-6
        assert act2[-1][2] < act2[0][2] / 2
        assert act3["octile"][1] <= 1e-9 and act3["Euclidean"][1] <= 1e-9 and act3["Manhattan"][1] > 1
        a4 = list(act4.values())
        assert a4[0] > a4[1] > a4[2]
        a5 = list(act5.values())
        assert a5[0][3] > 0 and a5[1][3] == 0 and a5[2][3] == 0 and a5[2][2] > a5[1][2] + 0.05
        assert all(a < d / 2 for _, d, a, _ in act6)
        st = out["stats"]
        assert st["A*, octile"][0] == 0 and st["A*, Manhattan"][0] > 0
        assert st["weighted A*, w = 2"][1] <= 1.0 and st["greedy best-first"][2] < st["A*, octile"][2]
        print("\nheadless checks passed")
        return 0
    out.update(G=G, occ=occ, s=s, g=g, res=res, D=D)
    animate(out, args)
    return 0


# ----------------------------------------------------------------------------
def animate(d, args):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    G, s, g, res = d["G"], d["s"], d["g"], d["res"]
    runs = [("Dijkstra", dict(kind="zero")), ("A* (octile)", dict(kind="octile")), ("greedy best-first", dict(kind="octile", greedy=True))]
    data = []
    for name, kw in runs:
        p, c, n, order = search(G, s, g, record=True, **kw)
        data.append((name, p, order))

    plt.rcParams.update({"font.size": 9})
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.82, bottom=0.04, wspace=0.06)
    fig.suptitle("Lesson 11.2: graph search across Lesson 10.1's building (grey: walls grown by the robot's radius)", fontsize=12, fontweight="bold")
    ext = (0, W, 0, H)
    imgs, lines, ttls = [], [], []
    base = np.where(d["occ"], 0.25, np.where(G, 0.6, 1.0))
    for ax, (name, p, order) in zip(axes, data):
        ax.imshow(base, cmap="gray", origin="lower", extent=ext, vmin=0, vmax=1)
        im = ax.imshow(np.full(G.shape, np.nan), cmap="viridis", origin="lower", extent=ext, vmin=0, vmax=max(len(o) for _, _, o in data), alpha=0.75)
        ln, = ax.plot([], [], color="#d1242f", lw=2)
        ax.plot((s[1] + 0.5) * res, (s[0] + 0.5) * res, "o", color="#2a9d6f", ms=7)
        ax.plot((g[1] + 0.5) * res, (g[0] + 0.5) * res, "*", color="#d1242f", ms=12)
        ax.set_xticks([]); ax.set_yticks([])
        imgs.append(im); lines.append(ln); ttls.append(ax.set_title(name))
    longest = max(len(o) for _, _, o in data)
    step = max(1, longest // 70)
    frames = longest // step + 12

    def update(f):
        k = f * step
        for im, ln, ttl, (name, p, order) in zip(imgs, lines, ttls, data):
            A = np.full(G.shape, np.nan)
            sub = order[:k]
            if sub:
                rr, cc = np.array(sub).T
                A[rr, cc] = np.arange(len(sub))
            im.set_data(A)
            if k >= len(order):
                ln.set_data([(q[1] + 0.5) * res for q in p], [(q[0] + 0.5) * res for q in p])
                ttl.set_text(f"{name}: {len(order)} expanded, {length(p) * res:.2f} m")
            else:
                ttl.set_text(f"{name}: {min(k, len(order))} expanded")
        return []

    anim = FuncAnimation(fig, update, frames=frames, interval=70, blit=False, repeat=not args.save)
    if args.save:
        print(f"saving {args.save} ...")
        anim.save(args.save, writer=PillowWriter(fps=14))
        print("done")
    else:
        plt.show()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=1, help="random seed for the random queries in act 3")
    p.add_argument("--save", metavar="FILE.gif")
    p.add_argument("--headless", action="store_true")
    return run_all(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
