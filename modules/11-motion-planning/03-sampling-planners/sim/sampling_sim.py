"""Lesson 11.3 simulation: sampling-based planning (PRM, RRT, RRT*).

A point robot crosses a 10 × 10 m field of walls and posts; then a 7-joint arm plans in a C-space no grid
could hold. In six acts:

  1. RRT: one run, then 30 runs: how often it succeeds, how long it takes, how long its paths are;
  2. step size and goal bias: the two knobs of RRT;
  3. narrow passages: what makes sampling-based planning hard;
  4. PRM: build a roadmap once, then answer many queries;
  5. RRT*: paths that keep improving towards the optimum, against RRT plus shortcutting;
  6. seven joints: RRT in a 7-dimensional C-space (Lesson 11.1's grid would need 4.4 trillion cells).

Usage
-----
    python sampling_sim.py
    python sampling_sim.py --seed 2
    python sampling_sim.py --save sampling.gif
    python sampling_sim.py --headless
"""

from __future__ import annotations

import argparse
import heapq
import math
import sys
import time

import numpy as np

# ----------------------------------------------------------------------------- the field
SIZE = 10.0
RECTS = np.array([(2.0, 0.0, 2.5, 6.0), (4.5, 4.0, 5.0, 10.0), (7.0, 0.0, 7.5, 6.5)])
CIRCS = np.array([(3.5, 8.0, 0.6), (6.0, 7.6, 0.5), (8.6, 3.0, 0.7), (1.2, 4.2, 0.4), (3.4, 2.5, 0.5), (6.0, 2.0, 0.6)])
START, GOAL = np.array([1.0, 1.0]), np.array([9.0, 9.0])
BOUNDS = (np.zeros(2), np.full(2, SIZE))
RES = 0.05                                     # edge-check resolution, metres


def make_free(rects, circs):
    def free(Q):
        Q = np.atleast_2d(Q)
        ok = np.all((Q >= 0) & (Q <= SIZE), axis=1)
        for x0, y0, x1, y1 in rects:
            ok &= ~((Q[:, 0] >= x0) & (Q[:, 0] <= x1) & (Q[:, 1] >= y0) & (Q[:, 1] <= y1))
        for cx, cy, r in circs:
            ok &= (Q[:, 0] - cx) ** 2 + (Q[:, 1] - cy) ** 2 > r * r
        return ok
    return free


FREE = make_free(RECTS, CIRCS)


def seg_free(a, b, free, res=RES):
    k = max(1, int(math.ceil(float(np.linalg.norm(b - a)) / res)))
    t = np.linspace(0, 1, k + 1)[:, None]
    return bool(free(a + t * (b - a)).all())


def plen(P):
    P = np.asarray(P)
    return float(np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1)))


# ----------------------------------------------------------------------------- planners
def rrt(start, goal, free, bounds, rng, step=0.5, bias=0.05, max_iter=5000, tol=None, res=RES):
    lo, hi = bounds
    d = len(start)
    tol = step if tol is None else tol
    N = np.empty((max_iter + 2, d)); P = np.full(max_iter + 2, -1)
    N[0] = start
    n = 1
    for it in range(1, max_iter + 1):
        tgt = goal if rng.random() < bias else rng.uniform(lo, hi)
        i = int(np.argmin(np.sum((N[:n] - tgt) ** 2, axis=1)))
        dv = tgt - N[i]
        L = float(np.linalg.norm(dv))
        q = tgt.copy() if L <= step else N[i] + dv * (step / L)
        if not seg_free(N[i], q, free, res):
            continue
        N[n], P[n] = q, i
        n += 1
        if np.linalg.norm(q - goal) <= tol and seg_free(q, goal, free, res):
            N[n], P[n] = goal, n - 1
            n += 1
            path, j = [], n - 1
            while j != -1:
                path.append(N[j]); j = P[j]
            return N[:n], P[:n], np.array(path[::-1]), it
    return N[:n], P[:n], None, max_iter


def rrt_connect(start, goal, free, bounds, rng, step=0.3, max_iter=5000, res=RES):
    """RRT-Connect (Kuffner and LaValle, 2000): a tree from each end. Extend one towards a random sample, then
    pull the other tree towards the new node, step after step, until it arrives or is blocked. Swap and repeat."""
    lo, hi = bounds
    d = len(start)
    T = [{"N": np.empty((max_iter * 4 + 2, d)), "P": np.full(max_iter * 4 + 2, -1), "n": 1} for _ in range(2)]
    T[0]["N"][0], T[1]["N"][0] = start, goal

    def add(tr, q, parent):
        tr["N"][tr["n"]], tr["P"][tr["n"]] = q, parent
        tr["n"] += 1
        return tr["n"] - 1

    def toward(tr, tgt):
        N = tr["N"][:tr["n"]]
        i = int(np.argmin(np.sum((N - tgt) ** 2, axis=1)))
        dv = tgt - N[i]
        L = float(np.linalg.norm(dv))
        q = tgt.copy() if L <= step else N[i] + dv * (step / L)
        if not seg_free(N[i], q, free, res):
            return None, False
        return add(tr, q, i), L <= step

    def branch(tr, j):
        out = []
        while j != -1:
            out.append(tr["N"][j]); j = tr["P"][j]
        return out

    a, b = 0, 1
    for it in range(1, max_iter + 1):
        j, _ = toward(T[a], rng.uniform(lo, hi))
        if j is not None:
            qn = T[a]["N"][j]
            while True:
                k, reached = toward(T[b], qn)
                if k is None:
                    break
                if reached:
                    pa, pb = branch(T[a], j), branch(T[b], k)
                    path = pa[::-1] + pb[1:] if a == 0 else pb[::-1] + pa[1:]
                    return np.array(path), it, T[0]["n"] + T[1]["n"]
        a, b = b, a
    return None, max_iter, T[0]["n"] + T[1]["n"]


def rrt_star(start, goal, free, bounds, rng, n_iter=4000, step=0.5, bias=0.05, gamma=6.0, checkpoints=(), res=RES):
    lo, hi = bounds
    d = len(start)
    N = np.empty((n_iter + 1, d)); P = np.full(n_iter + 1, -1); C = np.zeros(n_iter + 1)
    kids = [[] for _ in range(n_iter + 1)]
    N[0] = start
    n = 1
    record = {}

    def best_path():
        dg = np.linalg.norm(N[:n] - goal, axis=1)
        for j in np.argsort(C[:n] + dg):
            if dg[j] > step:
                continue
            if seg_free(N[j], goal, free, res):
                path, u = [goal], int(j)
                while u != -1:
                    path.append(N[u]); u = P[u]
                return np.array(path[::-1])
        return None

    cps = set(checkpoints)
    for it in range(1, n_iter + 1):
        tgt = goal if rng.random() < bias else rng.uniform(lo, hi)
        dist2 = np.sum((N[:n] - tgt) ** 2, axis=1)
        i = int(np.argmin(dist2))
        dv = tgt - N[i]
        L = float(np.linalg.norm(dv))
        q = tgt.copy() if L <= step else N[i] + dv * (step / L)
        if seg_free(N[i], q, free, res):
            r = min(step, gamma * (math.log(n + 1) / (n + 1)) ** (1 / d))
            dist = np.linalg.norm(N[:n] - q, axis=1)
            near = np.nonzero(dist <= r)[0]
            best, bc = i, C[i] + dist[i]
            for j in near[np.argsort(C[near] + dist[near])]:
                if C[j] + dist[j] >= bc - 1e-12:
                    break
                if seg_free(N[j], q, free, res):
                    best, bc = int(j), C[j] + dist[j]
                    break
            N[n], P[n], C[n] = q, best, bc
            kids[best].append(n)
            for j in near:
                if j == best:
                    continue
                c = bc + dist[j]
                if c < C[j] - 1e-12 and seg_free(q, N[j], free, res):
                    kids[P[j]].remove(j)
                    P[j] = n
                    kids[n].append(int(j))
                    delta = c - C[j]
                    stack = [int(j)]
                    while stack:
                        u = stack.pop()
                        C[u] += delta
                        stack.extend(kids[u])
            n += 1
        if it in cps:
            record[it] = best_path()
    return N[:n], P[:n], best_path(), record


def shortcut(path, free, rng, tries=200, res=RES):
    Pth = [np.asarray(p, float) for p in path]
    for _ in range(tries):
        if len(Pth) < 3:
            break
        seg = np.linalg.norm(np.diff(np.array(Pth), axis=0), axis=1)
        cum = np.concatenate([[0], np.cumsum(seg)])
        s1, s2 = np.sort(rng.uniform(0, cum[-1], 2))
        i1 = min(int(np.searchsorted(cum, s1, "right") - 1), len(seg) - 1)
        i2 = min(int(np.searchsorted(cum, s2, "right") - 1), len(seg) - 1)
        if i2 <= i1:
            continue
        a = Pth[i1] + (Pth[i1 + 1] - Pth[i1]) * ((s1 - cum[i1]) / max(seg[i1], 1e-12))
        b = Pth[i2] + (Pth[i2 + 1] - Pth[i2]) * ((s2 - cum[i2]) / max(seg[i2], 1e-12))
        if seg_free(a, b, free, res):
            Pth = Pth[:i1 + 1] + [a, b] + Pth[i2 + 1:]
    return np.array(Pth)


def prm_build(n, k, free, bounds, rng, res=RES):
    lo, hi = bounds
    V = []
    while len(V) < n:
        Q = rng.uniform(lo, hi, (4 * n, len(lo)))
        V.extend(Q[free(Q)][: n - len(V)])
    V = np.array(V)
    D = np.linalg.norm(V[:, None] - V[None], axis=2)
    adj = [[] for _ in range(n)]
    done = set()
    for i in range(n):
        for j in np.argsort(D[i])[1:k + 1]:
            key = (min(i, j), max(i, j))
            if key in done:
                continue
            done.add(key)
            if seg_free(V[i], V[j], free, res):
                adj[i].append((int(j), D[i, j])); adj[int(j)].append((i, D[i, j]))
    return V, adj


def components(adj):
    lab = [-1] * len(adj)
    k = 0
    for s in range(len(adj)):
        if lab[s] >= 0:
            continue
        stack = [s]; lab[s] = k
        while stack:
            u = stack.pop()
            for v, _ in adj[u]:
                if lab[v] < 0:
                    lab[v] = k; stack.append(v)
        k += 1
    return lab, k


def prm_query(V, adj, s, g, free, k=10, res=RES):
    n = len(V)
    graph = {i: list(adj[i]) for i in range(n)}
    graph[n], graph[n + 1] = [], []
    pts = {n: s, n + 1: g}
    for node, q in pts.items():
        d = np.linalg.norm(V - q, axis=1)
        for j in np.argsort(d)[:k]:
            if seg_free(q, V[j], free, res):
                graph[node].append((int(j), d[j])); graph[int(j)].append((node, d[j]))
    dist, came, heap, done = {n: 0.0}, {n: None}, [(0.0, n)], set()
    while heap:
        du, u = heapq.heappop(heap)
        if u in done:
            continue
        done.add(u)
        if u == n + 1:
            break
        for v, w in graph[u]:
            if du + w < dist.get(v, math.inf):
                dist[v] = du + w; came[v] = u; heapq.heappush(heap, (du + w, v))
    if n + 1 not in came:
        return None
    path, u = [], n + 1
    while u is not None:
        path.append(pts.get(u, V[u] if u < n else None)); u = came[u]
    return np.array(path[::-1])


def reference_length(free, s, g, res=0.05):
    """Near-optimal reference: A* on a fine 8-connected grid, then line-of-sight shortcuts."""
    n = int(round(SIZE / res))
    xs = (np.arange(n) + 0.5) * res
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    F = free(np.stack([X.ravel(), Y.ravel()], 1)).reshape(n, n)
    si, gi = tuple((s / res).astype(int)), tuple((g / res).astype(int))
    gs, came, heap, closed = {si: 0.0}, {si: None}, [(0.0, si)], set()
    oct_ = lambda a: max(abs(a[0] - gi[0]), abs(a[1] - gi[1])) + 0.41421356 * min(abs(a[0] - gi[0]), abs(a[1] - gi[1]))
    while heap:
        _, u = heapq.heappop(heap)
        if u in closed:
            continue
        closed.add(u)
        if u == gi:
            break
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if not (dr or dc):
                    continue
                v = (u[0] + dr, u[1] + dc)
                if not (0 <= v[0] < n and 0 <= v[1] < n) or not F[v] or (dr and dc and not (F[u[0] + dr, u[1]] and F[u[0], u[1] + dc])):
                    continue
                c = gs[u] + (1.41421356 if dr and dc else 1.0)
                if c < gs.get(v, math.inf):
                    gs[v] = c; came[v] = u; heapq.heappush(heap, (c + oct_(v), v))
    p, u = [], gi
    while u is not None:
        p.append((np.array(u) + 0.5) * res); u = came[u]
    p = [s] + p[::-1][1:-1] + [g]
    out, i = [p[0]], 0
    while i < len(p) - 1:
        j = len(p) - 1
        while j > i + 1 and not seg_free(p[i], p[j], free, 0.02):
            j -= 1
        out.append(p[j]); i = j
    return plen(out), np.array(out)


# ----------------------------------------------------------------------------- the 7-joint arm
NJ, LINK, ARM_W = 7, 0.25, 0.03
ARM_OBS = np.array([(0.95, 0.75, 0.25), (1.15, -0.45, 0.3), (-0.35, 1.25, 0.28), (0.1, -1.25, 0.3), (-1.2, -0.3, 0.2)])
Q_ARM_START = np.array([2.73, 0.1, 0.05, 0.03, -0.41, 0.39, 0.21])          # reaching left
Q_ARM_GOAL = np.array([0.81, -0.49, -0.34, 0.19, 0.0, -0.58, -0.23])         # threaded between the two right-hand posts
ARM_BOUNDS = (np.full(NJ, -math.pi), np.full(NJ, math.pi))


def arm_points(Q):
    Q = np.atleast_2d(Q)
    ang = np.cumsum(Q, axis=1)
    xy = np.zeros((len(Q), NJ + 1, 2))
    xy[:, 1:, 0] = np.cumsum(LINK * np.cos(ang), axis=1)
    xy[:, 1:, 1] = np.cumsum(LINK * np.sin(ang), axis=1)
    return xy


def arm_free(Q):
    xy = arm_points(Q)
    A, B = xy[:, :-1], xy[:, 1:]
    D = B - A
    L2 = np.maximum(np.sum(D * D, axis=2), 1e-12)
    ok = np.ones(len(xy), bool)
    for cx, cy, r in ARM_OBS:
        c = np.array([cx, cy])
        t = np.clip(np.sum((c - A) * D, axis=2) / L2, 0, 1)
        dist = np.linalg.norm(A + t[..., None] * D - c, axis=2)
        ok &= np.all(dist > r + ARM_W, axis=1)
    return ok


# ----------------------------------------------------------------------------
def run_all(args):
    out = {}
    head = args.headless
    print("A point robot in a 10 × 10 m field: three walls and six posts; start (1, 1), goal (9, 9). Edges checked every 5 cm.")
    t0 = time.perf_counter()
    Lref, Pref = reference_length(FREE, START, GOAL)
    print(f"reference: A* on a 5 cm grid, then line-of-sight shortcuts: {Lref:.2f} m (≈ the optimum), {1000 * (time.perf_counter() - t0):.0f} ms")
    out["Lref"], out["Pref"] = Lref, Pref

    # 1 ------------------------------------------------------------------
    print("\n1. RRT (step 0.5 m, goal bias 5 %)")
    rng = np.random.default_rng(args.seed)
    t0 = time.perf_counter()
    N1, P1, path1, it1 = rrt(START, GOAL, FREE, BOUNDS, rng)
    dt1 = time.perf_counter() - t0
    sc1 = shortcut(path1, FREE, np.random.default_rng(args.seed))
    print(f"   one run: {it1} iterations, {len(N1)} nodes, {1000 * dt1:.0f} ms; path {plen(path1):.2f} m ({plen(path1) / Lref:.2f} × the reference), "
          f"{plen(sc1):.2f} m after shortcutting ({plen(sc1) / Lref:.3f} ×)")
    its, lens, lsc, fails, times = [], [], [], 0, []
    for s in range(30):
        r = np.random.default_rng(1000 + s)
        t0 = time.perf_counter()
        _, _, p, it = rrt(START, GOAL, FREE, BOUNDS, r)
        times.append(time.perf_counter() - t0)
        if p is None:
            fails += 1
            continue
        its.append(it); lens.append(plen(p) / Lref); lsc.append(plen(shortcut(p, FREE, r)) / Lref)
    print("   30 runs:")
    print(f"     succeeded within 5000 iterations   {30 - fails} of 30")
    print(f"     iterations                         median {np.median(its):.0f}, range {min(its)}–{max(its)}")
    print(f"     time                               median {1000 * np.median(times):.0f} ms")
    print(f"     path length / reference            median {np.median(lens):.2f}, worst {max(lens):.2f}")
    print(f"     after shortcutting                 median {np.median(lsc):.3f}, worst {max(lsc):.3f}")
    out.update(N1=N1, P1=P1, path1=path1, sc1=sc1, rrt_fails=fails, rrt_len=np.median(lens), rrt_sc=np.median(lsc), rrt_its=np.median(its))

    # 2 ------------------------------------------------------------------
    print("\n2. step size and goal bias: median iterations to a path over 10 runs (failures within 5000 in brackets)")
    steps, biases = (0.25, 0.5, 1.0, 2.0), (0.0, 0.05, 0.2, 0.5)
    print("   step  \\ bias " + "".join(f"{b:>12.2f}" for b in biases))
    grid2 = {}
    for st in steps:
        row = []
        for b in biases:
            itv, fl = [], 0
            for s in range(10):
                _, _, p, it = rrt(START, GOAL, FREE, BOUNDS, np.random.default_rng(2000 + s), step=st, bias=b)
                if p is None:
                    fl += 1
                else:
                    itv.append(it)
            med = np.median(itv) if itv else np.inf
            grid2[(st, b)] = (med, fl)
            row.append(f"{med:7.0f}" + (f" ({fl})" if fl else "    "))
        print(f"   {st:4.2f} m       " + "".join(f"{x:>12s}" for x in row))
    print("   longer steps cross open space faster, but beyond about 1 m the gain stops: long extensions keep hitting obstacles.")
    print("   A little goal bias helps; a lot turns RRT greedy, and it keeps running into the same wall")
    out["grid2"] = grid2

    # 3 ------------------------------------------------------------------
    print("\n3. narrow passages: a wall across the field at x = 5 with one gap; median iterations over 10 runs (budget 10000)")
    print("   gap      share of the field the gap is   median iterations   failures")
    act3 = []
    for w in (2.0, 1.0, 0.5, 0.25, 0.1):
        rects = np.array([(4.8, 0.0, 5.2, 5.0 - w / 2), (4.8, 5.0 + w / 2, 5.2, SIZE)])
        free3 = make_free(rects, np.zeros((0, 3)))
        itv, fl = [], 0
        for s in range(10):
            _, _, p, it = rrt(START, GOAL, free3, BOUNDS, np.random.default_rng(3000 + s), max_iter=10000)
            if p is None:
                fl += 1
            else:
                itv.append(it)
        med = np.median(itv) if itv else np.inf
        act3.append((w, med, fl))
        print(f"   {w:4.2f} m          {100 * w * 0.4 / SIZE ** 2:6.3f} %               {med:7.0f}           {fl:2d} of 10")
    print("   the chance that a sample lands in (or the tree grows into) the passage falls with its width: uniform sampling's weakness")
    out["act3"] = act3

    # 4 ------------------------------------------------------------------
    print("\n4. PRM: build a roadmap once (k = 10 nearest neighbours), answer 25 random queries")
    rngq = np.random.default_rng(4000 + args.seed)
    queries = []
    while len(queries) < 25:
        a, b = rngq.uniform(0, SIZE, (2, 2))
        if FREE(np.array([a, b])).all() and np.linalg.norm(a - b) > 4:
            queries.append((a, b))
    print("   samples   build time   edges   components   queries answered   mean query time   mean length (after shortcutting)")
    act4 = []
    for n in (30, 100, 300, 1000):
        rb = np.random.default_rng(5000 + n + args.seed)
        t0 = time.perf_counter()
        V, adj = prm_build(n, 10, FREE, BOUNDS, rb)
        tb = time.perf_counter() - t0
        _, kc = components(adj)
        ok, tq, Ls = 0, [], []
        for a, b in queries:
            t0 = time.perf_counter()
            p = prm_query(V, adj, a, b, FREE)
            tq.append(time.perf_counter() - t0)
            if p is not None:
                ok += 1
                Ls.append(plen(shortcut(p, FREE, rb, 100)))
        act4.append((n, tb, ok, np.mean(tq)))
        ne = sum(len(a_) for a_ in adj) // 2
        print(f"   {n:5d}     {1000 * tb:7.0f} ms   {ne:5d}       {kc:3d}             {ok:2d} of 25          {1000 * np.mean(tq):6.1f} ms        {np.mean(Ls) if Ls else float('nan'):6.2f} m")
        if n == 300:
            out["prm"] = (V, adj)
    rr = []
    t0 = time.perf_counter()
    for qi, (a, b) in enumerate(queries):
        _, _, p, _ = rrt(a, b, FREE, BOUNDS, np.random.default_rng(6000 + qi))
        rr.append(p is not None)
    trr = time.perf_counter() - t0
    print(f"   the same 25 queries by RRT, each from scratch: {sum(rr)} answered, {1000 * trr / 25:.0f} ms per query")
    print("   a roadmap pays its building cost once, then answers each query in milliseconds. In open space it connects easily;")
    w4 = 0.25
    free4 = make_free(np.array([(4.8, 0.0, 5.2, 5.0 - w4 / 2), (4.8, 5.0 + w4 / 2, 5.2, SIZE)]), np.zeros((0, 3)))
    cross = []
    while len(cross) < 20:
        a = rngq.uniform((0.2, 0.2), (4.5, 9.8)); b = rngq.uniform((5.5, 0.2), (9.8, 9.8))
        cross.append((a, b))
    print(f"   the narrow-passage field of act 3 (gap {w4} m), 20 queries from one side of the wall to the other:")
    print("   samples   components   queries answered")
    act4n = []
    for n in (100, 300, 1000, 3000):
        V, adj = prm_build(n, 10, free4, BOUNDS, np.random.default_rng(5500 + n + args.seed))
        _, kc = components(adj)
        ok = sum(prm_query(V, adj, a, b, free4) is not None for a, b in cross)
        act4n.append((n, kc, ok))
        print(f"   {n:5d}       {kc:4d}           {ok:2d} of 20")
    print("   the roadmap only crosses the wall once a sample happens to land in or near the gap")
    out["act4n"] = act4n
    out["act4"] = act4
    out["rrt25"] = trr / 25

    # 5 ------------------------------------------------------------------
    print("\n5. RRT* (step 0.5 m, rewiring radius min(0.5, 6·(log n / n)^½)): path length / reference as the iterations grow")
    cps = (500, 1000, 2000, 4000)
    rec5 = {c: [] for c in cps}
    t5 = []
    for s in range(5):
        t0 = time.perf_counter()
        Ns, Ps, ps, rec = rrt_star(START, GOAL, FREE, BOUNDS, np.random.default_rng(7000 + s), n_iter=4000, checkpoints=cps)
        t5.append(time.perf_counter() - t0)
        for c in cps:
            rec5[c].append(plen(rec[c]) / Lref if rec[c] is not None else np.inf)
        if s == 0:
            out.update(Ns=Ns, Ps=Ps, ps=ps)
    print("   iterations    RRT* (median of 5)    found in")
    for c in cps:
        v = np.array(rec5[c])
        print(f"   {c:6d}           {np.median(v):6.3f}             {int(np.isfinite(v).sum())} of 5")
    print(f"   4000 iterations take {np.median(t5):.1f} s here. RRT for comparison: {out['rrt_len']:.2f} raw, {out['rrt_sc']:.3f} after shortcutting")
    print("   RRT* is asymptotically optimal: its paths keep shortening; RRT's never do. Shortcutting gets close cheaply, but")
    print("   can't leave the 'homotopy class' (the side of each obstacle) that RRT happened to pick")
    out["rec5"] = {c: float(np.median(rec5[c])) for c in cps}

    # 6 ------------------------------------------------------------------
    print(f"\n6. seven joints: a planar arm of {NJ} links × {LINK} m among {len(ARM_OBS)} posts; RRT in the 7-D joint space")
    assert arm_free(Q_ARM_START)[0] and arm_free(Q_ARM_GOAL)[0]
    straight = seg_free(Q_ARM_START, Q_ARM_GOAL, arm_free, 0.02)
    print(f"   moving every joint straight to its goal angle: {'free' if straight else 'collides'}")
    r6 = np.random.default_rng(8000 + args.seed)
    t0 = time.perf_counter()
    N6, P6, p6r, it6r = rrt(Q_ARM_START, Q_ARM_GOAL, arm_free, ARM_BOUNDS, r6, step=0.3, bias=0.1, max_iter=5000, res=0.02)
    dt6r = time.perf_counter() - t0
    print(f"   RRT (goal bias 10 %): {'no path' if p6r is None else f'path after {it6r} iterations'} within 5000 iterations, {len(N6)} nodes, {dt6r:.1f} s")
    t0 = time.perf_counter()
    p6, it6, nn6 = rrt_connect(Q_ARM_START, Q_ARM_GOAL, arm_free, ARM_BOUNDS, r6, step=0.3, max_iter=5000, res=0.02)
    dt6 = time.perf_counter() - t0
    if p6 is None:
        print("   RRT-Connect: no path within 5000 iterations")
        out["arm"] = None
    else:
        s6 = shortcut(p6, arm_free, r6, 300, 0.02)
        fine_ok = all(seg_free(a, b, arm_free, 0.005) for a, b in zip(s6, s6[1:]))
        print(f"   RRT-Connect (a tree from each end): {it6} iterations, {nn6} nodes, {dt6:.2f} s; path {plen(p6):.2f} rad, {plen(s6):.2f} rad after shortcutting")
        print(f"   the shortcut path re-checked at 0.005 rad: {'free' if fine_ok else 'COLLIDES'}")
        print(f"   a grid with 64 cells per joint would need 64^7 = {64 ** 7:,} cells; the two trees used {nn6} nodes")
        out["arm"] = (p6, s6, fine_ok, it6)
    out["arm_rrt"] = p6r is not None
    out["arm_straight"] = straight

    if head:
        assert out["rrt_fails"] == 0 and 1.0 < out["rrt_len"] and out["rrt_sc"] < out["rrt_len"]
        g2 = out["grid2"]
        assert g2[(0.5, 0.05)][0] < g2[(0.25, 0.05)][0]
        a3 = out["act3"]
        assert a3[-1][1] > 3 * a3[0][1] or a3[-1][2] > 0
        a4 = out["act4"]
        assert a4[-1][2] >= 24 and a4[-1][3] < out["rrt25"]
        a4n = out["act4n"]
        assert a4n[0][2] < a4n[-1][2]
        r5 = out["rec5"]
        assert r5[4000] < r5[500] and r5[4000] < out["rrt_len"] and r5[4000] < 1.1
        assert not out["arm_straight"] and out["arm"] is not None and out["arm"][2]
        print("\nheadless checks passed")
        return 0
    animate(out, args)
    return 0


# ----------------------------------------------------------------------------
def animate(d, args):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Circle, Rectangle

    plt.rcParams.update({"font.size": 9})
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.9))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.84, bottom=0.04, wspace=0.08)
    fig.suptitle("Lesson 11.3: sampling-based planning", fontsize=12, fontweight="bold")
    for ax in axes[:2]:
        for x0, y0, x1, y1 in RECTS:
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, color="#9aa2ad"))
        for cx, cy, r in CIRCS:
            ax.add_patch(Circle((cx, cy), r, color="#9aa2ad"))
        ax.plot(*START, "o", color="#2a9d6f", ms=7); ax.plot(*GOAL, "*", color="#d1242f", ms=12)
        ax.set_xlim(0, SIZE); ax.set_ylim(0, SIZE); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    N1, P1 = d["N1"], d["P1"]
    tree = LineCollection([], colors="#2457d6", linewidths=0.6)
    axes[0].add_collection(tree)
    p1, = axes[0].plot([], [], color="#d1242f", lw=2)
    s1, = axes[0].plot([], [], color="#2a9d6f", lw=1.6, ls="--")
    t0 = axes[0].set_title("")
    Ns, Ps, ps = d["Ns"], d["Ps"], d["ps"]
    axes[1].add_collection(LineCollection([[Ns[P], Ns[i]] for i, P in enumerate(Ps) if P >= 0], colors="#7c4dbd", linewidths=0.4, alpha=0.6))
    axes[1].plot(ps[:, 0], ps[:, 1], color="#d1242f", lw=2)
    axes[1].plot(d["Pref"][:, 0], d["Pref"][:, 1], color="#1b1f24", lw=1, ls=":")
    axes[1].set_title(f"RRT*, 4000 iterations: {plen(ps):.2f} m (dotted: reference {d['Lref']:.2f} m)")

    ax = axes[2]
    for cx, cy, r in ARM_OBS:
        ax.add_patch(Circle((cx, cy), r, color="#9aa2ad"))
    R = NJ * LINK
    ax.add_patch(Circle((0, 0), R, fill=False, ls=":", color="#cfd4da"))
    for q, col in ((Q_ARM_START, "#2a9d6f"), (Q_ARM_GOAL, "#d1242f")):
        xy = arm_points(q)[0]
        ax.plot(xy[:, 0], xy[:, 1], color=col, lw=2, alpha=0.35)
    arm, = ax.plot([], [], "-o", color="#2457d6", lw=3, ms=3)
    ax.set_xlim(-R - 0.1, R + 0.1); ax.set_ylim(-R - 0.1, R + 0.1); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    if d["arm"] is not None:
        sp = d["arm"][1]
        fine = np.concatenate([np.linspace(a, b, max(2, int(np.linalg.norm(b - a) / 0.04))) for a, b in zip(sp, sp[1:])])
        ax.set_title(f"7 joints: RRT-Connect ({d['arm'][3]} iterations), shortcut")
    else:
        fine = np.array([Q_ARM_START])
    n1 = len(N1)
    grow = 80
    frames = grow + 20 + 0

    def update(f):
        k = min(n1, int(n1 * min(f, grow) / grow))
        segs = [[N1[P1[i]], N1[i]] for i in range(1, k)]
        tree.set_segments(segs)
        if f >= grow:
            p1.set_data(d["path1"][:, 0], d["path1"][:, 1])
            s1.set_data(d["sc1"][:, 0], d["sc1"][:, 1])
            t0.set_text(f"RRT: {plen(d['path1']):.2f} m; shortcut (dashed) {plen(d['sc1']):.2f} m")
        else:
            p1.set_data([], []); s1.set_data([], [])
            t0.set_text(f"RRT growing: {k} nodes")
        q = fine[min(len(fine) - 1, int(len(fine) * f / frames))]
        xy = arm_points(q)[0]
        arm.set_data(xy[:, 0], xy[:, 1])
        return []

    anim = FuncAnimation(fig, update, frames=frames, interval=80, blit=False, repeat=not args.save)
    if args.save:
        print(f"saving {args.save} ...")
        anim.save(args.save, writer=PillowWriter(fps=12))
        print("done")
    else:
        plt.show()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=1, help="random seed for the single runs (act 1, 4 and 6)")
    p.add_argument("--save", metavar="FILE.gif")
    p.add_argument("--headless", action="store_true")
    return run_all(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
