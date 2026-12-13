"""Lesson 14.3 simulation: multi-robot systems.

Several robots at once: who does which job, how they agree without a leader, how they get out of each other's
way, and how they plan through a warehouse together. Six acts, printed as tables, then an animation.

  1. Task allocation: greedy, auction and optimal assignments of robots to tasks.
  2. Consensus: agreeing on a value over a communication graph; connectivity sets the speed; rendezvous with a
     radio of limited range.
  3. Formations: consensus on offsets.
  4. Collision avoidance: eight robots swap places across a circle, with nothing, velocity obstacles, and
     reciprocal velocity obstacles.
  5. Multi-robot path planning: a warehouse; independent A* against prioritized planning in space and time.
  6. Communication: consensus when messages are lost.

Run:
    python multi_sim.py               # tables, then the animation
    python multi_sim.py --headless    # tables and checks only
    python multi_sim.py --save multi.gif
    python multi_sim.py --seed 2

This file is self-contained: it does not import solutions.py.
"""

from __future__ import annotations

import argparse
import heapq
import math
import sys
import time

import numpy as np

# ==========================================================================
# The lesson's functions (the same as solutions.py)


def disk_graph(P, radius):
    D = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
    A = (D <= radius).astype(int)
    np.fill_diagonal(A, 0)
    return A


def graph_laplacian(A):
    A = np.asarray(A, float)
    return np.diag(A.sum(axis=1)) - A


def algebraic_connectivity(L):
    return float(np.sort(np.linalg.eigvalsh(L))[1])


def consensus_step(x, L, eps):
    return x - eps * (L @ x)


def formation_step(x, offsets, A, eps):
    return x - eps * (graph_laplacian(A) @ (x - offsets))


def greedy_assignment(C):
    n, m = C.shape
    a = np.full(n, -1)
    free_r, free_t = set(range(n)), set(range(m))
    while free_r:
        i, j = min(((i, j) for i in free_r for j in free_t), key=lambda ij: C[ij])
        a[i] = j
        free_r.remove(i)
        free_t.remove(j)
    return a


def auction_assignment(C, eps):
    n, m = C.shape
    price, owner, a = np.zeros(m), np.full(m, -1), np.full(n, -1)
    unassigned, bids = list(range(n)), 0
    while unassigned:
        i = unassigned.pop(0)
        v = -C[i] - price
        order = np.argsort(-v)
        j = int(order[0])
        second = v[order[1]] if m > 1 else v[j]
        price[j] += v[j] - second + eps
        bids += 1
        if owner[j] >= 0:
            a[owner[j]] = -1
            unassigned.append(int(owner[j]))
        owner[j], a[i] = i, j
    return a, bids


def time_to_collision(p, v, R):
    c = p @ p - R * R
    if c <= 0:
        return 0.0
    a = v @ v
    b = -2 * p @ v
    disc = b * b - 4 * a * c
    if a < 1e-12 or disc <= 0 or b >= 0:
        return math.inf
    t = (-b - math.sqrt(disc)) / (2 * a)
    return t if t >= 0 else math.inf


def choose_velocity(v_pref, v_current, C, neighbours, R, tau, reciprocal=True):
    best, best_key = None, None
    for v in C:
        vt = 2 * v - v_current if reciprocal else v
        ttc = min([time_to_collision(p, vt - vo, R) for p, vo in neighbours] or [math.inf])
        key = (0, float(np.linalg.norm(v - v_pref))) if ttc > tau else (1, -ttc, float(np.linalg.norm(v - v_pref)))
        if best_key is None or key < best_key:
            best, best_key = v, key
    return best


def space_time_astar(grid, start, goal, reserved, max_t, reserved_goal_last=None):
    H, W = grid.shape
    goal, start = tuple(goal), tuple(start)
    last_goal_res = reserved_goal_last.get(goal, -1) if reserved_goal_last is not None else -1

    def h(c):
        return abs(c[0] - goal[0]) + abs(c[1] - goal[1])
    openq = [(h(start), 0, start)]
    came, seen = {}, {(start, 0)}
    while openq:
        _, t, c = heapq.heappop(openq)
        if c == goal and t > last_goal_res:
            path, k = [c], (c, t)
            while k in came:
                k = came[k]
                path.append(k[0])
            return path[::-1]
        if t >= max_t:
            continue
        for dx, dy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
            n = (c[0] + dx, c[1] + dy)
            if not (0 <= n[0] < W and 0 <= n[1] < H) or grid[n[1], n[0]]:
                continue
            if (n[0], n[1], t + 1) in reserved or ("edge", n, c, t) in reserved or (n, t + 1) in seen:
                continue
            seen.add((n, t + 1))
            came[(n, t + 1)] = (c, t)
            heapq.heappush(openq, (t + 1 + h(n), t + 1, n))
    return []


# ==========================================================================
# Helpers


def optimal_assignment(C):
    """The exact minimum-cost assignment by dynamic programming over subsets of tasks (fine for n <= 12)."""
    n, m = C.shape
    best = {0: (0.0, ())}
    for i in range(n):
        nxt = {}
        for mask, (c, a) in best.items():
            for j in range(m):
                if mask & (1 << j):
                    continue
                k = mask | (1 << j)
                cand = (c + C[i, j], a + (j,))
                if k not in nxt or cand[0] < nxt[k][0]:
                    nxt[k] = cand
        best = nxt
    c, a = min(best.values())
    return np.array(a)


def bfs_path(grid, s, g):
    """Plain shortest path on the grid, ignoring other robots."""
    H, W = grid.shape
    prev = {tuple(s): None}
    q = [tuple(s)]
    for c in q:
        if c == tuple(g):
            break
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = (c[0] + dx, c[1] + dy)
            if 0 <= n[0] < W and 0 <= n[1] < H and not grid[n[1], n[0]] and n not in prev:
                prev[n] = c
                q.append(n)
    if tuple(g) not in prev:
        return []
    p, c = [], tuple(g)
    while c is not None:
        p.append(c)
        c = prev[c]
    return p[::-1]


def conflicts(paths):
    """Vertex conflicts (two robots in one cell at once) and swaps, executing the paths together (each robot waits
    at its goal once there)."""
    T = max(len(p) for p in paths)
    at = lambda p, t: p[min(t, len(p) - 1)]
    vc = ec = 0
    for t in range(T):
        cells = [at(p, t) for p in paths]
        vc += len(cells) - len(set(cells))
        if t + 1 < T:
            for i in range(len(paths)):
                for j in range(i + 1, len(paths)):
                    if at(paths[i], t) == at(paths[j], t + 1) and at(paths[j], t) == at(paths[i], t + 1) and at(paths[i], t) != at(paths[i], t + 1):
                        ec += 1
    return vc, ec


def prioritized(grid, starts, goals, order, max_t=120):
    reserved, goal_last, paths = set(), {}, [None] * len(starts)
    # robots not yet planned still sit on their starts at t = 0; reserve the starts of lower-priority robots too
    for k, i in enumerate(order):
        res = set(reserved)
        for j in order[k + 1:]:
            res |= {(starts[j][0], starts[j][1], 0), (starts[j][0], starts[j][1], 1)}
        p = space_time_astar(grid, starts[i], goals[i], res, max_t, goal_last)
        if not p:
            return None
        paths[i] = p
        for t, c in enumerate(p):
            reserved.add((c[0], c[1], t))
            if t + 1 < len(p):
                reserved.add(("edge", c, p[t + 1], t))
        for t in range(len(p), max_t + 1):                     # it stays at its goal
            reserved.add((p[-1][0], p[-1][1], t))
        for t in range(len(p)):
            goal_last[p[t]] = max(goal_last.get(p[t], -1), t)
    return paths


def warehouse(rng, n_robots):
    """A 24 x 12 warehouse: rows of shelves with aisles; robots start along the bottom and go to random shelves'
    pick points."""
    W, H = 24, 12
    g = np.zeros((H, W), int)
    for y in (3, 4, 7, 8):
        for x0 in (3, 9, 15):
            g[y, x0:x0 + 5] = 1
    free_pick = [(x, y) for y in (2, 5, 6, 9) for x in range(3, 20) if not g[y, x]]
    starts = [(2 + 2 * i, 0) for i in range(n_robots)]
    goals = [free_pick[k] for k in rng.choice(len(free_pick), n_robots, replace=False)]
    return g, starts, goals


# ==========================================================================


def run_all(args):
    T0 = time.perf_counter()
    rng = np.random.default_rng(args.seed)
    out = {}
    print("Lesson 14.3: multi-robot systems")

    # ---------------------------------------------------------------- act 1
    print("\n1. task allocation: 8 robots and 8 tasks at random in a 10 m x 10 m yard, 200 times; cost = distance")
    print("   method                  total distance (mean)   vs optimal: mean   worst    longest single trip   bids")
    tot = {"greedy (nearest pair first)": [], "auction (eps = 0.01 m)": [], "optimal": []}
    mk = {k: [] for k in tot}
    bids = []
    for _ in range(200):
        R_ = rng.uniform(0, 10, (8, 2))
        T_ = rng.uniform(0, 10, (8, 2))
        C = np.hypot(R_[:, None, 0] - T_[None, :, 0], R_[:, None, 1] - T_[None, :, 1])
        ag = greedy_assignment(C)
        aa, nb = auction_assignment(C, 0.01)
        ao = optimal_assignment(C)
        bids.append(nb)
        for k, a in zip(tot, (ag, aa, ao)):
            tot[k].append(C[np.arange(8), a].sum())
            mk[k].append(C[np.arange(8), a].max())
    opt = np.array(tot["optimal"])
    a1 = {}
    for k in tot:
        r = np.array(tot[k]) / opt
        a1[k] = (float(np.mean(tot[k])), float(r.mean()), float(r.max()), float(np.mean(mk[k])))
        print(f"   {k:28s}  {a1[k][0]:6.2f} m                {100 * (a1[k][1] - 1):5.1f} %     {100 * (a1[k][2] - 1):5.1f} %"
              f"       {a1[k][3]:5.2f} m" + (f"            {np.mean(bids):.0f}" if k.startswith("auction") else ""))
    print("   greedy grabs the cheapest pair first and leaves expensive leftovers; the auction reaches the optimum")
    print("   (to within 8 x eps) by robots bidding against each other, with no central planner: each robot needs only")
    print("   its own costs and the current prices. Minimizing the total isn't minimizing the longest trip, which is")
    print("   what sets how long the whole job takes")
    out["act1"] = a1

    # ---------------------------------------------------------------- act 2
    print("\n2. consensus: 10 robots agree on the average of their readings (x <- x - eps L x, eps = 1 / (2 max degree))")
    print("   graph                         links   algebraic connectivity   steps until all within 1 % of the average")
    n = 10
    x0 = rng.normal(0, 1, n)
    graphs = {}
    A = np.zeros((n, n), int)
    for i in range(n - 1):
        A[i, i + 1] = A[i + 1, i] = 1
    graphs["a line"] = A.copy()
    A[0, n - 1] = A[n - 1, 0] = 1
    graphs["a ring"] = A.copy()
    B = A.copy()
    for i in range(n):
        B[i, (i + 3) % n] = B[(i + 3) % n, i] = 1
    graphs["a ring plus chords"] = B
    graphs["everyone to everyone"] = np.ones((n, n), int) - np.eye(n, dtype=int)
    a2 = {}
    for name, A in graphs.items():
        L = graph_laplacian(A)
        eps = 1 / (2 * A.sum(1).max())
        x = x0.copy()
        k = 0
        spread0 = np.ptp(x0)
        while np.max(np.abs(x - x0.mean())) > 0.01 * spread0 and k < 10000:
            x = consensus_step(x, L, eps)
            k += 1
        a2[name] = (int(A.sum() // 2), algebraic_connectivity(L), k)
        print(f"   {name:28s}  {a2[name][0]:4d}         {a2[name][1]:7.3f}                 {k:5d}")
    print("   each robot only ever talks to its neighbours, and still everyone ends at the exact average: the sum is")
    print("   conserved at every step. How fast depends on the second-smallest eigenvalue of L: a line of 10 needs"
          f" {a2['a line'][2] / a2['everyone to everyone'][2]:.0f}")
    print("   times as many steps as everyone-to-everyone")
    print("   rendezvous: 12 robots scattered over 20 m x 20 m move by consensus on their positions; radios reach r")
    print("   radio range     connected at the start   groups at the end   largest group")
    P0 = rng.uniform(0, 20, (12, 2))
    a2r = {}
    for r in (4.0, 6.0, 9.0, 14.0):
        P = P0.copy()
        con0 = algebraic_connectivity(graph_laplacian(disk_graph(P, r))) > 1e-9
        for _ in range(400):
            A = disk_graph(P, r)
            P = P - 0.05 * (graph_laplacian(A) @ P)
        A = disk_graph(P, 0.5)
        L = graph_laplacian(A)
        groups = int(np.sum(np.linalg.eigvalsh(L) < 1e-9))
        sizes = []
        seen = set()
        for i in range(12):
            if i in seen:
                continue
            comp, stack = {i}, [i]
            while stack:
                u = stack.pop()
                for v in np.nonzero(A[u])[0]:
                    if v not in comp:
                        comp.add(int(v))
                        stack.append(int(v))
            seen |= comp
            sizes.append(len(comp))
        a2r[r] = (con0, groups, max(sizes))
        print(f"   {r:5.1f} m          {'yes' if con0 else 'no ':3s}                     {groups:3d}                 {max(sizes):3d}")
    print("   a robot only moves towards those it can hear. If the graph starts disconnected, the groups meet separately")
    print("   and never find each other; connectivity is the whole game")
    out["act2"] = (a2, a2r)

    # ---------------------------------------------------------------- act 3
    print("\n3. formations: 6 robots form a hexagon of radius 2 m by consensus on x_i - offset_i, from random starts")
    off = np.array([[2 * math.cos(k * math.pi / 3), 2 * math.sin(k * math.pi / 3)] for k in range(6)])
    Xs = rng.uniform(-6, 6, (6, 2))
    ring6 = np.zeros((6, 6), int)
    for i in range(6):
        ring6[i, (i + 1) % 6] = ring6[(i + 1) % 6, i] = 1
    print("   graph            steps until the shape is within 1 cm   where the hexagon ends up (its centre)")
    a3 = {}
    traj3 = None
    for name, A in (("ring", ring6), ("everyone", np.ones((6, 6), int) - np.eye(6, dtype=int))):
        X = Xs.copy()
        tr = [X.copy()]
        k = 0
        while True:
            d = X - off
            if np.max(np.linalg.norm(d - d.mean(0), axis=1)) < 0.01 or k > 5000:
                break
            X = formation_step(X, off, A, 0.25 / A.sum(1).max())
            tr.append(X.copy())
            k += 1
        c = (X - off).mean(0)
        a3[name] = (k, c, Xs.mean(0))
        if name == "ring":
            traj3 = np.array(tr)
        print(f"   {name:15s}  {k:5d}                                  ({c[0]:+.2f}, {c[1]:+.2f}); the robots' average start was"
              f" ({Xs.mean(0)[0]:+.2f}, {Xs.mean(0)[1]:+.2f})")
    print("   the shape comes from the offsets; where it ends up comes from where the robots began (the average is")
    print("   preserved). To move the formation, move one robot (a leader) and the rest follow through the graph")
    out["act3"] = a3
    out["traj3"] = (traj3, off)

    # ---------------------------------------------------------------- act 4
    print("\n4. collision avoidance: 8 robots (radius 0.3 m, 1 m/s) on a circle of radius 4 m swap to the opposite side")
    print("   method                        collisions   closest pair   all arrived   path length / straight   heading wiggle")
    angles = np.linspace(-math.pi, math.pi, 32, endpoint=False)
    cands = np.vstack([np.column_stack([s * np.cos(angles), s * np.sin(angles)]) for s in (0.25, 0.5, 0.75, 1.0)] + [np.zeros((1, 2))])
    a4 = {}
    traces = {}
    for name, mode in (("none (straight at the goal)", None), ("velocity obstacles", False), ("reciprocal velocity obstacles", True)):
        N = 8
        th0 = np.linspace(0, 2 * math.pi, N, endpoint=False) + 0.05 * rng.normal(size=N)
        P = np.column_stack([4 * np.cos(th0), 4 * np.sin(th0)])
        G = -P.copy()
        V = np.zeros((N, 2))
        dt, Rr = 0.1, 0.6
        tr = [P.copy()]
        L_path = np.zeros(N)
        wig = np.zeros(N)
        prev_h = np.full(N, np.nan)
        min_d = math.inf
        coll = set()
        t_done = None
        for k in range(400):
            Vn = V.copy()
            for i in range(N):
                to = G[i] - P[i]
                d = np.linalg.norm(to)
                vp = to / d * min(1.0, d / 0.5) if d > 0.05 else np.zeros(2)
                if mode is None:
                    Vn[i] = vp
                    continue
                nbs = [(P[j] - P[i], V[j]) for j in range(N) if j != i and np.linalg.norm(P[j] - P[i]) < 4.0]
                Vn[i] = choose_velocity(vp, V[i], cands, nbs, Rr, 2.0, reciprocal=mode)
            V = Vn
            P = P + dt * V
            L_path += dt * np.linalg.norm(V, axis=1)
            h = np.arctan2(V[:, 1], V[:, 0])
            moving = np.linalg.norm(V, axis=1) > 0.05
            dh = np.abs((h - prev_h + math.pi) % (2 * math.pi) - math.pi)
            wig += np.where(moving & np.isfinite(prev_h), dh, 0.0)
            prev_h = np.where(moving, h, prev_h)
            tr.append(P.copy())
            D = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1]) + np.eye(N) * 99
            min_d = min(min_d, float(D.min()))
            for i, j in zip(*np.nonzero(D < Rr)):
                if i < j:
                    coll.add((i, j))
            if t_done is None and np.all(np.linalg.norm(P - G, axis=1) < 0.1):
                t_done = (k + 1) * dt
                break
        a4[name] = (len(coll), min_d, t_done, float(np.mean(L_path / 8.0)), float(np.mean(wig)))
        traces[name] = np.array(tr)
        print(f"   {name:29s}  {len(coll):5d}        {min_d:5.2f} m       " + (f"{t_done:5.1f} s" if t_done else "   no  ")
              + f"        {a4[name][3]:5.2f}                  {math.degrees(a4[name][4]):5.0f} deg")
    kk = list(a4)
    print("   with plain velocity obstacles each robot assumes the others won't move aside, so both swerve; next step")
    print("   both see the way clear and swing back, and so on: the wiggle, and here"
          + (f" {a4[kk[1]][0]} collisions as they swing into each other." if a4[kk[1]][0] else " near misses."))
    print("   Reciprocal velocity obstacles split the avoiding, half each: no collisions, and"
          f" {100 * a4[kk[2]][4] / max(a4[kk[1]][4], 1e-9):.0f} % of the wiggle,")
    print("   with no communication beyond seeing each other's velocity. (Some wiggle remains: eight robots meeting")
    print("   in the middle is a crowd, and the velocities are picked from a coarse set)")
    out["act4"] = a4
    out["traces"] = traces

    # ---------------------------------------------------------------- act 5
    print("\n5. multi-robot path planning: a 24 x 12 warehouse with shelves, robots start at the dock and go to pick points")
    print("   robots   independent shortest paths: collisions   prioritized: solved   makespan   sum of path lengths")
    a5 = {}
    demo = None
    for nr in (4, 8, 11):
        stats = {"conf": [], "solved": 0, "retry": 0, "mk": [], "soc": [], "ind_soc": []}
        for trial in range(20):
            g, S, Gs = warehouse(rng, nr)
            ind = [bfs_path(g, S[i], Gs[i]) for i in range(nr)]
            vc, ec = conflicts(ind)
            stats["conf"].append(vc + ec)
            paths = prioritized(g, S, Gs, list(range(nr)))
            tries = 1
            while paths is None and tries < 10:
                paths = prioritized(g, S, Gs, list(rng.permutation(nr)))
                tries += 1
            if paths is not None:
                stats["solved"] += 1
                stats["retry"] += tries > 1
                stats["mk"].append(max(len(p) - 1 for p in paths))
                stats["soc"].append(sum(len(p) - 1 for p in paths))
                stats["ind_soc"].append(sum(len(p) - 1 for p in ind))
                assert conflicts(paths) == (0, 0)
                if nr == 8 and demo is None:
                    demo = (g, paths, Gs)
        a5[nr] = (float(np.mean(stats["conf"])), stats["solved"], stats["retry"], float(np.mean(stats["mk"])),
                  float(np.mean(stats["soc"])) / float(np.mean(stats["ind_soc"])))
        print(f"   {nr:4d}        {a5[nr][0]:5.1f} per run                       {stats['solved']:2d} of 20"
              + (f" ({stats['retry']} needed another order)" if stats['retry'] else "") + f"   {a5[nr][3]:5.1f} steps"
              f"   {100 * (a5[nr][4] - 1):+5.1f} % vs ignoring each other")
    print("   planned one at a time, each robot treats the earlier ones' paths as moving obstacles in space and time")
    retries = sum(v[2] for v in a5.values())
    print("   (waiting is allowed). Collision-free, with a few percent of detours and waits. Not optimal, and not")
    print("   complete: a bad order can leave a robot no way through, and then another order must be tried"
          + (f" ({retries} of 60 runs here)" if retries else " (here the first order always worked)"))
    out["act5"] = a5
    out["demo"] = demo

    # ---------------------------------------------------------------- act 6
    print("\n6. communication: the ring-plus-chords consensus of act 2, when each message is lost with probability p")
    print("   lost       steps to 1 %   average when done (true 1.000)")
    A = graphs["a ring plus chords"]
    x1 = x0 - x0.mean() + 1.0
    a6 = {}
    for p in (0.0, 0.3, 0.6, 0.9):
        r6 = np.random.default_rng(100 + args.seed)
        x = x1.copy()
        k = 0
        eps = 1 / (2 * A.sum(1).max())
        while np.max(np.abs(x - x.mean())) > 0.01 * np.ptp(x1) and k < 20000:
            M = (r6.random(A.shape) > p).astype(int) * A
            M = np.triu(M, 1)
            M = M + M.T                                  # a link works both ways in a step, or not at all
            x = consensus_step(x, graph_laplacian(M), eps)
            k += 1
        a6[p] = (k, float(x.mean()))
        print(f"   {100 * p:3.0f} %      {k:6d}         {x.mean():.6f}")
    print("   lost messages slow consensus down but don't bias it, as long as each exchange is symmetric (both sides")
    print("   update, or neither) and the graph stays connected over time. One-sided updates break the conservation of")
    print("   the sum, and the robots agree on the wrong value")
    out["act6"] = a6
    print(f"\n(total {time.perf_counter() - T0:.1f} s)")

    if args.headless:
        a1 = out["act1"]
        k = list(a1)
        assert a1[k[0]][1] > 1.03 and a1[k[1]][1] < 1.0 + 8 * 0.01 / 20 + 1e-6 and abs(a1[k[2]][1] - 1) < 1e-12
        a2, a2r = out["act2"]
        names = list(a2)
        assert a2[names[0]][1] < a2[names[1]][1] < a2[names[2]][1] < a2[names[3]][1]
        assert a2[names[0]][2] > a2[names[1]][2] > a2[names[2]][2] > a2[names[3]][2]
        assert a2r[14.0][1] == 1 and any(v[1] > 1 for v in a2r.values())
        a3 = out["act3"]
        assert all(np.allclose(v[1], v[2], atol=0.02) for v in a3.values()) and a3["everyone"][0] < a3["ring"][0]
        a4 = out["act4"]
        k = list(a4)
        assert a4[k[0]][0] > 0 and a4[k[2]][0] == 0 and a4[k[2]][1] >= 0.6 - 1e-9
        assert a4[k[2]][4] < a4[k[1]][4] and a4[k[2]][2] is not None and a4[k[1]][1] < a4[k[2]][1]
        a5 = out["act5"]
        assert a5[8][0] > 0 and all(v[1] >= 18 for v in a5.values())
        a6 = out["act6"]
        assert a6[0.6][0] > a6[0.0][0] and all(abs(v[1] - 1.0) < 1e-9 for v in a6.values())
        print("\nheadless checks passed")
    return out


def animate(out, args):
    import matplotlib
    if args.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    traces = out["traces"]
    k = list(traces)
    trV, trR = traces[k[1]], traces[k[2]]
    g, paths, goals = out["demo"]
    fig = plt.figure(figsize=(15, 5.2))
    fig.suptitle("Lesson 14.3: multi-robot systems", fontweight="bold")
    axs = [fig.add_subplot(1, 3, i + 1) for i in range(3)]
    cols = plt.cm.tab10(np.arange(10))
    arts = []
    for ax, tr, title in ((axs[0], trV, "velocity obstacles: the wiggle"), (axs[1], trR, "reciprocal velocity obstacles")):
        ax.set_xlim(-5, 5)
        ax.set_ylim(-5, 5)
        ax.set_aspect("equal")
        ax.set_title(f"eight robots swap across a circle:\n{title}", fontsize=9)
        lines = [ax.plot([], [], color=cols[i % 10], lw=1)[0] for i in range(tr.shape[1])]
        dots = [plt.Circle((0, 0), 0.3, color=cols[i % 10], alpha=0.7) for i in range(tr.shape[1])]
        for d in dots:
            ax.add_patch(d)
        arts.append((tr, lines, dots))
    ax = axs[2]
    ax.imshow(g, origin="lower", cmap="Greys", alpha=0.7, extent=[-0.5, g.shape[1] - 0.5, -0.5, g.shape[0] - 0.5])
    ax.set_title("warehouse: prioritized planning in space and time", fontsize=9)
    for i, gg in enumerate(goals):
        ax.plot(*gg, "x", color=cols[i % 10], ms=8)
    wdots = [ax.plot([], [], "o", color=cols[i % 10], ms=9)[0] for i in range(len(paths))]
    T = max(len(p) for p in paths)
    nf = max(max(a[0].shape[0] for a in arts), T * 4) + 10

    def update(f):
        for tr, lines, dots in arts:
            i = min(f, tr.shape[0] - 1)
            for r in range(tr.shape[1]):
                lines[r].set_data(tr[:i + 1, r, 0], tr[:i + 1, r, 1])
                dots[r].center = tr[i, r]
        t = min(f / 4, T - 1)
        for r, p in enumerate(paths):
            a = p[min(int(t), len(p) - 1)]
            b = p[min(int(t) + 1, len(p) - 1)]
            s = t - int(t)
            wdots[r].set_data([a[0] + s * (b[0] - a[0])], [a[1] + s * (b[1] - a[1])])
        return []

    anim = FuncAnimation(fig, update, frames=nf, interval=50, blit=False, repeat=not args.save)
    fig.tight_layout()
    if args.save:
        anim.save(args.save, writer="pillow", fps=20)
        print(f"saved {args.save}")
    else:
        plt.show()
    return anim


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--headless", action="store_true", help="print the tables and run the checks; no animation")
    p.add_argument("--save", metavar="FILE", help="save the animation (e.g. multi.gif)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    out = run_all(args)
    if not args.headless:
        animate(out, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
