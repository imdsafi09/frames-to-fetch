"""Lesson 14.3 reference solutions: multi-robot systems.

Try exercises.py yourself first. These are here so you can check your work.

Conventions
-----------
* n robots. Positions are an (n, 2) array (or (n,) for a scalar each). A communication graph is a symmetric
  adjacency matrix A (n, n) of 0/1 with a zero diagonal: A[i, j] = 1 if robots i and j can talk.
* Task allocation: cost[i, j] is what robot i pays to do task j (n robots <= m tasks). An assignment is an int
  array a (n,) with a[i] the task of robot i, all different.
* Collision avoidance: discs of combined radius R; p_rel = p_other - p_self, v_rel = v_self - v_other.
* Grids: cell (x, y) is free where grid[y, x] == 0. Paths are lists of cells, one per time step.
"""

from __future__ import annotations

import heapq
import math

import numpy as np


# ==========================================================================
# 1. Who can talk to whom
def disk_graph(positions, radius):
    """The adjacency matrix of robots within radius of each other (not of themselves)."""
    P = np.asarray(positions, float)
    D = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
    A = (D <= radius).astype(int)
    np.fill_diagonal(A, 0)
    return A


# --------------------------------------------------------------------------
# 2. The graph Laplacian
def graph_laplacian(A):
    """L = D - A, with D the diagonal matrix of the degrees (row sums of A)."""
    A = np.asarray(A, float)
    return np.diag(A.sum(axis=1)) - A


# --------------------------------------------------------------------------
# 3. How well connected
def algebraic_connectivity(L):
    """The second-smallest eigenvalue of the (symmetric) Laplacian: zero exactly when the graph is disconnected,
    and the larger it is, the faster consensus converges."""
    return float(np.sort(np.linalg.eigvalsh(L))[1])


# --------------------------------------------------------------------------
# 4. Agreeing
def consensus_step(x, L, eps):
    """One step of discrete consensus, x <- x - eps L x: each robot moves towards its neighbours' values. Works on
    (n,) or (n, d) arrays. The average is preserved; for eps < 1 / max degree everything converges to it on a
    connected graph."""
    x = np.asarray(x, float)
    return x - eps * (np.asarray(L, float) @ x)


# --------------------------------------------------------------------------
# 5. Formations
def formation_step(x, offsets, A, eps):
    """One step of formation control: consensus on x_i - offset_i, so that each robot moves to restore its desired
    offset from its neighbours:  x_i <- x_i + eps sum_j A_ij ((x_j - x_i) - (offset_j - offset_i)).
    The formation settles at the shape of offsets, translated to wherever the robots agree."""
    x, d = np.asarray(x, float), np.asarray(offsets, float)
    L = graph_laplacian(A)
    return x - eps * (L @ (x - d))


# --------------------------------------------------------------------------
# 6. Task allocation, greedily
def greedy_assignment(cost):
    """Repeatedly take the cheapest remaining (robot, task) pair until every robot has a task."""
    C = np.asarray(cost, float)
    n, m = C.shape
    a = np.full(n, -1)
    free_r, free_t = set(range(n)), set(range(m))
    while free_r:
        i, j = min(((i, j) for i in free_r for j in free_t), key=lambda ij: C[ij])
        a[i] = j
        free_r.remove(i)
        free_t.remove(j)
    return a


# --------------------------------------------------------------------------
# 7. Task allocation by auction
def auction_assignment(cost, eps):
    """Bertsekas' auction: tasks have prices, starting at 0. While some robot has no task, it bids for the task j*
    with the best value v_j = -cost[i, j] - price[j]: it raises price[j*] by (best value - second-best value + eps),
    takes j*, and evicts whoever held it. Returns the assignment; its total cost is within n * eps of the optimum.
    (With a single task there is no second-best value: raise its price by eps.)"""
    C = np.asarray(cost, float)
    n, m = C.shape
    price = np.zeros(m)
    owner = np.full(m, -1)
    a = np.full(n, -1)
    unassigned = list(range(n))
    while unassigned:
        i = unassigned.pop(0)
        v = -C[i] - price
        order = np.argsort(-v)
        j = int(order[0])
        second = v[order[1]] if m > 1 else v[j]
        price[j] += v[j] - second + eps
        if owner[j] >= 0:
            a[owner[j]] = -1
            unassigned.append(int(owner[j]))
        owner[j] = i
        a[i] = j
    return a


# --------------------------------------------------------------------------
# 8. Will two robots collide?
def time_to_collision(p_rel, v_rel, R):
    """The first time t >= 0 at which two discs come within R of each other, if robot A moves at v_rel relative to
    B and B is at p_rel from A: the smallest t >= 0 with |p_rel - v_rel t| = R. 0 if they already overlap,
    inf if they never meet."""
    p, v = np.asarray(p_rel, float), np.asarray(v_rel, float)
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


# --------------------------------------------------------------------------
# 9. Choosing a velocity
def choose_velocity(v_pref, v_current, candidates, neighbours, R, tau, reciprocal=True):
    """Pick a velocity from candidates (k, 2) for a robot that wants v_pref, given neighbours as a list of
    (p_rel, v_other). A candidate v is tested against each neighbour with the relative velocity v - v_other (a
    velocity obstacle), or, if reciprocal, (2 v - v_current) - v_other (a reciprocal velocity obstacle: each robot
    assumes the other does half the avoiding). Among candidates with no collision within tau, return the one
    closest to v_pref; if every candidate collides, return the one that maximizes the time to the first collision
    (ties: closest to v_pref)."""
    C = np.asarray(candidates, float)
    vp, vc = np.asarray(v_pref, float), np.asarray(v_current, float)
    best, best_key = None, None
    for v in C:
        vt = 2 * v - vc if reciprocal else v
        ttc = min([time_to_collision(p, vt - np.asarray(vo, float), R) for p, vo in neighbours] or [math.inf])
        safe = ttc > tau
        key = (0, np.linalg.norm(v - vp)) if safe else (1, -ttc, np.linalg.norm(v - vp))
        if best_key is None or key < best_key:
            best, best_key = v, key
    return best


# --------------------------------------------------------------------------
# 10. Planning in space and time
def space_time_astar(grid, start, goal, reserved, max_t):
    """The shortest path (a list of cells, one per time step from t = 0) from start to goal on a 4-connected grid,
    where a robot may also wait in place, that avoids:
      * cells reserved at a time: (x, y, t) in reserved;
      * swaps: moving from c to c' between t and t+1 while another robot moves from c' to c, recorded in reserved
        as ("edge", c', c, t);
    and that reaches the goal at a time after which the goal is never reserved again (up to max_t), so the robot
    can stay there. Returns [] if there is no such path within max_t steps."""
    H, W = np.asarray(grid).shape
    goal = tuple(goal)
    start = tuple(start)
    last_goal_res = max([t for (*c, t) in [r for r in reserved if r[0] != "edge"] if tuple(c) == goal] or [-1])

    def h(c):
        return abs(c[0] - goal[0]) + abs(c[1] - goal[1])

    openq = [(h(start), 0, start)]
    came = {}
    seen = {(start, 0)}
    while openq:
        _, t, c = heapq.heappop(openq)
        if c == goal and t > last_goal_res:
            path = [c]
            k = (c, t)
            while k in came:
                k = came[k]
                path.append(k[0])
            return path[::-1]
        if t >= max_t:
            continue
        for dx, dy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
            n = (c[0] + dx, c[1] + dy)
            if not (0 <= n[0] < W and 0 <= n[1] < H) or grid[n[1]][n[0]]:
                continue
            if (n[0], n[1], t + 1) in reserved or ("edge", n, c, t) in reserved:
                continue
            if (n, t + 1) in seen:
                continue
            seen.add((n, t + 1))
            came[(n, t + 1)] = (c, t)
            heapq.heappush(openq, (t + 1 + h(n), t + 1, n))
    return []
