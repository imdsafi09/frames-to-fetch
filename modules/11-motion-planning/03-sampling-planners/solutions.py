"""Lesson 11.3 reference solutions: sampling-based planning (PRM, RRT, RRT*).

Try exercises.py yourself first. These are here so you can check your work.

Conventions
-----------
* Configurations are NumPy arrays of length d (any d: 2 for a point in the plane, 7 for a 7-joint arm).
* bounds = (lo, hi), two length-d arrays: the box that samples are drawn from.
* is_free(Q) takes an (m, d) array of configurations and returns an (m,) boolean array: True = collision-free.
  (Checking many configurations in one call is much faster in NumPy than one at a time.)
* A tree is a list of nodes (arrays) and a list of parent indices; the root's parent is −1.
* rng is a numpy.random.Generator; use it for every random choice, so runs are repeatable.
"""

from __future__ import annotations

import heapq
import math

import numpy as np


# ==========================================================================
# 1. Sampling the free space
def sample_free(rng, bounds, is_free, max_tries=10000):
    """Draw uniform samples from the box until one is free; return it."""
    lo, hi = (np.asarray(b, float) for b in bounds)
    for _ in range(max_tries):
        q = rng.uniform(lo, hi)
        if is_free(q[None, :])[0]:
            return q
    raise RuntimeError("no free sample found")


# --------------------------------------------------------------------------
# 2. Nearest neighbour
def nearest(nodes, q):
    """Index of the node closest to q (Euclidean distance). nodes is an (n, d) array or a list of arrays."""
    N = np.asarray(nodes, float)
    return int(np.argmin(np.sum((N - q) ** 2, axis=1)))


# --------------------------------------------------------------------------
# 3. Steering
def steer(q_from, q_to, step):
    """Move from q_from towards q_to by at most `step`: q_to itself if it is closer than that."""
    q_from, q_to = np.asarray(q_from, float), np.asarray(q_to, float)
    d = q_to - q_from
    L = float(np.linalg.norm(d))
    return q_to.copy() if L <= step else q_from + d * (step / L)


# --------------------------------------------------------------------------
# 4. Checking an edge
def segment_free(a, b, is_free, resolution):
    """True if the straight segment a–b is free, checked at points no more than `resolution` apart,
    both ends included (Lesson 11.1, act 4)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    k = max(1, int(math.ceil(np.linalg.norm(b - a) / resolution)))
    t = np.linspace(0.0, 1.0, k + 1)[:, None]
    return bool(np.all(is_free(a + t * (b - a))))


# --------------------------------------------------------------------------
# 5. Reading a path out of a tree
def extract_path(nodes, parents, i):
    """The list of nodes from the root to node i, following the parents."""
    path = []
    while i != -1:
        path.append(np.asarray(nodes[i], float))
        i = parents[i]
    return path[::-1]


# --------------------------------------------------------------------------
# 6. Path length
def path_length(path):
    """Sum of the segment lengths."""
    return float(sum(np.linalg.norm(np.asarray(b) - np.asarray(a)) for a, b in zip(path, path[1:])))


# --------------------------------------------------------------------------
# 7. RRT
def rrt(start, goal, is_free, bounds, rng, step=0.5, goal_bias=0.05, goal_tol=None, max_iter=5000, resolution=0.05):
    """A rapidly-exploring random tree. Each iteration: with probability goal_bias the target is the goal,
    otherwise a uniform sample from the box (free or not); extend the nearest node towards it by `step`;
    keep the new node if the edge is free. Stop as soon as a new node is within goal_tol (default: step) of
    the goal AND the edge from it to the goal is free: add the goal as its child.
    Return (nodes, parents, path), with path None if max_iter runs out."""
    goal = np.asarray(goal, float)
    goal_tol = step if goal_tol is None else goal_tol
    lo, hi = (np.asarray(b, float) for b in bounds)
    nodes, parents = [np.asarray(start, float)], [-1]
    for _ in range(max_iter):
        target = goal if rng.random() < goal_bias else rng.uniform(lo, hi)
        i = nearest(nodes, target)
        q = steer(nodes[i], target, step)
        if not segment_free(nodes[i], q, is_free, resolution):
            continue
        nodes.append(q)
        parents.append(i)
        if np.linalg.norm(q - goal) <= goal_tol and segment_free(q, goal, is_free, resolution):
            if np.linalg.norm(q - goal) > 1e-12:
                nodes.append(goal.copy())
                parents.append(len(nodes) - 2)
            return nodes, parents, extract_path(nodes, parents, len(nodes) - 1)
    return nodes, parents, None


# --------------------------------------------------------------------------
# 8. PRM: build the roadmap once ...
def prm_build(n, k, is_free, bounds, rng, resolution=0.05):
    """A probabilistic roadmap: n free samples, each joined to its k nearest neighbours when the edge is free.
    Edges are undirected. Return (nodes as an (n, d) array, adj: a list of lists of (j, length))."""
    V = np.array([sample_free(rng, bounds, is_free) for _ in range(n)])
    adj = [[] for _ in range(n)]
    have = set()
    for i in range(n):
        d = np.linalg.norm(V - V[i], axis=1)
        for j in np.argsort(d)[1:k + 1]:
            j = int(j)
            key = (min(i, j), max(i, j))
            if key in have:
                continue
            if segment_free(V[i], V[j], is_free, resolution):
                have.add(key)
                adj[i].append((j, float(d[j])))
                adj[j].append((i, float(d[j])))
    return V, adj


# --------------------------------------------------------------------------
# 9. ... and query it many times
def prm_query(V, adj, start, goal, is_free, k=10, resolution=0.05):
    """Connect start and goal to up to k nearest roadmap nodes each (free edges only), then run Dijkstra
    (Lesson 11.2) over the roadmap. Return the path as a list of arrays from start to goal, or None."""
    start, goal = np.asarray(start, float), np.asarray(goal, float)
    n = len(V)
    S, G = n, n + 1
    graph = {i: list(adj[i]) for i in range(n)}
    graph[S], graph[G] = [], []
    if segment_free(start, goal, is_free, resolution):
        L = float(np.linalg.norm(goal - start))
        graph[S].append((G, L))
    for node, q in ((S, start), (G, goal)):
        d = np.linalg.norm(V - q, axis=1)
        for j in np.argsort(d)[:k]:
            j = int(j)
            if segment_free(q, V[j], is_free, resolution):
                graph[node].append((j, float(d[j])))
                graph[j].append((node, float(d[j])))
    dist = {S: 0.0}
    came = {S: None}
    heap = [(0.0, S)]
    done = set()
    while heap:
        du, u = heapq.heappop(heap)
        if u in done:
            continue
        done.add(u)
        if u == G:
            break
        for v, w in graph[u]:
            if du + w < dist.get(v, math.inf):
                dist[v] = du + w
                came[v] = u
                heapq.heappush(heap, (du + w, v))
    if G not in came:
        return None
    pts = {S: start, G: goal}
    path, u = [], G
    while u is not None:
        path.append(pts[u] if u in pts else V[u].copy())
        u = came[u]
    return path[::-1]


# --------------------------------------------------------------------------
# 10. RRT*: choose the best parent, then rewire
def rrt_star(start, goal, is_free, bounds, rng, n_iter=2000, step=0.5, goal_bias=0.05, gamma=3.0, goal_tol=None,
             resolution=0.05):
    """RRT* (Karaman and Frazzoli, 2011). Like RRT, but for each new node q (after steering from the nearest):
    * neighbours: every node within r = min(step, gamma·(log n / n)^(1/d)) of q, n = nodes so far;
    * choose parent: connect q to the neighbour (or the nearest node) that gives it the lowest cost-from-start
      over a free edge;
    * rewire: for every neighbour, if going through q is cheaper and the edge is free, make q its parent.
    Never stop early: run all n_iter iterations. Keep cost[i] = cost of the path from the root to node i, and
    when a node is rewired, update the costs of all its descendants too.
    Finally connect the goal to the node within goal_tol (default: step) of it that gives the cheapest path
    over a free edge. Return (nodes, parents, cost, path), path None if no node can reach the goal."""
    goal = np.asarray(goal, float)
    goal_tol = step if goal_tol is None else goal_tol
    lo, hi = (np.asarray(b, float) for b in bounds)
    d = len(lo)
    nodes, parents, cost = [np.asarray(start, float)], [-1], [0.0]
    children = [[]]
    for _ in range(n_iter):
        target = goal if rng.random() < goal_bias else rng.uniform(lo, hi)
        N = np.asarray(nodes)
        i_near = int(np.argmin(np.sum((N - target) ** 2, axis=1)))
        q = steer(nodes[i_near], target, step)
        if not segment_free(nodes[i_near], q, is_free, resolution):
            continue
        n = len(nodes)
        r = min(step, gamma * (math.log(n + 1) / (n + 1)) ** (1.0 / d))
        dist = np.linalg.norm(N - q, axis=1)
        near = [int(j) for j in np.nonzero(dist <= r)[0]]
        best, best_c = i_near, cost[i_near] + float(dist[i_near])
        for j in near:
            c = cost[j] + float(dist[j])
            if c < best_c - 1e-12 and segment_free(nodes[j], q, is_free, resolution):
                best, best_c = j, c
        nodes.append(q)
        parents.append(best)
        cost.append(best_c)
        children.append([])
        children[best].append(n)
        for j in near:
            if j == best:
                continue
            c = best_c + float(dist[j])
            if c < cost[j] - 1e-12 and segment_free(q, nodes[j], is_free, resolution):
                children[parents[j]].remove(j)
                parents[j] = n
                children[n].append(j)
                delta = c - cost[j]
                stack = [j]
                while stack:
                    u = stack.pop()
                    cost[u] += delta
                    stack.extend(children[u])
    N = np.asarray(nodes)
    dg = np.linalg.norm(N - goal, axis=1)
    best = None
    for j in np.argsort(np.asarray(cost) + dg):            # cheapest total first: the first free one wins
        j = int(j)
        if dg[j] <= goal_tol and segment_free(nodes[j], goal, is_free, resolution):
            best = j
            break
    if best is None:
        return nodes, parents, cost, None
    path = extract_path(nodes, parents, best)
    if np.linalg.norm(path[-1] - goal) > 1e-12:
        path.append(goal.copy())
    return nodes, parents, cost, path


# --------------------------------------------------------------------------
# 11. Smoothing a path by random shortcuts
def shortcut(path, is_free, rng, n_tries=100, resolution=0.05):
    """Pick two random points on the path (anywhere along it, not just at vertices); if the straight
    segment between them is free, replace the part in between with it. Repeat n_tries times.
    Return the new path (a list of arrays), never longer than the original."""
    P = [np.asarray(p, float) for p in path]
    for _ in range(n_tries):
        if len(P) < 3:
            break
        seg = np.array([np.linalg.norm(b - a) for a, b in zip(P, P[1:])])
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        s1, s2 = np.sort(rng.uniform(0, cum[-1], 2))
        i1 = int(np.searchsorted(cum, s1, side="right") - 1)
        i2 = int(np.searchsorted(cum, s2, side="right") - 1)
        i1, i2 = min(i1, len(seg) - 1), min(i2, len(seg) - 1)
        if i2 <= i1:
            continue
        a = P[i1] + (P[i1 + 1] - P[i1]) * ((s1 - cum[i1]) / max(seg[i1], 1e-12))
        b = P[i2] + (P[i2 + 1] - P[i2]) * ((s2 - cum[i2]) / max(seg[i2], 1e-12))
        if segment_free(a, b, is_free, resolution):
            P = P[:i1 + 1] + [a, b] + P[i2 + 1:]
    return P
