"""Lesson 11.2 reference solutions: graph search (BFS, Dijkstra, A*).

Try exercises.py yourself first. These are here so you can check your work.

Conventions
-----------
* A grid is a 2D boolean array: True means blocked. A cell is a tuple (row, col).
* 8-connected moves: the 4 straight moves cost 1, the 4 diagonals cost √2. A diagonal is allowed only when
  both straight cells it passes between are free (no cutting corners). With connectivity=4, straight only.
* An optional cost array (same shape, values ≥ 1) makes cells more expensive to enter: a move costs its
  length times the cost of the cell it enters.
* Searches return (path, cost, expanded): path is a list of cells from start to goal (None if unreachable,
  with cost = inf), expanded is the number of cells taken off the frontier and expanded.
"""

from __future__ import annotations

import heapq
import math
from collections import deque

import numpy as np

SQ2 = math.sqrt(2.0)


# ==========================================================================
# 1. Neighbours on a grid
def neighbors(grid, cell, connectivity=8):
    """The free cells reachable from `cell` in one move, as a list of (cell, move_length)."""
    grid = np.asarray(grid, bool)
    n, m = grid.shape
    r, c = cell
    out = []
    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        a, b = r + dr, c + dc
        if 0 <= a < n and 0 <= b < m and not grid[a, b]:
            out.append(((a, b), 1.0))
    if connectivity == 8:
        for dr, dc in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            a, b = r + dr, c + dc
            if 0 <= a < n and 0 <= b < m and not grid[a, b] and not grid[r + dr, c] and not grid[r, c + dc]:
                out.append(((a, b), SQ2))
    return out


# --------------------------------------------------------------------------
# 2. Following the parent pointers back
def reconstruct_path(came_from, goal):
    """came_from maps each reached cell to its parent (the start maps to None). Return the list of cells
    from the start to goal, or None if goal was never reached."""
    if goal not in came_from:
        return None
    path = [goal]
    while came_from[path[-1]] is not None:
        path.append(came_from[path[-1]])
    return path[::-1]


# --------------------------------------------------------------------------
# 3. Breadth-first search
def bfs(grid, start, goal, connectivity=8):
    """Breadth-first search: the path with the fewest MOVES (not the shortest length, when diagonals cost
    √2). Return (path, cost, expanded), with cost the path's length in cell units."""
    came = {start: None}
    q = deque([start])
    expanded = 0
    while q:
        u = q.popleft()
        expanded += 1
        if u == goal:
            break
        for v, _ in neighbors(grid, u, connectivity):
            if v not in came:
                came[v] = u
                q.append(v)
    path = reconstruct_path(came, goal)
    return path, (path_cost(path) if path else math.inf), expanded


# --------------------------------------------------------------------------
# 4. Heuristics
def heuristic(a, b, kind="octile"):
    """An estimate of the cost from cell a to cell b on an empty grid:
    'zero' → 0; 'manhattan' → |dr| + |dc|; 'euclidean' → √(dr² + dc²);
    'octile' → max + (√2 − 1)·min of |dr| and |dc| (exact for 8-connected moves on an empty grid)."""
    dr, dc = abs(a[0] - b[0]), abs(a[1] - b[1])
    if kind == "zero":
        return 0.0
    if kind == "manhattan":
        return float(dr + dc)
    if kind == "euclidean":
        return math.hypot(dr, dc)
    if kind == "octile":
        return max(dr, dc) + (SQ2 - 1) * min(dr, dc)
    raise ValueError(kind)


# --------------------------------------------------------------------------
# 5. A* (and Dijkstra, which is A* with h = 0)
def astar(grid, start, goal, kind="octile", weight=1.0, cost=None, connectivity=8):
    """A*: expand the frontier cell with the smallest f = g + weight·h. g is the best known cost from the
    start; when a cheaper way to a cell is found, update it and push it again (skip stale heap entries when
    they are popped). Stop when the goal is popped. Return (path, cost, expanded)."""
    g = {start: 0.0}
    came = {start: None}
    closed = set()
    heap = [(weight * heuristic(start, goal, kind), 0.0, start)]
    expanded = 0
    while heap:
        f, gu, u = heapq.heappop(heap)
        if u in closed:
            continue
        closed.add(u)
        expanded += 1
        if u == goal:
            return reconstruct_path(came, goal), gu, expanded
        for v, length in neighbors(grid, u, connectivity):
            step = length * (1.0 if cost is None else float(cost[v]))
            gv = gu + step
            if gv < g.get(v, math.inf):
                g[v] = gv
                came[v] = u
                heapq.heappush(heap, (gv + weight * heuristic(v, goal, kind), gv, v))
    return None, math.inf, expanded


def dijkstra(grid, start, goal, cost=None, connectivity=8):
    """Dijkstra's algorithm: A* with the zero heuristic."""
    return astar(grid, start, goal, kind="zero", cost=cost, connectivity=connectivity)


# --------------------------------------------------------------------------
# 6. The cost of a path
def path_cost(path, cost=None):
    """Sum of move lengths (1 or √2) times the cost of each cell entered (1 if cost is None)."""
    total = 0.0
    for a, b in zip(path, path[1:]):
        length = SQ2 if (a[0] != b[0] and a[1] != b[1]) else 1.0
        total += length * (1.0 if cost is None else float(cost[b]))
    return total


# --------------------------------------------------------------------------
# 7. Dijkstra on any graph
def dijkstra_graph(adj, start, goal):
    """adj maps a node to a list of (neighbour, edge_cost ≥ 0). Return (path, cost); (None, inf) if the
    goal can't be reached. This is the same algorithm, on a roadmap instead of a grid (Lesson 11.3)."""
    dist = {start: 0.0}
    came = {start: None}
    heap = [(0.0, 0, start)]
    tie = 1
    done = set()
    while heap:
        d, _, u = heapq.heappop(heap)
        if u in done:
            continue
        done.add(u)
        if u == goal:
            return reconstruct_path(came, goal), d
        for v, w in adj.get(u, []):
            if d + w < dist.get(v, math.inf):
                dist[v] = d + w
                came[v] = u
                heapq.heappush(heap, (d + w, tie, v))
                tie += 1
    return None, math.inf


# --------------------------------------------------------------------------
# 8. Cost-to-go: Dijkstra from the goal
def cost_to_go(grid, goal, connectivity=8):
    """The true cost h*(c) from every cell to the goal (inf for blocked or unreachable cells): Dijkstra run
    backwards from the goal, never stopping early. Moves are symmetric, so forwards and backwards agree."""
    grid = np.asarray(grid, bool)
    H = np.full(grid.shape, np.inf)
    H[goal] = 0.0
    heap = [(0.0, goal)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > H[u]:
            continue
        for v, length in neighbors(grid, u, connectivity):
            if d + length < H[v]:
                H[v] = d + length
                heapq.heappush(heap, (d + length, v))
    return H


# --------------------------------------------------------------------------
# 9. Is a heuristic admissible?
def max_overestimate(grid, goal, kind):
    """The largest h(c, goal) − h*(c) over every free cell that can reach the goal. A heuristic is
    admissible (never overestimates, so A* returns optimal paths) when this is ≤ 0."""
    H = cost_to_go(grid, goal)
    worst = -math.inf
    for c in zip(*np.nonzero(np.isfinite(H))):
        worst = max(worst, heuristic(c, goal, kind) - H[c])
    return worst


# --------------------------------------------------------------------------
# 10. Distance to the nearest obstacle
def obstacle_distance(grid):
    """For every cell, the 8-connected path distance (1 and √2 moves, through any cells) to the nearest
    blocked cell: 0 on obstacles. A multi-source Dijkstra (a "brushfire") started from every blocked cell.
    Cells outside the grid are not obstacles."""
    grid = np.asarray(grid, bool)
    n, m = grid.shape
    D = np.full(grid.shape, np.inf)
    heap = []
    for r, c in zip(*np.nonzero(grid)):
        D[r, c] = 0.0
        heap.append((0.0, (int(r), int(c))))
    heapq.heapify(heap)
    while heap:
        d, (r, c) = heapq.heappop(heap)
        if d > D[r, c]:
            continue
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == dc == 0:
                    continue
                a, b = r + dr, c + dc
                if 0 <= a < n and 0 <= b < m:
                    nd = d + (SQ2 if dr and dc else 1.0)
                    if nd < D[a, b]:
                        D[a, b] = nd
                        heapq.heappush(heap, (nd, (a, b)))
    return D


# --------------------------------------------------------------------------
# 11. A costmap: inflation plus a penalty near walls
def costmap(grid, robot_radius, falloff, penalty=10.0):
    """Lesson 11.1's C-space for a disk robot, on a grid, with a soft margin. Using D = obstacle_distance:
    blocked where D ≤ robot_radius (in cells); elsewhere cost = 1 + penalty·exp(−(D − robot_radius)/falloff).
    Return (blocked, cost)."""
    D = obstacle_distance(grid)
    blocked = D <= robot_radius
    cost = 1.0 + penalty * np.exp(-(np.maximum(D - robot_radius, 0.0)) / falloff)
    return blocked, cost
