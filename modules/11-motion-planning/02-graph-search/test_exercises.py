"""Tests for Lesson 11.2. Run:  pytest modules/11-motion-planning/02-graph-search

By default these check YOUR exercises.py. Set ROBOCOURSE_CHECK_SOLUTIONS=1 to
check solutions.py instead (that's what CI does).
"""

import importlib.util
import math
import os
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).parent
TARGET = "solutions" if os.environ.get("ROBOCOURSE_CHECK_SOLUTIONS") else "exercises"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"lesson_11_2_{name}", HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ex = _load(TARGET)
sol = _load("solutions")
SQ2 = math.sqrt(2)


def call(fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except NotImplementedError:
        pytest.fail(f"{fn.__name__}() is not implemented yet. Open {TARGET}.py and fill it in.", pytrace=False)


def maze():
    """A 20 × 30 grid with two walls that force a detour."""
    G = np.zeros((20, 30), bool)
    G[0:15, 10] = True
    G[5:20, 20] = True
    G[8, 3:8] = True
    return G


def valid(path, grid, start, goal):
    assert path[0] == start and path[-1] == goal
    for a, b in zip(path, path[1:]):
        assert max(abs(a[0] - b[0]), abs(a[1] - b[1])) == 1 and not grid[b]
        if a[0] != b[0] and a[1] != b[1]:
            assert not grid[a[0], b[1]] and not grid[b[0], a[1]], "the path cuts a corner"


# ---------------------------------------------------------------- 1-2
def test_neighbors_no_corner_cutting():
    G = np.zeros((3, 3), bool)
    got = dict(call(ex.neighbors, G, (1, 1)))
    assert len(got) == 8 and got[(0, 0)] == pytest.approx(SQ2) and got[(0, 1)] == 1
    G[0, 1] = True
    got = dict(call(ex.neighbors, G, (1, 1)))
    assert (0, 1) not in got and (0, 0) not in got and (0, 2) not in got and len(got) == 5
    assert len(call(ex.neighbors, np.zeros((3, 3), bool), (0, 0), connectivity=4)) == 2


def test_reconstruct_path():
    came = {(0, 0): None, (0, 1): (0, 0), (1, 2): (0, 1)}
    assert call(ex.reconstruct_path, came, (1, 2)) == [(0, 0), (0, 1), (1, 2)]
    assert call(ex.reconstruct_path, came, (5, 5)) is None


# ---------------------------------------------------------------- 3-5
def test_bfs_fewest_moves():
    G = maze()
    path, cost, n = call(ex.bfs, G, (0, 0), (19, 29))
    valid(path, G, (0, 0), (19, 29))
    ref = sol.bfs(G, (0, 0), (19, 29))
    assert len(path) == len(ref[0]) and n > 50


def test_heuristics():
    assert call(ex.heuristic, (0, 0), (3, 4), "manhattan") == 7
    assert call(ex.heuristic, (0, 0), (3, 4), "euclidean") == pytest.approx(5)
    assert call(ex.heuristic, (0, 0), (3, 4), "octile") == pytest.approx(4 + 3 * (SQ2 - 1))
    assert call(ex.heuristic, (2, 2), (9, 1), "zero") == 0


def test_astar_optimal_and_cheaper_than_dijkstra():
    G = maze()
    s, g = (0, 0), (19, 29)
    pd, cd, nd = call(ex.dijkstra, G, s, g)
    pa, ca, na = call(ex.astar, G, s, g, "octile")
    ref = sol.dijkstra(G, s, g)[1]
    valid(pd, G, s, g); valid(pa, G, s, g)
    assert cd == pytest.approx(ref) and ca == pytest.approx(ref)
    assert na < nd
    G2 = G.copy(); G2[:, 25] = True
    p, c, _ = call(ex.astar, G2, s, g)
    assert p is None and c == math.inf


def test_weighted_astar_bounded():
    G = maze()
    s, g = (0, 0), (19, 29)
    best = sol.dijkstra(G, s, g)[1]
    _, c1, n1 = call(ex.astar, G, s, g, "octile", 1.0)
    _, c3, n3 = call(ex.astar, G, s, g, "octile", 3.0)
    assert c1 == pytest.approx(best) and best - 1e-9 <= c3 <= 3 * best and n3 <= n1


def test_cost_grid_and_path_cost():
    G = np.zeros((5, 9), bool)
    C = np.ones((5, 9)); C[2, 1:8] = 50.0                 # an expensive band across the middle row
    p, c, _ = call(ex.astar, G, (2, 0), (2, 8), cost=C)
    assert c == pytest.approx(sol.astar(G, (2, 0), (2, 8), cost=C)[1])
    assert all(C[q] == 1 for q in p[1:-1]) or c < 50       # it goes round the band
    assert call(ex.path_cost, [(0, 0), (0, 1), (1, 2)]) == pytest.approx(1 + SQ2)
    assert call(ex.path_cost, [(0, 0), (0, 1)], C) == pytest.approx(1)


# ---------------------------------------------------------------- 7-9
def test_dijkstra_graph():
    adj = {"A": [("B", 1), ("C", 4)], "B": [("C", 1), ("D", 5)], "C": [("D", 1)], "D": []}
    p, c = call(ex.dijkstra_graph, adj, "A", "D")
    assert p == ["A", "B", "C", "D"] and c == pytest.approx(3)
    assert call(ex.dijkstra_graph, adj, "D", "A") == (None, math.inf)


def test_cost_to_go_and_admissibility():
    G = maze()
    H = call(ex.cost_to_go, G, (19, 29))
    assert np.allclose(H[np.isfinite(H)], sol.cost_to_go(G, (19, 29))[np.isfinite(H)])
    assert np.isinf(H[G]).all() and H[0, 0] == pytest.approx(sol.dijkstra(G, (0, 0), (19, 29))[1])
    assert call(ex.max_overestimate, G, (19, 29), "octile") <= 1e-9
    assert call(ex.max_overestimate, G, (19, 29), "euclidean") <= 1e-9
    assert call(ex.max_overestimate, G, (19, 29), "manhattan") > 0.5          # overestimates diagonals


# ---------------------------------------------------------------- 10-11
def test_obstacle_distance_and_costmap():
    G = np.zeros((7, 7), bool); G[3, 3] = True
    D = call(ex.obstacle_distance, G)
    assert D[3, 3] == 0 and D[3, 5] == 2 and D[1, 1] == pytest.approx(2 * SQ2) and D[0, 3] == 3
    blocked, cost = call(ex.costmap, G, 1.5, 1.0, 10.0)
    assert blocked[3, 4] and blocked[2, 2] and not blocked[3, 5]
    assert cost[3, 5] == pytest.approx(1 + 10 * math.exp(-0.5)) and cost[0, 0] < cost[3, 5]
