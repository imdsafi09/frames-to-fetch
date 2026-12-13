"""Tests for Lesson 14.3. Run:  pytest modules/14-software/03-multi-robot

By default these check YOUR exercises.py. Set ROBOCOURSE_CHECK_SOLUTIONS=1 to
check solutions.py instead (that's what CI does).
"""

import importlib.util
import itertools
import math
import os
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).parent
TARGET = "solutions" if os.environ.get("ROBOCOURSE_CHECK_SOLUTIONS") else "exercises"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"lesson_14_3_{name}", HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ex = _load(TARGET)
sol = _load("solutions")


def call(fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except NotImplementedError:
        pytest.fail(f"{fn.__name__}() is not implemented yet. Open {TARGET}.py and fill it in.", pytrace=False)


def optimal_cost(C):
    n, m = C.shape
    return min(sum(C[i, p[i]] for i in range(n)) for p in itertools.permutations(range(m), n))


def ring(n):
    A = np.zeros((n, n), int)
    for i in range(n):
        A[i, (i + 1) % n] = A[(i + 1) % n, i] = 1
    return A


def test_disk_graph():
    A = call(ex.disk_graph, np.array([[0.0, 0.0], [1.0, 0.0], [3.0, 0.0]]), 1.5)
    assert np.array_equal(A, [[0, 1, 0], [1, 0, 0], [0, 0, 0]])


def test_graph_laplacian():
    A = np.array([[0, 1, 1], [1, 0, 0], [1, 0, 0]])
    L = call(ex.graph_laplacian, A)
    assert np.allclose(L, [[2, -1, -1], [-1, 1, 0], [-1, 0, 1]]) and np.allclose(L.sum(1), 0)


def test_algebraic_connectivity():
    path3 = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]])
    assert np.isclose(call(ex.algebraic_connectivity, sol.graph_laplacian(path3)), 1.0)
    two = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]])
    assert np.isclose(call(ex.algebraic_connectivity, sol.graph_laplacian(two)), 0.0, atol=1e-12)
    full = np.ones((5, 5), int) - np.eye(5, dtype=int)
    assert np.isclose(call(ex.algebraic_connectivity, sol.graph_laplacian(full)), 5.0)


def test_consensus_step():
    L = sol.graph_laplacian(ring(6))
    x = np.array([0.0, 1.0, 5.0, -2.0, 3.0, 9.0])
    y = call(ex.consensus_step, x, L, 0.2)
    assert np.isclose(y.mean(), x.mean()) and np.allclose(y, x - 0.2 * L @ x)
    for _ in range(300):
        y = call(ex.consensus_step, y, L, 0.2)
    assert np.allclose(y, x.mean(), atol=1e-6)
    X = np.random.default_rng(0).normal(size=(6, 2))
    assert call(ex.consensus_step, X, L, 0.1).shape == (6, 2)


def test_formation_step():
    offsets = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])            # a unit square
    x = np.random.default_rng(1).normal(size=(4, 2)) * 3
    A = ring(4)
    for _ in range(500):
        x = call(ex.formation_step, x, offsets, A, 0.2)
    d = x - offsets
    assert np.allclose(d, d.mean(0), atol=1e-6)                                     # the square, translated


def test_greedy_assignment():
    C = np.array([[1.0, 2.0], [2.0, 100.0]])
    a = call(ex.greedy_assignment, C)
    assert list(a) == [0, 1]                                                         # 101: greedy is short-sighted
    C2 = np.array([[3.0, 1.0, 5.0], [2.0, 4.0, 1.0]])
    assert list(call(ex.greedy_assignment, C2)) == [1, 2]


def test_auction_assignment():
    rng = np.random.default_rng(2)
    for n, m in ((2, 2), (5, 5), (4, 6)):
        C = rng.uniform(0, 10, (n, m))
        a = call(ex.auction_assignment, C, 0.01)
        assert len(set(a)) == n and all(0 <= j < m for j in a)
        assert sum(C[i, a[i]] for i in range(n)) <= optimal_cost(C) + n * 0.01 + 1e-9
    a = call(ex.auction_assignment, np.array([[1.0, 2.0], [2.0, 100.0]]), 0.01)
    assert list(a) == [1, 0]


def test_time_to_collision():
    # B 10 m ahead, A closing at 2 m/s, combined radius 1: they touch after 4.5 s
    assert np.isclose(call(ex.time_to_collision, [10.0, 0.0], [2.0, 0.0], 1.0), 4.5)
    assert call(ex.time_to_collision, [10.0, 0.0], [-2.0, 0.0], 1.0) == math.inf     # moving apart
    assert call(ex.time_to_collision, [10.0, 3.0], [2.0, 0.0], 1.0) == math.inf      # passes 3 m to the side
    assert call(ex.time_to_collision, [0.5, 0.0], [0.0, 0.0], 1.0) == 0.0            # already touching
    assert call(ex.time_to_collision, [10.0, 0.0], [0.0, 0.0], 1.0) == math.inf      # not moving


def test_choose_velocity():
    angles = np.linspace(-math.pi, math.pi, 72, endpoint=False)
    cands = np.vstack([np.column_stack([np.cos(angles), np.sin(angles)]), [[0.0, 0.0]]])
    # a robot dead ahead coming the other way: going straight is not safe
    nb = [([3.0, 0.0], [-1.0, 0.0])]
    v = call(ex.choose_velocity, [1.0, 0.0], [1.0, 0.0], cands, nb, 0.6, 3.0, reciprocal=False)
    assert sol.time_to_collision([3.0, 0.0], v - np.array([-1.0, 0.0]), 0.6) > 3.0 and v[0] > 0.5
    # nobody around: the preferred velocity itself
    v = call(ex.choose_velocity, [1.0, 0.0], [1.0, 0.0], cands, [], 0.6, 3.0)
    assert np.allclose(v, [1.0, 0.0])
    # reciprocal: a smaller swerve than a velocity obstacle needs
    v_r = call(ex.choose_velocity, [1.0, 0.0], [1.0, 0.0], cands, nb, 0.6, 3.0, reciprocal=True)
    v_v = sol.choose_velocity([1.0, 0.0], [1.0, 0.0], cands, nb, 0.6, 3.0, reciprocal=False)
    assert np.linalg.norm(v_r - [1, 0]) <= np.linalg.norm(v_v - [1, 0]) + 1e-12


def test_space_time_astar():
    grid = np.zeros((3, 5), int)
    grid[0, :] = 1
    grid[2, :] = 1                                     # a corridor: row 1, x = 0..4
    path = call(ex.space_time_astar, grid, (0, 1), (4, 1), set(), 20)
    assert path == [(0, 1), (1, 1), (2, 1), (3, 1), (4, 1)]
    # another robot sits at (2, 1) at times 1-3: wait, then go
    res = {(2, 1, 1), (2, 1, 2), (2, 1, 3)}
    path = call(ex.space_time_astar, grid, (0, 1), (4, 1), res, 20)
    assert len(path) == 7 and all((c[0], c[1], t) not in res for t, c in enumerate(path))
    # the goal is reserved at t = 8: arrive, but only in time to stay
    path = call(ex.space_time_astar, grid, (0, 1), (4, 1), {(4, 1, 8)}, 20)
    assert path[-1] == (4, 1) and len(path) - 1 > 8
    # a swap is forbidden: the other robot moves (1,1) -> (0,1) between t = 0 and 1
    grid2 = np.zeros((1, 3), int)
    path = call(ex.space_time_astar, grid2, (0, 0), (2, 0), {("edge", (1, 0), (0, 0), 0), (1, 0, 0)}, 10)
    assert path[1] == (0, 0)
    # a wall with no way round: no path
    grid3 = np.zeros((3, 3), int)
    grid3[:, 1] = 1
    assert call(ex.space_time_astar, grid3, (0, 0), (2, 0), set(), 10) == []
