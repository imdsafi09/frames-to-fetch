"""Tests for Lesson 11.3. Run:  pytest modules/11-motion-planning/03-sampling-planners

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
    spec = importlib.util.spec_from_file_location(f"lesson_11_3_{name}", HERE / f"{name}.py")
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


BOUNDS = (np.zeros(2), np.full(2, 10.0))


def empty(Q):
    return np.ones(len(Q), bool)


def wall(Q):
    """A wall at 4.5 < x < 5.5, open only for 4 < y < 6."""
    Q = np.atleast_2d(Q)
    inwall = (Q[:, 0] > 4.5) & (Q[:, 0] < 5.5) & ((Q[:, 1] < 4) | (Q[:, 1] > 6))
    return ~inwall


def valid(path, is_free, start, goal):
    assert np.allclose(path[0], start) and np.allclose(path[-1], goal)
    for a, b in zip(path, path[1:]):
        assert sol.segment_free(a, b, is_free, 0.05)       # the planners' own check resolution


# ---------------------------------------------------------------- 1-5
def test_sample_free_nearest_steer():
    rng = np.random.default_rng(0)
    for _ in range(20):
        q = call(ex.sample_free, rng, BOUNDS, wall)
        assert wall(q[None])[0] and np.all(q >= 0) and np.all(q <= 10)
    nodes = [np.array([0.0, 0.0]), np.array([5.0, 5.0]), np.array([9.0, 1.0])]
    assert call(ex.nearest, nodes, np.array([8.0, 2.0])) == 2
    q = call(ex.steer, [0, 0], [3, 4], 1.0)
    assert np.allclose(q, [0.6, 0.8])
    assert np.allclose(call(ex.steer, [0, 0], [0.3, 0.4], 1.0), [0.3, 0.4])


def test_segment_free_and_paths():
    assert not call(ex.segment_free, [4, 2], [6, 2], wall, 0.05)
    assert call(ex.segment_free, [4, 5], [6, 5], wall, 0.05)
    assert call(ex.segment_free, [4, 2], [6, 2], wall, 3.0)            # far too coarse: it steps over the wall
    nodes = [np.array([0.0, 0]), np.array([1.0, 0]), np.array([1.0, 1]), np.array([5.0, 5])]
    parents = [-1, 0, 1, 0]
    p = call(ex.extract_path, nodes, parents, 2)
    assert len(p) == 3 and np.allclose(p[-1], [1, 1])
    assert call(ex.path_length, p) == pytest.approx(2.0)


# ---------------------------------------------------------------- 6
def test_rrt_full_goal_bias_goes_straight():
    rng = np.random.default_rng(1)
    nodes, parents, path = call(ex.rrt, [1, 1], [7, 9], empty, BOUNDS, rng, step=1.0, goal_bias=1.0)
    assert path is not None and len(nodes) == 11                       # 10 m in steps of 1, plus the start
    assert call(ex.path_length, path) == pytest.approx(10.0)


def test_rrt_finds_a_valid_path_through_the_gap():
    rng = np.random.default_rng(3)
    nodes, parents, path = call(ex.rrt, [1, 1], [9, 9], wall, BOUNDS, rng, step=0.5, goal_bias=0.05, max_iter=5000)
    assert path is not None
    valid(path, wall, [1, 1], [9, 9])
    assert len(nodes) == len(parents) and parents[0] == -1
    for i in range(1, len(nodes)):
        assert np.linalg.norm(nodes[i] - nodes[parents[i]]) <= 0.5 + 1e-9


# ---------------------------------------------------------------- 7-8
def test_prm_build_and_query():
    rng = np.random.default_rng(2)
    V, adj = call(ex.prm_build, 150, 8, wall, BOUNDS, rng)
    assert V.shape == (150, 2) and wall(V).all()
    for i, edges in enumerate(adj):
        for j, L in edges:
            assert any(k == i for k, _ in adj[j]), "edges must be undirected"
            assert L == pytest.approx(np.linalg.norm(V[i] - V[j]))
            assert sol.segment_free(V[i], V[j], wall, 0.05)
    path = call(ex.prm_query, V, adj, [1, 1], [9, 9], wall)
    assert path is not None
    valid(path, wall, [1, 1], [9, 9])
    ref = sol.prm_query(V, adj, [1, 1], [9, 9], wall)
    assert sol.path_length(path) == pytest.approx(sol.path_length(ref), rel=1e-6)


# ---------------------------------------------------------------- 9
def test_rrt_star_costs_consistent_and_near_optimal():
    rng = np.random.default_rng(4)
    nodes, parents, cost, path = call(ex.rrt_star, [1, 1], [9, 9], empty, BOUNDS, rng, n_iter=1500, step=1.0, gamma=6.0)
    assert path is not None
    for i in range(1, len(nodes)):
        assert cost[i] == pytest.approx(cost[parents[i]] + np.linalg.norm(nodes[i] - nodes[parents[i]]))
    assert sol.path_length(path) < 1.06 * math.hypot(8, 8)


def test_rrt_star_beats_rrt_through_the_gap():
    lr, ls = [], []
    for seed in range(4):
        _, _, p = sol.rrt([1, 1], [9, 9], wall, BOUNDS, np.random.default_rng(seed), step=0.5, max_iter=5000)
        lr.append(sol.path_length(p))
        _, _, _, q = call(ex.rrt_star, [1, 1], [9, 9], wall, BOUNDS, np.random.default_rng(seed), n_iter=1500, step=0.5, gamma=6.0)
        assert q is not None
        valid(q, wall, [1, 1], [9, 9])
        ls.append(sol.path_length(q))
    assert np.mean(ls) < np.mean(lr)


# ---------------------------------------------------------------- 10
def test_shortcut():
    rng = np.random.default_rng(5)
    zig = [np.array([1.0, 1.0]), np.array([3.0, 8.0]), np.array([4.8, 5.0]), np.array([5.2, 5.0]), np.array([7.0, 1.0]), np.array([9.0, 9.0])]
    out = call(ex.shortcut, zig, wall, rng, 200)
    valid(out, wall, [1, 1], [9, 9])
    assert sol.path_length(out) < 0.85 * sol.path_length(zig)
