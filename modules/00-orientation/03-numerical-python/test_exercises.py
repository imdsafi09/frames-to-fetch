"""Tests for Lesson 0.3. Run:  pytest modules/00-orientation/03-numerical-python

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
    spec = importlib.util.spec_from_file_location(f"lesson_0_3_{name}", HERE / f"{name}.py")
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


def test_rotation_matrix():
    R = call(ex.rotation_matrix, math.pi / 2)
    assert R.shape == (2, 2) and np.allclose(R @ [1, 0], [0, 1])
    R = call(ex.rotation_matrix, 0.7)
    assert np.allclose(R @ R.T, np.eye(2)) and np.isclose(np.linalg.det(R), 1.0)


def test_transform_points():
    pts = np.array([[1.0, 0.0], [0.0, 2.0], [0.0, 0.0]])
    W = call(ex.transform_points, (3.0, 4.0, math.pi / 2), pts)
    assert W.shape == (3, 2) and np.allclose(W, [[3.0, 5.0], [1.0, 4.0], [3.0, 4.0]])
    rng = np.random.default_rng(0)
    P = rng.normal(size=(500, 2))
    pose = (0.3, -1.2, 2.1)
    expect = np.array([sol.rotation_matrix(2.1) @ p + [0.3, -1.2] for p in P])
    assert np.allclose(call(ex.transform_points, pose, P), expect)


def test_ranges_to_points():
    P = call(ex.ranges_to_points, [1.0, 2.0, 3.0], -math.pi / 2, math.pi / 2)
    assert P.shape == (3, 2) and np.allclose(P, [[0.0, -1.0], [2.0, 0.0], [0.0, 3.0]])


def test_valid_mask():
    r = np.array([0.05, 0.5, np.inf, np.nan, 12.0, 3.0, -1.0])
    m = call(ex.valid_mask, r, 0.1, 10.0)
    assert m.dtype == bool and m.tolist() == [False, True, False, False, False, True, False]
    assert call(ex.valid_mask, [0.1, 10.0], 0.1, 10.0).tolist() == [True, True]      # the limits count


def test_pairwise_distances():
    A = np.array([[0.0, 0.0], [1.0, 1.0]])
    B = np.array([[3.0, 4.0], [0.0, 0.0], [1.0, 0.0]])
    D = call(ex.pairwise_distances, A, B)
    assert D.shape == (2, 3) and np.allclose(D, [[5.0, 0.0, 1.0], [math.hypot(2, 3), math.sqrt(2), 1.0]])
    rng = np.random.default_rng(1)
    A, B = rng.normal(size=(40, 3)), rng.normal(size=(25, 3))
    expect = np.array([[np.linalg.norm(a - b) for b in B] for a in A])
    assert np.allclose(call(ex.pairwise_distances, A, B), expect)


def test_nearest_neighbors():
    A = np.array([[0.1, 0.0], [2.9, 4.2], [0.9, 0.2]])
    B = np.array([[3.0, 4.0], [0.0, 0.0], [1.0, 0.0]])
    idx, d = call(ex.nearest_neighbors, A, B)
    assert list(idx) == [1, 0, 2] and np.allclose(d, [0.1, math.hypot(0.1, 0.2), math.hypot(0.1, 0.2)])


def test_integrate_unicycle():
    rng = np.random.default_rng(2)
    v, w = rng.uniform(0, 1, 200), rng.uniform(-1, 1, 200)
    P = call(ex.integrate_unicycle, (1.0, 2.0, 0.3), v, w, 0.05)
    assert P.shape == (201, 3) and np.allclose(P[0], (1.0, 2.0, 0.3))
    p = (1.0, 2.0, 0.3)
    for k in range(200):                                                     # the same as a loop of Euler steps
        p = (p[0] + v[k] * 0.05 * math.cos(p[2]), p[1] + v[k] * 0.05 * math.sin(p[2]), p[2] + w[k] * 0.05)
        assert np.allclose(P[k + 1], p)


def test_moving_average():
    x = np.array([1.0, 2.0, 3.0, 4.0, 10.0])
    assert np.allclose(call(ex.moving_average, x, 2), [1.5, 2.5, 3.5, 7.0])
    assert np.allclose(call(ex.moving_average, x, 5), [4.0])
    assert np.allclose(call(ex.moving_average, x, 1), x)


def test_grid_cells():
    pts = np.array([[0.05, 0.05], [0.25, 0.15], [-0.01, 0.5], [0.99, 0.49], [1.0, 0.2]])
    i, j, inside = call(ex.grid_cells, pts, (0.0, 0.0), 0.1, (5, 10))
    assert list(i) == [0, 2, -1, 9, 10] and list(j) == [0, 1, 5, 4, 2]
    assert inside.tolist() == [True, True, False, True, False]
    i, j, inside = call(ex.grid_cells, np.array([[1.05, -0.95]]), (1.0, -1.0), 0.1, (5, 10))
    assert (i[0], j[0], inside[0]) == (0, 0, True)
