"""Tests for Lesson 15.1. Run:  pytest modules/15-capstone/01-mobile-manipulator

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
    spec = importlib.util.spec_from_file_location(f"lesson_15_1_{name}", HERE / f"{name}.py")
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


def test_ray_cells():
    cells = call(ex.ray_cells, (0.05, 0.05), (0.45, 0.05), (0.0, 0.0), 0.1)
    assert cells == [(0, 0), (1, 0), (2, 0), (3, 0)]
    cells = call(ex.ray_cells, (0.05, 0.05), (0.35, 0.35), (0.0, 0.0), 0.1)
    assert cells[0] == (0, 0) and (3, 3) not in cells and len(cells) == len(set(cells))
    assert call(ex.ray_cells, (0.0, 0.0), (0.04, 0.0), (0.0, 0.0), 0.1) == []        # start and end share a cell
    assert call(ex.ray_cells, (1.05, 0.05), (1.45, 0.05), (1.0, 0.0), 0.1) == [(0, 0), (1, 0), (2, 0), (3, 0)]


def test_update_log_odds():
    L = np.zeros((3, 6))
    L2 = call(ex.update_log_odds, L, (0.0, 0.0), 0.1, (0.05, 0.15), np.array([[0.45, 0.15], [0.55, 0.15]]), [True, False],
              -0.4, 0.85, 4.0)
    assert np.allclose(L, 0)                                       # a copy
    assert np.isclose(L2[1, 4], 0.85)                              # hit by beam 0 (beam 1 passes it: hit wins)
    assert np.allclose(L2[1, 0:4], -0.4)                           # passed through once each, though two beams did
    assert L2[1, 5] == 0 and np.allclose(L2[0], 0) and np.allclose(L2[2], 0)
    L3 = L2
    for _ in range(10):
        L3 = call(ex.update_log_odds, L3, (0.0, 0.0), 0.1, (0.05, 0.15), np.array([[0.45, 0.15]]), [True], -0.4, 0.85, 4.0)
    assert np.isclose(L3[1, 4], 4.0) and np.isclose(L3[1, 0], -4.0)
    # a beam leaving the grid is fine
    call(ex.update_log_odds, L, (0.0, 0.0), 0.1, (0.05, 0.15), np.array([[2.0, 0.15]]), [True], -0.4, 0.85, 4.0)


def test_match_score():
    field = np.zeros((10, 10))
    field[5, 7] = 1.0
    field[2, 2] = 0.5
    pts = np.array([[0.2, 0.0], [5.0, 5.0]])
    assert np.isclose(call(ex.match_score, field, (0.0, 0.0), 0.1, (0.55, 0.55, 0.0), pts), 1.0)
    # turned 90 degrees: the point (0.2, 0) lands at (0.55, 0.75) -> cell (5, 7), i.e. field[7, 5]
    field[7, 5] = 2.0
    assert np.isclose(call(ex.match_score, field, (0.0, 0.0), 0.1, (0.55, 0.55, math.pi / 2), pts), 2.0)


def test_correlative_match():
    rng = np.random.default_rng(0)
    field = np.zeros((60, 60))
    field[10, :] = 1.0                 # a wall along y = 0.5..0.55
    field[:, 50] = 1.0                 # and one along x = 2.5..2.55
    pts = np.vstack([np.column_stack([rng.uniform(-1, 1, 30), np.full(30, -1.0)]),
                     np.column_stack([np.full(30, 1.0), rng.uniform(-1, 1, 30)])])
    true = (1.525, 1.525, 0.0)
    best = call(ex.correlative_match, field, (0.0, 0.0), 0.05, (1.425, 1.575, 0.0), pts, 0.05, 0.02, 3, 2)
    assert abs(best[0] - true[0]) < 0.026 and abs(best[1] - true[1]) < 0.026 and abs(best[2]) <= 0.02 + 1e-9
    assert np.isclose(sol.match_score(field, (0.0, 0.0), 0.05, best, pts), 60)          # every point on a wall


def test_frontier_mask():
    P = np.full((5, 5), 0.5)
    P[1:4, 0:3] = 0.1                  # known free
    P[2, 1] = 0.9
    F = call(ex.frontier_mask, P)
    assert F.dtype == bool and F.shape == P.shape
    assert F[1, 0] and F[1, 2] and F[3, 1] and not F[2, 1] and not F[0, 0]
    assert not F[2, 0] or P[2, 0] < 0.35                            # (2, 0) is free; its neighbours (1,0),(3,0),(2,1): no unknown
    assert not F[2, 0]


def test_backproject():
    K = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])
    assert np.allclose(call(ex.backproject, 320, 240, 2.0, K), [0, 0, 2])
    p = call(ex.backproject, 420, 140, 1.5, K)
    assert np.allclose(p, [0.3, -0.3, 1.5])
    assert np.allclose((K @ p)[:2] / p[2], [420, 140])


def test_pose_matrix():
    T = call(ex.pose_matrix, 1.0, 2.0, 3.0, 0.0, 0.0, math.pi / 2)
    assert np.allclose(T @ [1, 0, 0, 1], [1, 3, 3, 1])
    T = call(ex.pose_matrix, 0, 0, 0, 0.1, 0.2, 0.3)
    R = T[:3, :3]
    assert np.allclose(R @ R.T, np.eye(3)) and np.isclose(np.linalg.det(R), 1)
    cy, sy, cp, sp, cr, sr = math.cos(0.3), math.sin(0.3), math.cos(0.2), math.sin(0.2), math.cos(0.1), math.sin(0.1)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    assert np.allclose(R, Rz @ Ry @ Rx) and np.allclose(T[3], [0, 0, 0, 1])


def test_standoff_candidates():
    C = call(ex.standoff_candidates, (2.0, 1.0), 0.5, 4)
    assert np.asarray(C).shape == (4, 3)
    assert np.allclose(C[0], [2.5, 1.0, math.pi]) or np.allclose(C[0], [2.5, 1.0, -math.pi])
    assert np.allclose(C[1], [2.0, 1.5, -math.pi / 2])
    for x, y, th in C:
        assert np.isclose(math.hypot(x - 2, y - 1), 0.5)
        assert np.allclose([x + 0.5 * math.cos(th), y + 0.5 * math.sin(th)], [2, 1])


def test_arm_fk():
    assert np.allclose(call(ex.arm_fk, (0, 0, 0), 0.35, 0.35), [0.7, 0, 0])
    assert np.allclose(call(ex.arm_fk, (math.pi / 2, math.pi / 2, -math.pi / 2), 0.35, 0.35), [0, 0.35, 0.35])


def test_arm_ik():
    rng = np.random.default_rng(1)
    for _ in range(50):
        p = rng.uniform([-0.5, -0.5, -0.2], [0.5, 0.5, 0.5])
        q = call(ex.arm_ik, p, 0.35, 0.35)
        if np.linalg.norm(p) > 0.7:
            assert q is None
            continue
        assert q is not None and q[2] <= 1e-12
        assert np.allclose(sol.arm_fk(q, 0.35, 0.35), p, atol=1e-9)
        assert np.isclose(q[0], math.atan2(p[1], p[0]))
    assert call(ex.arm_ik, (0.8, 0.0, 0.0), 0.35, 0.35) is None


def test_quintic():
    q0, q1 = np.array([0.0, 1.0, -2.0]), np.array([1.0, 0.0, 0.0])
    assert np.allclose(call(ex.quintic, q0, q1, 2.0, 0.0), q0) and np.allclose(call(ex.quintic, q0, q1, 2.0, 2.0), q1)
    assert np.allclose(call(ex.quintic, q0, q1, 2.0, 1.0), (q0 + q1) / 2)
    assert np.allclose(call(ex.quintic, q0, q1, 2.0, -1.0), q0) and np.allclose(call(ex.quintic, q0, q1, 2.0, 5.0), q1)
    h = 1e-5
    v0 = (call(ex.quintic, q0, q1, 2.0, h) - q0) / h
    assert np.allclose(v0, 0, atol=1e-6)
