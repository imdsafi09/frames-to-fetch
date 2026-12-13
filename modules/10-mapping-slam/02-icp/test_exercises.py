"""Tests for Lesson 10.2. Run:  pytest modules/10-mapping-slam/02-icp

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
    spec = importlib.util.spec_from_file_location(f"lesson_10_2_{name}", HERE / f"{name}.py")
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


def room_scan(n=120):
    """Points on the walls of a 6 × 4 m room with a 1 m box in one corner: an L-shaped, asymmetric cloud."""
    pts = []
    for t in np.linspace(0, 1, n // 4, endpoint=False):
        pts += [(-3 + 6 * t, -2), (3, -2 + 4 * t), (3 - 6 * t, 2), (-3, 2 - 4 * t)]
    for t in np.linspace(0, 1, 12):
        pts += [(1.5 + t, 1.0), (1.5, 1.0 + t)]
    return np.array(pts, float)


def close_pose(a, b, tol_xy=1e-3, tol_th=1e-3):
    return math.hypot(a[0] - b[0], a[1] - b[1]) < tol_xy and abs(sol.wrap(a[2] - b[2])) < tol_th


# ---------------------------------------------------------------- 1-2
def test_transform_points():
    P = np.array([[1.0, 0.0], [0.0, 2.0]])
    Q = call(ex.transform_points, P, (1.0, -1.0, math.pi / 2))
    assert np.allclose(Q, [[1.0, 0.0], [-1.0, -1.0]])


def test_compose():
    a, b = (1.0, 2.0, math.pi / 2), (3.0, 0.0, math.pi)
    c = call(ex.compose, a, b)
    assert np.allclose(c, [1.0, 5.0, -math.pi / 2])
    P = np.random.default_rng(0).normal(size=(5, 2))
    assert np.allclose(sol.transform_points(P, c), sol.transform_points(sol.transform_points(P, b), a))


# ---------------------------------------------------------------- 3-4
def test_nearest_neighbors():
    A = np.array([[0.0, 0.0], [5.0, 5.0], [1.9, 0.0]])
    B = np.array([[2.0, 0.0], [0.0, 0.1], [5.0, 4.0]])
    idx, d = call(ex.nearest_neighbors, A, B)
    assert list(idx) == [1, 2, 0] and np.allclose(d, [0.1, 1.0, 0.1])


def test_best_fit_transform_exact():
    A = room_scan()
    T = np.array([0.4, -0.3, 0.35])
    assert close_pose(call(ex.best_fit_transform, A, sol.transform_points(A, T)), T, 1e-9, 1e-9)


def test_best_fit_transform_no_reflection():
    A = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    B = A * [1, -1]                      # a mirror image: the best ROTATION is not a reflection
    T = call(ex.best_fit_transform, A, B)
    R = np.array([[math.cos(T[2]), -math.sin(T[2])], [math.sin(T[2]), math.cos(T[2])]])
    assert np.linalg.det(R) == pytest.approx(1)


# ---------------------------------------------------------------- 5
def test_icp_point_to_point_converges():
    dst = room_scan()
    T = np.array([0.05, -0.06, math.radians(2)])          # small: point-to-point ICP gets stuck from farther away
    src = sol.transform_points(dst, _inv(T))
    pose, errs = call(ex.icp_point_to_point, src, dst, max_iter=100)
    assert close_pose(pose, T, 1e-3, 1e-3) and errs[-1] < 1e-3 and errs[0] > errs[-1]


def test_icp_point_to_point_uses_init_and_max_dist():
    dst = room_scan()
    T = np.array([0.1, 0.0, 0.0])
    src = sol.transform_points(dst, _inv(T))
    pose, errs = call(ex.icp_point_to_point, src, dst, init=T, max_iter=5)
    assert close_pose(pose, T) and errs[0] < 1e-9
    _, errs = call(ex.icp_point_to_point, src, dst, max_iter=1, max_dist=0.05)
    assert errs[0] < 0.05


def _inv(T):
    c, s = math.cos(T[2]), math.sin(T[2])
    return np.array([-(c * T[0] + s * T[1]), s * T[0] - c * T[1], -T[2]])


# ---------------------------------------------------------------- 6-8
def test_estimate_normals():
    P = np.c_[np.linspace(0, 1, 11), 2 * np.linspace(0, 1, 11)]
    N = call(ex.estimate_normals, P, 4)
    assert np.allclose(np.abs(N @ np.array([1, 2]) / math.sqrt(5)), 0, atol=1e-9)
    assert np.allclose(np.linalg.norm(N, axis=1), 1)


def test_point_to_plane_step_matches_reference():
    dst = room_scan()
    Nn = sol.estimate_normals(dst)
    src = sol.transform_points(dst, (0.1, -0.05, 0.04))
    pose, e = call(ex.point_to_plane_step, src, dst, Nn, np.zeros(3))
    ref, er = sol.point_to_plane_step(src, dst, Nn, np.zeros(3))
    assert np.allclose(pose, ref) and e == pytest.approx(er)


def test_icp_point_to_plane_converges_fast():
    dst = room_scan()
    T = np.array([0.2, -0.25, math.radians(10)])
    src = sol.transform_points(dst, _inv(T))
    pose, errs = call(ex.icp_point_to_plane, src, dst)
    assert close_pose(pose, T, 1e-4, 1e-4) and len(errs) < 15
    pp, _ = sol.icp_point_to_point(src, dst, max_iter=200)
    assert not close_pose(pp, T, 1e-2, 1e-2)               # point-to-point, from the same start, gets stuck


# ---------------------------------------------------------------- 9-10
def test_trimmed_mask():
    m = call(ex.trimmed_mask, np.array([0.5, 0.1, 9.0, 0.2, 0.3]), 0.6)
    assert list(m) == [False, True, False, True, True]
    assert call(ex.trimmed_mask, np.arange(4.0), 0.1).sum() == 3
    assert call(ex.trimmed_mask, np.arange(2.0), 0.5).sum() == 2


def test_alignment_hessian_sees_a_corridor():
    x = np.linspace(-5, 5, 50)
    P = np.r_[np.c_[x, np.full(50, 1.0)], np.c_[x, np.full(50, -1.0)]]
    Nn = np.tile([0.0, 1.0], (100, 1))
    Hc = call(ex.alignment_hessian, P, Nn)
    w = np.linalg.eigvalsh(Hc)
    assert w[0] == pytest.approx(0, abs=1e-9) and w[-1] > 10            # sliding along x is invisible
    room = room_scan()
    w2 = np.linalg.eigvalsh(sol.alignment_hessian(room, sol.estimate_normals(room)))
    assert w2[0] > 1
