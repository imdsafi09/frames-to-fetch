"""Tests for Lesson 8.4. Run:  pytest modules/08-mobile-kinematics/04-path-following

By default these check YOUR exercises.py. Set ROBOCOURSE_CHECK_SOLUTIONS=1 to
check solutions.py instead (that's what CI does).
"""

import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).parent
TARGET = "solutions" if os.environ.get("ROBOCOURSE_CHECK_SOLUTIONS") else "exercises"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"lesson_8_4_{name}", HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ex = _load(TARGET)


def call(fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except NotImplementedError:
        pytest.fail(f"{fn.__name__}() is not implemented yet. Open {TARGET}.py and fill it in.", pytrace=False)


L, DMAX = 2.7, np.radians(35)
LINE = np.c_[np.linspace(0, 100, 201), np.zeros(201)]
SQ = np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 3.0]])


def circle_path(R=20.0, n=721):
    t = np.linspace(-np.pi / 2, 1.5 * np.pi, n)
    return np.c_[R * np.cos(t), R + R * np.sin(t)]  # starts at the origin heading +x, turns left


# ---------------------------------------------------------------- 1-4. geometry
def test_path_arclength():
    assert np.allclose(call(ex.path_arclength, SQ), [0, 4, 7])


def test_nearest_on_path():
    s_cum = np.array([0, 4, 7.0])
    s, f, i = call(ex.nearest_on_path, SQ, s_cum, (2.0, 1.0))
    assert np.isclose(s, 2.0) and np.allclose(f, (2, 0)) and i == 0
    s, f, i = call(ex.nearest_on_path, SQ, s_cum, (5.0, 2.0))
    assert np.isclose(s, 6.0) and np.allclose(f, (4, 2)) and i == 1
    s, f, i = call(ex.nearest_on_path, SQ, s_cum, (-1.0, -1.0))
    assert np.isclose(s, 0.0) and np.allclose(f, (0, 0))


def test_path_errors_signs():
    s_cum = np.array([0, 4, 7.0])
    e, h, s = call(ex.path_errors, SQ, s_cum, (2.0, 0.5), 0.1)
    assert np.isclose(e, 0.5) and np.isclose(h, 0.1) and np.isclose(s, 2.0)
    e, h, s = call(ex.path_errors, SQ, s_cum, (4.5, 1.0), np.pi / 2)
    assert np.isclose(e, -0.5) and np.isclose(h, 0.0)  # right of the upward segment


def test_point_at():
    s_cum = np.array([0, 4, 7.0])
    assert np.allclose(call(ex.point_at, SQ, s_cum, 5.5), (4, 1.5))
    assert np.allclose(call(ex.point_at, SQ, s_cum, -3), (0, 0)) and np.allclose(call(ex.point_at, SQ, s_cum, 99), (4, 3))


# ---------------------------------------------------------------- 5-6. controllers
def test_pure_pursuit_geometry():
    s_cum = np.arange(201) * 0.5
    d, g = call(ex.pure_pursuit, (0.0, 0.0, 0.0), LINE, s_cum, 5.0, L)
    assert np.allclose(g, (5, 0)) and abs(d) < 1e-12
    d, g = call(ex.pure_pursuit, (10.0, 1.0, 0.0), LINE, s_cum, 5.0, L)
    assert np.allclose(g, (15, 0))
    alpha = np.arctan2(-1, 5)
    assert d == pytest.approx(np.arctan(2 * L * np.sin(alpha) / np.hypot(5, 1))) and d < 0  # left of the path: steer right


def test_pure_pursuit_exact_on_a_circle():
    C = circle_path()
    s_cum = call(ex.path_arclength, C)
    d, _ = call(ex.pure_pursuit, (0.0, 0.0, 0.0), C, s_cum, 6.0, L)
    assert d == pytest.approx(np.arctan(L / 20.0), rel=2e-3)  # on the circle it asks for exactly its curvature


def test_stanley():
    s_cum = np.arange(201) * 0.5
    assert abs(call(ex.stanley, (10.0, 0.0, 0.0), LINE, s_cum, 5.0, L, 2.0)) < 1e-12
    d = call(ex.stanley, (10.0, 1.0, 0.0), LINE, s_cum, 5.0, L, 2.0)
    assert d == pytest.approx(-np.arctan(2.0 / 6.0))
    d = call(ex.stanley, (10.0, 0.0, 0.2), LINE, s_cum, 5.0, L, 2.0)  # front axle is L sin 0.2 to the left
    assert d == pytest.approx(-0.2 - np.arctan(2.0 * L * np.sin(0.2) / 6.0))


# ---------------------------------------------------------------- 7. steering
def test_steering_step():
    assert call(ex.steering_step, 0.0, 0.1, 0.0, 10.0, DMAX, 0.01) == pytest.approx(0.1)
    assert call(ex.steering_step, 0.0, 0.1, 0.0, 1.0, DMAX, 0.01) == pytest.approx(0.01)
    assert call(ex.steering_step, 0.0, 0.1, 0.2, 10.0, DMAX, 0.01) == pytest.approx(0.1 * 0.01 / 0.2)
    assert call(ex.steering_step, 0.6, 2.0, 0.0, 10.0, DMAX, 0.01) == pytest.approx(DMAX)


# ---------------------------------------------------------------- 8-9. closing the loop
def test_follow_pure_pursuit_converges_on_line():
    s_cum = np.arange(201) * 0.5
    ctrl = lambda p: ex.pure_pursuit(p, LINE, s_cum, 6.0, L)[0]
    poses, deltas = call(ex.follow, (0.0, 2.0, 0.0), 5.0, ctrl, L, DMAX, 0.1, 1.0, 0.01, 12.0)
    assert poses.shape == (1201, 3) and deltas.shape == (1201,) and deltas[0] == 0
    assert abs(poses[-1][1]) < 0.02 and abs(poses[-1][2]) < 0.01
    assert np.all(np.abs(deltas) <= DMAX + 1e-12)


def test_follow_stanley_converges_and_holds_a_circle():
    C = circle_path()
    s_cum = call(ex.path_arclength, C)
    ctrl = lambda p: ex.stanley(p, C, s_cum, 5.0, L, 2.0)
    poses, _ = call(ex.follow, (0.0, -1.0, 0.0), 5.0, ctrl, L, DMAX, 0.0, 10.0, 0.01, 15.0)
    e_max, e_rms = call(ex.tracking_metrics, C, s_cum, poses[-300:], offset=L)
    assert e_max < 0.05  # the front axle sits on the circle once settled


def test_tracking_metrics():
    s_cum = np.arange(201) * 0.5
    poses = np.array([[1.0, 0.3, 0.0], [2.0, -0.4, 0.0], [3.0, 0.0, np.pi / 2]])
    m, r = call(ex.tracking_metrics, LINE, s_cum, poses)
    assert np.isclose(m, 0.4) and np.isclose(r, np.sqrt((0.09 + 0.16) / 3))
    m, r = call(ex.tracking_metrics, LINE, s_cum, poses, offset=1.0)
    assert np.isclose(m, 1.0)  # the last pose points up: its front point is 1 m to the left
