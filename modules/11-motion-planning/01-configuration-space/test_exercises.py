"""Tests for Lesson 11.1. Run:  pytest modules/11-motion-planning/01-configuration-space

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
    spec = importlib.util.spec_from_file_location(f"lesson_11_1_{name}", HERE / f"{name}.py")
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


CIRCLES = [(1.2, 0.6, 0.3), (-0.8, 1.1, 0.25), (0.2, -1.4, 0.35)]


# ---------------------------------------------------------------- 1-3
def test_angle_diff():
    assert call(ex.angle_diff, 0.1, -0.1) == pytest.approx(0.2)
    assert call(ex.angle_diff, math.pi - 0.1, -math.pi + 0.1) == pytest.approx(-0.2)
    assert call(ex.angle_diff, 0.0, math.pi) == pytest.approx(math.pi)
    d = call(ex.angle_diff, np.array([3.0, -3.0]), np.array([-3.0, 3.0]))
    assert np.allclose(d, [6 - 2 * math.pi, 2 * math.pi - 6])


def test_torus_distance_wraps():
    assert call(ex.torus_distance, (math.pi - 0.3, 0.0), (-math.pi + 0.1, 0.0)) == pytest.approx(0.4)
    assert call(ex.torus_distance, (0.0, 0.0), (0.3, 0.4)) == pytest.approx(0.5)


def test_fk_2link():
    e, t = call(ex.fk_2link, (math.pi / 2, -math.pi / 2), 1.0, 0.5)
    assert np.allclose(e, [0, 1]) and np.allclose(t, [0.5, 1])


# ---------------------------------------------------------------- 4-6
def test_segment_point_distance():
    assert call(ex.segment_point_distance, (0, 0), (2, 0), (1, 1)) == pytest.approx(1)
    assert call(ex.segment_point_distance, (0, 0), (2, 0), (3, 1)) == pytest.approx(math.sqrt(2))
    assert call(ex.segment_point_distance, (0, 0), (0, 0), (3, 4)) == pytest.approx(5)


def test_arm_in_collision():
    assert call(ex.arm_in_collision, (0.0, 0.0), 1.0, 1.0, 0.05, [(1.5, 0.2, 0.2)])        # link 2 grazes it
    assert not call(ex.arm_in_collision, (0.0, 0.0), 1.0, 1.0, 0.05, [])
    assert not call(ex.arm_in_collision, (math.pi / 2, 0.0), 1.0, 1.0, 0.05, [(1.5, 0.2, 0.2)])
    assert call(ex.arm_in_collision, (0.0, math.pi / 2), 1.0, 1.0, 0.05, [(1.0, 0.8, 0.1)])


def test_cspace_grid_matches_reference():
    G = call(ex.cspace_grid, 24, 1.0, 0.8, 0.05, CIRCLES)
    assert G.shape == (24, 24) and G.dtype == bool
    assert np.array_equal(G, sol.cspace_grid(24, 1.0, 0.8, 0.05, CIRCLES))
    assert 0.05 < G.mean() < 0.95


# ---------------------------------------------------------------- 7-9
def test_point_rect_distance():
    r = (0, 0, 2, 1)
    assert call(ex.point_rect_distance, (1, 0.5), r) == 0
    assert call(ex.point_rect_distance, (3, 0.5), r) == pytest.approx(1)
    assert call(ex.point_rect_distance, (3, 2), r) == pytest.approx(math.sqrt(2))


def test_convex_hull():
    pts = [(0, 0), (2, 0), (2, 2), (0, 2), (1, 1), (1, 0), (2, 2)]
    H = call(ex.convex_hull, pts)
    assert len(H) == 4 and {tuple(p) for p in H} == {(0, 0), (2, 0), (2, 2), (0, 2)}
    x, y = H[:, 0], H[:, 1]
    assert 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) == pytest.approx(4)      # counter-clockwise


def test_c_obstacle():
    square = [(0, 0), (1, 0), (1, 1), (0, 1)]
    robot = [(-0.25, -0.25), (0.25, -0.25), (0.25, 0.25), (-0.25, 0.25)]
    C = call(ex.c_obstacle, square, robot)
    assert {tuple(np.round(p, 9)) for p in C} == {(-0.25, -0.25), (1.25, -0.25), (1.25, 1.25), (-0.25, 1.25)}
    tri = [(0, 0), (1, 0), (0, 1)]
    C2 = call(ex.c_obstacle, square, tri)       # the robot is reflected: −tri
    assert {tuple(np.round(p, 9)) for p in C2} == {tuple(np.round(p, 9)) for p in sol.c_obstacle(square, tri)}
    assert np.allclose(C2.min(axis=0), [-1, -1]) and np.allclose(C2.max(axis=0), [1, 1])


# ---------------------------------------------------------------- 10-11
def test_free_components_with_and_without_wrap():
    G = np.zeros((6, 6), bool)
    G[:, 2] = True                     # a wall: without wrap, left and right are separate ...
    lab, n = call(ex.free_components, G, wrap=False)
    assert n == 2 and lab[0, 0] == 0 and lab[0, 5] == 1 and lab[0, 2] == -1
    lab, n = call(ex.free_components, G, wrap=True)
    assert n == 1                      # ... but on a torus, column 5 neighbours column 0
    G[:, 4] = True
    assert call(ex.free_components, G, wrap=True)[1] == 2


def test_motion_collision_free_checks_in_between():
    wall = lambda q: abs(q[0] - 0.5) < 0.01          # a thin obstacle at θ1 = 0.5
    assert not call(ex.motion_collision_free, (0.0, 0.0), (0.9, 0.0), 0.005, wall)
    assert call(ex.motion_collision_free, (0.0, 0.0), (0.9, 0.0), 0.3, wall)          # checks 0, 0.3, 0.6, 0.9: misses it
    # the short way round from 3 to −3 crosses ±π, not 0.5
    assert call(ex.motion_collision_free, (3.0, 0.0), (-3.0, 0.0), 0.005, wall)
