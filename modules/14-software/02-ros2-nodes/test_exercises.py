"""Tests for Lesson 14.2. Run:  pytest modules/14-software/02-ros2-nodes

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
    spec = importlib.util.spec_from_file_location(f"lesson_14_2_{name}", HERE / f"{name}.py")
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


def test_yaw_to_quaternion():
    q = call(ex.yaw_to_quaternion, math.pi / 2)
    assert np.allclose(q, (0, 0, math.sqrt(0.5), math.sqrt(0.5)))
    for yaw in np.linspace(-3, 3, 7):
        q = call(ex.yaw_to_quaternion, yaw)
        assert np.isclose(np.linalg.norm(q), 1.0)


def test_quaternion_to_yaw():
    for yaw in np.linspace(-3.1, 3.1, 13):
        assert np.isclose(call(ex.quaternion_to_yaw, *sol.yaw_to_quaternion(yaw)), yaw)
    # the same rotation written with the opposite sign
    assert np.isclose(call(ex.quaternion_to_yaw, *[-c for c in sol.yaw_to_quaternion(1.0)]), 1.0)
    # a rotation with some roll: the yaw is still read off correctly (ZYX Euler angles)
    r, y = 0.3, 0.7
    # q = q_yaw * q_roll (R = Rz(yaw) Rx(roll))
    q = (math.cos(y / 2) * math.sin(r / 2), math.sin(y / 2) * math.sin(r / 2),
         math.sin(y / 2) * math.cos(r / 2), math.cos(y / 2) * math.cos(r / 2))
    assert np.isclose(call(ex.quaternion_to_yaw, *q), y)


def test_sec_to_stamp():
    assert call(ex.sec_to_stamp, 12.25) == (12, 250_000_000)
    assert call(ex.sec_to_stamp, -0.5) == (-1, 500_000_000)
    s, ns = call(ex.sec_to_stamp, 1.0000000004)
    assert (s, ns) == (1, 0)
    for t in (0.0, 3.999999999, 1e6 + 0.123456789):
        s, ns = call(ex.sec_to_stamp, t)
        assert 0 <= ns < 1_000_000_000 and abs(sol.stamp_to_sec(s, ns) - t) < 1e-8


def test_grid_from_msg():
    g = call(ex.grid_from_msg, 3, 2, [0, 1, 2, 3, 4, -1])
    assert g.shape == (2, 3) and g[0, 2] == 2 and g[1, 0] == 3 and g[1, 2] == -1


def test_world_to_grid_and_back():
    assert call(ex.world_to_grid, 0.25, 1.05, 0.0, 0.0, 0.1) == (2, 10)
    assert call(ex.world_to_grid, -0.01, 0.0, 0.0, 0.0, 0.1) == (-1, 0)
    assert call(ex.world_to_grid, 1.0, 1.0, -2.0, 0.5, 0.5) == (6, 1)
    assert np.allclose(call(ex.grid_to_world, 2, 10, 0.0, 0.0, 0.1), (0.25, 1.05))
    for x, y in np.random.default_rng(0).uniform(-3, 3, (20, 2)):
        i, j = sol.world_to_grid(x, y, -4.0, -4.0, 0.2)
        cx, cy = call(ex.grid_to_world, i, j, -4.0, -4.0, 0.2)
        assert abs(cx - x) <= 0.1 + 1e-12 and abs(cy - y) <= 0.1 + 1e-12


def test_inflate():
    g = np.zeros((9, 9), int)
    g[4, 4] = 100
    b = call(ex.inflate, g, 2.0)
    assert b.dtype == bool and b[4, 4] and b[4, 6] and b[6, 4] and not b[4, 7] and not b[6, 6]
    assert b.sum() == 13                                      # the cells within distance 2
    g[0, 0] = -1
    assert call(ex.inflate, g, 0.5)[0, 0]                     # unknown counts as blocked
    g2 = np.zeros((5, 5), int)
    g2[2, 2] = 30
    assert not call(ex.inflate, g2, 1.0).any()                # below the threshold: free


def test_scan_to_points():
    pts = call(ex.scan_to_points, -math.pi / 2, math.pi / 2, [1.0, float("inf"), 2.0, 0.01, float("nan")], 0.05, 10.0)
    assert pts.shape == (2, 2)
    assert np.allclose(pts, [[0.0, -1.0], [0.0, 2.0]], atol=1e-12)            # at -90 deg and +90 deg


def test_diff_drive_odometry():
    p = call(ex.diff_drive_odometry, (1.0, 2.0, 0.5), 0.3, 0.3, 0.3, 2.0)
    assert np.allclose(p, (1.0 + 0.6 * math.cos(0.5), 2.0 + 0.6 * math.sin(0.5), 0.5))
    p = call(ex.diff_drive_odometry, (0.0, 0.0, 0.0), -0.15, 0.15, 0.3, math.pi / 2)    # turn on the spot
    assert np.allclose(p, (0.0, 0.0, math.pi / 2))
    # a quarter circle of radius 1: v = 0.5, omega = 0.5
    p = call(ex.diff_drive_odometry, (0.0, 0.0, 0.0), 0.5 - 0.075, 0.5 + 0.075, 0.3, math.pi)
    assert np.allclose(p, (1.0, 1.0, math.pi / 2))
