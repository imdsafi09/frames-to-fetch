"""Tests for Lesson 11.5. Run:  pytest modules/11-motion-planning/05-dynamic-window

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
    spec = importlib.util.spec_from_file_location(f"lesson_11_5_{name}", HERE / f"{name}.py")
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


LIM = dict(v_max=1.0, w_max=2.0, a_v=1.0, a_w=3.0)


def test_motion_step():
    assert np.allclose(call(ex.motion_step, np.array([1.0, 2.0, 0.0]), 0.5, 0.0, 2.0), [2.0, 2.0, 0.0])
    assert np.allclose(call(ex.motion_step, np.array([0.0, 0.0, 0.0]), 1.0, 1.0, math.pi / 2), [1.0, 1.0, math.pi / 2])
    # against fine Euler steps
    p = np.array([0.3, -0.2, 0.7])
    q = p.copy()
    for _ in range(20000):
        q = q + 1e-4 * np.array([0.8 * math.cos(q[2]), 0.8 * math.sin(q[2]), -1.3])
    assert np.allclose(call(ex.motion_step, p, 0.8, -1.3, 2.0), q, atol=1e-3)


def test_rollout():
    T = call(ex.rollout, np.array([0.0, 0.0, 0.0]), 1.0, 0.5, 2.0, 0.1)
    assert T.shape == (21, 3) and np.allclose(T[0], 0)
    assert np.allclose(T[-1], sol.motion_step(np.zeros(3), 1.0, 0.5, 2.0), atol=1e-9)
    assert np.allclose(np.linalg.norm(np.diff(T[:, :2], axis=0), axis=1), 2 * math.sin(0.025) / 0.5, atol=1e-9)


def test_dynamic_window():
    assert call(ex.dynamic_window, 0.0, 0.0, LIM, 0.1) == pytest.approx((0.0, 0.1, -0.3, 0.3))
    assert call(ex.dynamic_window, 0.95, 1.9, LIM, 0.1) == pytest.approx((0.85, 1.0, 1.6, 2.0))
    assert call(ex.dynamic_window, 0.5, -1.0, LIM, 0.2) == pytest.approx((0.3, 0.7, -1.6, -0.4))


def test_clearance_and_distance_to_collision():
    line = np.column_stack([np.arange(0, 5.01, 0.1), np.zeros(51), np.zeros(51)])
    obs = np.array([[3.05, 0.0, 0.5], [2.0, 2.0, 0.3]])
    assert call(ex.clearance, line, obs, 0.2) < 0
    assert call(ex.clearance, line[:10], obs, 0.2) == pytest.approx(3.05 - 0.9 - 0.5 - 0.2)
    assert call(ex.clearance, line, np.zeros((0, 3)), 0.2) == math.inf
    assert call(ex.distance_to_collision, line, obs, 0.2) == pytest.approx(2.3), "up to the last pose before the first collision"
    assert call(ex.distance_to_collision, line, np.array([[2.0, 2.0, 0.3]]), 0.2) == math.inf
    # a point cloud: r = 0
    assert call(ex.clearance, line[:1], np.array([[0.0, 1.0, 0.0]]), 0.25) == pytest.approx(0.75)


def test_heading_score_and_admissible():
    g = np.array([5.0, 5.0])
    assert call(ex.heading_score, np.array([0.0, 0.0, math.pi / 4]), g) == pytest.approx(math.pi)
    assert call(ex.heading_score, np.array([0.0, 0.0, -3 * math.pi / 4]), g) == pytest.approx(0.0, abs=1e-12)
    assert call(ex.heading_score, np.array([0.0, 0.0, 3 * math.pi / 4]), g) == pytest.approx(math.pi / 2)
    assert call(ex.heading_score, np.array([0.0, 0.0, 2 * math.pi + math.pi / 4 + 0.1]), g) == pytest.approx(math.pi - 0.1)
    assert call(ex.admissible, 1.0, 0.5, 1.0) is True or call(ex.admissible, 1.0, 0.5, 1.0) == True
    assert not call(ex.admissible, 1.0, 0.4, 1.0)
    assert call(ex.admissible, 5.0, math.inf, 1.0)
    assert call(ex.admissible, 1.0, 0.6, 1.0, 0.1) and not call(ex.admissible, 1.0, 0.59, 1.0, 0.1)


def test_dwa_control_open_field_and_turning():
    vb, wb, traj = call(ex.dwa_control, np.array([0.0, 0.0, 0.0]), 0.0, 0.0, np.array([5.0, 0.0]), np.zeros((0, 3)), LIM, 0.2)
    assert vb == pytest.approx(0.1) and wb == pytest.approx(0.0, abs=1e-9) and traj.shape == (21, 3)
    # facing away from the goal: turn towards it as fast as the window allows
    vb, wb, _ = call(ex.dwa_control, np.array([0.0, 0.0, 0.0]), 0.5, 0.0, np.array([0.0, 5.0]), np.zeros((0, 3)), LIM, 0.2)
    assert wb == pytest.approx(0.3)


def test_dwa_control_respects_obstacles():
    pose = np.array([0.0, 0.0, 0.0])
    # a post straight ahead: the chosen rollout must keep clear of it
    obs = np.array([[1.6, 0.0, 0.4]])
    vb, wb, traj = call(ex.dwa_control, pose, 0.6, 0.0, np.array([5.0, 0.0]), obs, LIM, 0.2)
    assert vb is not None and sol.admissible(vb, sol.distance_to_collision(traj, obs, 0.2), 1.0, 0.1)
    # driving fast at a wall too close to stop for: nothing is admissible
    wall = np.array([[0.55, y, 0.0] for y in np.arange(-2, 2.01, 0.05)])
    assert call(ex.dwa_control, pose, 1.0, 0.0, np.array([5.0, 0.0]), wall, LIM, 0.2) == (None, None, None)


def test_run_dwa_reaches_the_goal():
    obs = np.array([[2.5, 0.8, 0.5], [4.2, -0.9, 0.4]])
    poses, status = call(ex.run_dwa, np.array([0.0, 0.0, 0.0]), np.array([6.0, 0.0]), obs, LIM, 0.2, max_steps=300)
    assert status == "goal"
    assert sol.clearance(poses, obs, 0.2) > 0
    v = np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1) / 0.1
    assert np.all(np.abs(np.diff(v)) <= 1.0 * 0.1 + 1e-6), "speed may change by at most a_v * dt per step"
    assert v.max() <= 1.0 + 1e-9


def wall(x0, y0, x1, y1):
    n = int(round(np.hypot(x1 - x0, y1 - y0) / 0.1)) + 1
    return np.column_stack([np.linspace(x0, x1, n), np.linspace(y0, y1, n), np.zeros(n)])


def test_run_dwa_deadlocks_in_a_cup():
    cup = np.vstack([wall(3.5, -1.2, 3.5, 1.2), wall(2.0, -1.2, 3.5, -1.2), wall(2.0, 1.2, 3.5, 1.2)])
    poses, status = call(ex.run_dwa, np.array([0.0, 0.0, 0.0]), np.array([6.0, 0.0]), cup, LIM, 0.2, max_steps=150)
    assert status == "timeout" and sol.clearance(poses, cup, 0.2) >= 0
    assert 2.0 < poses[-1][0] < 3.5 and abs(poses[-1][1]) < 1.2, "it drives into the cup and stays there"


def test_lookahead_goal():
    path = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 3.0]])
    assert np.allclose(call(ex.lookahead_goal, path, np.array([0.1, 0.2]), 1.0), [1.1, 0.0])
    assert np.allclose(call(ex.lookahead_goal, path, np.array([1.9, -0.1, 0.3]), 1.0), [2.0, 0.9])
    assert np.allclose(call(ex.lookahead_goal, path, np.array([2.5, 1.0]), 0.5), [2.0, 1.5]), 'project onto the nearest segment, not the nearest vertex'
    assert np.allclose(call(ex.lookahead_goal, path, np.array([2.1, 2.5]), 2.0), [2.0, 3.0])
