"""Tests for Lesson 0.1. Run:  pytest modules/00-orientation/01-sense-plan-act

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
    spec = importlib.util.spec_from_file_location(f"lesson_0_1_{name}", HERE / f"{name}.py")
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


def test_wrap_angle():
    assert np.isclose(call(ex.wrap_angle, 0.0), 0.0)
    assert np.isclose(call(ex.wrap_angle, 3 * math.pi / 2), -math.pi / 2)
    assert np.isclose(call(ex.wrap_angle, -3 * math.pi / 2), math.pi / 2)
    assert np.isclose(call(ex.wrap_angle, math.pi), math.pi)                 # (-pi, pi]: pi stays pi
    assert np.isclose(call(ex.wrap_angle, -math.pi), math.pi)
    assert np.isclose(call(ex.wrap_angle, 7.0), 7.0 - 2 * math.pi)
    for a in np.linspace(-20, 20, 101):
        w = call(ex.wrap_angle, a)
        assert -math.pi < w <= math.pi + 1e-12 and np.isclose(math.cos(w), math.cos(a)) and np.isclose(math.sin(w), math.sin(a))


def test_unicycle_step():
    assert np.allclose(call(ex.unicycle_step, (0.0, 0.0, 0.0), 1.0, 0.0, 0.5), (0.5, 0.0, 0.0))
    assert np.allclose(call(ex.unicycle_step, (1.0, 2.0, math.pi / 2), 2.0, 0.4, 0.1), (1.0, 2.2, math.pi / 2 + 0.04))


def test_sense():
    z = call(ex.sense, (1.0, 2.0, 0.5), (0.1, 0.2, 0.05), np.random.default_rng(3))
    r = np.random.default_rng(3)
    assert np.allclose(z, (1.0 + r.normal(0, 0.1), 2.0 + r.normal(0, 0.2), 0.5 + r.normal(0, 0.05)))
    assert np.allclose(call(ex.sense, (1.0, 2.0, 0.5), (0.0, 0.0, 0.0), np.random.default_rng(0)), (1.0, 2.0, 0.5))
    Z = np.array([call(ex.sense, (0.0, 0.0, 0.0), (0.1, 0.1, 0.1), np.random.default_rng(k)) for k in range(400)])
    assert np.all(np.abs(Z.mean(0)) < 0.02) and np.allclose(Z.std(0), 0.1, atol=0.015)


def test_go_to_goal():
    v, w = call(ex.go_to_goal, (0.0, 0.0, 0.0), (2.0, 0.0), 1.0, 2.0, 0.5)
    assert np.isclose(v, 0.5) and np.isclose(w, 0.0)                        # capped at v_max, straight ahead
    v, w = call(ex.go_to_goal, (0.0, 0.0, 0.0), (0.2, 0.0), 1.0, 2.0, 0.5)
    assert np.isclose(v, 0.2)                                                # slowing down near the goal
    v, w = call(ex.go_to_goal, (0.0, 0.0, 0.0), (0.0, 1.0), 1.0, 2.0, 0.5)
    assert np.isclose(v, 0.0, atol=1e-12) and np.isclose(w, math.pi)        # goal to the left: turn, don't drive
    v, w = call(ex.go_to_goal, (0.0, 0.0, 0.0), (-1.0, -0.001), 1.0, 2.0, 0.5)
    assert v == 0.0 and w < 0 and np.isclose(abs(w), 2 * math.pi, atol=0.01)  # behind: the shorter way round
    v, w = call(ex.go_to_goal, (0.0, 0.0, 3.0), (1.0, 0.0), 1.0, 2.0, 0.5)
    assert np.isclose(w, 2.0 * sol.wrap_angle(-3.0))                         # the heading error is wrapped


def test_reached():
    assert call(ex.reached, (0.0, 0.0, 1.0), (0.03, 0.04), 0.05)
    assert not call(ex.reached, (0.0, 0.0, 1.0), (0.03, 0.05), 0.05)


def test_run_loop():
    rng = np.random.default_rng(0)
    poses = call(ex.run_loop, (0.0, 0.0, 0.0), (2.0, 1.0), 0.05, 2000,
                 lambda p: sol.sense(p, (0.01, 0.01, 0.01), rng),
                 lambda z, g: sol.go_to_goal(z, g, 1.0, 3.0, 0.5),
                 sol.unicycle_step, 0.05)
    assert poses[0] == (0.0, 0.0, 0.0) and sol.reached(poses[-1], (2.0, 1.0), 0.05)
    assert not any(sol.reached(p, (2.0, 1.0), 0.05) for p in poses[:-1])        # it stops as soon as it arrives
    # with max_steps too small it gives up, with max_steps + 1 poses
    short = call(ex.run_loop, (0.0, 0.0, 0.0), (2.0, 1.0), 0.05, 10, lambda p: p,
                 lambda z, g: sol.go_to_goal(z, g, 1.0, 3.0, 0.5), sol.unicycle_step, 0.05)
    assert len(short) == 11
    # already there: no steps at all
    assert call(ex.run_loop, (2.0, 1.0, 0.0), (2.0, 1.0), 0.05, 10, lambda p: p, lambda z, g: (1.0, 0.0),
                sol.unicycle_step, 0.05) == [(2.0, 1.0, 0.0)]


def test_open_loop_plan():
    cmds = call(ex.open_loop_plan, (0.0, 0.0, 0.0), (0.0, 1.0), 0.5, 1.0, 0.1)
    turns = [c for c in cmds if c[0] == 0.0]
    drives = [c for c in cmds if c[0] != 0.0]
    assert len(turns) == round((math.pi / 2) / 0.1) and all(c[1] == 1.0 for c in turns)
    assert len(drives) == 20 and all(c == (0.5, 0.0) for c in drives) and cmds[:len(turns)] == turns
    cmds = call(ex.open_loop_plan, (0.0, 0.0, 0.0), (0.0, -1.0), 0.5, 1.0, 0.1)
    assert cmds[0][1] == -1.0                                                  # the shorter way: clockwise
    # a perfect robot ends close to the goal
    p = (1.0, 1.0, 2.0)
    for v, w in call(ex.open_loop_plan, p, (3.0, -0.5), 0.4, 0.8, 0.05):
        p = sol.unicycle_step(p, v, w, 0.05)
    assert math.hypot(p[0] - 3.0, p[1] + 0.5) < 0.05
