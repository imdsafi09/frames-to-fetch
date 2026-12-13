"""Tests for Lesson 8.1. Run:  pytest modules/08-mobile-kinematics/01-differential-drive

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
    spec = importlib.util.spec_from_file_location(f"lesson_8_1_{name}", HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ex = _load(TARGET)


def call(fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except NotImplementedError:
        pytest.fail(f"{fn.__name__}() is not implemented yet. Open {TARGET}.py and fill it in.", pytrace=False)


R, B = 0.05, 0.30


# ---------------------------------------------------------------- 1-2. wheels and body
def test_straight_spin_and_arc():
    assert np.allclose(call(ex.wheels_to_body, 4.0, 4.0, R, B), (0.2, 0.0))
    assert np.allclose(call(ex.wheels_to_body, -3.0, 3.0, R, B), (0.0, 1.0))
    v, om = call(ex.wheels_to_body, 2.0, 6.0, R, B)
    assert np.isclose(v, 0.2) and np.isclose(om, 0.2 / 0.3)


def test_body_to_wheels_inverts():
    for v, om in [(0.3, 0.0), (0.0, 2.0), (-0.2, 0.7), (0.4, -1.5)]:
        wl, wr = call(ex.body_to_wheels, v, om, R, B)
        assert np.allclose(call(ex.wheels_to_body, wl, wr, R, B), (v, om))


# ---------------------------------------------------------------- 3. ICC
def test_icc_left_turn():
    cx, cy, Rr = call(ex.icc, (1.0, 2.0, 0.0), 0.5, 1.0)
    assert np.allclose((cx, cy, Rr), (1.0, 2.5, 0.5))


def test_icc_right_turn_heading_up():
    cx, cy, Rr = call(ex.icc, (0.0, 0.0, np.pi / 2), 0.5, -1.0)
    assert np.allclose((cx, cy, Rr), (0.5, 0.0, -0.5))


def test_icc_straight_and_spin():
    cx, cy, Rr = call(ex.icc, (0, 0, 0.3), 0.4, 0.0)
    assert np.isnan(cx) and np.isinf(Rr)
    cx, cy, Rr = call(ex.icc, (1.0, -1.0, 0.3), 0.0, 2.0)
    assert np.allclose((cx, cy, Rr), (1.0, -1.0, 0.0))


def test_icc_from_wheels_formula():
    wl, wr = 2.0, 6.0
    v, om = call(ex.wheels_to_body, wl, wr, R, B)
    Rr = call(ex.icc, (0, 0, 0), v, om)[2]
    assert np.isclose(Rr, B / 2 * (wr + wl) / (wr - wl))


# ---------------------------------------------------------------- 4-5. integration
def test_exact_step_quarter_circle():
    p = call(ex.step_exact, (0.0, 0.0, 0.0), 1.0, 1.0, np.pi / 2)
    assert np.allclose(p, (1.0, 1.0, np.pi / 2))


def test_exact_step_straight_and_composes():
    p = call(ex.step_exact, (1.0, 1.0, np.pi), 0.5, 0.0, 2.0)
    assert np.allclose(p[:2], (0.0, 1.0)) and abs(ex.wrap(p[2] - np.pi)) < 1e-12
    a = call(ex.step_exact, call(ex.step_exact, (0.2, 0.1, 0.3), 0.4, 0.8, 0.7), 0.4, 0.8, 0.5)
    b = call(ex.step_exact, (0.2, 0.1, 0.3), 0.4, 0.8, 1.2)
    assert np.allclose(a, b)


def test_exact_step_stays_on_icc_circle():
    pose = (0.3, -0.2, 1.0)
    cx, cy, Rr = call(ex.icc, pose, 0.4, 0.9)
    for dt in (0.1, 1.0, 3.0):
        p = call(ex.step_exact, pose, 0.4, 0.9, dt)
        assert np.isclose(np.hypot(p[0] - cx, p[1] - cy), abs(Rr))


def test_euler_step():
    p = call(ex.step_euler, (0.0, 0.0, np.pi / 2), 2.0, 1.0, 0.1)
    assert np.allclose(p, (0.0, 0.2, np.pi / 2 + 0.1))


def test_euler_drifts_and_converges():
    def half_lap(dt):  # Euler against the exact arc after half a lap
        p = np.array([0.0, 0.0, 0.0])
        n = int(round(np.pi / dt))
        for _ in range(n):
            p = call(ex.step_euler, p, 1.0, 1.0, dt)
        q = call(ex.step_exact, (0.0, 0.0, 0.0), 1.0, 1.0, n * dt)
        return np.hypot(p[0] - q[0], p[1] - q[1])
    e1, e2 = half_lap(0.1), half_lap(0.05)
    assert e1 > 0.05 and e2 < 0.6 * e1  # about dt: the error halves with dt (first order)

# ---------------------------------------------------------------- 6. saturation
def test_saturate_keeps_curvature():
    v, om = call(ex.saturate, 1.0, 4.0, R, B, 10.0)
    wl, wr = call(ex.body_to_wheels, v, om, R, B)
    assert max(abs(wl), abs(wr)) == pytest.approx(10.0)
    assert om / v == pytest.approx(4.0)


def test_saturate_leaves_feasible_alone():
    assert call(ex.saturate, 0.2, 0.5, R, B, 10.0) == (0.2, 0.5)


# ---------------------------------------------------------------- 7. constraint
def test_sideways_speed():
    assert call(ex.sideways_speed, 0.0, 1.0, 0.0) == pytest.approx(0.0)
    assert call(ex.sideways_speed, 0.0, 0.0, 1.0) == pytest.approx(1.0)
    assert call(ex.sideways_speed, np.pi / 2, 1.0, 0.0) == pytest.approx(-1.0)


def test_unicycle_never_slides():
    th = 0.7
    for v, om in [(0.3, 0.0), (0.5, 2.0)]:
        xd, yd = v * np.cos(th), v * np.sin(th)
        assert abs(call(ex.sideways_speed, th, xd, yd)) < 1e-12


# ---------------------------------------------------------------- 8. commands
def test_run_commands_square():
    cmds = [(0.5, 0.0, 2.0), (0.0, np.pi / 2, 1.0)] * 4
    P = call(ex.run_commands, (0.0, 0.0, 0.0), cmds, dt=0.03)
    assert np.allclose(P[0], 0) and np.allclose(P[-1][:2], 0, atol=1e-9)
    assert abs(ex.wrap(P[-1][2])) < 1e-9


def test_run_commands_parallel_park_shifts_sideways():
    e = 0.4  # forward, turn, back, turn back: a net shift to the side of about 0.3 e²
    cmds = [(0.3, 0.0, e), (0.0, 1.0, e), (-0.3, 0.0, e), (0.0, -1.0, e)]
    P = call(ex.run_commands, (0.0, 0.0, 0.0), cmds)
    assert abs(P[-1][2]) < 1e-9
    assert np.allclose(P[-1][:2], (0.3 * e * (1 - np.cos(e)), -0.3 * e * np.sin(e)))


# ---------------------------------------------------------------- 9. go to point
def test_go_to_point_basic():
    v, om = call(ex.go_to_point, (0.0, 0.0, 0.0), (1.0, 0.0))
    assert v == pytest.approx(0.5) and om == pytest.approx(0.0)
    v, om = call(ex.go_to_point, (0.0, 0.0, 0.0), (0.0, 1.0))
    assert abs(v) < 1e-12 and om > 0
    v, om = call(ex.go_to_point, (0.0, 0.0, 0.0), (-1.0, -0.01))
    assert v == 0.0 and om < 0


def test_go_to_point_reaches_goal():
    p = np.array([0.0, 0.0, np.pi])
    goal = (2.0, 1.0)
    for _ in range(3000):
        v, om = call(ex.go_to_point, p, goal)
        p = call(ex.step_exact, p, v, om, 0.01)
    assert np.hypot(p[0] - goal[0], p[1] - goal[1]) < 0.02
