"""Tests for Lesson 8.2. Run:  pytest modules/08-mobile-kinematics/02-car-like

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
    spec = importlib.util.spec_from_file_location(f"lesson_8_2_{name}", HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ex = _load(TARGET)


def call(fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except NotImplementedError:
        pytest.fail(f"{fn.__name__}() is not implemented yet. Open {TARGET}.py and fill it in.", pytrace=False)


L, W = 2.7, 1.6
DMAX = np.radians(35)


def follow(start, word, segs, rho, n=400):
    """An independent integration of a Dubins path (fine exact-arc steps), for checking endpoints."""
    p = np.asarray(start, float)
    for ch, s in zip(word, segs):
        om = {"L": 1 / rho, "R": -1 / rho, "S": 0.0}[ch]
        for _ in range(n):
            p = ex.arc_step(p, 1.0, om, s * rho / n)
    return p


def close_pose(p, q, tol=1e-6):
    return np.hypot(p[0] - q[0], p[1] - q[1]) < tol and abs(ex.wrap(p[2] - q[2])) < tol


# ---------------------------------------------------------------- 1. turning radius
def test_turning_radius():
    assert call(ex.turning_radius, np.arctan(0.5), 2.0) == pytest.approx(4.0)
    assert call(ex.turning_radius, -np.arctan(0.5), 2.0) == pytest.approx(-4.0)
    assert np.isinf(call(ex.turning_radius, 0.0, 2.0))
    assert call(ex.turning_radius, DMAX, L) == pytest.approx(3.856, abs=1e-3)


# ---------------------------------------------------------------- 2. Ackermann
def test_ackermann_straight_and_inner_wheel():
    assert np.allclose(call(ex.ackermann_angles, 0.0, L, W), (0.0, 0.0))
    dl, dr = call(ex.ackermann_angles, np.radians(20), L, W)
    assert dl > np.radians(20) > dr > 0  # turning left: the left (inner) wheel steers more
    dl2, dr2 = call(ex.ackermann_angles, -np.radians(20), L, W)
    assert np.allclose((dl2, dr2), (-dr, -dl))


def test_ackermann_wheels_share_one_centre():
    for deg in (5, 15, 30, -25):
        d = np.radians(deg)
        Rr = L / np.tan(d)
        dl, dr = call(ex.ackermann_angles, d, L, W)
        # each wheel at (L, ±w/2) must roll perpendicular to the line from the centre (0, R) to it
        for ang, side in ((dl, W / 2), (dr, -W / 2)):
            assert abs(L * np.cos(ang) + (side - Rr) * np.sin(ang)) < 1e-9


# ---------------------------------------------------------------- 3. bicycle step
def test_bicycle_step_straight_and_quarter_circle():
    assert np.allclose(call(ex.bicycle_step, (1.0, 2.0, 0.0), 3.0, 0.0, L, 2.0), (7.0, 2.0, 0.0))
    d = np.arctan(0.5)  # R = 2 L
    Rr = 2 * L
    p = call(ex.bicycle_step, (0.0, 0.0, 0.0), 1.0, d, L, Rr * np.pi / 2)
    assert np.allclose(p, (Rr, Rr, np.pi / 2))


def test_bicycle_step_reversing_turns_the_other_way():
    p = call(ex.bicycle_step, (0.0, 0.0, 0.0), -1.0, np.radians(30), L, 1.0)
    assert p[0] < 0 and p[2] < 0  # backing up with left lock: the nose swings right


# ---------------------------------------------------------------- 4. CG model
def test_cg_rates_straight():
    assert np.allclose(call(ex.cg_rates, (0, 0, 0.4), 2.0, 0.0, 1.2, L), (2 * np.cos(0.4), 2 * np.sin(0.4), 0.0))


def test_cg_model_matches_rear_axle_model():
    th, v_r, d, lr = 0.3, 2.0, np.radians(25), 1.2
    om = v_r * np.tan(d) / L
    vel = v_r * np.array([np.cos(th), np.sin(th)]) + lr * om * np.array([-np.sin(th), np.cos(th)])
    v_cg = np.hypot(*vel)  # the CG moves faster than the rear axle midpoint
    xd, yd, thd = call(ex.cg_rates, (0, 0, th), v_cg, d, lr, L)
    assert np.allclose((xd, yd), vel) and thd == pytest.approx(om)


# ---------------------------------------------------------------- 5. steering at speed
def test_max_steer():
    assert call(ex.max_steer, 0.0, L, DMAX, 4.0) == DMAX
    assert call(ex.max_steer, 1.0, L, DMAX, 4.0) == DMAX
    d = call(ex.max_steer, 10.0, L, DMAX, 4.0)
    assert d == pytest.approx(np.arctan(L * 4 / 100))
    assert 10.0**2 * np.tan(d) / L == pytest.approx(4.0)


# ---------------------------------------------------------------- 6. rate-limited driving
def test_run_bicycle_shapes_and_rate_limit():
    P, D = call(ex.run_bicycle, (0, 0, 0), [(2.0, 0.5, 1.0), (2.0, -0.5, 1.0)], L, DMAX, 0.4, dt=0.01)
    assert P.shape == (201, 3) and D.shape == (201,)
    assert np.all(np.abs(np.diff(D)) <= 0.4 * 0.01 + 1e-12)
    assert np.max(D) == pytest.approx(0.4) and np.max(np.abs(D)) <= DMAX + 1e-12


def test_run_bicycle_fast_steering_is_plain_arc():
    P, D = call(ex.run_bicycle, (0, 0, 0), [(1.0, 0.3, 2.0)], L, DMAX, 1e6, dt=0.01)
    assert np.allclose(P[-1], ex.arc_step((0, 0, 0), 1.0, np.tan(0.3) / L, 2.0))
    Ps, _ = call(ex.run_bicycle, (0, 0, 0), [(1.0, 0.3, 2.0)], L, DMAX, 0.2, dt=0.01)
    assert Ps[-1][2] < P[-1][2]  # a slow steering wheel turns less in the same time


# ---------------------------------------------------------------- 7-9. Dubins
CASES = [((0, 0, 0), (6, 3, np.pi / 2)), ((0, 0, 0), (1, 1, np.pi)), ((1, -2, 2.0), (-3, 1, -1.0)),
         ((0, 0, 0), (2, 0, 0.1)), ((0, 0, 0), (-4, 0, 0))]


def test_dubins_candidates_reach_the_goal():
    for st, g in CASES:
        c = call(ex.dubins_candidates, st, g, 1.5)
        assert len(c) >= 2
        for word, segs in c.items():
            assert word in ("LSL", "RSR", "LSR", "RSL", "RLR", "LRL")
            assert segs[0] >= 0 and segs[1] >= 0 and segs[2] >= 0
            assert close_pose(follow(st, word, segs, 1.5), g), word


def test_dubins_candidates_straight_ahead_and_far():
    c = call(ex.dubins_candidates, (0, 0, 0), (10, 0, 0), 2.0)
    assert np.allclose(c["LSL"], (0, 5, 0)) and np.allclose(c["RSR"], (0, 5, 0))
    assert "RLR" not in c and "LRL" not in c  # three turns only help when start and goal are close


def test_dubins_shortest():
    for st, g in CASES:
        length, word, segs = call(ex.dubins_shortest, st, g, 1.5)
        c = call(ex.dubins_candidates, st, g, 1.5)
        assert length == pytest.approx(1.5 * min(sum(v) for v in c.values()))
        assert length >= np.hypot(g[0] - st[0], g[1] - st[1]) - 1e-9
    length, word, segs = call(ex.dubins_shortest, (0, 0, 0), (0, 4, np.pi), 2.0)
    assert length == pytest.approx(2 * np.pi) and word[0] == "L"  # half a circle to the left


def test_dubins_sample():
    st, g = (0.5, 0.2, 0.3), (4.0, -3.0, -2.5)
    length, word, segs = call(ex.dubins_shortest, st, g, 1.2)
    P = call(ex.dubins_sample, st, word, segs, 1.2, step=0.1)
    assert np.allclose(P[0], st) and close_pose(P[-1], g, 1e-9)
    gaps = np.hypot(*np.diff(P[:, :2], axis=0).T)
    assert gaps.max() <= 0.1 + 1e-9 and np.sum(gaps) == pytest.approx(length, rel=1e-3)
