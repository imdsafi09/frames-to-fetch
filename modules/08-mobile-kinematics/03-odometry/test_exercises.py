"""Tests for Lesson 8.3. Run:  pytest modules/08-mobile-kinematics/03-odometry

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
    spec = importlib.util.spec_from_file_location(f"lesson_8_3_{name}", HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ex = _load(TARGET)


def call(fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except NotImplementedError:
        pytest.fail(f"{fn.__name__}() is not implemented yet. Open {TARGET}.py and fill it in.", pytrace=False)


N, R, B = 2000, 0.05, 0.30


def wheel_ticks(cmds, r_l, r_r, b, dt=0.01):
    """Exact tick counts (floats) for (v, omega, T) commands on a robot with radii r_l, r_r, track b,
    and the true poses: a reference to test against."""
    tl, tr, poses = [0.0], [0.0], [np.zeros(3)]
    for v, om, T in cmds:
        for _ in range(int(round(T / dt))):
            sl, sr = (v - om * b / 2) * dt, (v + om * b / 2) * dt
            tl.append(tl[-1] + sl / (2 * np.pi * r_l) * N)
            tr.append(tr[-1] + sr / (2 * np.pi * r_r) * N)
            x, y, th = poses[-1]
            a = th + om * dt / 2
            poses.append(np.array([x + v * dt * np.cos(a), y + v * dt * np.sin(a), th + om * dt]))
    return np.array(tl), np.array(tr), np.array(poses)


# ---------------------------------------------------------------- 1-3
def test_ticks_to_distance():
    assert call(ex.ticks_to_distance, 2000, N, R) == pytest.approx(2 * np.pi * R)
    assert np.allclose(call(ex.ticks_to_distance, np.array([0, 500, -1000]), N, R), [0, np.pi * R / 2, -np.pi * R])


def test_wheel_increments():
    assert np.allclose(call(ex.wheel_increments, 0.1, 0.1, B), (0.1, 0.0))
    assert np.allclose(call(ex.wheel_increments, -0.03, 0.03, B), (0.0, 0.2))
    assert np.allclose(call(ex.wheel_increments, 0.1, 0.16, B), (0.13, 0.2))


def test_odometry_update():
    assert np.allclose(call(ex.odometry_update, (1.0, 2.0, np.pi / 2), 0.5, 0.0), (1.0, 2.5, np.pi / 2))
    p = call(ex.odometry_update, (0.0, 0.0, 0.0), 1.0, 0.4)
    assert np.allclose(p, (np.cos(0.2), np.sin(0.2), 0.4))
    p = call(ex.odometry_update, (0.0, 0.0, 3.0), 0.0, 0.5)
    assert abs(p[2] - ex.wrap(3.5)) < 1e-12 and p[2] < 0  # wrapped


# ---------------------------------------------------------------- 4
def test_dead_reckon_matches_truth_with_right_parameters():
    tl, tr, truth = wheel_ticks([(0.3, 0.0, 2.0), (0.2, 1.0, 3.0), (0.3, -0.5, 2.0)], R, R, B)
    P = call(ex.dead_reckon, (0.0, 0.0, 0.0), np.round(tl).astype(int), np.round(tr).astype(int), N, R, R, B)
    assert P.shape == truth.shape and np.allclose(P[0], 0)
    assert np.hypot(*(P[-1, :2] - truth[-1, :2])) < 2e-3  # only the tick rounding is left


def test_dead_reckon_unequal_radii():
    tl, tr, truth = wheel_ticks([(0.3, 0.0, 3.0)], 0.0495, 0.0505, B)
    P = call(ex.dead_reckon, (0.0, 0.0, 0.0), tl, tr, N, 0.0495, 0.0505, B)
    assert np.allclose(P[-1], truth[-1], atol=1e-9)
    wrong = call(ex.dead_reckon, (0.0, 0.0, 0.0), tl, tr, N, R, R, B)
    assert wrong[-1][2] < -0.05  # assuming equal radii, the odometry thinks it curved right


# ---------------------------------------------------------------- 5
def test_calibrate_recovers_parameters():
    r_l, r_r, b = 0.0497, 0.0503, 0.308
    # a nearly straight run that curves slightly, as an uncalibrated robot does
    tl2, tr2, tr_pose = wheel_ticks([(0.3, 0.02, 10.0)], r_l, r_r, b)
    D, dth = np.hypot(*tr_pose[-1, :2]), tr_pose[-1, 2]
    sl, sr, sp = wheel_ticks([(0.0, np.pi / 2, 8.0)], r_l, r_r, b)  # exactly two turns
    est = call(ex.calibrate, (tl2[-1], tr2[-1]), (sl[-1], sr[-1]), D, dth, 2, N)
    assert np.allclose(est, (r_l, r_r, b), rtol=1e-4)


def test_calibrate_straight_run():
    est = call(ex.calibrate, (20000, 20000), (-6000, 6000), 20 * np.pi * R, 0.0, 1, N)
    assert np.allclose(est, (R, R, 6000 * 2 * np.pi * R / N * 2 / (2 * np.pi)))


# ---------------------------------------------------------------- 6-8
def test_propagate_cov_jacobian():
    pose, P0 = np.array([0.3, -0.2, 0.7]), np.zeros((3, 3))
    new, P = call(ex.propagate_cov, pose, P0, 0.05, 0.08, B, 1e-4)
    assert np.allclose(new, call(ex.odometry_update, pose, 0.065, 0.1))
    # compare with a numerical Jacobian of the update with respect to the wheel distances
    def f(sl, sr):
        return call(ex.odometry_update, pose, (sl + sr) / 2, (sr - sl) / B)
    eps = 1e-7
    J = np.c_[(f(0.05 + eps, 0.08) - f(0.05 - eps, 0.08)) / (2 * eps), (f(0.05, 0.08 + eps) - f(0.05, 0.08 - eps)) / (2 * eps)]
    assert np.allclose(P, J @ np.diag([1e-4 * 0.05, 1e-4 * 0.08]) @ J.T, rtol=1e-5, atol=1e-14)


def test_propagate_cov_heading_error_spreads_sideways():
    pose, P = np.zeros(3), np.diag([0.0, 0.0, 0.01**2])
    pose, P = call(ex.propagate_cov, pose, P, 1.0, 1.0, B, 0.0)
    assert P[1, 1] == pytest.approx(0.01**2) and P[0, 0] == pytest.approx(0.0, abs=1e-15)


def test_error_ellipse():
    a, b, ang = call(ex.error_ellipse, np.diag([4.0, 1.0, 9.0]))
    assert np.allclose((a, b), (4.0, 2.0)) and abs(ang) < 1e-12
    a, b, ang = call(ex.error_ellipse, np.array([[1.0, 0.9, 0], [0.9, 1.0, 0], [0, 0, 1]]), n_sigma=1)
    assert np.allclose((a, b, ang), (np.sqrt(1.9), np.sqrt(0.1), np.pi / 4))
    assert -np.pi / 2 < call(ex.error_ellipse, np.array([[1.0, -0.5], [-0.5, 2.0]]))[2] <= np.pi / 2


def test_monte_carlo_agrees_with_covariance():
    n_steps, k = 50, 4e-5
    sl = np.full(n_steps, 0.04)
    sr = np.full(n_steps, 0.05)
    X = call(ex.mc_endpoints, (0, 0, 0), sl, sr, B, k, 4000, seed=1)
    assert X.shape == (4000, 3)
    pose, P = np.zeros(3), np.zeros((3, 3))
    for a, c in zip(sl, sr):
        pose, P = call(ex.propagate_cov, pose, P, a, c, B, k)
    assert np.allclose(X.mean(axis=0), pose, atol=3e-3)
    C = np.cov(X.T)
    assert np.allclose(np.sqrt(np.diag(C)), np.sqrt(np.diag(P)), rtol=0.08)


def test_monte_carlo_reproducible():
    a = call(ex.mc_endpoints, (0, 0, 0), [0.1] * 5, [0.1] * 5, B, 1e-4, 10, seed=3)
    b = call(ex.mc_endpoints, (0, 0, 0), [0.1] * 5, [0.1] * 5, B, 1e-4, 10, seed=3)
    assert np.array_equal(a, b) and np.std(a[:, 1]) > 0


# ---------------------------------------------------------------- 9
def test_gyrodometry_uses_gyro_only_when_wheels_disagree():
    p = call(ex.gyrodometry_step, (0, 0, 0), 0.1, 0.1, B, 0.001, 0.01)
    assert np.allclose(p, (0.1, 0, 0))  # small disagreement: trust the wheels
    p = call(ex.gyrodometry_step, (0, 0, 0), 0.1, 0.16, B, 0.0, 0.01)
    assert np.allclose(p, (0.13, 0, 0))  # wheel slip: the gyro says no turn
