"""Tests for Lesson 6.4. Run:  pytest modules/06-control/04-task-space-impedance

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
    spec = importlib.util.spec_from_file_location(f"lesson_6_4_{name}", HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ex = _load(TARGET)


def call(fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except NotImplementedError:
        pytest.fail(f"{fn.__name__}() is not implemented yet. Open {TARGET}.py and fill it in.", pytrace=False)


ARM = dict(L=[0.4, 0.3], m=[3.0, 2.0], lc=[0.18, 0.14], Ic=[0.05, 0.02])
X_HOME = np.array([0.45, 0.0])
Q_HOME = ex.ik(X_HOME, ARM)


def hand_accel(q, qd, tau, f_ext=np.zeros(2)):
    """ẍ from the true dynamics with a force on the hand (independent of the exercises)."""
    M, J = ex.mass_matrix(q, ARM), ex.jacobian(q, ARM)
    qdd = np.linalg.solve(M, tau + J.T @ f_ext - ex.coriolis(q, qd, ARM) @ qd - ex.gravity(q, ARM))
    h = 1e-6  # J̇ q̇ by finite differences, along the motion
    Jdqd = (ex.jacobian(q + h * qd, ARM) - ex.jacobian(q - h * qd, ARM)) / (2 * h) @ qd
    return J @ qdd + Jdqd


# ------------------------------------------------------------------ 1. jdot_qdot
def test_jdot_qdot_matches_finite_differences():
    rng = np.random.default_rng(1)
    for _ in range(5):
        q, qd = rng.normal(size=2), rng.normal(size=2)
        h = 1e-6
        want = (ex.jacobian(q + h * qd, ARM) - ex.jacobian(q - h * qd, ARM)) / (2 * h) @ qd
        assert np.allclose(call(ex.jdot_qdot, q, qd, ARM), want, atol=1e-6)


def test_jdot_qdot_is_centripetal():
    assert np.allclose(call(ex.jdot_qdot, [0.3, 0.5], [0, 0], ARM), 0)
    # the stretched arm spinning at 2 rad/s about the shoulder: (L1 + L2) ω² towards the base
    assert np.allclose(call(ex.jdot_qdot, [0.0, 0.0], [2.0, 0.0], ARM), [-0.7 * 4, 0.0])


# ------------------------------------------------------------------ 2. jt_control
def test_jt_holds_on_target():
    assert np.allclose(call(ex.jt_control, Q_HOME, [0, 0], X_HOME, 300.0, 30.0, ARM), ex.gravity(Q_HOME, ARM))


def test_jt_is_a_hand_spring():
    q, qd, xd = np.array([0.2, 1.2]), np.array([0.5, -0.3]), np.array([0.3, 0.3])
    J = ex.jacobian(q, ARM)
    K, D = np.diag([200.0, 400.0]), np.diag([20.0, 10.0])
    f = K @ (xd - ex.fk(q, ARM)) - D @ (J @ qd)
    assert np.allclose(call(ex.jt_control, q, qd, xd, K, D, ARM), J.T @ f + ex.gravity(q, ARM))


def test_jt_reaches_the_target():
    xb = np.array([0.45, 0.2])
    ctl = lambda t, q, qd, f: ex.jt_control(q, qd, xb, 300.0, 30.0, ARM)
    _, Q, _, _, _ = call(ex.simulate_task, ctl, ex.ik([0.3, -0.25], ARM), [0, 0], 2.5, 0.001, ARM)
    assert np.linalg.norm(ex.fk(Q[-1], ARM) - xb) < 1e-4


# ------------------------------------------------------------------ 3. task_space_mass
def test_lambda_is_the_inverse_of_J_Minv_JT():
    q = ex.ik([0.5, 0.1], ARM)
    Lam = call(ex.task_space_mass, q, ARM)
    J, M = ex.jacobian(q, ARM), ex.mass_matrix(q, ARM)
    assert np.allclose(Lam, Lam.T) and np.all(np.linalg.eigvalsh(Lam) > 0)
    assert np.allclose(J @ np.linalg.solve(M, J.T) @ Lam, np.eye(2))


def test_lambda_values_and_singularity():
    w = np.linalg.eigvalsh(call(ex.task_space_mass, ex.ik([0.5, 0.0], ARM), ARM))
    assert np.allclose(w, [0.6578, 2.92], atol=1e-3)
    w_near = np.linalg.eigvalsh(call(ex.task_space_mass, ex.ik([0.69, 0.0], ARM), ARM))
    assert w_near[1] > 15  # almost stretched: very heavy along the arm


# ------------------------------------------------------------------ 4. operational_space_torque
def test_os_produces_the_chosen_hand_acceleration():
    rng = np.random.default_rng(4)
    for _ in range(5):
        q = ex.ik([rng.uniform(0.25, 0.6), rng.uniform(-0.3, 0.3)], ARM)
        qd, xr, xdr, xddr = rng.normal(size=2), rng.normal(size=2) * 0.1 + 0.4, rng.normal(size=2), rng.normal(size=2)
        tau = call(ex.operational_space_torque, q, qd, xr, xdr, xddr, 100.0, 20.0, ARM)
        J = ex.jacobian(q, ARM)
        a = xddr + 20.0 * (xdr - J @ qd) + 100.0 * (xr - ex.fk(q, ARM))
        assert np.allclose(hand_accel(q, qd, tau), a, atol=1e-5)


def test_os_moves_the_hand_in_a_straight_line():
    xa, xb = np.array([0.30, -0.25]), np.array([0.45, 0.20])
    ctl = lambda t, q, qd, f: ex.operational_space_torque(q, qd, xb, [0, 0], [0, 0], 100.0, 20.0, ARM)
    _, Q, _, _, _ = call(ex.simulate_task, ctl, ex.ik(xa, ARM), [0, 0], 1.5, 0.001, ARM)
    P = np.array([ex.fk(q, ARM) for q in Q])
    d = (xb - xa) / np.linalg.norm(xb - xa)
    assert np.abs((P - xa) @ np.array([-d[1], d[0]])).max() < 1e-3
    assert np.linalg.norm(P[-1] - xb) < 1e-4


def test_os_error_is_critically_damped_in_task_space():
    x_goal = X_HOME + np.array([0.0, 0.05])
    ctl = lambda t, q, qd, f: ex.operational_space_torque(q, qd, x_goal, [0, 0], [0, 0], 100.0, 20.0, ARM)
    t, Q, _, _, _ = call(ex.simulate_task, ctl, Q_HOME, [0, 0], 1.0, 0.001, ARM)
    ey = x_goal[1] - np.array([ex.fk(q, ARM)[1] for q in Q])
    assert np.allclose(ey, 0.05 * (1 + 10 * t) * np.exp(-10 * t), atol=2e-4)

# ------------------------------------------------------------------ 5. wall_force
def test_wall_force():
    wall = (0.5, 5000.0, 20.0)
    assert np.allclose(call(ex.wall_force, [0.49, 0.0], [1.0, 0.0], wall), 0)
    assert np.allclose(call(ex.wall_force, [0.502, 0.1], [0.0, 0.3], wall), [-10.0, 0.0])
    assert np.allclose(call(ex.wall_force, [0.502, 0.0], [0.1, 0.0], wall), [-12.0, 0.0])
    assert np.allclose(call(ex.wall_force, [0.501, 0.0], [-1.0, 0.0], wall), 0)  # leaving fast: it can't pull
    assert np.allclose(call(ex.wall_force, [0.6, 0.0], [0.0, 0.0], None), 0)


# ------------------------------------------------------------------ 6. contact_equilibrium
def test_contact_equilibrium_values():
    f, pen = call(ex.contact_equilibrium, 300.0, 5000.0, 0.05)
    assert np.isclose(f, 300 * 5000 / 5300 * 0.05) and np.isclose(pen, f / 5000)
    assert call(ex.contact_equilibrium, 300.0, 5000.0, -0.01) == (0.0, 0.0)
    f_rigid, _ = call(ex.contact_equilibrium, 300.0, 1e12, 0.05)
    assert np.isclose(f_rigid, 15.0, rtol=1e-6)


def test_contact_equilibrium_matches_simulation():
    wall, K = (0.5, 5000.0, 20.0), 300.0
    x0, xs = np.array([0.40, 0.0]), np.array([0.55, 0.0])
    ctl = lambda t, q, qd, f: ex.jt_control(q, qd, x0 + min(t, 1.0) * (xs - x0), K, 2 * np.sqrt(K), ARM)
    _, Q, _, _, F = call(ex.simulate_task, ctl, ex.ik(x0, ARM), [0, 0], 3.0, 0.001, ARM, wall=wall)
    f, pen = call(ex.contact_equilibrium, K, 5000.0, 0.05)
    assert np.isclose(-F[-1, 0], f, rtol=1e-3)
    assert np.isclose(ex.fk(Q[-1], ARM)[0] - 0.5, pen, rtol=1e-3)


# ------------------------------------------------------------------ 7. impedance_torque
def test_impedance_produces_the_target_dynamics():
    rng = np.random.default_rng(7)
    for _ in range(5):
        q = ex.ik([rng.uniform(0.3, 0.6), rng.uniform(-0.2, 0.2)], ARM)
        qd, f = rng.normal(size=2), rng.normal(size=2) * 5
        tau = call(ex.impedance_torque, q, qd, X_HOME, 1.5, 20.0, 100.0, f, ARM)
        x, xd = ex.fk(q, ARM), ex.jacobian(q, ARM) @ qd
        want = (f - 20.0 * xd - 100.0 * (x - X_HOME)) / 1.5
        assert np.allclose(hand_accel(q, qd, tau, f), want, atol=1e-5)


def test_impedance_feels_like_a_mass_spring_damper():
    push = lambda t: np.array([5.0, 0.0]) if t >= 0.2 else np.zeros(2)
    ctl = lambda t, q, qd, f: ex.impedance_torque(q, qd, X_HOME, 1.0, 20.0, 100.0, f, ARM)
    t, Q, _, _, _ = call(ex.simulate_task, ctl, Q_HOME, [0, 0], 1.5, 0.001, ARM, f_push=push)
    P = np.array([ex.fk(q, ARM) for q in Q])
    tt = np.clip(t - 0.2, 0, None)
    want = 0.05 * (1 - (1 + 10 * tt) * np.exp(-10 * tt))  # 5 N on 100 N/m, ωn = 10, ζ = 1
    assert np.abs(P[:, 0] - X_HOME[0] - want).max() < 5e-4
    assert np.abs(P[:, 1]).max() < 5e-4


# ------------------------------------------------------------------ 8. admittance_step
def test_admittance_step_values():
    xc, v = call(ex.admittance_step, (np.array([0.4, 0.0]), np.array([0.1, 0.0])), [3.0, 1.0], 0.01, 2.0, 10.0, 0.0, [0.4, 0.0])
    v_want = np.array([0.1, 0.0]) + 0.01 * (np.array([3.0, 1.0]) - 10.0 * np.array([0.1, 0.0])) / 2.0
    assert np.allclose(v, v_want) and np.allclose(xc, np.array([0.4, 0.0]) + 0.01 * v_want)


def test_admittance_settles_and_coasts():
    st = (np.array([0.4, 0.0]), np.zeros(2))
    for _ in range(20000):
        st = call(ex.admittance_step, st, [4.0, -2.0], 0.001, 1.0, 20.0, 100.0, [0.4, 0.0])
    assert np.allclose(st[0], [0.44, -0.02], atol=1e-6)  # x0 + F / Ka
    st = (np.zeros(2), np.zeros(2))
    for k in range(10000):
        st = call(ex.admittance_step, st, [5.0, 0.0] if k < 500 else [0.0, 0.0], 0.001, 2.0, 20.0, 0.0, [0.0, 0.0])
    assert np.allclose(st[0], [5.0 * 0.5 / 20.0, 0.0], atol=2e-4)  # impulse / damping


# ------------------------------------------------------------------ 9. simulate_task
def test_simulate_shapes():
    ctl = lambda t, q, qd, f: ex.gravity(q, ARM)
    t, Q, QD, TAU, F = call(ex.simulate_task, ctl, Q_HOME, [0, 0], 0.1, 0.01, ARM)
    assert t.shape == (11,) and Q.shape == QD.shape == TAU.shape == F.shape == (11, 2)
    assert np.allclose(Q, Q_HOME, atol=1e-9) and np.allclose(F, 0)


def test_simulate_records_the_push_and_the_arm_yields():
    push = lambda t: np.array([0.0, -3.0])
    ctl = lambda t, q, qd, f: ex.gravity(q, ARM)  # holds itself up, but nothing resists the push
    t, Q, _, _, F = call(ex.simulate_task, ctl, Q_HOME, [0, 0], 0.2, 0.001, ARM, f_push=push)
    assert np.allclose(F, [0.0, -3.0])
    assert ex.fk(Q[-1], ARM)[1] < -0.01


def test_simulate_wall_stops_the_hand():
    x0 = np.array([0.45, 0.0])
    ctl = lambda t, q, qd, f: ex.jt_control(q, qd, [0.6, 0.0], 200.0, 30.0, ARM)
    _, Q, _, _, F = call(ex.simulate_task, ctl, ex.ik(x0, ARM), [0, 0], 2.0, 0.001, ARM, wall=(0.5, 5000.0, 20.0))
    P = np.array([ex.fk(q, ARM) for q in Q])
    assert P[:, 0].max() < 0.51 and F[-1, 0] < -10
    assert np.isclose(-F[-1, 0], 200 * 5000 / 5200 * 0.1, rtol=1e-3)


def test_admittance_guides_the_arm_like_a_damped_mass():
    st = [X_HOME.copy(), np.zeros(2)]

    def ctl(t, q, qd, f):
        st[0], st[1] = ex.admittance_step(st, f, 0.001, 2.0, 20.0, 0.0, X_HOME)
        return ex.operational_space_torque(q, qd, st[0], st[1], [0, 0], 900.0, 60.0, ARM)

    push = lambda t: np.array([5.0, 0.0]) if 0.2 <= t < 0.7 else np.zeros(2)
    _, Q, _, _, _ = call(ex.simulate_task, ctl, Q_HOME, [0, 0], 3.0, 0.001, ARM, f_push=push)
    assert np.isclose(ex.fk(Q[-1], ARM)[0] - X_HOME[0], 5.0 * 0.5 / 20.0, atol=2e-3)
