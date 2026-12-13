"""Tests for Lesson 6.3. Run:  pytest modules/06-control/03-joint-space-control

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
    spec = importlib.util.spec_from_file_location(f"lesson_6_3_{name}", HERE / f"{name}.py")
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
Q_HANG = np.array([-np.pi / 2, 0.0])
Q_GOAL = np.array([0.0, np.pi / 2])
KP = np.array([60.0, 15.0])
KD = np.array([8.0, 1.5])


# ------------------------------------------------------------------ 1. pd_torque
def test_pd_torque_values():
    tau = call(ex.pd_torque, [0.1, -0.2], [0.5, 1.0], [0.3, 0.0], KP, KD)
    assert np.allclose(tau, [60 * 0.2 - 8 * 0.5, 15 * 0.2 - 1.5 * 1.0])


def test_pd_torque_scalar_gains_and_zero_at_rest_on_target():
    assert np.allclose(call(ex.pd_torque, [0.4, 0.7], [0, 0], [0.4, 0.7], 50.0, 5.0), 0)
    assert np.allclose(call(ex.pd_torque, [0.0, 0.0], [0, 0], [0.1, 0.2], 10.0, 1.0), [1.0, 2.0])


# ------------------------------------------------------------------ 2. pd_droop
def test_droop_is_an_equilibrium():
    qs = call(ex.pd_droop, Q_GOAL, KP, ARM)
    assert np.allclose(KP * (Q_GOAL - qs), ex.gravity(qs, ARM), atol=1e-9)


def test_droop_values():
    qs = call(ex.pd_droop, Q_GOAL, KP, ARM)
    assert np.allclose(np.degrees(Q_GOAL - qs), [12.948, 2.858], atol=2e-3)


def test_stiffer_gains_droop_less():
    e = [np.abs(Q_GOAL - call(ex.pd_droop, Q_GOAL, k * KP, ARM)) for k in (0.5, 1, 2.5)]
    assert np.all(e[0] > e[1]) and np.all(e[1] > e[2])


# ------------------------------------------------------------------ 3. pd_gravity_torque
def test_pd_gravity_holds_the_arm_on_target():
    assert np.allclose(call(ex.pd_gravity_torque, Q_GOAL, [0, 0], Q_GOAL, KP, KD, ARM), ex.gravity(Q_GOAL, ARM))


def test_pd_gravity_is_pd_plus_gravity():
    q, qd, qdes = np.array([0.3, -0.4]), np.array([1.0, -2.0]), np.array([0.1, 0.5])
    want = KP * (qdes - q) - KD * qd + ex.gravity(q, ARM)
    assert np.allclose(call(ex.pd_gravity_torque, q, qd, qdes, KP, KD, ARM), want)


# ------------------------------------------------------------------ 4. lyapunov_V
def test_V_value_and_minimum():
    q, qd = np.array([0.2, 0.9]), np.array([0.5, -1.0])
    e = Q_GOAL - q
    want = 0.5 * qd @ ex.mass_matrix(q, ARM) @ qd + 0.5 * (KP[0] * e[0] ** 2 + KP[1] * e[1] ** 2)
    assert np.isclose(call(ex.lyapunov_V, q, qd, Q_GOAL, KP, ARM), want)
    assert np.isclose(call(ex.lyapunov_V, Q_GOAL, [0, 0], Q_GOAL, KP, ARM), 0)


def test_V_never_rises_under_pd_gravity():
    ctl = lambda t, q, qd: ex.pd_gravity_torque(q, qd, Q_GOAL, KP, KD, ARM)
    t, Q, QD, _ = call(ex.simulate_control, ctl, Q_HANG, [0, 0], 2.0, 0.001, ARM)
    V = np.array([call(ex.lyapunov_V, Q[i], QD[i], Q_GOAL, KP, ARM) for i in range(len(t))])
    assert np.all(np.diff(V) < 1e-6)
    assert V[-1] < 1e-3 * V[0]


# ------------------------------------------------------------------ 5. ct_gains
def test_ct_gains():
    assert np.allclose(call(ex.ct_gains, 10.0, 1.0), (100.0, 20.0))
    kp, kd = call(ex.ct_gains, 4.0, 0.5)
    assert np.isclose(kp, 16.0) and np.isclose(kd, 4.0)


# ------------------------------------------------------------------ 6. computed_torque
def test_ct_holds_at_rest_with_gravity_only():
    q = np.array([0.4, 1.1])
    assert np.allclose(call(ex.computed_torque, q, [0, 0], q, [0, 0], [0, 0], 100.0, 20.0, ARM), ex.gravity(q, ARM))


def test_ct_makes_the_arm_follow_v():
    rng = np.random.default_rng(3)
    for _ in range(5):
        q, qd, qr, qdr, qddr = rng.normal(size=(5, 2))
        tau = call(ex.computed_torque, q, qd, qr, qdr, qddr, 25.0, 7.0, ARM)
        v = qddr + 7.0 * (qdr - qd) + 25.0 * (qr - q)
        assert np.allclose(ex.forward_dynamics(q, qd, tau, ARM), v, atol=1e-9)


def test_ct_error_is_the_same_in_every_configuration():
    kp, kd = 100.0, 20.0
    errs = []
    for qc in (np.array([0.0, 0.0]), np.array([0.0, 2.6]), np.array([-1.0, 1.0])):
        ctl = lambda t, q, qd, qc=qc: ex.computed_torque(q, qd, qc, [0, 0], [0, 0], kp, kd, ARM)
        t, Q, _, _ = call(ex.simulate_control, ctl, qc - np.radians([10, -5]), [0, 0], 1.0, 0.001, ARM)
        errs.append(qc - Q)
    assert np.allclose(errs[0], errs[1], atol=2e-4) and np.allclose(errs[0], errs[2], atol=2e-4)  # 0.01°, digital hold aside
    # and it follows e(t) = e0 (1 + ωn t) e^(−ωn t), critically damped with ωn = 10
    t = np.arange(len(errs[0])) * 0.001
    assert np.allclose(errs[0][:, 0], np.radians(10) * (1 + 10 * t) * np.exp(-10 * t), atol=1e-3)


# ------------------------------------------------------------------ 7. feedforward_torque
def test_ff_on_the_reference_is_inverse_dynamics():
    qr, qdr, qddr = np.array([0.3, 0.8]), np.array([1.0, -0.5]), np.array([2.0, 3.0])
    want = ex.mass_matrix(qr, ARM) @ qddr + ex.coriolis(qr, qdr, ARM) @ qdr + ex.gravity(qr, ARM)
    assert np.allclose(call(ex.feedforward_torque, qr, qdr, qr, qdr, qddr, KP, KD, ARM), want)


def test_ff_tracks_a_one_second_move():
    ref = lambda t: ex.quintic_ref(Q_HANG, Q_GOAL, 1.0, t)
    ctl = lambda t, q, qd: ex.feedforward_torque(q, qd, *ref(t), KP, KD, ARM)
    t, Q, _, _ = call(ex.simulate_control, ctl, Q_HANG, [0, 0], 1.5, 0.001, ARM)
    E = np.array([ref(ti)[0] for ti in t]) - Q
    assert np.degrees(np.abs(E).max()) < 0.1


def test_pd_gravity_lags_the_same_move():
    ref = lambda t: ex.quintic_ref(Q_HANG, Q_GOAL, 1.0, t)
    ctl = lambda t, q, qd: ex.pd_gravity_torque(q, qd, ref(t)[0], KP, KD, ARM)
    t, Q, _, _ = call(ex.simulate_control, ctl, Q_HANG, [0, 0], 1.5, 0.001, ARM)
    E = np.array([ref(ti)[0] for ti in t]) - Q
    assert np.degrees(np.abs(E).max()) > 15


# ------------------------------------------------------------------ 8. add_payload
def test_no_payload_changes_nothing():
    a = call(ex.add_payload, ARM, 0.0)
    for k in ("L", "m", "lc", "Ic"):
        assert np.allclose(a[k], ARM[k])


def test_payload_mass_moment_and_inertia():
    mp = 1.5
    a = call(ex.add_payload, ARM, mp)
    assert np.isclose(a["m"][1], 3.5)
    assert np.isclose(a["m"][1] * a["lc"][1], 2.0 * 0.14 + mp * 0.3)  # first moment about joint 2
    I_j2 = lambda arm: arm["Ic"][1] + arm["m"][1] * arm["lc"][1] ** 2  # inertia about joint 2
    assert np.isclose(I_j2(a), I_j2(ARM) + mp * 0.3**2)
    assert np.allclose(a["m"][0], ARM["m"][0]) and np.allclose(a["L"], ARM["L"])


def test_payload_adds_its_weight_at_the_tip():
    q = np.array([0.0, 0.0])  # stretched out horizontally
    dg = ex.gravity(q, call(ex.add_payload, ARM, 1.0)) - ex.gravity(q, ARM)
    assert np.allclose(dg, [9.81 * 0.7, 9.81 * 0.3])


# ------------------------------------------------------------------ 9. simulate_control
def test_simulate_shapes_and_start():
    t, Q, QD, TAU = call(ex.simulate_control, lambda t, q, qd: np.zeros(2), Q_HANG, [0, 0], 0.1, 0.01, ARM)
    assert t.shape == (11,) and Q.shape == QD.shape == TAU.shape == (11, 2)
    assert np.allclose(Q[0], Q_HANG) and np.isclose(t[-1], 0.1)


def test_hanging_at_rest_stays_put():
    _, Q, QD, _ = call(ex.simulate_control, lambda t, q, qd: np.zeros(2), Q_HANG, [0, 0], 1.0, 0.001, ARM)
    assert np.allclose(Q, Q_HANG, atol=1e-9) and np.allclose(QD, 0, atol=1e-9)


def test_torque_is_clipped():
    ctl = lambda t, q, qd: ex.pd_gravity_torque(q, qd, Q_GOAL, KP, KD, ARM)
    _, _, _, TAU = call(ex.simulate_control, ctl, Q_HANG, [0, 0], 0.5, 0.001, ARM, tau_max=10.0)
    assert np.abs(TAU).max() <= 10.0 + 1e-12 and np.isclose(np.abs(TAU).max(), 10.0)


def test_simulate_matches_a_falling_double_pendulum_energy():
    # no torque: the arm swings freely and RK4 at 1 ms keeps its energy to well under 0.1 %
    def energy(q, qd):
        L, m, lc = ARM["L"], ARM["m"], ARM["lc"]
        y = m[0] * lc[0] * np.sin(q[0]) + m[1] * (L[0] * np.sin(q[0]) + lc[1] * np.sin(q[0] + q[1]))
        return 0.5 * qd @ ex.mass_matrix(q, ARM) @ qd + 9.81 * y
    _, Q, QD, _ = call(ex.simulate_control, lambda t, q, qd: np.zeros(2), [0.0, 0.0], [0, 0], 2.0, 0.001, ARM)
    E = np.array([energy(Q[i], QD[i]) for i in range(len(Q))])
    assert np.abs(E - E[0]).max() < 1e-3 * np.abs(E[0]) + 1e-6
    assert np.ptp(Q[:, 0]) > 1.0  # it really did swing
