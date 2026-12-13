"""Tests for Lesson 5.2. Run:  pytest modules/05-dynamics/02-lagrangian-dynamics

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
    spec = importlib.util.spec_from_file_location(f"lesson_5_2_{name}", HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ex = _load(TARGET)


def call(fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except NotImplementedError:
        pytest.fail(f"{fn.__name__}() is not implemented yet. Open {TARGET}.py and fill it in.", pytrace=False)


rng = np.random.default_rng(52)

# the two-link arm of Lesson 5.1, and a classic double pendulum (point masses on light rods)
ARM = dict(L=[0.4, 0.3], m=[3.0, 2.0], lc=[0.18, 0.14], Ic=[0.05, 0.02])
DP = dict(L=[1.0, 1.0], m=[1.0, 1.0], lc=[1.0, 1.0], Ic=[0.0, 0.0])
G = 9.81


def rne(q, qd, qdd, L, m, lc, Ic, g=G):
    """Reference inverse dynamics (recursive Newton–Euler, Lesson 5.1) for a planar arm of any length."""
    th, w, al = np.cumsum(q), np.cumsum(qd), np.cumsum(qdd)
    cr = lambda a, b: a[0] * b[1] - a[1] * b[0]
    aj, ac, rc, rn = np.zeros(2), [], [], []
    for i in range(len(q)):
        u = np.array([np.cos(th[i]), np.sin(th[i])])
        r_c, r_n = lc[i] * u, L[i] * u
        ac.append(aj + al[i] * np.array([-r_c[1], r_c[0]]) - w[i] ** 2 * r_c)
        aj = aj + al[i] * np.array([-r_n[1], r_n[0]]) - w[i] ** 2 * r_n
        rc.append(r_c)
        rn.append(r_n)
    tau, fN, nN = np.zeros(len(q)), np.zeros(2), 0.0
    for i in reversed(range(len(q))):
        F = m[i] * (ac[i] - np.array([0.0, -g]))
        nN = Ic[i] * al[i] + cr(rc[i], F) + nN + cr(rn[i], fN)
        fN = F + fN
        tau[i] = nN
    return tau


def ref_M(q, p):
    n = len(q)
    return np.column_stack([rne(q, np.zeros(n), np.eye(n)[i], **p, g=0.0) for i in range(n)])


def random_state(n=2):
    return rng.uniform(-np.pi, np.pi, n), rng.normal(0, 2, n)


# ------------------------------------------------------------------ 1. pendulum_energy
def test_pendulum_energy_hanging_and_horizontal():
    T, V = call(ex.pendulum_energy, 0.0, 0.0, 2.0, 0.5, 0.1)
    assert T == pytest.approx(0.0) and V == pytest.approx(-2.0 * G * 0.5)
    T, V = call(ex.pendulum_energy, np.pi / 2, 3.0, 2.0, 0.5, 0.1)
    assert V == pytest.approx(0.0, abs=1e-12)
    assert T == pytest.approx(0.5 * (0.1 + 2.0 * 0.25) * 9.0)


def test_pendulum_energy_inverted_is_highest():
    _, V_up = call(ex.pendulum_energy, np.pi, 0.0, 1.0, 0.8, 0.0)
    _, V_down = call(ex.pendulum_energy, 0.0, 0.0, 1.0, 0.8, 0.0)
    assert V_up - V_down == pytest.approx(2 * 1.0 * G * 0.8)


# ------------------------------------------------------------------ 2. pendulum_accel
def test_pendulum_accel_matches_newton_euler():
    m, lc, Ic = 1.5, 0.3, 0.02
    for th in [0.3, 1.2, -2.5]:
        # RNE with q measured from the x axis: θ from down is q + π/2
        tau_hold = rne([th - np.pi / 2], [0.0], [0.0], [0.6], [m], [lc], [Ic])[0]
        assert call(ex.pendulum_accel, th, 0.0, tau_hold, m, lc, Ic) == pytest.approx(0.0, abs=1e-12)
        qdd = call(ex.pendulum_accel, th, 1.0, 0.7, m, lc, Ic)
        assert rne([th - np.pi / 2], [1.0], [qdd], [0.6], [m], [lc], [Ic])[0] == pytest.approx(0.7)


def test_pendulum_accel_small_angle_frequency_and_damping():
    m, lc, Ic = 1.0, 0.5, 0.05
    wn2 = m * G * lc / (Ic + m * lc**2)
    eps = 1e-6
    assert call(ex.pendulum_accel, eps, 0.0, 0.0, m, lc, Ic) / eps == pytest.approx(-wn2, rel=1e-6)
    a0 = call(ex.pendulum_accel, 0.0, 2.0, 0.0, m, lc, Ic)
    a1 = call(ex.pendulum_accel, 0.0, 2.0, 0.0, m, lc, Ic, b=0.1)
    assert a0 == pytest.approx(0.0) and a1 == pytest.approx(-0.2 / (Ic + m * lc**2))


# ------------------------------------------------------------------ 3. mass_matrix_2r
def test_mass_matrix_matches_newton_euler():
    for _ in range(10):
        q, _ = random_state()
        np.testing.assert_allclose(call(ex.mass_matrix_2r, q, **ARM), ref_M(q, ARM), atol=1e-12)


def test_mass_matrix_symmetric_positive_definite_and_shoulder_free():
    for _ in range(10):
        q, _ = random_state()
        M = np.asarray(call(ex.mass_matrix_2r, q, **DP))
        np.testing.assert_allclose(M, M.T, atol=1e-14)
        assert np.all(np.linalg.eigvalsh(M) > 0)
        np.testing.assert_allclose(call(ex.mass_matrix_2r, [q[0] + 1.0, q[1]], **DP), M, atol=1e-12)


# ------------------------------------------------------------------ 4. coriolis_2r
def test_coriolis_matches_newton_euler_velocity_terms():
    for _ in range(10):
        q, qd = random_state()
        Cqd = np.asarray(call(ex.coriolis_2r, q, qd, **ARM)) @ qd
        np.testing.assert_allclose(Cqd, rne(q, qd, np.zeros(2), **ARM, g=0.0), atol=1e-12)


def test_coriolis_makes_Mdot_minus_2C_skew():
    for _ in range(10):
        q, qd = random_state()
        h = 1e-6
        Mdot = (ref_M(q + h * qd, ARM) - ref_M(q - h * qd, ARM)) / (2 * h)
        S = Mdot - 2 * np.asarray(call(ex.coriolis_2r, q, qd, **ARM))
        np.testing.assert_allclose(S, -S.T, atol=1e-8)


def test_coriolis_vanishes_at_rest_and_when_straight():
    np.testing.assert_allclose(call(ex.coriolis_2r, [0.3, 1.0], [0.0, 0.0], **ARM), 0.0, atol=1e-15)
    np.testing.assert_allclose(call(ex.coriolis_2r, [0.3, 0.0], [2.0, -1.0], **ARM), 0.0, atol=1e-15)


# ------------------------------------------------------------------ 5. gravity_2r
def test_gravity_matches_newton_euler():
    for _ in range(10):
        q, _ = random_state()
        np.testing.assert_allclose(call(ex.gravity_2r, q, ARM["L"], ARM["m"], ARM["lc"]), rne(q, np.zeros(2), np.zeros(2), **ARM), atol=1e-12)


def test_gravity_is_zero_hanging_and_largest_horizontal():
    np.testing.assert_allclose(call(ex.gravity_2r, [-np.pi / 2, 0.0], ARM["L"], ARM["m"], ARM["lc"]), 0.0, atol=1e-12)
    g = call(ex.gravity_2r, [0.0, 0.0], ARM["L"], ARM["m"], ARM["lc"], g=10.0)
    np.testing.assert_allclose(g, [10 * (3 * 0.18 + 2 * 0.4 + 2 * 0.14), 10 * 2 * 0.14], atol=1e-12)


# ------------------------------------------------------------------ 6. energy_2r
def test_energy_kinetic_is_quadratic_form_of_M():
    for _ in range(10):
        q, qd = random_state()
        T, _ = call(ex.energy_2r, q, qd, **ARM)
        assert T == pytest.approx(0.5 * qd @ ref_M(q, ARM) @ qd, rel=1e-12)


def test_energy_potential_gradient_is_gravity_torque():
    for _ in range(5):
        q, qd = random_state()
        h = 1e-6
        grad = [(call(ex.energy_2r, q + h * e, qd, **ARM)[1] - call(ex.energy_2r, q - h * e, qd, **ARM)[1]) / (2 * h) for e in np.eye(2)]
        np.testing.assert_allclose(grad, rne(q, np.zeros(2), np.zeros(2), **ARM), atol=1e-6)
    _, V = call(ex.energy_2r, [-np.pi / 2, 0.0], [0.0, 0.0], **DP)
    assert V == pytest.approx(-G * (1.0 + 2.0))


# ------------------------------------------------------------------ 7. christoffel_C
def test_christoffel_reproduces_two_link_velocity_terms():
    for _ in range(5):
        q, qd = random_state()
        C = np.asarray(call(ex.christoffel_C, lambda x: ref_M(x, ARM), q, qd))
        np.testing.assert_allclose(C @ qd, rne(q, qd, np.zeros(2), **ARM, g=0.0), atol=1e-7)


def test_christoffel_works_for_three_links():
    P3 = dict(L=[0.5, 0.4, 0.3], m=[3.0, 2.0, 1.0], lc=[0.25, 0.2, 0.15], Ic=[0.06, 0.03, 0.01])
    for _ in range(5):
        q, qd = random_state(3)
        C = np.asarray(call(ex.christoffel_C, lambda x: ref_M(x, P3), q, qd))
        np.testing.assert_allclose(C @ qd, rne(q, qd, np.zeros(3), **P3, g=0.0), atol=1e-7)
        h = 1e-6
        S = (ref_M(q + h * qd, P3) - ref_M(q - h * qd, P3)) / (2 * h) - 2 * C
        np.testing.assert_allclose(S, -S.T, atol=1e-7)


# ------------------------------------------------------------------ 8. forward_dynamics_2r
def test_forward_dynamics_inverts_newton_euler():
    for _ in range(10):
        q, qd = random_state()
        tau = rng.normal(0, 10, 2)
        qdd = call(ex.forward_dynamics_2r, q, qd, tau, **ARM)
        np.testing.assert_allclose(rne(q, qd, qdd, **ARM), tau, atol=1e-10)


def test_forward_dynamics_hanging_still_and_held():
    np.testing.assert_allclose(call(ex.forward_dynamics_2r, [-np.pi / 2, 0.0], [0.0, 0.0], [0.0, 0.0], **ARM), 0.0, atol=1e-12)
    q = [0.4, 0.9]
    hold = rne(q, np.zeros(2), np.zeros(2), **ARM)
    np.testing.assert_allclose(call(ex.forward_dynamics_2r, q, [0.0, 0.0], hold, **ARM), 0.0, atol=1e-12)


# ------------------------------------------------------------------ 9. simulate_2r
def energy(q, qd, p):
    M = ref_M(q, p)
    L, m, lc = p["L"], p["m"], p["lc"]
    y1, y2 = lc[0] * np.sin(q[0]), L[0] * np.sin(q[0]) + lc[1] * np.sin(q[0] + q[1])
    return 0.5 * qd @ M @ qd + G * (m[0] * y1 + m[1] * y2)


def test_simulate_shapes_and_start():
    t, Q, QD = call(ex.simulate_2r, [0.1, 0.2], [0.3, 0.4], 0.5, 0.01, **ARM)
    assert np.shape(t) == (51,) and np.shape(Q) == (51, 2) and np.shape(QD) == (51, 2)
    assert t[0] == 0.0 and t[-1] == pytest.approx(0.5)
    np.testing.assert_allclose(Q[0], [0.1, 0.2])
    np.testing.assert_allclose(QD[0], [0.3, 0.4])


def test_simulate_double_pendulum_conserves_energy():
    q0, qd0 = [0.3, 1.5], [0.0, 0.0]
    _, Q, QD = call(ex.simulate_2r, q0, qd0, 3.0, 0.002, **DP)
    E = np.array([energy(Q[i], QD[i], DP) for i in range(0, len(Q), 50)])
    assert np.ptp(E) < 1e-6 * abs(E[0])
    assert np.ptp(Q[:, 1]) > 1.0  # it really moved


def test_simulate_runs_backwards_and_follows_torques():
    q0, qd0 = np.array([-1.0, 0.8]), np.array([1.0, -2.0])
    _, Q, QD = call(ex.simulate_2r, q0, qd0, 1.0, 0.001, **ARM)
    _, Qb, QDb = call(ex.simulate_2r, Q[-1], -QD[-1], 1.0, 0.001, **ARM)
    np.testing.assert_allclose(Qb[-1], q0, atol=1e-8)
    np.testing.assert_allclose(-QDb[-1], qd0, atol=1e-7)
    hold = lambda t, q, qd: rne(q, np.zeros(2), np.zeros(2), **ARM)
    _, Q, _ = call(ex.simulate_2r, [0.4, 0.9], [0.0, 0.0], 1.0, 0.01, **ARM, tau=hold)
    np.testing.assert_allclose(Q[-1], [0.4, 0.9], atol=1e-9)
