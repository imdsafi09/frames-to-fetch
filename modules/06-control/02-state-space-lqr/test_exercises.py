"""Tests for Lesson 6.2. Run:  pytest modules/06-control/02-state-space-lqr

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
    spec = importlib.util.spec_from_file_location(f"lesson_6_2_{name}", HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ex = _load(TARGET)


def call(fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except NotImplementedError:
        pytest.fail(f"{fn.__name__}() is not implemented yet. Open {TARGET}.py and fill it in.", pytrace=False)


G = 9.81
A_REF = np.array([[0, 1, 0, 0], [0, -0.1, -0.2 * G, 0], [0, 0, 0, 1], [0, 0.2, 1.2 * G / 0.5, 0]])
B_REF = np.array([[0], [1.0], [0], [-2.0]])


def riccati_residual(A, B, Q, R, P):
    return np.abs(A.T @ P + P @ A - P @ B @ np.linalg.inv(R) @ B.T @ P + Q).max()


# ------------------------------------------------------------------ 1. cartpole_dynamics
def test_dynamics_at_rest_upright_is_an_equilibrium():
    np.testing.assert_allclose(call(ex.cartpole_dynamics, np.zeros(4), 0.0), np.zeros(4), atol=1e-12)


def test_dynamics_push_and_tilt():
    d = np.asarray(call(ex.cartpole_dynamics, np.zeros(4), 1.0))
    # a push accelerates the cart forward and swings the pole back
    assert d[1] > 0 and d[3] < 0
    np.testing.assert_allclose(d, [0, 1.0, 0, -2.0], atol=1e-12)  # linear at θ = 0: ẍ = u/M, θ̈ = −u/(M l)
    d = np.asarray(call(ex.cartpole_dynamics, np.array([0, 0, 0.1, 0]), 0.0))
    assert d[3] > 0  # leaning forward, it falls further forward


def test_dynamics_hanging_down_is_stable():
    # θ = π (hanging): a small extra angle swings back
    d = np.asarray(call(ex.cartpole_dynamics, np.array([0, 0, np.pi + 0.1, 0]), 0.0))
    assert d[3] < 0


def test_dynamics_conserves_energy_without_friction():
    M, m, l = 1.0, 0.2, 0.5
    def energy(s):
        x, xd, th, thd = s
        return 0.5 * (M + m) * xd**2 + m * l * xd * thd * np.cos(th) + 0.5 * m * l * l * thd**2 + m * G * l * np.cos(th)
    s, dt = np.array([0.0, 0.3, 0.4, -1.0]), 1e-3
    E0 = energy(s)
    for _ in range(2000):
        f = lambda z: np.asarray(call(ex.cartpole_dynamics, z, 0.0, b=0.0))
        k1 = f(s); k2 = f(s + dt / 2 * k1); k3 = f(s + dt / 2 * k2); k4 = f(s + dt * k3)
        s = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    assert energy(s) == pytest.approx(E0, abs=1e-8)


# ------------------------------------------------------------------ 2. linearize
def test_linearize_a_known_function():
    f = lambda x, u: np.array([x[0] * x[1] + u, np.sin(x[0]) - 2 * u**2])
    A, B = call(ex.linearize, f, np.array([0.5, 2.0]), 1.5)
    np.testing.assert_allclose(A, [[2.0, 0.5], [np.cos(0.5), 0.0]], atol=1e-7)
    np.testing.assert_allclose(B, [[1.0], [-6.0]], atol=1e-6)


def test_linearize_vector_input():
    f = lambda x, u: np.array([u[0] - u[1] * x[0]])
    A, B = call(ex.linearize, f, np.array([3.0]), np.array([1.0, 2.0]))
    assert np.shape(B) == (1, 2)
    np.testing.assert_allclose(A, [[-2.0]], atol=1e-7)
    np.testing.assert_allclose(B, [[1.0, -3.0]], atol=1e-7)


def test_linearize_cartpole_matches_hand_derivation():
    A, B = call(ex.linearize, lambda s, u: np.asarray(call(ex.cartpole_dynamics, s, u)), np.zeros(4), 0.0)
    np.testing.assert_allclose(A, A_REF, atol=1e-6)
    np.testing.assert_allclose(B, B_REF, atol=1e-6)


# ------------------------------------------------------------------ 3. cartpole_AB
def test_cartpole_AB_values():
    A, B = call(ex.cartpole_AB)
    np.testing.assert_allclose(A, A_REF, atol=1e-12)
    np.testing.assert_allclose(np.reshape(B, (4, 1)), B_REF, atol=1e-12)


def test_cartpole_AB_other_parameters():
    A, B = call(ex.cartpole_AB, M=2.0, m=0.5, l=1.0, b=0.0)
    lam = np.sort(np.linalg.eigvals(A).real)
    np.testing.assert_allclose(lam, [-np.sqrt(2.5 * G / 2.0), 0, 0, np.sqrt(2.5 * G / 2.0)], atol=1e-6)


# ------------------------------------------------------------------ 4. is_stable
def test_stability_continuous():
    assert call(ex.is_stable, np.array([[-1.0, 5.0], [0.0, -2.0]])) is True
    assert call(ex.is_stable, np.array([[0.0, 1.0], [-4.0, 0.0]])) is False  # undamped: not asymptotically stable
    assert call(ex.is_stable, A_REF) is False


def test_stability_discrete():
    assert call(ex.is_stable, np.array([[0.5, 1.0], [0.0, -0.9]]), discrete=True) is True
    assert call(ex.is_stable, np.array([[1.01, 0.0], [0.0, 0.2]]), discrete=True) is False
    assert call(ex.is_stable, np.array([[-0.5, 0.0], [0.0, -0.2]]), discrete=True) is True  # negative is fine in discrete time


# ------------------------------------------------------------------ 5. controllability_matrix
def test_controllability_of_the_cartpole():
    C = np.asarray(call(ex.controllability_matrix, A_REF, B_REF))
    assert C.shape == (4, 4)
    np.testing.assert_allclose(C[:, 1:2], A_REF @ B_REF)
    np.testing.assert_allclose(C[:, 3:4], np.linalg.matrix_power(A_REF, 3) @ B_REF)
    assert np.linalg.matrix_rank(C) == 4


def test_an_uncontrollable_system():
    A = np.diag([-1.0, -2.0, 3.0])
    B = np.array([[1.0], [1.0], [0.0]])  # the unstable third state gets no input
    assert np.linalg.matrix_rank(call(ex.controllability_matrix, A, B)) == 2


# ------------------------------------------------------------------ 6. place_poles
def test_place_poles_cartpole():
    want = np.array([-1.0, -2.0, -3.0, -4.0])
    K = np.reshape(call(ex.place_poles, A_REF, B_REF, want), (1, 4))
    np.testing.assert_allclose(np.sort(np.linalg.eigvals(A_REF - B_REF @ K).real), np.sort(want), atol=1e-6)


def test_place_complex_poles():
    want = [-2 + 1j, -2 - 1j, -5, -6]
    K = np.reshape(call(ex.place_poles, A_REF, B_REF, want), (1, 4))
    got = np.linalg.eigvals(A_REF - B_REF @ K)
    assert np.all(np.isreal(K))
    np.testing.assert_allclose(np.sort_complex(got), np.sort_complex(np.array(want)), atol=1e-6)


# ------------------------------------------------------------------ 7. lqr
def test_lqr_scalar_case_by_hand():
    # ẋ = a x + b u: P = (a + sqrt(a² + b² q / r)) r / b², K = b P / r
    a, b, q, r = 2.0, 1.0, 3.0, 0.5
    K, P = call(ex.lqr, np.array([[a]]), np.array([[b]]), np.array([[q]]), np.array([[r]]))
    p = (a + np.sqrt(a * a + b * b * q / r)) * r / (b * b)
    assert np.asarray(P).item() == pytest.approx(p)
    assert np.asarray(K).item() == pytest.approx(b * p / r)


def test_lqr_cartpole_solves_riccati_and_stabilises():
    Q, R = np.diag([1.0, 0.0, 10.0, 0.0]), np.array([[0.1]])
    K, P = call(ex.lqr, A_REF, B_REF, Q, R)
    K, P = np.asarray(K).reshape(1, 4), np.asarray(P)
    assert riccati_residual(A_REF, B_REF, Q, R, P) < 1e-8
    np.testing.assert_allclose(P, P.T, atol=1e-9)
    assert np.all(np.linalg.eigvalsh(P) > -1e-9)
    assert np.all(np.linalg.eigvals(A_REF - B_REF @ K).real < 0)
    np.testing.assert_allclose(K, [[-3.1623, -4.4050, -40.5032, -8.3915]], atol=1e-3)


def test_lqr_cheaper_effort_means_bigger_gains():
    Q = np.diag([1.0, 0.0, 10.0, 0.0])
    norms = [np.linalg.norm(call(ex.lqr, A_REF, B_REF, Q, np.array([[r]]))[0]) for r in (0.01, 0.1, 1.0)]
    assert norms[0] > norms[1] > norms[2]


# ------------------------------------------------------------------ 8. discretize
def test_discretize_scalar():
    Ad, Bd = call(ex.discretize, np.array([[-2.0]]), np.array([[3.0]]), 0.1)
    assert np.asarray(Ad).item() == pytest.approx(np.exp(-0.2))
    assert np.asarray(Bd).item() == pytest.approx(3.0 * (1 - np.exp(-0.2)) / 2.0)


def test_discretize_double_integrator():
    Ad, Bd = call(ex.discretize, np.array([[0.0, 1.0], [0.0, 0.0]]), np.array([[0.0], [1.0]]), 0.5)
    np.testing.assert_allclose(Ad, [[1, 0.5], [0, 1]], atol=1e-12)
    np.testing.assert_allclose(np.reshape(Bd, (2, 1)), [[0.125], [0.5]], atol=1e-12)


def test_discretize_cartpole_against_eigendecomposition():
    dt = 0.3  # large enough to need the scaling and squaring
    Ad, _ = call(ex.discretize, A_REF, B_REF, dt)
    lam, V = np.linalg.eig(A_REF * dt)
    np.testing.assert_allclose(Ad, np.real(V @ np.diag(np.exp(lam)) @ np.linalg.inv(V)), atol=1e-9)


# ------------------------------------------------------------------ 9. dlqr
def test_dlqr_scalar_fixed_point():
    a, b, q, r = 1.2, 0.5, 1.0, 0.1
    K, P = call(ex.dlqr, np.array([[a]]), np.array([[b]]), np.array([[q]]), np.array([[r]]))
    p, k = np.asarray(P).item(), np.asarray(K).item()
    assert p == pytest.approx(q + a * a * p - (a * p * b) ** 2 / (r + b * b * p), rel=1e-8)
    assert abs(a - b * k) < 1


def test_dlqr_approaches_lqr_for_small_steps():
    Q, R = np.diag([1.0, 0.0, 10.0, 0.0]), np.array([[0.1]])
    dt = 0.001
    Ad, Bd = call(ex.discretize, A_REF, B_REF, dt)
    Kd, _ = call(ex.dlqr, Ad, Bd, Q * dt, R * dt)
    np.testing.assert_allclose(np.reshape(Kd, (1, 4)), [[-3.1623, -4.4050, -40.5032, -8.3915]], rtol=0.01)


def test_dlqr_stabilises_a_slow_sampled_cartpole():
    Q, R = np.diag([1.0, 0.0, 10.0, 0.0]), np.array([[0.1]])
    dt = 0.3
    Ad, Bd = call(ex.discretize, A_REF, B_REF, dt)
    Kd, _ = call(ex.dlqr, Ad, Bd, Q * dt, R * dt)
    assert max(abs(np.linalg.eigvals(Ad - Bd @ np.reshape(Kd, (1, 4))))) < 1
