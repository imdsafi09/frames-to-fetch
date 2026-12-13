"""Tests for Lesson 5.3. Run:  pytest modules/05-dynamics/03-numerical-integration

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
    spec = importlib.util.spec_from_file_location(f"lesson_5_3_{name}", HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ex = _load(TARGET)


def call(fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except NotImplementedError:
        pytest.fail(f"{fn.__name__}() is not implemented yet. Open {TARGET}.py and fill it in.", pytrace=False)


W = 2.0  # oscillator frequency (rad/s)
osc = lambda t, x: np.array([x[1], -W**2 * x[0]])
osc_a = lambda t, q, v: -W**2 * q
pend = lambda t, x: np.array([x[1], -9.81 * np.sin(x[0])])


def run(step, f, x0, t_end, h):
    x, t = np.asarray(x0, float), 0.0
    for _ in range(int(round(t_end / h))):
        x = step(f, t, x, h)
        t += h
    return x


def exact_osc(t, x0=(1.0, 0.0)):
    q0, v0 = x0
    return np.array([q0 * np.cos(W * t) + v0 / W * np.sin(W * t), -q0 * W * np.sin(W * t) + v0 * np.cos(W * t)])


def energy(x):
    return 0.5 * x[1] ** 2 + 0.5 * W**2 * x[0] ** 2


def semi_as_x(f, t, x, h):
    """Semi-implicit Euler written as a step on x = (q, v), using f's acceleration component."""
    q, v = call(ex.semi_implicit_euler_step, lambda t, q, v: f(t, np.array([q[0], v[0]]))[1:], t, x[:1], x[1:], h)
    return np.concatenate([q, v])


def order_of(step, f=osc, x0=(1.0, 0.0), t_end=2.0, hs=(0.02, 0.01, 0.005), exact=None):
    exact = exact_osc(t_end) if exact is None else exact
    errs = [np.abs(run(step, f, x0, t_end, h) - exact).max() for h in hs]
    return np.polyfit(np.log(hs), np.log(errs), 1)[0]


# ------------------------------------------------------------------ 1. euler_step
def test_euler_step_one_step():
    np.testing.assert_allclose(call(ex.euler_step, osc, 0.0, np.array([1.0, 0.5]), 0.1), [1.05, 0.5 - 0.4])
    np.testing.assert_allclose(call(ex.euler_step, lambda t, x: np.array([t]), 2.0, np.array([0.0]), 0.5), [1.0])


def test_euler_is_first_order_and_gains_energy():
    assert order_of(lambda f, t, x, h: call(ex.euler_step, f, t, x, h)) == pytest.approx(1.0, abs=0.1)
    x = run(lambda f, t, x, h: call(ex.euler_step, f, t, x, h), osc, [1.0, 0.0], 20.0, 0.01)
    assert energy(x) > 1.1 * energy([1.0, 0.0])


# ------------------------------------------------------------------ 2. semi_implicit_euler_step
def test_semi_implicit_uses_the_new_velocity():
    q, v = call(ex.semi_implicit_euler_step, osc_a, 0.0, np.array([1.0]), np.array([0.5]), 0.1)
    np.testing.assert_allclose(v, [0.5 - 0.4])
    np.testing.assert_allclose(q, [1.0 + 0.1 * 0.1])


def test_semi_implicit_energy_stays_bounded():
    x, E0, worst = np.array([1.0, 0.0]), energy([1.0, 0.0]), 0.0
    for k in range(20000):  # 200 s, about 64 periods
        x = semi_as_x(osc, k * 0.01, x, 0.01)
        worst = max(worst, abs(energy(x) - E0) / E0)
    assert worst < 0.02
    assert order_of(semi_as_x) == pytest.approx(1.0, abs=0.15)


# ------------------------------------------------------------------ 3. midpoint_step
def test_midpoint_one_step_and_second_order():
    x = call(ex.midpoint_step, lambda t, x: np.array([t**2]), 0.0, np.array([0.0]), 1.0)
    np.testing.assert_allclose(x, [0.25])  # slope at t = 0.5
    assert order_of(lambda f, t, x, h: call(ex.midpoint_step, f, t, x, h)) == pytest.approx(2.0, abs=0.1)


# ------------------------------------------------------------------ 4. rk4_step
def test_rk4_exact_for_cubics_and_fourth_order():
    x = call(ex.rk4_step, lambda t, x: np.array([3 * t**2 + 1.0]), 1.0, np.array([0.0]), 0.5)
    np.testing.assert_allclose(x, [1.5**3 - 1.0 + 0.5], atol=1e-14)
    assert order_of(lambda f, t, x, h: call(ex.rk4_step, f, t, x, h), hs=(0.1, 0.05, 0.025)) == pytest.approx(4.0, abs=0.15)


def test_rk4_pendulum_accuracy():
    # a pendulum released at 90° from rest is back at 90° after one period, 2.36784 s for ℓ = 1 m
    T = 2.3678419475762
    x = run(lambda f, t, x, h: call(ex.rk4_step, f, t, x, h), pend, [np.pi / 2, 0.0], T, T / 2000)
    np.testing.assert_allclose(x, [np.pi / 2, 0.0], atol=1e-5)


# ------------------------------------------------------------------ 5. velocity_verlet_step
def test_verlet_matches_formula_and_returns_new_acceleration():
    acc = lambda q: -W**2 * q
    q, v, a = call(ex.velocity_verlet_step, acc, np.array([1.0]), np.array([0.5]), 0.1)
    q_ref = 1.0 + 0.05 + 0.5 * 0.01 * (-4.0)
    np.testing.assert_allclose(q, [q_ref])
    np.testing.assert_allclose(a, [-4.0 * q_ref])
    np.testing.assert_allclose(v, [0.5 + 0.05 * (-4.0 - 4.0 * q_ref)])


def test_verlet_second_order_and_bounded_energy():
    acc = lambda q: -W**2 * q

    def step(f, t, x, h):
        q, v, _ = call(ex.velocity_verlet_step, acc, x[:1], x[1:], h)
        return np.concatenate([q, v])

    assert order_of(step) == pytest.approx(2.0, abs=0.1)
    q, v, a = np.array([1.0]), np.array([0.0]), None
    worst = 0.0
    for _ in range(5000):
        q, v, a = call(ex.velocity_verlet_step, acc, q, v, 0.05, a)
        worst = max(worst, abs(energy([q[0], v[0]]) - 2.0) / 2.0)
    assert worst < 0.01


# ------------------------------------------------------------------ 6. convergence_order
def test_convergence_order_recovers_power_laws():
    hs = np.array([0.1, 0.05, 0.02, 0.01])
    assert call(ex.convergence_order, hs, 3.0 * hs**2) == pytest.approx(2.0)
    assert call(ex.convergence_order, hs, 0.1 * hs**4 * (1 + 0.01 * np.array([1, -1, 1, -1]))) == pytest.approx(4.0, abs=0.02)


def test_convergence_order_of_measured_euler_errors():
    hs = [0.04, 0.02, 0.01, 0.005]
    errs = [np.abs(run(lambda f, t, x, h: call(ex.euler_step, f, t, x, h), osc, [1.0, 0.0], 1.0, h) - exact_osc(1.0)).max() for h in hs]
    assert call(ex.convergence_order, hs, errs) == pytest.approx(1.0, abs=0.1)


# ------------------------------------------------------------------ 7. oscillator_step_matrix
def test_step_matrix_of_euler_and_its_energy_growth():
    h = 0.1
    A = np.asarray(call(ex.oscillator_step_matrix, lambda f, t, x, h: call(ex.euler_step, f, t, x, h), h, W))
    np.testing.assert_allclose(A, [[1, h], [-W**2 * h, 1]], atol=1e-14)
    assert np.abs(np.linalg.eigvals(A)).max() == pytest.approx(np.sqrt(1 + (h * W) ** 2))


def test_step_matrix_semi_implicit_preserves_area_and_rk4_is_slightly_damped():
    h = 0.2
    A = np.asarray(call(ex.oscillator_step_matrix, semi_as_x, h, W))
    assert np.linalg.det(A) == pytest.approx(1.0)
    assert np.abs(np.linalg.eigvals(A)).max() == pytest.approx(1.0)  # stable while h ω < 2
    R = np.asarray(call(ex.oscillator_step_matrix, lambda f, t, x, h: call(ex.rk4_step, f, t, x, h), h, W))
    z = h * W
    assert np.abs(np.linalg.eigvals(R)).max() == pytest.approx(np.sqrt(1 - z**6 / 72 + z**8 / 576))


def test_step_matrix_midpoint_grows_slowly_and_implicit_euler_decays():
    h = 0.1
    z = h * W
    M = np.asarray(call(ex.oscillator_step_matrix, lambda f, t, x, h: call(ex.midpoint_step, f, t, x, h), h, W))
    assert np.abs(np.linalg.eigvals(M)).max() == pytest.approx(np.sqrt(1 + z**4 / 4))
    A = np.array([[0.0, 1.0], [-W**2, 0.0]])
    impl = lambda f, t, x, h: call(ex.implicit_euler_step, f, lambda t, x: A, t, x, h)
    B = np.asarray(call(ex.oscillator_step_matrix, impl, h, W))
    assert np.abs(np.linalg.eigvals(B)).max() == pytest.approx(1 / np.sqrt(1 + z**2))


# ------------------------------------------------------------------ 8. rk4_adaptive_step
def test_adaptive_step_accepts_and_rejects():
    f = lambda t, x: -50.0 * x
    x, t, h_next, ok = call(ex.rk4_adaptive_step, f, 0.0, np.array([1.0]), 0.2, 1e-8)
    assert not ok and t == 0.0 and h_next < 0.2 and x[0] == 1.0
    x, t, h_next, ok = call(ex.rk4_adaptive_step, f, 0.0, np.array([1.0]), 0.001, 1e-8)
    assert ok and t == pytest.approx(0.001) and h_next > 0.001
    assert x[0] == pytest.approx(np.exp(-0.05), abs=1e-10)


def test_adaptive_step_grows_fourfold_when_exact():
    x, t, h_next, ok = call(ex.rk4_adaptive_step, lambda t, x: np.zeros(1), 1.0, np.array([3.0]), 0.25, 1e-9)
    assert ok and t == pytest.approx(1.25) and h_next == pytest.approx(1.0) and x[0] == 3.0


def test_adaptive_integration_meets_tolerance_with_few_steps():
    t, x, h, steps = 0.0, np.array([np.pi / 2, 0.0]), 0.1, 0
    T = 2.3678419475762
    while t < T - 1e-12:
        x, t, h, ok = call(ex.rk4_adaptive_step, pend, t, x, min(h, T - t), 1e-9)
        steps += ok
    np.testing.assert_allclose(x, [np.pi / 2, 0.0], atol=1e-6)
    assert steps < 200


# ------------------------------------------------------------------ 9. implicit_euler_step
def test_implicit_euler_linear_system_is_exact_solve():
    A = np.array([[0.0, 1.0], [-100.0, -2.0]])
    x0 = np.array([1.0, 0.0])
    y = call(ex.implicit_euler_step, lambda t, x: A @ x, lambda t, x: A, 0.0, x0, 0.05)
    np.testing.assert_allclose(y, np.linalg.solve(np.eye(2) - 0.05 * A, x0), atol=1e-12)


def test_implicit_euler_is_first_order():
    A = np.array([[0.0, 1.0], [-W**2, 0.0]])
    step = lambda f, t, x, h: call(ex.implicit_euler_step, f, lambda t, x: A, t, x, h)
    assert order_of(step) == pytest.approx(1.0, abs=0.1)


def test_implicit_euler_stable_on_stiff_and_solves_nonlinear():
    lam = -1000.0
    x = np.array([1.0])
    for _ in range(20):
        x = call(ex.implicit_euler_step, lambda t, x: lam * x, lambda t, x: np.array([[lam]]), 0.0, x, 0.01)
    assert 0 < x[0] < 1e-10  # explicit Euler at this step would blow up by 9²⁰
    f = lambda t, x: -x**3
    y = call(ex.implicit_euler_step, f, lambda t, x: np.diag(-3 * x**2), 0.0, np.array([2.0]), 0.5)
    assert y[0] - 2.0 - 0.5 * f(0, y)[0] == pytest.approx(0.0, abs=1e-10)
