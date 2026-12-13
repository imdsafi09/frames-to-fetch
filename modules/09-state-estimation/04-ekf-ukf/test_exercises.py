"""Tests for Lesson 9.4. Run:  pytest modules/09-state-estimation/04-ekf-ukf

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
    spec = importlib.util.spec_from_file_location(f"lesson_9_4_{name}", HERE / f"{name}.py")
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


X0 = np.array([1.0, 2.0, 0.7])
LM = np.array([4.0, -1.0])


# ---------------------------------------------------------------- 1-3. Jacobians
def test_motion_jacobians_match_numerical():
    u, dt = np.array([1.5, 0.4]), 0.1
    Fx, Fu = call(ex.motion_jacobians, X0, u, dt)
    nFx = sol.numerical_jacobian(lambda s: sol.motion(s, u, dt), X0, angle_out=(2,))
    nFu = sol.numerical_jacobian(lambda c: sol.motion(X0, c, dt), u, angle_out=(2,))
    assert Fx.shape == (3, 3) and Fu.shape == (3, 2)
    assert np.allclose(Fx, nFx, atol=1e-7) and np.allclose(Fu, nFu, atol=1e-7)


def test_measurement_jacobian_matches_numerical():
    H = call(ex.measurement_jacobian, X0, LM)
    nH = sol.numerical_jacobian(lambda s: sol.measure(s, LM), X0, angle_out=(1,))
    assert H.shape == (2, 3) and np.allclose(H, nH, atol=1e-7)


def test_numerical_jacobian():
    J = call(ex.numerical_jacobian, lambda v: np.array([v[0] * v[1], math.sin(v[1])]), np.array([2.0, 0.5]))
    assert np.allclose(J, [[0.5, 2.0], [0.0, math.cos(0.5)]], atol=1e-8)
    # an angle output crossing ±π must be wrapped
    f = lambda v: np.array([wrap_pi(v[0])])
    assert np.allclose(call(ex.numerical_jacobian, f, np.array([math.pi]), angle_out=(0,)), [[1.0]], atol=1e-6)


def wrap_pi(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


# ---------------------------------------------------------------- 4-5. EKF
def test_ekf_predict():
    P, M = np.diag([0.01, 0.02, 0.03]), np.diag([0.04, 0.05])
    x, Pn = call(ex.ekf_predict, X0, P, (1.0, 0.2), 0.5, M)
    Fx, Fu = sol.motion_jacobians(X0, (1.0, 0.2), 0.5)
    assert np.allclose(x, sol.motion(X0, (1.0, 0.2), 0.5)) and np.allclose(Pn, Fx @ P @ Fx.T + Fu @ M @ Fu.T)


def test_ekf_update_moves_toward_measurement_and_wraps():
    P, R = np.diag([0.5, 0.5, 0.2]), np.diag([0.01, 0.001])
    truth = np.array([1.2, 1.8, 0.75])
    z = sol.measure(truth, LM)
    x, Pn, y, S = call(ex.ekf_update, X0, P, z, LM, R)
    assert np.linalg.norm(sol.measure(x, LM) - z) < np.linalg.norm(sol.measure(X0, LM) - z)
    assert np.all(np.linalg.eigvalsh(Pn) > 0) and np.trace(Pn) < np.trace(P)
    # a landmark straight behind: bearings near ±π must not produce a 2π innovation
    xb = np.array([0.0, 0.0, 0.0]); lm = np.array([-5.0, 0.01])
    zb = np.array([5.0, -math.pi + 0.002])  # just across the ±π line from the prediction
    _, _, yb, _ = call(ex.ekf_update, xb, np.diag([0.1, 0.1, 0.01]), zb, lm, R)
    assert abs(yb[1]) < 0.01


# ---------------------------------------------------------------- 6-7. unscented transform
def test_sigma_points():
    P = np.array([[2.0, 0.5], [0.5, 1.0]])
    X, Wm, Wc = call(ex.sigma_points, np.array([1.0, -1.0]), P, 1.0, 2.0, 1.0)
    assert X.shape == (5, 2) and np.isclose(Wm.sum(), 1)
    assert np.allclose(Wm @ X, [1, -1])
    D = X - [1, -1]
    assert np.allclose((Wc[:, None] * D).T @ D, P)  # the points carry the covariance exactly
    lam = 1.0 * 3 - 2
    assert Wm[0] == pytest.approx(lam / 3) and Wc[0] == pytest.approx(lam / 3 + 2) and Wm[1] == pytest.approx(1 / 6)


def test_unscented_transform_linear_is_exact():
    P = np.array([[2.0, 0.3, 0.0], [0.3, 1.0, 0.2], [0.0, 0.2, 0.5]])
    A = np.array([[1.0, 2.0, 0.0], [0.0, -1.0, 3.0]])
    X, Wm, Wc = sol.sigma_points(np.array([1.0, 2.0, 3.0]), P)
    m, C, Y = call(ex.unscented_transform, X, Wm, Wc, lambda v: A @ v + 1)
    assert np.allclose(m, A @ [1, 2, 3] + 1) and np.allclose(C, A @ P @ A.T) and Y.shape == (7, 2)


def test_unscented_transform_beats_linearisation_on_polar():
    r0, b0, sr, sb = 10.0, 0.5, 0.1, math.radians(30)
    mt, Ct = sol.polar_moments(r0, b0, sr, sb)
    X, Wm, Wc = sol.sigma_points(np.array([r0, b0]), np.diag([sr**2, sb**2]), 1.0, 2.0, 1.0)
    m, C, _ = call(ex.unscented_transform, X, Wm, Wc, lambda v: np.array([v[0] * math.cos(v[1]), v[0] * math.sin(v[1])]))
    lin = np.array([r0 * math.cos(b0), r0 * math.sin(b0)])
    assert np.linalg.norm(m - mt) < 0.3 * np.linalg.norm(lin - mt)


def test_unscented_transform_angles():
    X = np.array([[math.pi - 0.1], [-math.pi + 0.1], [math.pi - 0.1]])
    Wm = np.array([0.5, 0.25, 0.25]); Wc = Wm.copy()
    m, C, _ = call(ex.unscented_transform, X, Wm, Wc, lambda v: v, angles=(0,))
    assert m[0] == pytest.approx(math.pi - 0.0501, abs=2e-4)  # a circular mean, not the arithmetic 0.92
    assert C[0, 0] == pytest.approx(0.5 * 0.05**2 + 0.25 * 0.15**2 + 0.25 * 0.05**2, rel=0.02)  # residuals wrapped


# ---------------------------------------------------------------- 8. UKF
def test_ukf_update_close_to_ekf_when_nearly_linear():
    P, R = np.diag([0.01, 0.01, 0.001]), np.diag([0.01, 0.001])
    z = sol.measure(np.array([1.05, 2.02, 0.71]), LM)
    xe, Pe, _, _ = sol.ekf_update(X0, P, z, LM, R)
    xu, Pu, y, S = call(ex.ukf_update, X0, P, z, LM, R)
    assert np.allclose(xu, xe, atol=2e-3) and np.allclose(Pu, Pe, atol=2e-4)


def test_ukf_update_wraps():
    xb = np.array([0.0, 0.0, 0.0]); lm = np.array([-5.0, 0.01])
    zb = np.array([5.0, -math.pi + 0.002])
    xn, Pn, yb, _ = call(ex.ukf_update, xb, np.diag([0.1, 0.1, 0.01]), zb, lm, np.diag([0.01, 0.001]))
    assert abs(yb[1]) < 0.02 and abs(xn[2]) < 0.05


# ---------------------------------------------------------------- 9. exact moments
def test_polar_moments():
    rng = np.random.default_rng(0)
    r = 5 + 0.2 * rng.standard_normal(400_000); b = 1.0 + 0.4 * rng.standard_normal(400_000)
    pts = np.c_[r * np.cos(b), r * np.sin(b)]
    m, C = call(ex.polar_moments, 5.0, 1.0, 0.2, 0.4)
    assert np.allclose(m, pts.mean(axis=0), atol=0.01) and np.allclose(C, np.cov(pts.T), atol=0.03)
