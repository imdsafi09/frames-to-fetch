"""Tests for Lesson 9.3. Run:  pytest modules/09-state-estimation/03-kalman-filter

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
    spec = importlib.util.spec_from_file_location(f"lesson_9_3_{name}", HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ex = _load(TARGET)


def call(fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except NotImplementedError:
        pytest.fail(f"{fn.__name__}() is not implemented yet. Open {TARGET}.py and fill it in.", pytrace=False)


H1 = np.array([[1.0, 0.0]])


def simulate(T=400, dt=0.1, q=0.5, r=1.0, seed=0):
    rng = np.random.default_rng(seed)
    F = np.array([[1, dt], [0, 1.0]])
    Q = q * np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]])
    L = np.linalg.cholesky(Q)
    x, xs, zs = np.array([0.0, 1.0]), [], []
    for _ in range(T):
        x = F @ x + L @ rng.standard_normal(2)
        xs.append(x)
        zs.append(np.array([x[0] + np.sqrt(r) * rng.standard_normal()]))
    return np.array(xs), np.array(zs), F, Q


# ---------------------------------------------------------------- 1-2. the two steps
def test_kf_predict():
    F = np.array([[1, 0.5], [0, 1.0]])
    x, P = call(ex.kf_predict, np.array([1.0, 2.0]), np.eye(2), F, 0.1 * np.eye(2))
    assert np.allclose(x, [2, 2]) and np.allclose(P, F @ F.T + 0.1 * np.eye(2))
    x, P = call(ex.kf_predict, np.array([1.0, 2.0]), np.eye(2), F, np.zeros((2, 2)), np.array([[0.125], [0.5]]), 2.0)
    assert np.allclose(x, [2.25, 3.0])


def test_kf_update_scalar_matches_lesson_9_2():
    # 1D: prior N(0, 4), measurement 10 with variance 1 -> N(8, 0.8)
    x, P, y, S = call(ex.kf_update, np.array([0.0]), np.array([[4.0]]), 10.0, np.array([[1.0]]), np.array([[1.0]]))
    assert np.allclose(x, [8.0]) and np.allclose(P, [[0.8]]) and np.allclose(y, [10]) and np.allclose(S, [[5]])


def test_kf_update_partial_observation():
    P = np.array([[2.0, 1.0], [1.0, 3.0]])
    x, P2, y, S = call(ex.kf_update, np.array([0.0, 0.0]), P, 1.0, H1, np.array([[1.0]]))
    K = P @ H1.T / 3.0
    assert np.allclose(x, K.ravel()) and np.allclose(P2, P - K @ H1 @ P)
    assert np.allclose(P2, P2.T) and P2[1, 1] < P[1, 1]  # velocity learnt from position, via the correlation


# ---------------------------------------------------------------- 3-4. the model and the loop
def test_cv_model():
    F, Q = call(ex.cv_model, 0.5, 2.0)
    assert np.allclose(F, [[1, 0.5], [0, 1]]) and np.allclose(Q, 2 * np.array([[0.125 / 3, 0.125], [0.125, 0.5]]))


def test_run_kf_tracks():
    xt, zs, F, Q = simulate()
    xs, Ps = call(ex.run_kf, np.zeros(2), 100 * np.eye(2), zs, F, Q, H1, np.array([[1.0]]))
    assert xs.shape == (400, 2) and Ps.shape == (400, 2, 2)
    raw = np.sqrt(np.mean((zs[:, 0] - xt[:, 0]) ** 2))
    est = np.sqrt(np.mean((xs[100:, 0] - xt[100:, 0]) ** 2))
    assert est < 0.6 * raw
    assert np.sqrt(np.mean((xs[100:, 1] - xt[100:, 1]) ** 2)) < 1.0  # velocity, never measured


# ---------------------------------------------------------------- 5-7. consistency
def test_nees_nis():
    assert call(ex.nees, [1.0, 2.0], [0.0, 0.0], np.diag([1.0, 4.0])) == pytest.approx(2.0)
    assert call(ex.nis, np.array([3.0]), np.array([[9.0]])) == pytest.approx(1.0)
    assert call(ex.nis, 2.0, 4.0) == pytest.approx(1.0)


def test_filter_is_consistent():
    xt, zs, F, Q = simulate(T=2000, seed=3)
    xs, Ps = call(ex.run_kf, xt[0], np.eye(2) * 1e-6, zs, F, Q, H1, np.array([[1.0]]))
    e = [ex.nees(a, b, P) for a, b, P in zip(xt[200:], xs[200:], Ps[200:])]
    assert 1.7 < np.mean(e) < 2.3


def test_chi2_interval():
    lo, hi = call(ex.chi2_interval, 10)  # exact: 3.247, 20.483
    assert lo == pytest.approx(3.247, rel=0.01) and hi == pytest.approx(20.483, rel=0.01)
    lo, hi = call(ex.chi2_interval, 100)
    assert lo == pytest.approx(74.22, rel=0.005) and hi == pytest.approx(129.56, rel=0.005)
    assert call(ex.chi2_interval, 10, 0.99)[1] == pytest.approx(25.188, rel=0.01)


# ---------------------------------------------------------------- 8-9. steady state and smoothing
def test_steady_state_gain():
    # a random walk observed directly: the scalar Riccati equation has a closed form
    F, H, Q, R = np.eye(1), np.eye(1), np.array([[1.0]]), np.array([[1.0]])
    K, Pm = call(ex.steady_state_gain, F, Q, H, R)
    assert Pm[0, 0] == pytest.approx((1 + np.sqrt(5)) / 2) and K[0, 0] == pytest.approx(Pm[0, 0] / (Pm[0, 0] + 1))
    xt, zs, F2, Q2 = simulate(T=300)
    xs, Ps = _load("solutions").run_kf(np.zeros(2), 100 * np.eye(2), zs, F2, Q2, H1, np.array([[1.0]]))
    K2, Pm2 = call(ex.steady_state_gain, F2, Q2, H1, np.array([[1.0]]))
    assert np.allclose(F2 @ Ps[-1] @ F2.T + Q2, Pm2, rtol=1e-6)


def test_rts_smoother():
    xt, zs, F, Q = simulate(T=600, seed=5)
    sol = _load("solutions")
    xs, Ps = sol.run_kf(np.zeros(2), 100 * np.eye(2), zs, F, Q, H1, np.array([[1.0]]))
    xss, Pss = call(ex.rts_smoother, xs, Ps, F, Q)
    assert np.allclose(xss[-1], xs[-1]) and np.allclose(Pss[-1], Ps[-1])
    ef = np.sqrt(np.mean((xs[50:-50, 0] - xt[50:-50, 0]) ** 2))
    es = np.sqrt(np.mean((xss[50:-50, 0] - xt[50:-50, 0]) ** 2))
    assert es < 0.85 * ef and np.all(np.diagonal(Pss, axis1=1, axis2=2) <= np.diagonal(Ps, axis1=1, axis2=2) + 1e-12)
