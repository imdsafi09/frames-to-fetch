"""Tests for Lesson 13.3. Run:  pytest modules/13-advanced-control/03-imitation-learning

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
    spec = importlib.util.spec_from_file_location(f"lesson_13_3_{name}", HERE / f"{name}.py")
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


DT = 0.1
A2 = np.array([[1.0, DT], [0.0, 1.0]])
B2 = np.array([[DT * DT / 2], [DT]])


def test_frenet_errors():
    s = np.linspace(0, 10, 1001)
    path = np.column_stack([s, np.zeros_like(s)])               # the x axis, heading 0
    e, psi, i = call(ex.frenet_errors, np.array([[3.0, 0.4], [7.0, -0.2]]), np.array([0.1, -3.1]), path, np.zeros_like(s))
    assert np.allclose(e, [0.4, -0.2]) and np.allclose(psi, [0.1, -3.1]) and list(i) == [300, 700]
    # a road heading north: being east of it is to its right
    path2 = np.column_stack([np.zeros_like(s), s])
    e, psi, _ = call(ex.frenet_errors, np.array([[0.5, 5.0]]), np.array([np.pi]), path2, np.full_like(s, np.pi / 2))
    assert np.isclose(e[0], -0.5) and np.isclose(psi[0], np.pi / 2)
    # heading errors are wrapped
    _, psi, _ = call(ex.frenet_errors, np.array([[1.0, 0.0]]), np.array([6.0]), path, np.zeros_like(s))
    assert np.isclose(psi[0], 6.0 - 2 * np.pi)


def test_lane_keeping():
    w = call(ex.lane_keeping, np.array([0.2, -0.2, 0.0, 0.0]), np.array([0.0, 0.0, 0.1, 0.0]), np.array([0.0, 0.0, 0.0, 0.5]),
             2.0, 1.5, 3.0, 2.0)
    assert np.allclose(w, [-0.3, 0.3, -0.3, 1.0])
    assert np.isclose(call(ex.lane_keeping, 10.0, 0.0, 0.0, 2.0, 1.5, 3.0, 2.0), -2.0)       # clipped


def test_scaled_inputs():
    X = call(ex.scaled_inputs, [np.array([1.0, 2.0]), np.array([0.5, -0.5])], [2.0, 0.5])
    assert X.shape == (2, 2) and np.allclose(X, [[0.5, 1.0], [1.0, -1.0]])

def test_rbf_features():
    C = np.array([[0.0, 0.0], [1.0, 0.0]])
    Phi = call(ex.rbf_features, np.array([[0.0, 0.0], [0.5, 0.0]]), C, 0.5)
    assert Phi.shape == (2, 3)
    assert np.allclose(Phi[:, -1], 1) and np.isclose(Phi[0, 0], 1.0)
    assert np.isclose(Phi[0, 1], np.exp(-1 / (2 * 0.25))) and np.isclose(Phi[1, 0], Phi[1, 1])


def test_ridge_fit():
    rng = np.random.default_rng(1)
    Phi = rng.normal(size=(40, 5))
    W = rng.normal(size=(5, 2))
    assert np.allclose(call(ex.ridge_fit, Phi, Phi @ W, 1e-12), W, atol=1e-8)
    w1 = call(ex.ridge_fit, Phi, Phi @ W[:, 0], 10.0)
    assert w1.shape == (5,) and np.linalg.norm(w1) < np.linalg.norm(W[:, 0])     # shrunk towards zero
    assert np.allclose(w1, np.linalg.solve(Phi.T @ Phi + 10 * np.eye(5), Phi.T @ (Phi @ W[:, 0])))


def test_mixed_action():
    rng = np.random.default_rng(2)
    ue, ul = np.ones(20000), np.zeros(20000)
    assert np.all(call(ex.mixed_action, ue, ul, 1.0, rng) == 1) and np.all(call(ex.mixed_action, ue, ul, 0.0, rng) == 0)
    assert np.isclose(call(ex.mixed_action, ue, ul, 0.3, rng).mean(), 0.3, atol=0.015)


def test_knn_policy():
    Xd = np.array([[0.0, 1.0], [0.0, -1.0], [5.0, 0.0]])
    Ud = np.array([[0.0, 1.0], [0.0, -1.0], [1.0, 0.0]])
    q = np.array([[0.1, 0.9], [0.1, -0.8], [0.0, 0.01]])
    assert np.allclose(call(ex.knn_policy, q, Xd, Ud, 1), Ud[[0, 1, 0]])
    assert np.allclose(call(ex.knn_policy, q[2:], Xd, Ud, 2), [[0.0, 0.0]])            # k = 2 averages the two modes


def test_gain_mismatch():
    Q, R = np.diag([2.0, 0.5]), np.array([[0.1]])
    K, _ = sol.dlqr(A2, B2, Q, R)
    assert call(ex.gain_mismatch, np.log([2.0, 0.5]), K, A2, B2, R) < 1e-8
    assert call(ex.gain_mismatch, np.log([20.0, 0.5]), K, A2, B2, R) > 0.1


def test_fit_cost_weights_recovers_q():
    Q, R = np.diag([2.0, 0.5]), np.array([[0.1]])
    K, _ = sol.dlqr(A2, B2, Q, R)
    q, m = call(ex.fit_cost_weights, K, A2, B2, R, np.zeros(2))
    assert m < 2e-3 and np.allclose(np.exp(q), [2.0, 0.5], rtol=0.03)
