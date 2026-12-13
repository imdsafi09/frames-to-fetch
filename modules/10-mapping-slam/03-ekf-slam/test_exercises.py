"""Tests for Lesson 10.3. Run:  pytest modules/10-mapping-slam/03-ekf-slam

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
    spec = importlib.util.spec_from_file_location(f"lesson_10_3_{name}", HERE / f"{name}.py")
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


Q = np.diag([0.1 ** 2, math.radians(2) ** 2])
M = np.diag([0.1 ** 2, math.radians(5) ** 2])


def state_with_two_landmarks():
    mu = np.array([1.0, 2.0, 0.3, 4.0, 3.0, 0.0, 6.0])
    A = np.random.default_rng(0).normal(size=(7, 7))
    return mu, 0.05 * A @ A.T + 0.01 * np.eye(7)


def num_jac(f, x, eps=1e-6):
    x = np.asarray(x, float)
    f0 = np.asarray(f(x))
    J = np.zeros((len(f0), len(x)))
    for k in range(len(x)):
        d = np.zeros(len(x)); d[k] = eps
        J[:, k] = (np.asarray(f(x + d)) - np.asarray(f(x - d))) / (2 * eps)
    return J


# ---------------------------------------------------------------- 1-3
def test_motion_model():
    p = call(ex.motion_model, (1.0, 2.0, math.pi / 2), (2.0, 1.0), 0.5)
    assert np.allclose(p, [1.0, 3.0, math.pi / 2 + 0.5])
    p = call(ex.motion_model, (0.0, 0.0, 3.0), (0.0, 1.0), 1.0)
    assert -math.pi < p[2] <= math.pi and p[2] == pytest.approx(4.0 - 2 * math.pi)


def test_motion_jacobians_match_finite_differences():
    pose, u, dt = np.array([1.0, 2.0, 0.7]), np.array([0.8, -0.3]), 0.2
    G, V = call(ex.motion_jacobians, pose, u, dt)
    assert np.allclose(G, num_jac(lambda p: sol.motion_model(p, u, dt), pose), atol=1e-6)
    assert np.allclose(V, num_jac(lambda uu: sol.motion_model(pose, uu, dt), u), atol=1e-6)


def test_predict_touches_only_the_robot():
    mu, S = state_with_two_landmarks()
    mu2, S2 = call(ex.predict, mu, S, (1.0, 0.2), 0.1, M)
    G, V = sol.motion_jacobians(mu[:3], (1.0, 0.2), 0.1)
    assert np.allclose(mu2[3:], mu[3:]) and np.allclose(S2[3:, 3:], S[3:, 3:])
    assert np.allclose(S2[:3, :3], G @ S[:3, :3] @ G.T + V @ M @ V.T)
    assert np.allclose(S2[:3, 3:], G @ S[:3, 3:]) and np.allclose(S2, S2.T)
    assert np.allclose(mu, state_with_two_landmarks()[0])          # inputs not modified


# ---------------------------------------------------------------- 4-6
def test_observe():
    mu = np.array([1.0, 1.0, math.pi / 2, 1.0, 3.0, 4.0, 1.0])
    assert np.allclose(call(ex.observe, mu, 0), [2.0, 0.0])
    assert np.allclose(call(ex.observe, mu, 1), [3.0, -math.pi / 2])


def test_observation_jacobian_matches_finite_differences():
    mu, _ = state_with_two_landmarks()
    for j in (0, 1):
        H = call(ex.observation_jacobian, mu, j)
        assert H.shape == (2, 7)
        assert np.allclose(H, num_jac(lambda m: sol.observe(m, j), mu), atol=1e-6)


def test_update_shrinks_uncertainty_and_wraps():
    mu, S = state_with_two_landmarks()
    z = sol.observe(mu, 0) + np.array([0.05, 0.02])
    mu2, S2 = call(ex.update, mu, S, z, 0, Q)
    assert np.trace(S2) < np.trace(S) and np.allclose(S2, S2.T)
    assert np.all(np.linalg.eigvalsh(S2) > 0)
    H = sol.observation_jacobian(mu, 0)
    K = S @ H.T @ np.linalg.inv(H @ S @ H.T + Q)
    assert np.allclose(mu2, mu + K @ (z - sol.observe(mu, 0)))
    # a bearing just across ±π must give a small innovation, not one of 2π
    mu3 = np.array([0.0, 0.0, 0.0, -2.0, 0.001])
    S3 = np.diag([0.01, 0.01, 0.01, 0.1, 0.1])
    mu4, _ = call(ex.update, mu3, S3, np.array([2.0, -math.pi + 0.001]), 0, Q)
    assert np.linalg.norm(mu4 - mu3) < 0.1


# ---------------------------------------------------------------- 7
def test_add_landmark():
    mu = np.array([1.0, 2.0, math.pi / 2])
    S = np.diag([0.04, 0.09, 0.01])
    mu2, S2 = call(ex.add_landmark, mu, S, np.array([2.0, -math.pi / 2]), Q)
    assert np.allclose(mu2, [1.0, 2.0, math.pi / 2, 3.0, 2.0])
    assert S2.shape == (5, 5) and np.allclose(S2, S2.T) and np.allclose(S2[:3, :3], S)
    # by sampling: the landmark's covariance and its correlation with the robot
    g = np.random.default_rng(1)
    P = g.multivariate_normal(mu, S, 200000)
    Z = g.multivariate_normal([2.0, -math.pi / 2], Q, 200000)
    L = np.c_[P[:, 0] + Z[:, 0] * np.cos(P[:, 2] + Z[:, 1]), P[:, 1] + Z[:, 0] * np.sin(P[:, 2] + Z[:, 1])]
    C = np.cov(np.c_[P, L].T)
    assert np.allclose(S2, C, atol=4e-3)


# ---------------------------------------------------------------- 8-10
def test_associate():
    mu = np.array([0.0, 0.0, 0.0, 3.0, 0.0, 3.0, 1.0])
    S = np.diag([1e-4, 1e-4, 1e-4, 0.01, 0.01, 0.01, 0.01])
    j, d2 = call(ex.associate, mu, S, sol.observe(mu, 1) + [0.02, 0.0], Q)
    assert j == 1 and d2 < 1
    j, d2 = call(ex.associate, mu, S, np.array([6.0, 1.0]), Q)
    assert j == -1 and d2 > 9.21
    assert call(ex.associate, np.zeros(3), np.eye(3), np.array([1.0, 0.0]), Q)[0] == -1


def test_associate_uses_the_covariance():
    # landmark 0 is closer in metres but very certain; landmark 1 is farther but very uncertain
    mu = np.array([0.0, 0.0, 0.0, 3.0, 0.3, 3.0, -0.6])
    S = np.diag([1e-6, 1e-6, 1e-6, 1e-4, 1e-4, 1.0, 1.0])
    j, _ = call(ex.associate, mu, S, np.array([3.0, 0.0]), Q)
    assert j == 1


def test_nees():
    assert call(ex.nees, [1.0, 2.0], np.diag([1.0, 4.0])) == pytest.approx(2.0)
    g = np.random.default_rng(2)
    P = np.array([[2.0, 0.5], [0.5, 1.0]])
    vals = [sol.nees(e, P) for e in g.multivariate_normal([0, 0], P, 4000)]
    assert np.mean(vals) == pytest.approx(2.0, abs=0.15)


def test_landmark_difference_cov():
    S = np.eye(7) * 4.0
    S[3:5, 5:7] = S[5:7, 3:5] = np.eye(2) * 3.9
    D = call(ex.landmark_difference_cov, S, 0, 1)
    assert np.allclose(D, np.eye(2) * 0.2)
