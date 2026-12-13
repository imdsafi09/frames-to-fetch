"""Tests for Lesson 13.2. Run:  pytest modules/13-advanced-control/02-reinforcement-learning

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
    spec = importlib.util.spec_from_file_location(f"lesson_13_2_{name}", HERE / f"{name}.py")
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


def chain_mdp():
    """Five states in a row; action 0 steps left, 1 right (walls at the ends). Reaching or staying in state 4 pays 1."""
    S, A = 5, 2
    nxt = np.zeros((S, A, 1), int)
    for s in range(S):
        nxt[s, 0, 0] = max(s - 1, 0)
        nxt[s, 1, 0] = min(s + 1, S - 1)
    R = (nxt[:, :, 0] == 4).astype(float)
    return nxt, np.ones((S, A, 1)), R


def test_interp_weights():
    lows, highs, counts = np.array([-1.0, 0.0]), np.array([1.0, 3.0]), np.array([5, 4])
    rng = np.random.default_rng(0)
    x = rng.uniform([-1, 0], [1, 3], (50, 2))
    idx, w = call(ex.interp_weights, x, lows, highs, counts)
    assert idx.shape == (50, 4) and np.allclose(w.sum(1), 1) and np.all(w >= -1e-12)
    # a linear function on the nodes is interpolated exactly
    g0, g1 = np.meshgrid(np.linspace(-1, 1, 5), np.linspace(0, 3, 4), indexing="ij")
    f = (2 * g0 - 3 * g1 + 1).ravel()
    assert np.allclose((w * f[idx]).sum(1), 2 * x[:, 0] - 3 * x[:, 1] + 1)
    # a node gets all the weight; outside points are clipped
    idx, w = call(ex.interp_weights, np.array([[0.5, 2.0], [5.0, -1.0]]), lows, highs, counts)
    assert np.isclose((w[0] * f[idx[0]]).sum(), 2 * 0.5 - 6 + 1) and np.isclose((w[1] * f[idx[1]]).sum(), 2 * 1 + 1)
    # one dimension, at the upper end
    idx, w = call(ex.interp_weights, np.array([[1.0]]), [0.0], [1.0], [3])
    assert np.isclose(w[0][idx[0] == 2].sum(), 1.0)


def test_grid_index():
    i = call(ex.grid_index, np.array([[-1.0, 0.0], [1.0, 3.0], [0.1, 1.4], [9.0, -9.0]]), [-1.0, 0.0], [1.0, 3.0], [5, 4])
    assert list(i) == [0, 19, 2 * 4 + 1, 4 * 4 + 0]


def test_bellman_backup():
    nxt = np.array([[[0, 1], [1, 1]], [[0, 0], [1, 0]]])
    w = np.array([[[0.5, 0.5], [1.0, 0.0]], [[1.0, 0.0], [0.25, 0.75]]])
    R = np.array([[1.0, 0.0], [0.0, 2.0]])
    Q = call(ex.bellman_backup, nxt, w, R, np.array([10.0, 20.0]), 0.5)
    assert np.allclose(Q, [[1 + 0.5 * 15, 0.5 * 20], [0.5 * 10, 2 + 0.5 * (0.25 * 20 + 0.75 * 10)]])


def test_value_iteration():
    nxt, w, R = chain_mdp()
    V, pi, it = call(ex.value_iteration, nxt, w, R, 0.9, tol=1e-10)
    assert np.allclose(V, [7.29, 8.1, 9.0, 10.0, 10.0], atol=1e-6)
    assert np.all(pi[:4] == 1) and it > 10


def test_epsilon_greedy():
    rng = np.random.default_rng(1)
    Q = np.array([[0.0, 2.0, 2.0], [5.0, 1.0, 0.0]])
    a = call(ex.epsilon_greedy, Q, 0.0, rng)
    assert list(a) == [1, 0]
    a = call(ex.epsilon_greedy, np.tile([[0.0, 9.0, 0.0]], (30000, 1)), 1.0, rng)
    assert np.allclose(np.bincount(a, minlength=3) / 30000, 1 / 3, atol=0.015)
    a = call(ex.epsilon_greedy, np.tile([[0.0, 9.0, 0.0]], (30000, 1)), 0.3, rng)
    assert np.isclose(np.mean(a == 1), 0.7 + 0.1, atol=0.015)


def test_q_learning_update():
    Q = np.zeros((3, 2))
    Q[2] = [1.0, 4.0]
    td = call(ex.q_learning_update, Q, np.array([0, 1]), np.array([1, 0]), np.array([1.0, 0.5]), np.array([2, 2]),
              np.array([False, True]), 0.5, 0.9)
    assert np.allclose(td, [1 + 0.9 * 4, 0.5])
    assert np.isclose(Q[0, 1], 0.5 * 4.6) and np.isclose(Q[1, 0], 0.25)
    # repeated pairs add up, both computed from the same old Q
    Q = np.zeros((2, 1))
    call(ex.q_learning_update, Q, np.array([0, 0]), np.array([0, 0]), np.array([1.0, 1.0]), np.array([1, 1]),
         np.array([True, True]), 0.5, 0.9)
    assert np.isclose(Q[0, 0], 1.0)


def test_returns():
    r = [1.0, 0.0, 2.0, -1.0]
    assert np.isclose(call(ex.discounted_return, r, 0.5), 1 + 0.5 * 0 + 0.25 * 2 - 0.125)
    G = call(ex.returns_to_go, r, 0.5)
    assert np.allclose(G, [sol.discounted_return(r[t:], 0.5) for t in range(4)])


def test_gaussian_logprob_grad():
    rng = np.random.default_rng(2)
    theta, X, U, sigma = rng.normal(size=3), rng.normal(size=(6, 3)), rng.normal(size=6), 0.7
    g = call(ex.gaussian_logprob_grad, theta, X, U, sigma)
    logp = lambda th: -0.5 * ((U - X @ th) / sigma) ** 2
    eps = 1e-6
    for j in range(3):
        d = np.zeros(3); d[j] = eps
        assert np.allclose(g[:, j], (logp(theta + d) - logp(theta - d)) / (2 * eps), atol=1e-6)


def test_reinforce_gradient_is_unbiased():
    # a one-step problem: x = 1, reward -(u - 2)^2. The true gradient of the expected reward is -2 (theta - 2).
    rng = np.random.default_rng(3)
    theta, sigma, E = np.array([0.5]), 0.5, 40000
    U = theta[0] + sigma * rng.normal(size=(E, 1))
    Xs, Rs = np.ones((E, 1, 1)), -(U - 2.0) ** 2
    g_b = call(ex.reinforce_gradient, Xs, U, Rs, theta, sigma, 0.99, baseline=True)
    g_n = call(ex.reinforce_gradient, Xs, U, Rs, theta, sigma, 0.99, baseline=False)
    assert np.isclose(g_b[0], 3.0, atol=0.06) and np.isclose(g_n[0], 3.0, atol=0.3)
    # several steps: the shapes line up
    g = call(ex.reinforce_gradient, rng.normal(size=(4, 7, 2)), rng.normal(size=(4, 7)), rng.normal(size=(4, 7)),
             np.zeros(2), 1.0, 0.9)
    assert g.shape == (2,)


def test_ars_update():
    theta = np.array([1.0, -1.0])
    deltas = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    rp, rm = np.array([3.0, 0.0, 1.0]), np.array([1.0, 2.0, -5.0])
    new = call(ex.ars_update, theta, deltas, rp, rm, 0.1, 2)          # keeps directions 0 (max 3) and 1 (max 2)
    sR = np.std([3.0, 0.0, 1.0, 2.0])
    assert np.allclose(new, theta + 0.1 / (2 * sR) * (2.0 * deltas[0] - 2.0 * deltas[1]))
    same = call(ex.ars_update, theta, deltas, np.ones(3), np.ones(3), 0.1, 3)
    assert np.allclose(same, theta)
