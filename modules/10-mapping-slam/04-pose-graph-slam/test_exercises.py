"""Tests for Lesson 10.4. Run:  pytest modules/10-mapping-slam/04-pose-graph-slam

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
    spec = importlib.util.spec_from_file_location(f"lesson_10_4_{name}", HERE / f"{name}.py")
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


OM = np.diag([1 / 0.05 ** 2, 1 / 0.05 ** 2, 1 / math.radians(2) ** 2])


def square_loop(n_side=5, noise=0.0, seed=0):
    """A square loop of 4·n_side poses, odometry edges between neighbours and one loop closure; the noisy
    odometry chain is the initial guess."""
    truth = []
    x = np.array([0.0, 0.0, 0.0])
    for k in range(4 * n_side):
        truth.append(x.copy())
        u = np.array([1.0, 0.0, math.pi / 2 if (k + 1) % n_side == 0 else 0.0])
        x = sol.t2v(sol.v2t(x) @ sol.v2t(u))
    truth = np.array(truth)
    g = np.random.default_rng(seed)
    edges, odo = [], []
    for k in range(len(truth) - 1):
        z = sol.relative_pose(truth[k], truth[k + 1]) + noise * g.normal(size=3) * [1, 1, 0.5]
        edges.append((k, k + 1, z, OM))
        odo.append(z)
    edges.append((len(truth) - 1, 0, sol.relative_pose(truth[-1], truth[0]), OM))
    return truth, edges, sol.chain_odometry(truth[0], odo)


def num_jac(f, x, eps=1e-6):
    x = np.asarray(x, float)
    J = np.zeros((3, 3))
    for k in range(3):
        d = np.zeros(3); d[k] = eps
        J[:, k] = (f(x + d) - f(x - d)) / (2 * eps)
    return J


# ---------------------------------------------------------------- 1-4
def test_v2t_t2v_round_trip():
    p = np.array([1.0, -2.0, 2.5])
    T = call(ex.v2t, p)
    assert np.allclose(T[:2, :2] @ [1, 0], [math.cos(2.5), math.sin(2.5)]) and np.allclose(T[2], [0, 0, 1])
    assert np.allclose(call(ex.t2v, T), p)


def test_relative_pose():
    a, b = (1.0, 1.0, math.pi / 2), (1.0, 3.0, math.pi)
    assert np.allclose(call(ex.relative_pose, a, b), [2.0, 0.0, math.pi / 2])


def test_edge_error_zero_and_wrapped():
    a, b = np.array([0.5, -1.0, 3.0]), np.array([2.0, 0.5, -3.0])
    assert np.allclose(call(ex.edge_error, a, b, sol.relative_pose(a, b)), 0, atol=1e-12)
    e = call(ex.edge_error, a, b, np.array([0.0, 0.0, 0.0]))
    assert -math.pi < e[2] <= math.pi


# ---------------------------------------------------------------- 5
def test_edge_jacobians_match_finite_differences():
    xi, xj, z = np.array([1.0, 2.0, 0.7]), np.array([2.5, 2.4, 1.2]), np.array([1.4, -0.3, 0.4])
    A, B = call(ex.edge_jacobians, xi, xj, z)
    assert np.allclose(A, num_jac(lambda p: sol.edge_error(p, xj, z), xi), atol=1e-6)
    assert np.allclose(B, num_jac(lambda p: sol.edge_error(xi, p, z), xj), atol=1e-6)


# ---------------------------------------------------------------- 6-8
def test_build_system_matches_reference():
    truth, edges, init = square_loop(3, noise=0.05, seed=1)
    H, b, chi2 = call(ex.build_system, init, edges)
    Hr, br, cr = sol.build_system(init, edges)
    assert np.allclose(H, Hr) and np.allclose(b, br) and chi2 == pytest.approx(cr)
    assert np.allclose(H, H.T)
    w = np.linspace(0.1, 1, len(edges))
    assert call(ex.build_system, init, edges, w)[2] == pytest.approx(sol.build_system(init, edges, w)[2])


def test_gauss_newton_step_keeps_the_anchor_and_lowers_chi2():
    truth, edges, init = square_loop(4, noise=0.05, seed=2)
    new, chi2 = call(ex.gauss_newton_step, init, edges)
    assert np.allclose(new[0], init[0])
    assert sol.build_system(new, edges)[2] < chi2
    ref, _ = sol.gauss_newton_step(init, edges)
    assert np.allclose(new, ref)


def test_optimize_closes_the_loop():
    truth, edges, init = square_loop(5, noise=0.03, seed=3)
    poses, hist = call(ex.optimize, init, edges)
    err_before = np.sqrt(np.mean(np.sum((init[:, :2] - truth[:, :2]) ** 2, axis=1)))
    err_after = np.sqrt(np.mean(np.sum((poses[:, :2] - truth[:, :2]) ** 2, axis=1)))
    assert err_after < err_before / 2 and hist[-1] < hist[0] and len(hist) <= 21
    perfect, edges0, _ = square_loop(5)
    p0, h0 = call(ex.optimize, perfect + [0, 0, 0.0], edges0)
    assert np.allclose(p0[:, :2], perfect[:, :2], atol=1e-9) and np.allclose(sol.wrap(p0[:, 2] - perfect[:, 2]), 0, atol=1e-9)
    assert h0[0] < 1e-12


# ---------------------------------------------------------------- 9-11
def test_chain_odometry():
    out = call(ex.chain_odometry, (0.0, 0.0, 0.0), [(1.0, 0.0, math.pi / 2), (1.0, 0.0, 0.0)])
    assert out.shape == (3, 3) and np.allclose(out[1], [1, 0, math.pi / 2]) and np.allclose(out[2], [1, 1, math.pi / 2])


def test_cauchy_weight():
    Om = np.diag([4.0, 4.0, 1.0])
    assert call(ex.cauchy_weight, [0, 0, 0], Om) == pytest.approx(1.0)
    assert call(ex.cauchy_weight, [0.5, 0, 0], Om, 1.0) == pytest.approx(0.5)
    assert call(ex.cauchy_weight, [5.0, 0, 0], Om, 2.0) == pytest.approx(1 / 26)


def test_marginal_covariance_grows_away_from_the_anchor():
    truth, edges, _ = square_loop(5)
    H, _, _ = sol.build_system(truth, edges)
    C1 = call(ex.marginal_covariance, H, 1)
    C10 = call(ex.marginal_covariance, H, 10)
    assert C1.shape == (3, 3) and np.trace(C10[:2, :2]) > np.trace(C1[:2, :2])
    # without the loop closure, the far end is less certain still
    H2, _, _ = sol.build_system(truth, edges[:-1])
    assert np.trace(sol.marginal_covariance(H2, 19)[:2, :2]) > np.trace(sol.marginal_covariance(H, 19)[:2, :2])
