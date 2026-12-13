"""Tests for Lesson 13.1. Run:  pytest modules/13-advanced-control/01-mpc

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
    spec = importlib.util.spec_from_file_location(f"lesson_13_1_{name}", HERE / f"{name}.py")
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
A2 = np.array([[1.0, DT], [0.0, 1.0]])                  # a double integrator: position, velocity
B2 = np.array([[DT * DT / 2], [DT]])


def random_system(seed=0, n=3, m=2):
    rng = np.random.default_rng(seed)
    return rng.normal(0, 0.5, (n, n)) + np.eye(n), rng.normal(0, 1, (n, m))


def simulate(A, B, x0, U, m):
    xs, x = [], np.asarray(x0, float)
    for k in range(len(U) // m):
        x = A @ x + B @ U[k * m:(k + 1) * m]
        xs.append(x)
    return np.concatenate(xs)


def kkt_box(H, f, z, lo, hi, tol=1e-5):
    g = H @ z + f
    at_lo, at_hi = z <= lo + 1e-7, z >= hi - 1e-7
    free = ~at_lo & ~at_hi
    return np.all(np.abs(g[free]) < tol) and np.all(g[at_lo] > -tol) and np.all(g[at_hi] < tol)


def test_prediction_matrices():
    A, B = random_system()
    Phi, Gam = call(ex.prediction_matrices, A, B, 5)
    assert Phi.shape == (15, 3) and Gam.shape == (15, 10)
    rng = np.random.default_rng(1)
    x0, U = rng.normal(size=3), rng.normal(size=10)
    assert np.allclose(Phi @ x0 + Gam @ U, simulate(A, B, x0, U, 2))
    assert np.allclose(Gam[:3, 2:], 0)                   # x_1 does not depend on u_1 ...


def test_mpc_cost_matrices():
    A, B = random_system(2)
    Q, R, P = np.diag([1.0, 2.0, 0.5]), np.diag([0.3, 0.1]), np.diag([5.0, 4.0, 3.0])
    N = 4
    H, F = call(ex.mpc_cost_matrices, A, B, Q, R, P, N)
    rng = np.random.default_rng(3)
    x0 = rng.normal(size=3)

    def J(U):
        X = simulate(A, B, x0, U, 2).reshape(N, 3)
        xs = np.vstack([x0, X])
        c = sum(xs[k] @ Q @ xs[k] + U[2 * k:2 * k + 2] @ R @ U[2 * k:2 * k + 2] for k in range(N))
        return c + X[-1] @ P @ X[-1]

    for _ in range(3):
        U = rng.normal(size=8)
        assert np.isclose(J(U) - J(np.zeros(8)), 0.5 * U @ H @ U + (F @ x0) @ U)
    assert np.allclose(H, H.T)


def test_unconstrained_mpc_with_terminal_cost_is_lqr():
    Q, R = np.diag([1.0, 0.1]), np.array([[0.05]])
    K, P = sol.dlqr(A2, B2, Q, R)
    for N in (1, 5, 20):
        Km = call(ex.unconstrained_mpc_gain, A2, B2, Q, R, P, N)
        assert Km.shape == (1, 2) and np.allclose(Km, K, atol=1e-8)


def test_riccati_gains_match_the_qp():
    A, B = random_system(4)
    Q, R = np.eye(3), 0.5 * np.eye(2)
    Ks = call(ex.riccati_gains, A, B, Q, R, Q, 8)
    assert len(Ks) == 8 and Ks[0].shape == (2, 3)
    assert np.allclose(Ks[0], sol.unconstrained_mpc_gain(A, B, Q, R, Q, 8), atol=1e-8)
    assert np.allclose(Ks[-1], sol.unconstrained_mpc_gain(A, B, Q, R, Q, 1), atol=1e-8)


def test_box_qp():
    rng = np.random.default_rng(5)
    M = rng.normal(size=(6, 6))
    H = M @ M.T + 0.5 * np.eye(6)
    f = rng.normal(size=6) * 3
    lo, hi = -np.ones(6) * 0.4, np.ones(6) * 0.4
    z, it = call(ex.box_qp, H, f, lo, hi, tol=1e-10)
    assert np.all(z >= lo - 1e-12) and np.all(z <= hi + 1e-12)
    assert kkt_box(H, f, z, lo, hi) and 1 <= it < 5000
    # with loose bounds it is the unconstrained minimum
    z2, _ = call(ex.box_qp, H, f, -1e3 * np.ones(6), 1e3 * np.ones(6), tol=1e-11)
    assert np.allclose(z2, -np.linalg.solve(H, f), atol=1e-6)


def test_qp_admm_matches_box_qp_and_handles_general_rows():
    rng = np.random.default_rng(6)
    M = rng.normal(size=(5, 5))
    H = M @ M.T + np.eye(5)
    f = rng.normal(size=5) * 3
    lo, hi = -0.3 * np.ones(5), 0.3 * np.ones(5)
    z, y, it, ok = call(ex.qp_admm, H, f, np.eye(5), lo, hi, eps=1e-8)
    zb, _ = sol.box_qp(H, f, lo, hi, tol=1e-12)
    assert ok and np.allclose(z, zb, atol=1e-5)
    # an equality (sum z = 1) and an inequality (z_0 - z_1 >= 0.5)
    G = np.vstack([np.ones(5), [1, -1, 0, 0, 0]])
    z, y, it, ok = call(ex.qp_admm, H, f, G, np.array([1.0, 0.5]), np.array([1.0, np.inf]), eps=1e-8)
    assert ok and np.isclose(z.sum(), 1, atol=1e-6) and z[0] - z[1] >= 0.5 - 1e-6
    assert np.allclose(H @ z + f + G.T @ y, 0, atol=1e-6)
    # warm-started from the answer, it stops almost at once
    _, _, it2, ok2 = call(ex.qp_admm, H, f, G, np.array([1.0, 0.5]), np.array([1.0, np.inf]), eps=1e-8, z0=z, y0=y)
    assert ok2 and it2 < it / 3


def test_state_constraints():
    A, B = random_system(7)
    Phi, Gam = sol.prediction_matrices(A, B, 6)
    C = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 1.0]])
    rng = np.random.default_rng(8)
    x0 = rng.normal(size=3)
    G, lo, hi = call(ex.state_constraints, Phi, Gam, x0, C, np.array([-1.0, -2.0]), np.array([1.0, 0.5]))
    assert G.shape == (12, 12) and lo.shape == (12,)
    for _ in range(5):
        U = rng.normal(size=12) * 0.3
        X = simulate(A, B, x0, U, 2).reshape(6, 3)
        CX = (X @ C.T).ravel()
        assert np.allclose(G @ U - lo, CX - np.tile([-1.0, -2.0], 6))
        assert np.allclose(hi - G @ U, np.tile([1.0, 0.5], 6) - CX)


def test_mpc_step_respects_limits():
    Q, R = np.diag([10.0, 1.0]), np.array([[0.01]])
    _, P = sol.dlqr(A2, B2, Q, R)
    x0 = np.array([-3.0, 0.0])                           # far from the target: push as hard as allowed
    u0, U, X, info = call(ex.mpc_step, A2, B2, Q, R, P, 30, x0, 2.0)
    assert np.isclose(u0[0], 2.0, atol=1e-6) and np.all(np.abs(U) <= 2 + 1e-9) and X.shape == (30, 2)
    assert np.allclose(X.ravel(), sol.prediction_matrices(A2, B2, 30)[0] @ x0 + sol.prediction_matrices(A2, B2, 30)[1] @ U)
    # and a speed limit of 0.8 m/s
    u0, U, X, info = call(ex.mpc_step, A2, B2, Q, R, P, 30, x0, 2.0, np.array([[0.0, 1.0]]), np.array([-0.8]), np.array([0.8]))
    assert info["converged"] and np.all(np.abs(X[:, 1]) <= 0.8 + 1e-4) and np.all(np.abs(U) <= 2 + 1e-4)
    assert X[:, 1].max() > 0.79                          # it uses the whole speed limit


def test_unicycle_jacobians():
    s, u, dt = np.array([0.5, -0.2, 0.7]), np.array([1.2, -0.4]), 0.1
    A, B, c = call(ex.unicycle_jacobians, s, u, dt)
    assert np.allclose(A @ s + B @ u + c, sol.unicycle_step(s, u, dt))
    eps = 1e-6
    for j in range(3):
        d = np.zeros(3); d[j] = eps
        assert np.allclose(A[:, j], (sol.unicycle_step(s + d, u, dt) - sol.unicycle_step(s - d, u, dt)) / (2 * eps), atol=1e-7)
    for j in range(2):
        d = np.zeros(2); d[j] = eps
        assert np.allclose(B[:, j], (sol.unicycle_step(s, u + d, dt) - sol.unicycle_step(s, u - d, dt)) / (2 * eps), atol=1e-7)


def test_ltv_prediction():
    rng = np.random.default_rng(9)
    N = 5
    As = [np.eye(3) + 0.2 * rng.normal(size=(3, 3)) for _ in range(N)]
    Bs = [rng.normal(size=(3, 2)) for _ in range(N)]
    cs = [rng.normal(size=3) for _ in range(N)]
    Phi, Gam, w = call(ex.ltv_prediction, As, Bs, cs)
    x0, U = rng.normal(size=3), rng.normal(size=2 * N)
    x, xs = x0, []
    for k in range(N):
        x = As[k] @ x + Bs[k] @ U[2 * k:2 * k + 2] + cs[k]
        xs.append(x)
    assert np.allclose(Phi @ x0 + Gam @ U + w, np.concatenate(xs))
    A, B = random_system(10)
    P2, G2, w2 = call(ex.ltv_prediction, [A] * 4, [B] * 4, [np.zeros(3)] * 4)
    P1, G1 = sol.prediction_matrices(A, B, 4)
    assert np.allclose(P2, P1) and np.allclose(G2, G1) and np.allclose(w2, 0)


def test_obstacle_halfplane():
    a, b = call(ex.obstacle_halfplane, np.array([3.0, 4.0]), np.array([0.0, 0.0]), 2.0)
    assert np.allclose(a, [0.6, 0.8]) and np.isclose(b, 2.0)
    a, b = call(ex.obstacle_halfplane, np.array([1.0, 5.0]), np.array([1.0, 1.0]), 0.5)
    assert np.allclose(a, [0, 1]) and np.isclose(b, 1.5)
    # every point of the half-plane is outside the circle
    rng = np.random.default_rng(11)
    for p in rng.normal(size=(200, 2)) * 4:
        if a @ p >= b:
            assert np.linalg.norm(p - [1.0, 1.0]) >= 0.5 - 1e-12
