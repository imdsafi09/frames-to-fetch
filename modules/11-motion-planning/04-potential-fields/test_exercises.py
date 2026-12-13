"""Tests for Lesson 11.4. Run:  pytest modules/11-motion-planning/04-potential-fields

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
    spec = importlib.util.spec_from_file_location(f"lesson_11_4_{name}", HERE / f"{name}.py")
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


GOAL = np.array([9.0, 5.0])
# a cup opening towards the start, with the goal behind its back wall
CUP = [("rect", 5.0, 3.0, 5.4, 7.0), ("rect", 3.0, 6.6, 5.4, 7.0), ("rect", 3.0, 3.0, 5.4, 3.4)]
FIELD = dict(zeta=1.0, d_star=2.0, eta=1.0, rho0=1.0)


def num_grad(f, q, h=1e-6):
    q = np.asarray(q, float)
    return np.array([(f(q + h * e) - f(q - h * e)) / (2 * h) for e in np.eye(len(q))])


def collision_free(path, obstacles):
    return all(sol.closest_point(q, o)[0] > 0 for q in path for o in obstacles)


def test_closest_point():
    rho, p = call(ex.closest_point, np.array([5.0, 0.0]), ("circle", 1.0, 0.0, 1.0))
    assert rho == pytest.approx(3.0) and np.allclose(p, [2.0, 0.0])
    rho, p = call(ex.closest_point, np.array([4.0, 6.0]), ("rect", 0.0, 0.0, 2.0, 3.0))
    assert rho == pytest.approx(math.hypot(2, 3)) and np.allclose(p, [2.0, 3.0])
    rho, p = call(ex.closest_point, np.array([1.0, 5.0]), ("rect", 0.0, 0.0, 2.0, 3.0))
    assert rho == pytest.approx(2.0) and np.allclose(p, [1.0, 3.0])
    rho, p = call(ex.closest_point, np.array([1.0, 1.0]), ("rect", 0.0, 0.0, 2.0, 3.0))
    assert rho == 0.0 and np.allclose(p, [1.0, 1.0])
    rho, _ = call(ex.closest_point, np.array([1.2, 0.1]), ("circle", 1.0, 0.0, 1.0))
    assert rho == 0.0


def test_attractive_potential_and_force():
    g = np.array([1.0, 2.0])
    for q in ([1.5, 2.5], [2.0, 1.0], [6.0, -3.0], [-4.0, 9.0]):
        q = np.array(q)
        F = call(ex.attractive_force, q, g, 1.5, 2.0)
        expected = -num_grad(lambda x: sol.attractive_potential(x, g, 1.5, 2.0), q)
        assert np.allclose(F, expected, atol=1e-5), "attractive_force must equal -grad of the attractive potential"
        assert call(ex.attractive_potential, q, g, 1.5, 2.0) == pytest.approx(sol.attractive_potential(q, g, 1.5, 2.0))
    # continuous at d_star, and the force is capped beyond it
    below = call(ex.attractive_potential, g + [1.999999, 0.0], g, 1.0, 2.0)
    above = call(ex.attractive_potential, g + [2.000001, 0.0], g, 1.0, 2.0)
    assert below == pytest.approx(above, abs=1e-4) and below == pytest.approx(2.0, abs=1e-4)
    assert np.linalg.norm(call(ex.attractive_force, g + [30.0, 40.0], g, 1.0, 2.0)) == pytest.approx(2.0)


def test_repulsive_potential_and_force():
    assert call(ex.repulsive_potential, 1.5, 1.0, 1.0) == 0.0
    assert call(ex.repulsive_potential, 0.0, 1.0, 1.0) == math.inf
    assert call(ex.repulsive_potential, 0.5, 2.0, 1.0) == pytest.approx(1.0)
    obs = ("circle", 0.0, 0.0, 1.0)
    for q in ([1.4, 0.3], [-0.2, 1.6], [1.1, -1.0]):
        q = np.array(q)
        _, p = sol.closest_point(q, obs)
        F = call(ex.repulsive_force, q, p, 0.7, 1.0)
        expected = -num_grad(lambda x: sol.repulsive_potential(sol.closest_point(x, obs)[0], 0.7, 1.0), q)
        assert np.allclose(F, expected, rtol=1e-4, atol=1e-6), "repulsive_force must equal -grad of the repulsive potential"
    assert np.allclose(call(ex.repulsive_force, np.array([3.0, 0.0]), np.array([1.0, 0.0]), 1.0, 1.0), 0.0)


def test_total_force_is_minus_the_gradient_of_the_potential():
    obstacles = [("circle", 4.0, 4.0, 1.0), ("rect", 6.0, 1.0, 7.0, 3.0)]
    for q in ([5.3, 4.2], [5.5, 2.5], [3.0, 2.0], [8.0, 8.0]):
        q = np.array(q)
        F = call(ex.total_force, q, GOAL, obstacles, **FIELD)
        U = lambda x: sol.potential(x, GOAL, obstacles, **FIELD)
        assert np.allclose(F, -num_grad(U, q), rtol=1e-4, atol=1e-5)
        assert call(ex.potential, q, GOAL, obstacles, **FIELD) == pytest.approx(U(q))


def test_descend_reaches_the_goal_around_an_obstacle():
    obstacles = [("circle", 5.0, 5.4, 1.0)]
    path, status = call(ex.descend, np.array([1.0, 5.0]), GOAL, obstacles, step=0.05, **FIELD)
    assert status == "goal"
    assert np.linalg.norm(path[-1] - GOAL) < 0.1 and np.allclose(path[0], [1.0, 5.0])
    assert collision_free(path, obstacles)
    steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
    assert np.allclose(steps, 0.05), "every step should have length `step`"


def test_descend_gets_stuck_in_a_cup():
    path, status = call(ex.descend, np.array([4.0, 5.0]), GOAL, CUP, step=0.05, **FIELD)
    assert status == "stuck"
    assert 3.4 < path[-1][0] < 5.0 and 3.4 < path[-1][1] < 6.6, "it should stay trapped inside the cup"
    path, status = call(ex.descend, np.array([1.0, 9.0]), GOAL, CUP, step=0.05, **FIELD)
    assert status == "goal", "a start above the cup is not trapped"


def make_grid():
    free = np.ones((8, 10), bool)
    free[1:7, 5] = False       # a wall with gaps at the top and bottom rows
    return free


def test_wavefront():
    free = make_grid()
    D = call(ex.wavefront, free, (4, 8))
    assert D[4, 8] == 0 and np.isinf(D[3, 5])
    assert D[4, 7] == 1 and D[3, 7] == 1 and D[2, 8] == 2
    assert np.allclose(D, sol.wavefront(free, (4, 8)))
    assert D[4, 2] == 8, "round the wall through the gap in row 0 or row 7: 8 moves"
    free2 = free.copy(); free2[0, 5] = free2[7, 5] = False
    assert np.isinf(call(ex.wavefront, free2, (4, 8))[4, 2]), "cells cut off by the wall are unreachable"
    # no corner cutting
    f3 = np.ones((3, 3), bool); f3[0, 1] = f3[1, 0] = False
    assert np.isinf(call(ex.wavefront, f3, (1, 1))[0, 0])


def test_descend_grid():
    free = make_grid()
    D = sol.wavefront(free, (4, 8))
    path = call(ex.descend_grid, D, (4, 2))
    assert path[0] == (4, 2) and path[-1] == (4, 8)
    assert len(path) == D[4, 2] + 1
    for a, b in zip(path, path[1:]):
        assert max(abs(a[0] - b[0]), abs(a[1] - b[1])) == 1 and free[b]
        assert D[b] < D[a]
    free2 = free.copy(); free2[0, 5] = free2[7, 5] = False
    assert call(ex.descend_grid, sol.wavefront(free2, (4, 8)), (4, 2)) is None


def test_randomized_descent_escapes_the_cup():
    wins = 0
    for s in range(3):
        rng = np.random.default_rng(s)
        path, status, walks = call(ex.randomized_descent, np.array([4.0, 5.0]), GOAL, CUP, rng,
                                   n_walks=40, walk_len=200, walk_step=0.2, step=0.05, **FIELD)
        if status == "goal":
            wins += 1
            assert walks >= 1 and np.linalg.norm(path[-1] - GOAL) < 0.1
            assert collision_free(path, CUP)
    assert wins >= 2


def test_arm_joints_and_torques():
    L = [1.0, 0.8, 0.5]
    q = np.array([0.4, -0.9, 1.3])
    P = call(ex.arm_joints, q, L)
    assert P.shape == (4, 2) and np.allclose(P, sol.arm_joints(q, L))
    assert np.allclose(call(ex.arm_joints, [math.pi / 2, -math.pi / 2], [1.0, 2.0]), [[0, 0], [0, 1], [2, 1]])
    # virtual work: tau . dq = F . dp for a point fixed on link 1, 40 % along it
    F = np.array([0.7, -1.9])

    def point(qq):
        J = sol.arm_joints(qq, L)
        return J[1] + 0.4 * (J[2] - J[1])

    tau = call(ex.point_force_torques, P, 1, point(q), F)
    Jnum = np.column_stack([(point(q + 1e-6 * e) - point(q - 1e-6 * e)) / 2e-6 for e in np.eye(3)])
    assert np.allclose(tau, Jnum.T @ F, atol=1e-6)
    assert tau[2] == 0.0
