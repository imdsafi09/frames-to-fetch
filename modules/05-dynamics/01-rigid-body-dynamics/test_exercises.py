"""Tests for Lesson 5.1. Run:  pytest modules/05-dynamics/01-rigid-body-dynamics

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
    spec = importlib.util.spec_from_file_location(f"lesson_5_1_{name}", HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ex = _load(TARGET)


def call(fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except NotImplementedError:
        pytest.fail(f"{fn.__name__}() is not implemented yet. Open {TARGET}.py and fill it in.", pytrace=False)


rng = np.random.default_rng(51)


def rot(axis, t):
    k = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def random_rotation():
    return rot(rng.normal(size=3), rng.uniform(0, np.pi))


def grid_body(size, center, n=36):
    """Cell-centre sample points of a box (equal masses): a numerical stand-in for the integral."""
    axes = [(np.arange(n) + 0.5) / n * s - s / 2 for s in size]
    X, Y, Z = np.meshgrid(*axes, indexing="ij")
    return np.c_[X.ravel(), Y.ravel(), Z.ravel()] + center


def point_inertia(P, masses, about):
    r = P - about
    return np.einsum("i,ij->", masses, r * r) * np.eye(3) - np.einsum("i,ij,ik->jk", masses, r, r)


# ------------------------------------------------------------------ 1. composite_com
def test_composite_com_example():
    m, c = call(ex.composite_com, [2.0, 1.0, 1.0], [[0, 0, 0], [3, 0, 0], [0, 4, 0]])
    assert np.isclose(m, 4.0)
    assert np.allclose(c, [0.75, 1.0, 0])


def test_composite_com_single_part():
    m, c = call(ex.composite_com, [5.0], [[1, 2, 3]])
    assert np.isclose(m, 5) and np.allclose(c, [1, 2, 3])


# ------------------------------------------------------------------ 2. box_inertia
def test_box_inertia_against_integration():
    size, m = np.array([0.4, 0.2, 0.1]), 3.0
    P = grid_body(size, np.zeros(3))
    num = point_inertia(P, np.full(len(P), m / len(P)), np.zeros(3))
    assert np.allclose(call(ex.box_inertia, m, size), num, rtol=2e-3)


def test_box_inertia_cube_is_isotropic():
    I = call(ex.box_inertia, 6.0, [0.5, 0.5, 0.5])
    assert np.allclose(I, np.eye(3) * 6 * 0.5 ** 2 / 6)


# ------------------------------------------------------------------ 3. parallel_axis
def test_parallel_axis_rod_about_its_end():
    m, Lr = 2.0, 0.8
    Ic = call(ex.box_inertia, m, [Lr, 1e-9, 1e-9])
    I_end = call(ex.parallel_axis, Ic, m, [Lr / 2, 0, 0])
    assert np.isclose(I_end[2, 2], m * Lr ** 2 / 3)
    assert np.isclose(I_end[0, 0], 0, atol=1e-12)


def test_parallel_axis_against_points():
    P = rng.normal(size=(50, 3))
    w = rng.uniform(0.1, 1, 50)
    c = (w[:, None] * P).sum(0) / w.sum()
    A = rng.normal(size=3)
    I_c = point_inertia(P, w, c)
    assert np.allclose(call(ex.parallel_axis, I_c, w.sum(), c - A), point_inertia(P, w, A))


# ------------------------------------------------------------------ 4. rotate_inertia
def test_rotate_inertia_quarter_turn_swaps_axes():
    I = np.diag([1.0, 2.0, 3.0])
    assert np.allclose(call(ex.rotate_inertia, I, rot([0, 0, 1], np.pi / 2)), np.diag([2.0, 1.0, 3.0]))


def test_rotate_inertia_against_points():
    P = rng.normal(size=(40, 3))
    w = rng.uniform(0.1, 1, 40)
    R = random_rotation()
    assert np.allclose(call(ex.rotate_inertia, point_inertia(P, w, np.zeros(3)), R), point_inertia(P @ R.T, w, np.zeros(3)))


# ------------------------------------------------------------------ 5. principal_axes
def test_principal_axes_recover_a_box():
    R = random_rotation()
    I = R @ np.diag([0.3, 0.1, 0.2]) @ R.T
    mom, V = call(ex.principal_axes, I)
    assert np.allclose(mom, [0.1, 0.2, 0.3])
    assert np.allclose(V.T @ V, np.eye(3)) and np.isclose(np.linalg.det(V), 1.0)
    assert np.allclose(V @ np.diag(mom) @ V.T, I)


# ------------------------------------------------------------------ 6. composite_inertia
def test_composite_inertia_l_shape_against_integration():
    # an L made of two boxes of equal density: 0.4 × 0.1 × 0.1 along x and 0.1 × 0.3 × 0.1 above its end
    rho = 2700.0
    s1, c1 = np.array([0.4, 0.1, 0.1]), np.array([0.2, 0.05, 0.05])
    s2, c2 = np.array([0.1, 0.3, 0.1]), np.array([0.35, 0.25, 0.05])
    m1, m2 = rho * s1.prod(), rho * s2.prod()
    parts = [(m1, c1, call(ex.box_inertia, m1, s1), np.eye(3)), (m2, c2, call(ex.box_inertia, m2, s2), np.eye(3))]
    m, c, I = call(ex.composite_inertia, parts)
    P1, P2 = grid_body(s1, c1), grid_body(s2, c2)
    P = np.r_[P1, P2]
    w = np.r_[np.full(len(P1), m1 / len(P1)), np.full(len(P2), m2 / len(P2))]
    cn = (w[:, None] * P).sum(0) / w.sum()
    assert np.isclose(m, m1 + m2)
    assert np.allclose(c, cn)
    assert np.allclose(I, point_inertia(P, w, cn), rtol=3e-3, atol=1e-6)


def test_composite_inertia_rotated_part():
    # one box, described turned by R: the composite is just its inertia turned into the common frame
    R = random_rotation()
    Ib = np.diag([0.02, 0.05, 0.06])
    m, c, I = call(ex.composite_inertia, [(1.5, [0.1, 0.2, 0.3], Ib, R)])
    assert np.isclose(m, 1.5) and np.allclose(c, [0.1, 0.2, 0.3])
    assert np.allclose(I, R @ Ib @ R.T)


# ------------------------------------------------------------------ 7. euler_equations
def test_euler_equations_component_form():
    I = np.diag([1.0, 2.0, 3.0])
    w = np.array([0.3, -0.7, 1.1])
    tau = np.array([0.2, 0.0, -0.1])
    wd = call(ex.euler_equations, I, w, tau)
    expect = [(tau[0] + (2 - 3) * w[1] * w[2]) / 1, (tau[1] + (3 - 1) * w[2] * w[0]) / 2, (tau[2] + (1 - 2) * w[0] * w[1]) / 3]
    assert np.allclose(wd, expect)


def test_euler_equations_steady_spin_about_principal_axis():
    I = np.diag([0.1, 0.2, 0.3])
    assert np.allclose(call(ex.euler_equations, I, [0, 5.0, 0], np.zeros(3)), 0)


def test_euler_equations_conserve_energy_and_momentum():
    I = np.diag([0.1, 0.25, 0.3])
    w = np.array([0.2, 4.0, 0.3])
    E0, L0 = 0.5 * w @ I @ w, np.linalg.norm(I @ w)
    h = 1e-3
    for _ in range(2000):  # RK4 in body coordinates (|L| and E are frame-independent)
        k1 = call(ex.euler_equations, I, w, np.zeros(3))
        k2 = call(ex.euler_equations, I, w + h / 2 * k1, np.zeros(3))
        k3 = call(ex.euler_equations, I, w + h / 2 * k2, np.zeros(3))
        k4 = call(ex.euler_equations, I, w + h * k3, np.zeros(3))
        w = w + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    assert np.isclose(0.5 * w @ I @ w, E0, rtol=1e-8)
    assert np.isclose(np.linalg.norm(I @ w), L0, rtol=1e-8)


# ------------------------------------------------------------------ 8. newton_euler_wrench
def test_newton_euler_wrench_holding_still():
    f, n = call(ex.newton_euler_wrench, 2.0, np.eye(3), np.zeros(3), np.zeros(3), np.zeros(3))
    assert np.allclose(f, [0, 0, 19.62]) and np.allclose(n, 0)


def test_newton_euler_wrench_spinning_off_axis_needs_a_moment():
    I = np.diag([0.1, 0.2, 0.3])
    w = np.array([0, 3.0, 4.0])
    f, n = call(ex.newton_euler_wrench, 1.0, I, w, np.zeros(3), np.zeros(3), g=np.zeros(3))
    assert np.allclose(f, 0)
    assert np.allclose(n, np.cross(w, I @ w)) and np.linalg.norm(n) > 0.1


def test_newton_euler_wrench_matches_euler_equations():
    R = random_rotation()
    I = R @ np.diag([0.1, 0.2, 0.35]) @ R.T
    w, al, a = rng.normal(size=3), rng.normal(size=3), rng.normal(size=3)
    f, n = call(ex.newton_euler_wrench, 1.3, I, w, al, a)
    assert np.allclose(np.linalg.solve(I, n - np.cross(w, I @ w)), al)
    assert np.allclose(f / 1.3 + np.array([0, 0, -9.81]), a)


# ------------------------------------------------------------------ 9. rne_planar
L2, M2, LC2, IC2 = [0.4, 0.3], [3.0, 2.0], [0.18, 0.14], [0.05, 0.02]


def two_link_closed_form(q, qd, qdd, g=9.81):
    (l1, _), (m1, m2), (r1, r2), (I1, I2) = L2, M2, LC2, IC2
    c2, s2 = np.cos(q[1]), np.sin(q[1])
    M = np.array([
        [I1 + I2 + m1 * r1 ** 2 + m2 * (l1 ** 2 + r2 ** 2 + 2 * l1 * r2 * c2), I2 + m2 * (r2 ** 2 + l1 * r2 * c2)],
        [I2 + m2 * (r2 ** 2 + l1 * r2 * c2), I2 + m2 * r2 ** 2],
    ])
    h = m2 * l1 * r2 * s2
    cor = np.array([-h * (2 * qd[0] * qd[1] + qd[1] ** 2), h * qd[0] ** 2])
    c1, c12 = np.cos(q[0]), np.cos(q[0] + q[1])
    grav = np.array([(m1 * r1 + m2 * l1) * g * c1 + m2 * r2 * g * c12, m2 * r2 * g * c12])
    return M @ qdd + cor + grav


def test_rne_planar_two_link_closed_form():
    for _ in range(5):
        q, qd, qdd = rng.uniform(-np.pi, np.pi, 2), rng.normal(size=2) * 2, rng.normal(size=2) * 5
        assert np.allclose(call(ex.rne_planar, q, qd, qdd, L2, M2, LC2, IC2), two_link_closed_form(q, qd, qdd))


def test_rne_planar_single_link_is_a_physical_pendulum():
    q, qd, qdd = [0.3], [1.2], [-2.0]
    tau = call(ex.rne_planar, q, qd, qdd, [0.5], [2.0], [0.25], [0.04])
    assert np.isclose(tau[0], (0.04 + 2.0 * 0.25 ** 2) * -2.0 + 2.0 * 9.81 * 0.25 * np.cos(0.3))


def test_rne_planar_power_balance_three_links():
    """τ · q̇ = dE/dt along any motion: an independent check of every term."""
    L, m, lc, Ic = [0.4, 0.3, 0.2], [3.0, 2.0, 1.0], [0.2, 0.15, 0.1], [0.04, 0.015, 0.004]

    def energy(q, qd):
        th, w = np.cumsum(q), np.cumsum(qd)
        p, v, E = np.zeros(2), np.zeros(2), 0.0
        for i in range(3):
            u, du = np.array([np.cos(th[i]), np.sin(th[i])]), np.array([-np.sin(th[i]), np.cos(th[i])])
            pc, vc = p + lc[i] * u, v + lc[i] * w[i] * du
            E += 0.5 * m[i] * vc @ vc + 0.5 * Ic[i] * w[i] ** 2 + m[i] * 9.81 * pc[1]
            p, v = p + L[i] * u, v + L[i] * w[i] * du
        return E

    A, B, C = rng.normal(size=3), rng.normal(size=3), rng.normal(size=3)
    q = lambda t: A + B * t + C * t ** 2
    qd = lambda t: B + 2 * C * t
    t, h = 0.4, 1e-5
    dE = (energy(q(t + h), qd(t + h)) - energy(q(t - h), qd(t - h))) / (2 * h)
    tau = call(ex.rne_planar, q(t), qd(t), 2 * C, L, m, lc, Ic)
    assert np.isclose(tau @ qd(t), dE, rtol=1e-6, atol=1e-6)
