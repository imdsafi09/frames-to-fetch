"""Tests for Lesson 3.2. Run:  pytest modules/03-inverse-kinematics/02-newton-raphson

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
    spec = importlib.util.spec_from_file_location(f"lesson_3_2_{name}", HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ex = _load(TARGET)


def call(fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except NotImplementedError:
        pytest.fail(f"{fn.__name__}() is not implemented yet. Open {TARGET}.py and fill it in.", pytrace=False)


rng = np.random.default_rng(32)
L2 = [0.35, 0.30]
L3 = [0.4, 0.3, 0.2]


# ------------------------------------------------------------------ independent references
def fk_ref(q, L):
    a, x, y = 0.0, 0.0, 0.0
    for qi, li in zip(q, L):
        a += qi
        x += li * np.cos(a)
        y += li * np.sin(a)
    return np.array([x, y])


def fd_ref(f, q, h=1e-6):
    q = np.asarray(q, float)
    return np.array([(f(q + h * e) - f(q - h * e)) / (2 * h) for e in np.eye(len(q))]).T


def dh(theta, d, a, alpha):
    ct, st, ca, sa = np.cos(theta), np.sin(theta), np.cos(alpha), np.sin(alpha)
    return np.array([[ct, -st * ca, st * sa, a * ct], [st, ct * ca, -ct * sa, a * st], [0, sa, ca, d], [0, 0, 0, 1.0]])


UR5 = [[0, 0.089159, 0, np.pi / 2], [0, 0, -0.425, 0], [0, 0, -0.39225, 0],
       [0, 0.10915, 0, np.pi / 2], [0, 0.09465, 0, -np.pi / 2], [0, 0.0823, 0, 0]]


def ur5_poe():
    T, S = np.eye(4), []
    for row in UR5:
        z, o = T[:3, 2], T[:3, 3]
        S.append(np.concatenate([z, -np.cross(z, o)]))
        T = T @ dh(*row)
    return T, np.array(S)


def fk_dh(q):
    T = np.eye(4)
    for (th, d, a, al), qi in zip(UR5, q):
        T = T @ dh(th + qi, d, a, al)
    return T


M_UR5, S_UR5 = ur5_poe()


def rot(axis, ang):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


def pose(R, p):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


# ------------------------------------------------------------------ 1. fk_planar
def test_fk_planar_matches_reference():
    for n in (1, 2, 3, 5):
        L = rng.uniform(0.1, 1.0, n)
        for _ in range(5):
            q = rng.uniform(-np.pi, np.pi, n)
            assert np.allclose(call(ex.fk_planar, q, L), fk_ref(q, L))


# ------------------------------------------------------------------ 2. jacobian_planar
def test_jacobian_planar_2r_closed_form():
    q = [0.4, 0.9]
    l1, l2 = L2
    s1, c1, s12, c12 = np.sin(0.4), np.cos(0.4), np.sin(1.3), np.cos(1.3)
    J = np.array([[-l1 * s1 - l2 * s12, -l2 * s12], [l1 * c1 + l2 * c12, l2 * c12]])
    assert np.allclose(call(ex.jacobian_planar, q, L2), J)


def test_jacobian_planar_matches_finite_differences():
    for n in (2, 3, 4, 6):
        L = rng.uniform(0.1, 1.0, n)
        q = rng.uniform(-np.pi, np.pi, n)
        J = np.asarray(call(ex.jacobian_planar, q, L))
        assert J.shape == (2, n)
        assert np.allclose(J, fd_ref(lambda v: fk_ref(v, L), q), atol=1e-8)


# ------------------------------------------------------------------ 3. numerical_jacobian
def test_numerical_jacobian_of_a_known_function():
    A = rng.normal(size=(3, 4))
    f = lambda q: A @ q + np.array([np.sin(q[0]), q[1] * q[2], 0.0])
    q = rng.normal(size=4)
    J_true = A + np.array([[np.cos(q[0]), 0, 0, 0], [0, q[2], q[1], 0], [0, 0, 0, 0]])
    J = np.asarray(call(ex.numerical_jacobian, f, q))
    assert J.shape == (3, 4)
    assert np.allclose(J, J_true, atol=1e-7)


def test_numerical_jacobian_of_the_arm():
    q = rng.uniform(-2, 2, 3)
    assert np.allclose(call(ex.numerical_jacobian, lambda v: fk_ref(v, L3), q), fd_ref(lambda v: fk_ref(v, L3), q), atol=1e-8)


# ------------------------------------------------------------------ 4. pinv_svd
@pytest.mark.parametrize("shape", [(2, 2), (2, 3), (3, 2), (6, 6), (6, 7)])
def test_pinv_svd_matches_numpy(shape):
    J = rng.normal(size=shape)
    P = np.asarray(call(ex.pinv_svd, J))
    assert P.shape == shape[::-1]
    assert np.allclose(P, np.linalg.pinv(J), atol=1e-10)


def test_pinv_svd_rank_deficient():
    """A singular Jacobian (the 2R arm stretched straight) must not blow up."""
    J = np.array([[0.0, 0.0], [0.65, 0.30]])
    P = np.asarray(call(ex.pinv_svd, J))
    assert np.all(np.isfinite(P))
    assert np.allclose(J @ P @ J, J)
    assert np.allclose(P @ J @ P, P)
    assert np.allclose(P, np.linalg.pinv(J))


def test_pinv_svd_gives_the_minimum_norm_step():
    J = rng.normal(size=(2, 4))
    b = rng.normal(size=2)
    x = np.asarray(call(ex.pinv_svd, J)) @ b
    assert np.allclose(J @ x, b)
    null = np.linalg.svd(J)[2][2:]  # basis of J's null space
    assert np.allclose(null @ x, 0, atol=1e-10)  # no wasted motion


# ------------------------------------------------------------------ 5. ik_newton
def test_ik_newton_2r_converges_to_the_nearby_solution():
    q_true = np.array([-0.6, 1.4])
    target = fk_ref(q_true, L2)
    q, ok, errs = call(ex.ik_newton, target, q_true + [0.25, -0.3], L2)
    assert ok
    assert np.allclose(fk_ref(q, L2), target, atol=1e-10)
    assert np.allclose(q, q_true, atol=1e-8)
    assert len(errs) <= 8
    assert np.isclose(errs[0], np.linalg.norm(target - fk_ref(q_true + [0.25, -0.3], L2)))
    assert errs[-1] < 1e-10


def test_ik_newton_finds_the_other_elbow_from_the_other_side():
    q_true = np.array([-0.6, 1.4])
    target = fk_ref(q_true, L2)
    q, ok, _ = call(ex.ik_newton, target, [0.6, -1.2], L2)
    assert ok and q[1] < 0
    assert np.allclose(fk_ref(q, L2), target, atol=1e-10)


def test_ik_newton_redundant_arm():
    for _ in range(10):
        q_true = rng.uniform(-1.5, 1.5, 3)
        target = fk_ref(q_true, L3)
        q, ok, errs = call(ex.ik_newton, target, q_true + rng.normal(0, 0.2, 3), L3)
        assert ok
        assert np.linalg.norm(fk_ref(q, L3) - target) < 1e-10


def test_ik_newton_out_of_reach_does_not_converge():
    q, ok, errs = call(ex.ik_newton, [0.9, 0.0], [0.3, 0.5], L2, max_iter=30)
    assert not ok
    assert len(errs) == 31
    assert min(errs) > 0.2  # it can never get closer than 0.25 m


# ------------------------------------------------------------------ 6. ik_transpose
def test_ik_transpose_converges_but_slowly():
    q_true = np.array([0.3, 1.1, -0.7])
    target = fk_ref(q_true, L3)
    q0 = q_true + [0.2, -0.2, 0.2]
    q, ok, errs = call(ex.ik_transpose, target, q0, L3, alpha=1.0, tol=1e-6)
    assert ok
    assert np.linalg.norm(fk_ref(q, L3) - target) < 1e-6
    _, ok_n, errs_n = call(ex.ik_newton, target, q0, L3, tol=1e-6)
    assert ok_n
    assert len(errs) > 5 * len(errs_n)
    assert all(b <= a + 1e-12 for a, b in zip(errs, errs[1:]))  # a small enough step only goes downhill


# ------------------------------------------------------------------ 7. convergence_order
def test_convergence_order_synthetic():
    quad = [10.0 ** -(2 ** k) for k in range(5)]
    assert np.allclose(call(ex.convergence_order, quad), 2)
    lin = [0.5 ** k for k in range(8)]
    assert np.allclose(call(ex.convergence_order, lin), 1)
    assert len(call(ex.convergence_order, lin)) == 6


def test_newton_converges_quadratically():
    q_true = np.array([0.5, 0.8, -1.0])
    target = fk_ref(q_true, L3)
    _, ok, errs = call(ex.ik_newton, target, q_true + [0.3, 0.3, -0.3], L3, tol=1e-15)
    errs = [e for e in errs if e > 1e-13]
    p = call(ex.convergence_order, errs)
    assert max(p) > 1.7


# ------------------------------------------------------------------ 8. se3_log
def roundtrip(T):
    V = np.asarray(call(ex.se3_log, T), float)
    assert V.shape == (6,)
    th = np.linalg.norm(V[:3]) or np.linalg.norm(V[3:])
    if th == 0:
        return np.eye(4), V
    return ex.exp_twist(V / th, th), V  # exp_twist is given in both files


def test_se3_log_round_trip():
    for _ in range(30):
        T = pose(rot(rng.normal(size=3), rng.uniform(0.01, 3.1)), rng.normal(size=3))
        E, V = roundtrip(T)
        assert np.allclose(E, T, atol=1e-9)
        assert np.linalg.norm(V[:3]) <= np.pi + 1e-12


def test_se3_log_special_cases():
    assert np.allclose(call(ex.se3_log, np.eye(4)), 0)
    assert np.allclose(call(ex.se3_log, pose(np.eye(3), [1, -2, 3])), [0, 0, 0, 1, -2, 3])
    # a quarter turn about z through the point (1, 0, 0): ω θ = (0, 0, π/2), v = −ω × q
    T = pose(rot([0, 0, 1], np.pi / 2), (np.eye(3) - rot([0, 0, 1], np.pi / 2)) @ [1, 0, 0])
    assert np.allclose(call(ex.se3_log, T), np.r_[0, 0, np.pi / 2, (np.pi / 2) * np.array([0, -1, 0])])


@pytest.mark.parametrize("ang", [np.pi - 1e-7, np.pi])
def test_se3_log_near_half_turn(ang):
    T = pose(rot([1, 2, 2], ang), [0.3, 0.1, -0.2])
    E, V = roundtrip(T)
    assert np.allclose(E, T, atol=1e-6)


# ------------------------------------------------------------------ 9. ik_pose
def test_given_poe_matches_dh():
    for _ in range(5):
        q = rng.uniform(-np.pi, np.pi, 6)
        assert np.allclose(ex.fk_space(M_UR5, S_UR5, q), fk_dh(q), atol=1e-12)


def test_ik_pose_six_axis_arm():
    for _ in range(10):
        q_true = rng.uniform(-np.pi, np.pi, 6)
        T_target = fk_dh(q_true)
        q, ok, iters = call(ex.ik_pose, T_target, q_true + rng.normal(0, 0.15, 6), S_UR5, M_UR5)
        assert ok
        assert iters <= 12
        assert np.allclose(fk_dh(q), T_target, atol=1e-9)


def test_ik_pose_already_there():
    q_true = rng.uniform(-2, 2, 6)
    q, ok, iters = call(ex.ik_pose, fk_dh(q_true), q_true, S_UR5, M_UR5)
    assert ok and iters == 0


def test_ik_pose_out_of_reach():
    T_far = pose(np.eye(3), [2.0, 0.0, 0.3])  # the arm reaches less than 1 m
    q, ok, iters = call(ex.ik_pose, T_far, np.full(6, 0.3), S_UR5, M_UR5, max_iter=40)
    assert not ok and iters == 40
