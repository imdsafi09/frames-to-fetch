"""Tests for Lesson 4.3. Run:  pytest modules/04-velocity-kinematics/03-statics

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
    spec = importlib.util.spec_from_file_location(f"lesson_4_3_{name}", HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ex = _load(TARGET)


def call(fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except NotImplementedError:
        pytest.fail(f"{fn.__name__}() is not implemented yet. Open {TARGET}.py and fill it in.", pytrace=False)


rng = np.random.default_rng(43)
D = np.deg2rad
GZ = np.array([0, 0, -9.81])
SIX = np.array([
    [0, 0.089159, 0, np.pi / 2],
    [0, 0, -0.425, 0],
    [0, 0, -0.39225, 0],
    [0, 0.10915, 0, np.pi / 2],
    [0, 0.09465, 0, -np.pi / 2],
    [0, 0.0823, 0, 0],
])
MASSES = [3.7, 8.4, 2.3, 1.2, 1.2, 0.2]
COMS = [[0, -0.02, 0], [0.21, 0, 0.12], [0.18, 0, 0.02], [0, 0.01, 0], [0, -0.01, 0], [0, 0, -0.02]]


def frames_six(q):
    T = np.eye(4)
    F = [T]
    for (th, d, a, al), qi in zip(SIX, q):
        th = th + qi
        ct, st, ca, sa = np.cos(th), np.sin(th), np.cos(al), np.sin(al)
        T = T @ np.array([[ct, -st * ca, st * sa, a * ct], [st, ct * ca, -ct * sa, a * st], [0, sa, ca, d], [0, 0, 0, 1.0]])
        F.append(T)
    return F


def jac_six(q):
    """Flange Jacobian (rows ω; v), written independently of the exercise file."""
    F = frames_six(q)
    on = F[-1][:3, 3]
    return np.array([np.r_[F[i][:3, 2], np.cross(F[i][:3, 2], on - F[i][:3, 3])] for i in range(6)]).T


def jac2r(q, l1=0.35, l2=0.30):
    s1, s12, c1, c12 = np.sin(q[0]), np.sin(q[0] + q[1]), np.cos(q[0]), np.cos(q[0] + q[1])
    return np.array([[-l1 * s1 - l2 * s12, -l2 * s12], [l1 * c1 + l2 * c12, l2 * c12]])


def skew(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0.0]])


# ------------------------------------------------------------------ 1. joint_torques
def test_joint_torques_is_j_transpose():
    J = rng.normal(size=(6, 6))
    F = rng.normal(size=6)
    assert np.allclose(call(ex.joint_torques, J, F), J.T @ F)


def test_joint_torques_virtual_work():
    """For any small motion, the work done by the joints equals the work done by the tool."""
    q = rng.uniform(-np.pi, np.pi, 6)
    J = jac_six(q)
    F = rng.normal(size=6)
    tau = call(ex.joint_torques, J, F)
    for _ in range(5):
        qd = rng.normal(size=6)
        assert np.isclose(tau @ qd, F @ (J @ qd))


def test_joint_torques_planar_example():
    # 2R arm stretched along x, pushing straight down with 10 N: both joints feel force × distance
    J = jac2r([0, 0])
    tau = call(ex.joint_torques, J, [0, -10])
    assert np.allclose(tau, [-6.5, -3.0])
    # pushing along the stretched arm: no torque at all
    assert np.allclose(call(ex.joint_torques, J, [10, 0]), 0)


# ------------------------------------------------------------------ 2. shift_wrench
def test_shift_wrench_example():
    # 10 N straight down at B, 0.5 m out along x from A: about A it also has a moment
    # r × f = (0.5, 0, 0) × (0, 0, −10) = (0, 5, 0) N·m
    F_B = np.r_[0, 0, 0, 0, 0, -10.0]
    F_A = call(ex.shift_wrench, F_B, [0.5, 0, 0])
    assert np.allclose(F_A, [0, 5, 0, 0, 0, -10])


def test_shift_wrench_keeps_power():
    F_B = rng.normal(size=6)
    r = rng.normal(size=3)
    F_A = call(ex.shift_wrench, F_B, r)
    w, vA = rng.normal(size=3), rng.normal(size=3)
    vB = vA + np.cross(w, r)  # the same rigid motion described at B
    assert np.isclose(np.r_[w, vA] @ F_A, np.r_[w, vB] @ F_B)


def test_shift_wrench_back_and_forth():
    F = rng.normal(size=6)
    r = rng.normal(size=3)
    assert np.allclose(call(ex.shift_wrench, call(ex.shift_wrench, F, r), -r), F)


# ------------------------------------------------------------------ 3. wrench_to_space
def test_wrench_to_space_keeps_power():
    q = rng.uniform(-np.pi, np.pi, 6)
    T = frames_six(q)[-1]
    F_b = rng.normal(size=6)
    F_s = call(ex.wrench_to_space, T, F_b)
    R, p = T[:3, :3], T[:3, 3]
    Ad = np.zeros((6, 6))
    Ad[:3, :3] = R
    Ad[3:, 3:] = R
    Ad[3:, :3] = skew(p) @ R
    V_b = rng.normal(size=6)
    assert np.isclose((Ad @ V_b) @ F_s, V_b @ F_b)


def test_wrench_to_space_pure_force():
    # a pure force along the tool's own z, at the tool origin
    q = rng.uniform(-np.pi, np.pi, 6)
    T = frames_six(q)[-1]
    F_s = call(ex.wrench_to_space, T, [0, 0, 0, 0, 0, 7.0])
    f = 7.0 * T[:3, 2]
    assert np.allclose(F_s[3:], f)
    assert np.allclose(F_s[:3], np.cross(T[:3, 3], f))


# ------------------------------------------------------------------ 4. gravity_torques
def test_gravity_torques_planar_hand_calculation():
    # a 2R arm in the vertical x-y plane (gravity along −y), uniform links, masses at the middle
    dh = [[0, 0, 0.35, 0], [0, 0, 0.30, 0]]
    q = D(np.array([30, 45.0]))
    m1, m2 = 2.0, 1.5
    coms = [[-0.175, 0, 0], [-0.15, 0, 0]]  # the middle of each link, in its own frame
    g = [0, -9.81, 0]
    tau = call(ex.gravity_torques, q, dh, [m1, m2], coms, g=g)
    c1, c12 = np.cos(q[0]), np.cos(q.sum())
    t2 = m2 * 9.81 * 0.15 * c12
    t1 = m1 * 9.81 * 0.175 * c1 + m2 * 9.81 * (0.35 * c1 + 0.15 * c12)
    assert np.allclose(tau, [t1, t2])


def test_gravity_torques_is_gradient_of_potential():
    def U(q):
        F = frames_six(q)
        return sum(-m * GZ @ (F[i + 1] @ np.r_[c, 1])[:3] for i, (m, c) in enumerate(zip(MASSES, COMS)))

    q = rng.uniform(-np.pi, np.pi, 6)
    h = 1e-6
    num = np.array([(U(q + h * e) - U(q - h * e)) / (2 * h) for e in np.eye(6)])
    assert np.allclose(call(ex.gravity_torques, q, SIX, MASSES, COMS), num, atol=1e-6)


def test_gravity_torques_base_axis_feels_nothing():
    # joint 1 turns about the vertical: gravity never loads it
    for _ in range(5):
        q = rng.uniform(-np.pi, np.pi, 6)
        assert abs(call(ex.gravity_torques, q, SIX, MASSES, COMS)[0]) < 1e-9


# ------------------------------------------------------------------ 5. max_force
def test_max_force_example():
    J = jac2r(D([0, 90]))  # elbow at (0.35, 0), tip at (0.35, 0.30)
    # pushing along −x: τ = Jᵀ d = (0.30, 0.30); limits 6 and 3 N·m → min(6/0.3, 3/0.3) = 10 N
    assert np.isclose(call(ex.max_force, J, [6.0, 3.0], [-1, 0]), 10.0)
    # pushing along +y: τ = (0.35, 0) → only joint 1 works: 6/0.35
    assert np.isclose(call(ex.max_force, J, [6.0, 3.0], [0, 2]), 6.0 / 0.35)


def test_max_force_singular_direction_is_unlimited():
    J = jac2r([0.4, 0.0])
    radial = [np.cos(0.4), np.sin(0.4)]
    assert call(ex.max_force, J, [5.0, 5.0], radial) == np.inf


def test_max_force_respects_every_limit():
    J = jac_six(rng.uniform(-np.pi, np.pi, 6))[3:]
    lim = np.array([150, 150, 150, 28, 28, 28.0])
    d = rng.normal(size=3)
    f = call(ex.max_force, J, lim, d)
    tau = J.T @ (f * d / np.linalg.norm(d))
    assert np.all(np.abs(tau) <= lim + 1e-9)
    assert np.isclose(np.max(np.abs(tau) / lim), 1.0)


# ------------------------------------------------------------------ 6. estimate_wrench
def test_estimate_wrench_recovers_a_wrench():
    J = jac_six(rng.uniform(-np.pi, np.pi, 6))
    F = rng.normal(size=6) * [2, 2, 2, 20, 20, 20]
    assert np.allclose(call(ex.estimate_wrench, J, J.T @ F), F)


def test_estimate_wrench_least_squares():
    # planar 3R arm, tip force only: 3 torques, 2 unknowns, noisy torques
    L = [0.4, 0.3, 0.2]
    q = D(np.array([20, 50, -30.0]))
    a = np.cumsum(q)
    tip = np.array([sum(l * np.cos(x) for l, x in zip(L, a)), sum(l * np.sin(x) for l, x in zip(L, a))])
    P = [np.zeros(2)]
    for l, x in zip(L, a):
        P.append(P[-1] + l * np.array([np.cos(x), np.sin(x)]))
    J = np.array([[-(tip - P[i])[1], (tip - P[i])[0]] for i in range(3)]).T
    F = np.array([4.0, -7.0])
    tau = J.T @ F + np.array([0.02, -0.01, 0.015])
    est = call(ex.estimate_wrench, J, tau)
    assert np.allclose(est, np.linalg.lstsq(J.T, tau, rcond=None)[0])
    assert np.linalg.norm(est - F) < 0.2


# ------------------------------------------------------------------ 7. cartesian_compliance
def test_cartesian_compliance_matches_joint_twist():
    J = jac_six(rng.uniform(-np.pi, np.pi, 6))[3:]
    k = np.array([3e4, 3e4, 2e4, 5e3, 5e3, 5e3])
    C = call(ex.cartesian_compliance, J, k)
    F = np.array([0, 0, -50.0])
    dq = (J.T @ F) / k
    assert np.allclose(C @ F, J @ dq)
    assert np.allclose(C, C.T)
    assert np.all(np.linalg.eigvalsh(C) >= -1e-15)


def test_cartesian_compliance_stiffer_joints_deflect_less():
    J = jac2r(D([20, 70]))
    C1 = call(ex.cartesian_compliance, J, [1e3, 1e3])
    C2 = call(ex.cartesian_compliance, J, [2e3, 2e3])
    assert np.allclose(C2, C1 / 2)


# ------------------------------------------------------------------ 8. directional_stiffness
def test_directional_stiffness_example():
    # 2R at θ2 = 90°: a push along +y twists joint 1 only (moment arm 0.35 m): k_d = k1 / 0.35²
    J = jac2r(D([0, 90]))
    assert np.isclose(call(ex.directional_stiffness, J, [800.0, 300.0], [0, 1]), 800 / 0.35 ** 2)


def test_directional_stiffness_is_inverse_compliance():
    J = jac_six(rng.uniform(-np.pi, np.pi, 6))[3:]
    k = np.array([3e4, 3e4, 2e4, 5e3, 5e3, 5e3])
    d = rng.normal(size=3)
    d /= np.linalg.norm(d)
    C = J @ np.diag(1 / k) @ J.T
    assert np.isclose(call(ex.directional_stiffness, J, k, 3 * d), 1 / (d @ C @ d))


def test_directional_stiffness_along_stretched_arm():
    J = jac2r([0.0, 0.0])
    assert call(ex.directional_stiffness, J, [500.0, 500.0], [1, 0]) == np.inf


# ------------------------------------------------------------------ 9. estimate_payload
def _payload_samples(m, c, n, noise, seed):
    r = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        q = r.uniform(-np.pi, np.pi, 6)
        J, T = jac_six(q), frames_six(q)[-1]
        R = T[:3, :3]
        W = np.r_[np.cross(R @ c, -m * GZ), -m * GZ]
        out.append((J, R, J.T @ W + r.normal(scale=noise, size=6)))
    return out


def test_estimate_payload_exact():
    m, c = 2.3, np.array([0.01, -0.02, 0.06])
    est_m, est_c = call(ex.estimate_payload, _payload_samples(m, c, 4, 0.0, 1))
    assert np.isclose(est_m, m)
    assert np.allclose(est_c, c)


def test_estimate_payload_with_noise():
    m, c = 1.6, np.array([0.0, 0.03, 0.08])
    est_m, est_c = call(ex.estimate_payload, _payload_samples(m, c, 30, 0.05, 2))
    assert abs(est_m - m) < 0.05
    assert np.linalg.norm(est_c - c) < 0.01
