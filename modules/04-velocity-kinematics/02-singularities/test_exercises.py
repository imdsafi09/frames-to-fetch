"""Tests for Lesson 4.2. Run:  pytest modules/04-velocity-kinematics/02-singularities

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
    spec = importlib.util.spec_from_file_location(f"lesson_4_2_{name}", HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ex = _load(TARGET)


def call(fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except NotImplementedError:
        pytest.fail(f"{fn.__name__}() is not implemented yet. Open {TARGET}.py and fill it in.", pytrace=False)


rng = np.random.default_rng(42)
D = np.deg2rad
SIX = np.array([
    [0, 0.089159, 0, np.pi / 2],
    [0, 0, -0.425, 0],
    [0, 0, -0.39225, 0],
    [0, 0.10915, 0, np.pi / 2],
    [0, 0.09465, 0, -np.pi / 2],
    [0, 0.0823, 0, 0],
])


def jac2r(q, l1=0.35, l2=0.30):
    s1, s12, c1, c12 = np.sin(q[0]), np.sin(q[0] + q[1]), np.cos(q[0]), np.cos(q[0] + q[1])
    return np.array([[-l1 * s1 - l2 * s12, -l2 * s12], [l1 * c1 + l2 * c12, l2 * c12]])


def jac_six(q):
    """Geometric Jacobian (rows ω; v) at the flange of the six-axis arm, written independently."""
    T = np.eye(4)
    F = [T]
    for (th, d, a, al), qi in zip(SIX, q):
        th = th + qi
        ct, st, ca, sa = np.cos(th), np.sin(th), np.cos(al), np.sin(al)
        T = T @ np.array([[ct, -st * ca, st * sa, a * ct], [st, ct * ca, -ct * sa, a * st], [0, sa, ca, d], [0, 0, 0, 1.0]])
        F.append(T)
    p = F[-1][:3, 3]
    return np.array([np.r_[F[i][:3, 2], np.cross(F[i][:3, 2], p - F[i][:3, 3])] for i in range(6)]).T


EXAMPLE_Q = D(np.array([-40.0, 60.0]))


# ------------------------------------------------------------------ 1. manipulability
def test_manipulability_2r():
    for t2 in (0.3, 1.2, np.pi / 2, 2.8):
        w = call(ex.manipulability, jac2r([0.4, t2]))
        assert np.isclose(w, 0.35 * 0.30 * abs(np.sin(t2)))  # depends on the elbow only


def test_manipulability_general():
    J = rng.normal(size=(3, 5))
    assert np.isclose(call(ex.manipulability, J), np.prod(np.linalg.svd(J, compute_uv=False)))
    assert call(ex.manipulability, jac2r([0.4, 0.0])) == pytest.approx(0, abs=1e-12)


# ------------------------------------------------------------------ 2. velocity_ellipse
def test_velocity_ellipse_example():
    axes, U = (np.asarray(x) for x in call(ex.velocity_ellipse, jac2r(EXAMPLE_Q)))
    assert np.allclose(axes, [0.62136, 0.14635], atol=1e-5)
    assert np.allclose(U.T @ U, np.eye(2))
    assert abs(abs(U[1, 0]) - 0.9945) < 1e-3  # the long axis is almost along y: the arm swings best sideways


def test_velocity_ellipse_contains_every_unit_joint_rate():
    J = rng.normal(size=(3, 4))
    axes, U = (np.asarray(x) for x in call(ex.velocity_ellipse, J))
    assert np.all(np.diff(axes) <= 0)
    for _ in range(20):
        qd = rng.normal(size=4)
        qd /= np.linalg.norm(qd)
        v = J @ qd
        assert np.sum((U.T @ v / axes) ** 2) <= 1 + 1e-9
    # and the extreme rates land on the surface, at the ends of the axes
    Vt = np.linalg.svd(J)[2]
    for i in range(3):
        assert np.isclose(np.sum((U.T @ (J @ Vt[i]) / axes) ** 2), 1)


# ------------------------------------------------------------------ 3. force_ellipse
def test_force_ellipse_is_the_inverse():
    J = jac2r(EXAMPLE_Q)
    axes, U = (np.asarray(x) for x in call(ex.force_ellipse, J))
    assert np.allclose(axes, [1 / 0.14634558, 1 / 0.62135575], rtol=1e-6)
    for a, u in zip(axes, U.T):
        assert np.isclose(np.linalg.norm(J.T @ (a * u)), 1)  # the end of each axis takes unit joint torque


def test_force_ellipse_at_a_singularity():
    axes, U = (np.asarray(x) for x in call(ex.force_ellipse, jac2r([0.3, 0.0])))
    assert np.isinf(axes[0]) and np.isfinite(axes[1])
    r = np.array([np.cos(0.3), np.sin(0.3)])
    assert np.isclose(abs(U[:, 0] @ r), 1)  # a straight arm resists any radial push, for free


# ------------------------------------------------------------------ 4. condition_number
def test_condition_number():
    assert call(ex.condition_number, np.eye(3)) == pytest.approx(1)
    assert call(ex.condition_number, jac2r(EXAMPLE_Q)) == pytest.approx(4.2458, abs=1e-3)
    assert np.isinf(call(ex.condition_number, jac2r([0.3, 0.0])))
    J = rng.normal(size=(2, 3))
    s = np.linalg.svd(J, compute_uv=False)
    assert np.isclose(call(ex.condition_number, J), s[0] / s[-1])


# ------------------------------------------------------------------ 5. peak_joint_rate
def test_peak_joint_rate_matches_the_pseudo_inverse():
    J = rng.normal(size=(3, 6))
    d = rng.normal(size=3)
    expected = 0.25 * np.max(np.abs(np.linalg.pinv(J) @ (d / np.linalg.norm(d))))
    assert np.isclose(call(ex.peak_joint_rate, J, d, 0.25), expected)
    assert np.isclose(call(ex.peak_joint_rate, J, 7 * d, 0.25), expected)  # direction is normalised


def test_peak_joint_rate_grows_near_a_singularity():
    rates = []
    for t2 in (0.5, 0.1, 0.02, 0.004):
        r = np.array([np.cos(0.3 + t2 / 2), np.sin(0.3 + t2 / 2)])  # roughly radial
        rates.append(call(ex.peak_joint_rate, jac2r([0.3, t2]), r, 0.1))
    assert all(b > 3 * a for a, b in zip(rates, rates[1:]))


# ------------------------------------------------------------------ 6. lost_directions
def test_lost_directions_straight_arm():
    Ul = np.asarray(call(ex.lost_directions, jac2r([0.3, 0.0])))
    assert Ul.shape == (2, 1)
    assert np.isclose(abs(Ul[:, 0] @ [np.cos(0.3), np.sin(0.3)]), 1)  # the radial direction


def test_lost_directions_shapes():
    assert np.asarray(call(ex.lost_directions, jac2r(EXAMPLE_Q))).shape == (2, 0)
    tall = rng.normal(size=(3, 2))
    Ul = np.asarray(call(ex.lost_directions, tall))
    assert Ul.shape == (3, 1) and np.allclose(Ul.T @ tall, 0)


def test_lost_directions_wrist_singularity():
    q = D(np.array([20, -70, 80, -40, 0, 10.0]))
    J = jac_six(q)
    Ul = np.asarray(call(ex.lost_directions, J))
    assert Ul.shape == (6, 1)
    assert np.allclose(Ul.T @ J, 0, atol=1e-9)


# ------------------------------------------------------------------ 7. self_motions
def test_self_motions_redundant():
    J = rng.normal(size=(2, 4))
    N = np.asarray(call(ex.self_motions, J))
    assert N.shape == (4, 2)
    assert np.allclose(J @ N, 0) and np.allclose(N.T @ N, np.eye(2))


def test_self_motions_at_a_singularity():
    assert np.asarray(call(ex.self_motions, jac2r(EXAMPLE_Q))).shape == (2, 0)
    N = np.asarray(call(ex.self_motions, jac_six(D(np.array([20, -70, 80, -40, 0, 10.0])))))
    assert N.shape == (6, 1)  # a 6-axis arm at a singularity: one joint motion that does nothing (to first order)
    assert np.allclose(jac_six(D(np.array([20, -70, 80, -40, 0, 10.0]))) @ N, 0, atol=1e-9)


# ------------------------------------------------------------------ 8. singularity_type
def shoulder_q():
    q2, q3 = D(-90.0), D(10.0)
    s234 = -(-0.425 * np.cos(q2) - 0.39225 * np.cos(q2 + q3)) / 0.09465
    q4 = np.arcsin(s234) - q2 - q3
    return np.array([0.4, q2, q3, q4, 0.8, -0.3])


@pytest.mark.parametrize("q,kind", [
    (D(np.array([20, -70, 0, -40, 60, 10.0])), {"elbow"}),
    (D(np.array([20, -70, 80, -40, 0, 10.0])), {"wrist"}),
    (D(np.array([20, -70, 80, -40, 180, 10.0])), {"wrist"}),
    (shoulder_q(), {"shoulder"}),
    (D(np.array([20, -70, 0, -40, 0, 10.0])), {"elbow", "wrist"}),
])
def test_singularity_type(q, kind):
    assert call(ex.singularity_type, q) == kind
    assert abs(np.linalg.det(jac_six(q))) < 1e-9


def test_singularity_type_generic():
    for _ in range(20):
        q = rng.uniform(-np.pi, np.pi, 6)
        kinds = call(ex.singularity_type, q)
        assert (abs(np.linalg.det(jac_six(q))) < 1e-6) == bool(kinds) or abs(np.linalg.det(jac_six(q))) < 1e-4


# ------------------------------------------------------------------ 9. best_condition_2r
def test_best_condition_isotropic():
    th, k = call(ex.best_condition_2r, np.sqrt(2) * 0.25, 0.25)
    assert np.isclose(np.degrees(th), 135, atol=0.05) and k == pytest.approx(1, abs=1e-5)


def test_best_condition_equal_links_is_golden():
    th, k = call(ex.best_condition_2r, 0.3, 0.3)
    assert k == pytest.approx((1 + np.sqrt(5)) / 2, abs=1e-5)
    assert np.isclose(np.cos(th), -2 / 3, atol=1e-3)


def test_best_condition_against_brute_force():
    th, k = call(ex.best_condition_2r, 0.35, 0.30)
    grid = np.linspace(0.01, np.pi - 0.01, 4000)
    ks = [np.linalg.cond(jac2r([0.7, t])) for t in grid]
    assert k == pytest.approx(min(ks), rel=1e-4)
    assert abs(th - grid[int(np.argmin(ks))]) < 2e-3
