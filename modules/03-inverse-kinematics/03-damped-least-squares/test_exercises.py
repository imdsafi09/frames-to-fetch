"""Tests for Lesson 3.3. Run:  pytest modules/03-inverse-kinematics/03-damped-least-squares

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
    spec = importlib.util.spec_from_file_location(f"lesson_3_3_{name}", HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ex = _load(TARGET)


def call(fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except NotImplementedError:
        pytest.fail(f"{fn.__name__}() is not implemented yet. Open {TARGET}.py and fill it in.", pytrace=False)


rng = np.random.default_rng(33)
D = np.deg2rad
L2 = [0.35, 0.30]
L4 = [0.3, 0.25, 0.2, 0.15]
LIM4 = D(np.array([[-150, 150], [-100, 100], [-100, 100], [-100, 100]]))


def fk_ref(q, L):
    phi = np.cumsum(q)
    return np.array([np.sum(np.asarray(L) * np.cos(phi)), np.sum(np.asarray(L) * np.sin(phi))])


def jac_ref(q, L, h=1e-7):
    return np.array([(fk_ref(q + h * e, L) - fk_ref(q - h * e, L)) / (2 * h) for e in np.eye(len(q))]).T


# ------------------------------------------------------------------ 1. dls_step
@pytest.mark.parametrize("shape", [(2, 2), (2, 4), (6, 7), (3, 2)])
def test_dls_step_matches_the_normal_equations(shape):
    J = rng.normal(size=shape)
    e = rng.normal(size=shape[0])
    lam = 0.3
    dq = np.asarray(call(ex.dls_step, J, e, lam))
    alt = np.linalg.solve(J.T @ J + lam ** 2 * np.eye(shape[1]), J.T @ e)
    assert dq.shape == (shape[1],)
    assert np.allclose(dq, alt)


def test_dls_step_minimises_the_damped_objective():
    J, e, lam = rng.normal(size=(2, 3)), rng.normal(size=2), 0.2
    dq = np.asarray(call(ex.dls_step, J, e, lam))
    f = lambda x: np.sum((J @ x - e) ** 2) + lam ** 2 * np.sum(x ** 2)
    for _ in range(20):
        assert f(dq) <= f(dq + 1e-3 * rng.normal(size=3)) + 1e-15


def test_dls_step_tends_to_the_pseudo_inverse():
    J, e = rng.normal(size=(2, 3)), rng.normal(size=2)
    assert np.allclose(call(ex.dls_step, J, e, 1e-7), np.linalg.pinv(J) @ e, atol=1e-8)


def test_dls_step_is_bounded_even_when_singular():
    J = np.array([[0.0, 0.0], [0.65, 0.30]])  # the 2R arm stretched straight
    e = np.array([0.2, 0.0])  # the direction it can't move in
    for lam in (0.01, 0.1, 0.5):
        dq = np.asarray(call(ex.dls_step, J, e, lam))
        assert np.all(np.isfinite(dq))
        assert np.linalg.norm(dq) <= np.linalg.norm(e) / (2 * lam) + 1e-12


# ------------------------------------------------------------------ 2. damped_gains
def test_damped_gains():
    s = np.array([2.0, 0.5, 0.1, 0.0])
    g = np.asarray(call(ex.damped_gains, s, 0.1))
    assert np.allclose(g, s / (s ** 2 + 0.01))
    assert np.isclose(g[2], 1 / (2 * 0.1))  # the largest possible gain, at σ = λ
    assert np.allclose(call(ex.damped_gains, np.array([2.0, 0.5, 0.0]), 0.0), [0.5, 2.0, 0.0])
    sg = np.logspace(-4, 1, 200)
    assert np.all(np.asarray(call(ex.damped_gains, sg, 0.05)) <= 1 / (2 * 0.05) + 1e-12)


# ------------------------------------------------------------------ 3. adaptive_damping
def test_adaptive_damping():
    assert call(ex.adaptive_damping, 0.2, 0.05, 0.1) == 0.0
    assert np.isclose(call(ex.adaptive_damping, 0.0, 0.05, 0.1), 0.1)
    assert np.isclose(call(ex.adaptive_damping, 0.05 - 1e-9, 0.05, 0.1), 0.0, atol=1e-4)
    vals = [call(ex.adaptive_damping, s, 0.05, 0.1) for s in np.linspace(0, 0.06, 30)]
    assert all(b <= a + 1e-15 for a, b in zip(vals, vals[1:]))
    assert isinstance(call(ex.adaptive_damping, 0.01), float)


# ------------------------------------------------------------------ 4. ik_dls
def test_ik_dls_reaches_a_reachable_target():
    q_true = np.array([0.4, 1.2])
    target = fk_ref(q_true, L2)
    q, ok, errs = call(ex.ik_dls, target, [0.0, 0.5], L2, lam=0.02)
    assert ok
    assert np.linalg.norm(fk_ref(q, L2) - target) < 1e-10
    assert np.isclose(errs[0], np.linalg.norm(target - fk_ref([0.0, 0.5], L2)))


def test_ik_dls_from_a_singular_start():
    """Straight arm: the pseudo-inverse step is huge; the damped one isn't, and it still converges."""
    target = np.array([0.42, -0.18])
    q, ok, errs = call(ex.ik_dls, target, [-0.4, 1e-4], L2, lam=0.05, max_iter=300)
    assert ok
    assert np.all(np.isfinite(errs))
    assert max(errs) < 1.0  # it never flung the arm far away


def test_ik_dls_out_of_reach_settles_at_the_closest_point():
    target = np.array([0.8, 0.0])
    q, ok, errs = call(ex.ik_dls, target, [0.3, 0.5], L2, lam=0.15, max_iter=300)
    assert not ok
    assert len(errs) == 301
    # it settles at the best it can do (stretched straight at it, 0.15 m short) and stays there
    assert abs(errs[-1] - 0.15) < 1e-6
    assert all(b <= a + 1e-12 for a, b in zip(errs[50:], errs[51:]))
    assert abs(np.arctan2(*fk_ref(q, L2)[::-1])) < 1e-4  # pointing straight at the target


# ------------------------------------------------------------------ 5. nullspace_projector
def test_nullspace_projector_properties():
    J = rng.normal(size=(2, 5))
    N = np.asarray(call(ex.nullspace_projector, J))
    assert N.shape == (5, 5)
    assert np.allclose(J @ N, 0, atol=1e-12)
    assert np.allclose(N @ N, N)
    assert np.allclose(N, N.T)
    assert np.isclose(np.trace(N), 3)  # rank n − m


def test_nullspace_projector_square_full_rank_is_zero():
    assert np.allclose(call(ex.nullspace_projector, rng.normal(size=(3, 3))), 0, atol=1e-12)


# ------------------------------------------------------------------ 6. joint_limit_gradient
def test_joint_limit_gradient_matches_finite_differences():
    q = rng.uniform(-1, 1, 4)
    lo, hi = LIM4[:, 0], LIM4[:, 1]
    H = lambda v: 0.5 * np.sum(((v - (lo + hi) / 2) / (hi - lo)) ** 2)
    fd = np.array([(H(q + 1e-6 * e) - H(q - 1e-6 * e)) / 2e-6 for e in np.eye(4)])
    assert np.allclose(call(ex.joint_limit_gradient, q, LIM4), fd, atol=1e-9)


def test_joint_limit_gradient_zero_in_the_middle():
    lim = np.array([[-1.0, 3.0], [0.0, 2.0]])
    assert np.allclose(call(ex.joint_limit_gradient, [1.0, 1.0], lim), 0)
    g = call(ex.joint_limit_gradient, [2.5, 0.2], lim)
    assert g[0] > 0 and g[1] < 0


# ------------------------------------------------------------------ 7. redundant_step
def test_redundant_step_keeps_the_primary_task():
    q = rng.uniform(-1, 1, 4)
    J = jac_ref(q, L4)
    e = rng.normal(size=2) * 0.01
    z = rng.normal(size=4)
    dq = np.asarray(call(ex.redundant_step, J, e, z))
    assert np.allclose(J @ dq, e)
    assert np.allclose(call(ex.redundant_step, J, e, np.zeros(4)), np.linalg.pinv(J) @ e)
    # the secondary part is exactly z projected onto the null space
    N = np.eye(4) - np.linalg.pinv(J) @ J
    assert np.allclose(dq - np.linalg.pinv(J) @ e, N @ z)


def test_redundant_step_damped():
    J, e, z = rng.normal(size=(2, 4)), rng.normal(size=2), rng.normal(size=4)
    N = np.eye(4) - np.linalg.pinv(J) @ J
    dls = J.T @ np.linalg.solve(J @ J.T + 0.04 * np.eye(2), e)
    assert np.allclose(call(ex.redundant_step, J, e, z, 0.2), dls + N @ z)


# ------------------------------------------------------------------ 8. ik_with_limits
def reachable_targets(n, seed=1):
    qs = np.random.default_rng(seed).uniform(LIM4[:, 0] * 0.9, LIM4[:, 1] * 0.9, (n, 4))
    return [fk_ref(q, L4) for q in qs]


def test_ik_with_limits_reaches_and_stays_inside():
    q0 = D(np.array([10.0, 30, 30, 30]))
    misses = []
    for target in reachable_targets(25):
        q, ok, errs = call(ex.ik_with_limits, target, q0, L4, LIM4)
        assert np.all(q >= LIM4[:, 0] - 1e-12) and np.all(q <= LIM4[:, 1] + 1e-12)
        if ok:
            assert np.linalg.norm(fk_ref(q, L4) - target) < 1e-8
        else:
            misses.append(target)
    # it is still a local method: about 1 target in 150 jams against a limit. Allow one miss.
    assert len(misses) <= 1, f"did not reach {misses}"


def test_ik_with_limits_where_plain_ik_breaks_them():
    target = np.array([-0.35, 0.15])  # behind the shoulder: the easy way round needs > 100° bends
    q0 = D(np.array([10.0, 30, 30, 30]))
    q_plain = q0.copy()
    for _ in range(200):  # unconstrained pseudo-inverse IK
        q_plain = q_plain + np.linalg.pinv(jac_ref(q_plain, L4)) @ (target - fk_ref(q_plain, L4))
    assert np.linalg.norm(fk_ref(q_plain, L4) - target) < 1e-8
    assert np.any(np.abs(q_plain) > LIM4[:, 1])  # it got there by breaking a limit
    q, ok, _ = call(ex.ik_with_limits, target, q0, L4, LIM4)
    assert ok
    assert np.all(np.abs(q) <= LIM4[:, 1] + 1e-12)


def test_ik_with_limits_start_outside_is_clipped():
    q, ok, errs = call(ex.ik_with_limits, reachable_targets(1)[0], D(np.array([200.0, 0, 0, 0])), L4, LIM4)
    assert np.all(q <= LIM4[:, 1] + 1e-12)


# ------------------------------------------------------------------ 9. self_motion
def test_self_motion_keeps_the_tip_still():
    q0 = D(np.array([20.0, 40, -30, 50]))
    p0 = fk_ref(q0, L4)
    Q = np.asarray(call(ex.self_motion, q0, L4, np.array([1.0, 0, 0, 0]), steps=60, step=0.03))
    assert Q.shape[1] == 4 and len(Q) > 30
    assert np.allclose(Q[0], q0)
    for q in Q:
        assert np.linalg.norm(fk_ref(q, L4) - p0) < 1e-6
    assert np.ptp(Q[:, 0]) > 0.5  # the shoulder really moved
    steps = np.linalg.norm(np.diff(Q, axis=0), axis=1)
    assert np.all(steps < 0.06)


def test_self_motion_square_arm_cannot_move():
    q0 = np.array([0.3, 1.0])
    Q = np.asarray(call(ex.self_motion, q0, L2, np.array([1.0, 0.0]), steps=10))
    assert len(Q) == 1  # a 2R arm has no null space away from singularities
