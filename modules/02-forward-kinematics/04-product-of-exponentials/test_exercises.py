"""Tests for Lesson 2.4. Run:  pytest modules/02-forward-kinematics/04-product-of-exponentials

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
    spec = importlib.util.spec_from_file_location(f"lesson_2_4_{name}", HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ex = _load(TARGET)


def call(fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except NotImplementedError:
        pytest.fail(f"{fn.__name__}() is not implemented yet. Open {TARGET}.py and fill it in.", pytrace=False)


D = np.deg2rad
rng = np.random.default_rng(24)


# ------------------------------------------------------------------ independent references
def expm_ref(A):
    """Matrix exponential by scaling and squaring a Taylor series (no closed form)."""
    k = max(0, int(np.ceil(np.log2(max(np.linalg.norm(A, 1), 1e-16)))) + 1)
    B = A / 2 ** k
    E, term = np.eye(len(A)), np.eye(len(A))
    for j in range(1, 30):
        term = term @ B / j
        E = E + term
    for _ in range(k):
        E = E @ E
    return E


def hat(S):
    w, v = S[:3], S[3:]
    return np.array([[0, -w[2], w[1], v[0]], [w[2], 0, -w[0], v[1]], [-w[1], w[0], 0, v[2]], [0, 0, 0, 0.0]])


def dh(theta, d, a, alpha):
    ct, st, ca, sa = np.cos(theta), np.sin(theta), np.cos(alpha), np.sin(alpha)
    return np.array([[ct, -st * ca, st * sa, a * ct], [st, ct * ca, -ct * sa, a * st], [0, sa, ca, d], [0, 0, 0, 1.0]])


def fk_dh(q, table, kinds):
    T = np.eye(4)
    for (th, d, a, al), k, qi in zip(table, kinds, q):
        T = T @ (dh(th + qi, d, a, al) if k == "R" else dh(th, d + qi, a, al))
    return T


UR5 = np.array([[0, 0.089159, 0, np.pi / 2], [0, 0, -0.425, 0], [0, 0, -0.39225, 0],
                [0, 0.10915, 0, np.pi / 2], [0, 0.09465, 0, -np.pi / 2], [0, 0.0823, 0, 0]])
SCARA = np.array([[0, 0.40, 0.35, 0], [0, 0, 0.30, np.pi], [0, 0, 0, 0], [0, 0.10, 0, 0]])
# The SCARA written by hand in PoE form (the lesson's example)
SCARA_M = np.array([[1, 0, 0, 0.65], [0, -1, 0, 0], [0, 0, -1, 0.30], [0, 0, 0, 1.0]])
SCARA_S = np.array([[0, 0, 1, 0, 0, 0], [0, 0, 1, 0, -0.35, 0], [0, 0, 0, 0, 0, -1], [0, 0, -1, 0, 0.65, 0.0]])


def rand_twist(unit=True):
    w = rng.normal(size=3)
    if unit:
        w /= np.linalg.norm(w)
    return np.concatenate([w, rng.normal(size=3)])


# --------------------------------------------------------------------- 1. screw_axis
class TestScrewAxis:
    def test_vertical_axis_off_origin(self):
        np.testing.assert_allclose(call(ex.screw_axis, "R", [0, 0, 1], [1, 0, 0]), [0, 0, 1, 0, -1, 0], atol=1e-12)

    def test_any_point_on_the_axis(self):
        u, q = rng.normal(size=3), rng.normal(size=3)
        a = call(ex.screw_axis, "R", u, q)
        b = call(ex.screw_axis, "R", u, q + 2.7 * u)
        np.testing.assert_allclose(a, b, atol=1e-12)

    def test_unit_direction(self):
        S = call(ex.screw_axis, "R", [0, 0, 5], [0, 2, 0])
        np.testing.assert_allclose(S, [0, 0, 1, 2, 0, 0], atol=1e-12)

    def test_pitch(self):
        S = call(ex.screw_axis, "R", [0, 0, 1], [0, 0, 0], pitch=0.1)
        np.testing.assert_allclose(S, [0, 0, 1, 0, 0, 0.1], atol=1e-12)

    def test_prismatic(self):
        np.testing.assert_allclose(call(ex.screw_axis, "P", [0, 3, 4]), [0, 0, 0, 0, 0.6, 0.8], atol=1e-12)

    def test_errors(self):
        with pytest.raises(ValueError):
            call(ex.screw_axis, "X", [0, 0, 1], [0, 0, 0])
        with pytest.raises(ValueError):
            call(ex.screw_axis, "R", [0, 0, 1])


# --------------------------------------------------------------------- 2. twist_matrix
class TestTwistMatrix:
    def test_matches(self):
        S = rand_twist()
        np.testing.assert_allclose(call(ex.twist_matrix, S), hat(S), atol=1e-15)

    def test_points_on_the_axis_do_not_move(self):
        u, q = rng.normal(size=3), rng.normal(size=3)
        S = call(ex.screw_axis, "R", u, q)
        vel = call(ex.twist_matrix, S) @ np.append(q + 0.4 * u, 1)
        np.testing.assert_allclose(vel, 0, atol=1e-12)


# --------------------------------------------------------------------- 3. exp_twist
class TestExp:
    @pytest.mark.parametrize("unit", [True, False])
    def test_matches_series(self, unit):
        for _ in range(10):
            S, th = rand_twist(unit), rng.uniform(-4, 4)
            np.testing.assert_allclose(call(ex.exp_twist, S, th), expm_ref(hat(S) * th), atol=1e-9)

    def test_prismatic(self):
        S = np.array([0, 0, 0, 0.6, 0, 0.8])
        T = call(ex.exp_twist, S, 0.5)
        np.testing.assert_allclose(T, [[1, 0, 0, 0.3], [0, 1, 0, 0], [0, 0, 1, 0.4], [0, 0, 0, 1]], atol=1e-15)

    def test_turns_about_its_line(self):
        u, q = rng.normal(size=3), rng.normal(size=3)
        u /= np.linalg.norm(u)
        T = call(ex.exp_twist, call(ex.screw_axis, "R", u, q), 1.3)
        np.testing.assert_allclose(T @ np.append(q - 0.8 * u, 1), np.append(q - 0.8 * u, 1), atol=1e-12)

    def test_full_turn(self):
        S = call(ex.screw_axis, "R", [1, 1, 0], [0.3, -0.2, 0.5])
        np.testing.assert_allclose(call(ex.exp_twist, S, 2 * np.pi), np.eye(4), atol=1e-12)

    def test_pitch_advances_along_the_axis(self):
        S = call(ex.screw_axis, "R", [0, 0, 1], [1, 0, 0], pitch=0.05)
        T = call(ex.exp_twist, S, 2 * np.pi)
        np.testing.assert_allclose(T[:3, 3], [0, 0, 0.05 * 2 * np.pi], atol=1e-12)

    def test_zero_angle(self):
        np.testing.assert_allclose(call(ex.exp_twist, rand_twist(), 0.0), np.eye(4), atol=1e-15)


# --------------------------------------------------------------------- 4. fk_space
class TestFKSpace:
    def test_planar_2r(self):
        M = np.eye(4)
        M[0, 3] = 0.65
        S = [[0, 0, 1, 0, 0, 0], [0, 0, 1, 0, -0.35, 0]]
        for _ in range(5):
            t1, t2 = rng.uniform(-np.pi, np.pi, 2)
            T = call(ex.fk_space, M, S, [t1, t2])
            np.testing.assert_allclose(T[:2, 3], [0.35 * np.cos(t1) + 0.3 * np.cos(t1 + t2), 0.35 * np.sin(t1) + 0.3 * np.sin(t1 + t2)], atol=1e-12)

    def test_home(self):
        np.testing.assert_allclose(call(ex.fk_space, SCARA_M, SCARA_S, np.zeros(4)), SCARA_M, atol=1e-15)

    def test_scara_matches_dh(self):
        for _ in range(10):
            q = np.concatenate([rng.uniform(-np.pi, np.pi, 2), [rng.uniform(0, 0.2)], [rng.uniform(-np.pi, np.pi)]])
            np.testing.assert_allclose(call(ex.fk_space, SCARA_M, SCARA_S, q), fk_dh(q, SCARA, "RRPR"), atol=1e-12)

    def test_order_matters(self):
        q = [0.4, -1.0, 0.1, 0.7]
        T = np.eye(4)
        for S, th in zip(SCARA_S[::-1], q[::-1]):
            T = T @ expm_ref(hat(S) * th)
        assert np.linalg.norm((T @ SCARA_M)[:3, 3] - call(ex.fk_space, SCARA_M, SCARA_S, q)[:3, 3]) > 0.05


# --------------------------------------------------------------------- 5. adjoint
class TestAdjoint:
    def T(self):
        return expm_ref(hat(rand_twist()) * rng.uniform(-2, 2))

    def test_changes_frame_of_a_twist(self):
        T, S = self.T(), rand_twist()
        np.testing.assert_allclose(hat(call(ex.adjoint, T) @ S), T @ hat(S) @ np.linalg.inv(T), atol=1e-12)

    def test_product_and_inverse(self):
        A, B = self.T(), self.T()
        np.testing.assert_allclose(call(ex.adjoint, A @ B), call(ex.adjoint, A) @ call(ex.adjoint, B), atol=1e-12)
        np.testing.assert_allclose(call(ex.adjoint, np.linalg.inv(A)), np.linalg.inv(call(ex.adjoint, A)), atol=1e-12)


# --------------------------------------------------------------------- 6/7. body form
class TestBody:
    def test_body_axes_of_the_scara(self):
        B = call(ex.space_to_body, SCARA_M, SCARA_S)
        assert np.shape(B) == (4, 6)
        # the tool sits on joint 4's axis, so in the tool frame that joint turns about its own z
        np.testing.assert_allclose(B[3], [0, 0, 1, 0, 0, 0], atol=1e-12)

    @pytest.mark.parametrize("which", ["SCARA", "UR5"])
    def test_body_equals_space(self, which):
        if which == "SCARA":
            M, S, n = SCARA_M, SCARA_S, 4
        else:
            M, S = call(ex.poe_from_dh, UR5)
            n = 6
        B = call(ex.space_to_body, M, S)
        for _ in range(5):
            q = rng.uniform(-np.pi, np.pi, n)
            np.testing.assert_allclose(call(ex.fk_body, M, B, q), call(ex.fk_space, M, S, q), atol=1e-12)


# --------------------------------------------------------------------- 8. poe_from_dh
class TestFromDH:
    def test_scara(self):
        M, S = call(ex.poe_from_dh, SCARA, "RRPR")
        np.testing.assert_allclose(M, SCARA_M, atol=1e-12)
        np.testing.assert_allclose(S, SCARA_S, atol=1e-12)

    def test_ur5_matches_dh_everywhere(self):
        M, S = call(ex.poe_from_dh, UR5)
        for _ in range(20):
            q = rng.uniform(-np.pi, np.pi, 6)
            np.testing.assert_allclose(call(ex.fk_space, M, S, q), fk_dh(q, UR5, "RRRRRR"), atol=1e-12)

    def test_offsets(self):
        table = UR5.copy()
        table[1, 0] = -np.pi / 2  # home is now the upright arm
        M, S = call(ex.poe_from_dh, table)
        assert M[2, 3] > 0.9  # the tool is about a metre up at home
        q = rng.uniform(-np.pi, np.pi, 6)
        np.testing.assert_allclose(call(ex.fk_space, M, S, q), fk_dh(q, table, "RRRRRR"), atol=1e-12)


# --------------------------------------------------------------------- 9. space_axes
class TestSpaceAxes:
    def test_first_axis_never_moves(self):
        M, S = call(ex.poe_from_dh, UR5)
        A = call(ex.space_axes, S, rng.uniform(-np.pi, np.pi, 6))
        np.testing.assert_allclose(A[0], S[0], atol=1e-15)

    def test_home(self):
        M, S = call(ex.poe_from_dh, UR5)
        np.testing.assert_allclose(call(ex.space_axes, S, np.zeros(6)), S, atol=1e-15)

    def test_they_are_the_joint_velocities(self):
        # nudging joint i moves the tool by the twist S_i(θ): d/dε T(θ + ε e_i) T(θ)⁻¹ = [S_i(θ)]
        M, S = call(ex.poe_from_dh, UR5)
        q = rng.uniform(-np.pi, np.pi, 6)
        A = call(ex.space_axes, S, q)
        T0inv = np.linalg.inv(call(ex.fk_space, M, S, q))
        h = 1e-6
        for i in range(6):
            dq = np.zeros(6)
            dq[i] = h
            Td = (call(ex.fk_space, M, S, q + dq) - call(ex.fk_space, M, S, q - dq)) / (2 * h)
            np.testing.assert_allclose(Td @ T0inv, hat(A[i]), atol=1e-7)
