"""Tests for Lesson 1.2. Run:  pytest modules/01-spatial-math/02-3d-rotations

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
    spec = importlib.util.spec_from_file_location(f"lesson_1_2_{name}", HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ex = _load(TARGET)


def call(fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except NotImplementedError:
        pytest.fail(f"{fn.__name__}() is not implemented yet. Open {TARGET}.py and fill it in.", pytrace=False)


rng = np.random.default_rng(12)
X, Y, Z = np.eye(3)


def random_R():
    """Random rotation via QR (independent of the learner's code)."""
    Q, Rr = np.linalg.qr(rng.normal(size=(3, 3)))
    Q = Q @ np.diag(np.sign(np.diag(Rr)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    return Q


def ref_rodrigues(k, t):
    k = np.asarray(k, float) / np.linalg.norm(k)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


# --------------------------------------------------------------------- 1. elementary rotations
class TestElementary:
    @pytest.mark.parametrize("name,axis", [("rotx", X), ("roty", Y), ("rotz", Z)])
    def test_axis_is_fixed(self, name, axis):
        R = call(getattr(ex, name), 0.7)
        np.testing.assert_allclose(R @ axis, axis, atol=1e-12, err_msg=f"{name} must leave its own axis unchanged")

    def test_cyclic_quarter_turns(self):
        np.testing.assert_allclose(call(ex.rotz, np.pi / 2) @ X, Y, atol=1e-12, err_msg="rotz(90°): x → y")
        np.testing.assert_allclose(call(ex.rotx, np.pi / 2) @ Y, Z, atol=1e-12, err_msg="rotx(90°): y → z")
        np.testing.assert_allclose(call(ex.roty, np.pi / 2) @ Z, X, atol=1e-12,
                                   err_msg="roty(90°): z → x. Check where the minus sign goes in roty.")

    @pytest.mark.parametrize("name", ["rotx", "roty", "rotz"])
    def test_proper_rotation(self, name):
        R = call(getattr(ex, name), -2.1)
        np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)
        assert np.isclose(np.linalg.det(R), 1)

    def test_non_commutative(self):
        A = call(ex.rotx, np.pi / 2) @ call(ex.rotz, np.pi / 2)
        B = call(ex.rotz, np.pi / 2) @ call(ex.rotx, np.pi / 2)
        np.testing.assert_allclose(A, [[0, -1, 0], [0, 0, -1], [1, 0, 0]], atol=1e-12)
        np.testing.assert_allclose(B, [[0, 0, 1], [1, 0, 0], [0, 1, 0]], atol=1e-12)


# --------------------------------------------------------------------- 2. is_rotation
class TestIsRotation:
    def test_accepts_rotations(self):
        for _ in range(5):
            assert call(ex.is_rotation, random_R())

    def test_rejects_reflection(self):
        assert not call(ex.is_rotation, np.diag([1.0, 1.0, -1.0])), "det = −1 is a reflection, not a rotation"

    def test_rejects_scaled(self):
        assert not call(ex.is_rotation, 1.01 * np.eye(3))

    def test_rejects_shear(self):
        M = np.eye(3)
        M[0, 1] = 0.05
        assert not call(ex.is_rotation, M)

    def test_rejects_wrong_shape(self):
        assert not call(ex.is_rotation, np.eye(2))

    def test_tolerance(self):
        R = random_R() + 1e-9
        assert call(ex.is_rotation, R), "tiny round-off should be tolerated"


# --------------------------------------------------------------------- 3. skew / unskew
class TestSkew:
    def test_cross_product(self):
        for _ in range(5):
            w, v = rng.normal(size=3), rng.normal(size=3)
            np.testing.assert_allclose(call(ex.skew, w) @ v, np.cross(w, v), atol=1e-12)

    def test_is_skew_symmetric(self):
        S = call(ex.skew, rng.normal(size=3))
        np.testing.assert_allclose(S, -S.T, atol=1e-12)

    def test_round_trip(self):
        w = rng.normal(size=3)
        np.testing.assert_allclose(call(ex.unskew, call(ex.skew, w)), w, atol=1e-12)


# --------------------------------------------------------------------- 4. Rodrigues
class TestRodrigues:
    def test_matches_elementary(self):
        np.testing.assert_allclose(call(ex.axis_angle_to_R, Z, 0.9), [[np.cos(.9), -np.sin(.9), 0], [np.sin(.9), np.cos(.9), 0], [0, 0, 1]], atol=1e-12)

    def test_normalises_axis(self):
        np.testing.assert_allclose(call(ex.axis_angle_to_R, np.array([0, 0, 5.0]), 0.9),
                                   call(ex.axis_angle_to_R, Z, 0.9), atol=1e-12,
                                   err_msg="The axis must be normalised inside the function")

    def test_general(self):
        for _ in range(5):
            k, t = rng.normal(size=3), rng.uniform(-np.pi, np.pi)
            R = call(ex.axis_angle_to_R, k, t)
            np.testing.assert_allclose(R, ref_rodrigues(k, t), atol=1e-10)
            np.testing.assert_allclose(R @ (k / np.linalg.norm(k)), k / np.linalg.norm(k), atol=1e-10,
                                       err_msg="the axis must be left unchanged")

    def test_120_about_diagonal_cycles_axes(self):
        R = call(ex.axis_angle_to_R, np.ones(3), 2 * np.pi / 3)
        np.testing.assert_allclose(R, [[0, 0, 1], [1, 0, 0], [0, 1, 0]], atol=1e-12)


# --------------------------------------------------------------------- 5. R → axis–angle
class TestToAxisAngle:
    def check(self, R):
        k, t = call(ex.R_to_axis_angle, R)
        k = np.asarray(k, float)
        assert 0 <= t <= np.pi + 1e-9, f"theta must be in [0, π], got {t}"
        assert np.isclose(np.linalg.norm(k), 1), "axis must be a unit vector"
        np.testing.assert_allclose(ref_rodrigues(k, t), R, atol=1e-7, err_msg="axis/angle do not reproduce R")

    def test_random(self):
        for _ in range(10):
            self.check(random_R())

    def test_identity(self):
        k, t = call(ex.R_to_axis_angle, np.eye(3))
        assert abs(t) < 1e-9

    def test_tiny_angle_no_nan(self):
        R = ref_rodrigues([1, 2, 3], 1e-9) + np.eye(3) * 1e-16  # trace may slightly exceed 3
        k, t = call(ex.R_to_axis_angle, R)
        assert np.isfinite(t), "clip the arccos argument to [−1, 1]"

    @pytest.mark.parametrize("axis", [X, Y, Z, np.array([1.0, 1, 0]), np.array([1.0, -2, 3])])
    def test_half_turn(self, axis):
        self.check(ref_rodrigues(axis, np.pi))


# --------------------------------------------------------------------- 6. angle_between
class TestAngleBetween:
    def test_known(self):
        R1 = random_R()
        R2 = R1 @ ref_rodrigues([0.3, -1, 2], 0.4)
        assert np.isclose(call(ex.angle_between, R1, R2), 0.4)

    def test_symmetric_and_zero(self):
        A, B = random_R(), random_R()
        assert np.isclose(call(ex.angle_between, A, B), call(ex.angle_between, B, A))
        assert call(ex.angle_between, A, A) < 1e-6


# --------------------------------------------------------------------- 7. orthonormalize
class TestOrthonormalize:
    def test_fixes_drifted_matrix(self):
        R = random_R()
        M = R + 0.02 * rng.normal(size=(3, 3))
        Rn = call(ex.orthonormalize, M)
        np.testing.assert_allclose(Rn.T @ Rn, np.eye(3), atol=1e-10)
        assert np.isclose(np.linalg.det(Rn), 1)
        assert np.linalg.norm(Rn - R) < 0.1, "result should stay close to the original rotation"

    def test_leaves_rotation_alone(self):
        R = random_R()
        np.testing.assert_allclose(call(ex.orthonormalize, R), R, atol=1e-10)

    def test_never_returns_reflection(self):
        Rn = call(ex.orthonormalize, np.diag([1.0, 1.0, -1.0]) + 0.01)
        assert np.isclose(np.linalg.det(Rn), 1), "fix the sign so det = +1"


# --------------------------------------------------------------------- 8. integrate_gyro
class TestIntegrateGyro:
    def test_shape_and_start(self):
        R0 = random_R()
        out = call(ex.integrate_gyro, R0, np.zeros((5, 3)), 0.1)
        assert np.shape(out) == (6, 3, 3)
        np.testing.assert_allclose(out[0], R0)
        np.testing.assert_allclose(out[-1], R0, atol=1e-12, err_msg="zero angular velocity must not move")

    def test_constant_spin_is_exact(self):
        w = np.array([0.3, -0.8, 1.1])
        N, dt = 50, 0.04
        out = call(ex.integrate_gyro, np.eye(3), np.tile(w, (N, 1)), dt)
        np.testing.assert_allclose(out[-1], ref_rodrigues(w, np.linalg.norm(w) * N * dt), atol=1e-9,
                                   err_msg="constant ω for T seconds = rotation by |ω|T about ω")

    def test_body_frame(self):
        R0 = ref_rodrigues([1, 0, 0], 0.7)  # tilted
        out = call(ex.integrate_gyro, R0, np.tile([0, 0, 1.0], (10, 1)), 0.1)
        np.testing.assert_allclose(out[-1], R0 @ ref_rodrigues(Z, 1.0), atol=1e-9,
                                   err_msg="gyro rates are in the BODY frame: post-multiply")

    def test_stays_on_so3(self):
        omegas = rng.normal(size=(2000, 3)) * 2
        out = call(ex.integrate_gyro, np.eye(3), omegas, 0.02)
        R = out[-1]
        np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-9, err_msg="the exponential update must not drift off SO(3)")
