"""Tests for Lesson 1.3. Run:  pytest modules/01-spatial-math/03-euler-angles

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
    spec = importlib.util.spec_from_file_location(f"lesson_1_3_{name}", HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ex = _load(TARGET)


def call(fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except NotImplementedError:
        pytest.fail(f"{fn.__name__}() is not implemented yet. Open {TARGET}.py and fill it in.", pytrace=False)


rng = np.random.default_rng(13)
D = np.deg2rad


# Independent reference helpers (not taken from the learner's file)
def Rx(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def Ry(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def Rz(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


ROT = {"x": Rx, "y": Ry, "z": Rz}


def ref_seq(seq, q):
    a, b, c = seq.lower()
    return ROT[a](q[0]) @ ROT[b](q[1]) @ ROT[c](q[2])


def angle_between(A, B):
    return np.arccos(np.clip((np.trace(A.T @ B) - 1) / 2, -1, 1))


# --------------------------------------------------------------------- 1. ypr_to_R
class TestYprToR:
    def test_matches_definition(self):
        y, p, r = 0.4, -0.7, 1.9
        np.testing.assert_allclose(call(ex.ypr_to_R, y, p, r), Rz(y) @ Ry(p) @ Rx(r), atol=1e-12)

    def test_camera_mount_from_lesson_1_2(self):
        np.testing.assert_allclose(call(ex.ypr_to_R, D(90), 0, D(90)), [[0, 0, 1], [1, 0, 0], [0, 1, 0]], atol=1e-12)

    def test_positive_pitch_tips_nose_down(self):
        nose = call(ex.ypr_to_R, 0, D(30), 0) @ [1, 0, 0]
        assert nose[2] < 0, "With z up, Ry(+θ) tips the x axis (nose) downward"


# --------------------------------------------------------------------- 2. R_to_ypr
class TestRToYpr:
    @pytest.mark.parametrize("ypr", [(0.3, 0.2, -0.4), (2.9, -1.2, 3.0), (-2.0, 1.4, -2.5), (0.0, 0.0, 0.0)])
    def test_round_trip(self, ypr):
        out = call(ex.R_to_ypr, Rz(ypr[0]) @ Ry(ypr[1]) @ Rx(ypr[2]))
        np.testing.assert_allclose(out, ypr, atol=1e-9)

    def test_pitch_range_and_same_orientation(self):
        # pitch 120° is outside [-90°, 90°]: the converter must return the OTHER solution
        R = Rz(0.5) @ Ry(D(120)) @ Rx(0.3)
        y, p, r = call(ex.R_to_ypr, R)
        assert -np.pi / 2 - 1e-12 <= p <= np.pi / 2 + 1e-12
        np.testing.assert_allclose(Rz(y) @ Ry(p) @ Rx(r), R, atol=1e-9)

    @pytest.mark.parametrize("pitch", [D(90), D(-90)])
    def test_gimbal_lock(self, pitch):
        R = Rz(D(40)) @ Ry(pitch) @ Rx(D(25))
        y, p, r = call(ex.R_to_ypr, R)
        assert np.all(np.isfinite([y, p, r])), "no NaN at gimbal lock"
        assert np.isclose(r, 0.0), "at gimbal lock, set roll = 0"
        np.testing.assert_allclose(Rz(y) @ Ry(p) @ Rx(r), R, atol=1e-9,
                                   err_msg="the returned angles must still reproduce R")


# --------------------------------------------------------------------- 3. euler_to_R
class TestEulerToR:
    @pytest.mark.parametrize("seq", ["ZYX", "XYZ", "ZXZ", "YZY", "XZY"])
    def test_intrinsic(self, seq):
        q = rng.uniform(-np.pi, np.pi, 3)
        np.testing.assert_allclose(call(ex.euler_to_R, seq, q), ref_seq(seq, q), atol=1e-12)

    def test_extrinsic_xyz_equals_intrinsic_zyx(self):
        a, b, c = 0.3, -0.8, 1.2
        np.testing.assert_allclose(call(ex.euler_to_R, "XYZ", (a, b, c), intrinsic=False),
                                   Rz(c) @ Ry(b) @ Rx(a), atol=1e-12,
                                   err_msg="extrinsic XYZ (a, b, c) = Rz(c) Ry(b) Rx(a)")

    def test_rejects_repeated_axis(self):
        with pytest.raises(ValueError):
            call(ex.euler_to_R, "ZZX", (0.1, 0.2, 0.3))


# --------------------------------------------------------------------- 4. euler_rate_matrix
class TestRateMatrix:
    @pytest.mark.parametrize("seq", ["ZYX", "XYZ", "ZXZ", "YZY"])
    def test_matches_numerical_derivative(self, seq):
        q = rng.uniform(-1.2, 1.2, 3) + np.array([0, 0.3, 0])
        qdot = rng.normal(size=3)
        h = 1e-6
        R = ref_seq(seq, q)
        dR = (ref_seq(seq, q + h * qdot) - ref_seq(seq, q - h * qdot)) / (2 * h)
        W = R.T @ dR  # = [ω_body]x
        omega = np.array([W[2, 1], W[0, 2], W[1, 0]])
        np.testing.assert_allclose(call(ex.euler_rate_matrix, seq, q) @ qdot, omega, atol=1e-6)

    def test_zyx_determinant_is_cos_pitch(self):
        J = call(ex.euler_rate_matrix, "ZYX", (0.4, 0.9, -0.3))
        assert np.isclose(abs(np.linalg.det(J)), np.cos(0.9))


# --------------------------------------------------------------------- 5. is_gimbal_locked
class TestGimbalLocked:
    def test_tait_bryan_locks_at_middle_90(self):
        assert call(ex.is_gimbal_locked, "ZYX", (0.3, np.pi / 2, 0.2))
        assert call(ex.is_gimbal_locked, "XYZ", (0.3, -np.pi / 2, 0.2))
        assert not call(ex.is_gimbal_locked, "ZYX", (0.3, 0.2, 0.2))

    def test_proper_euler_locks_at_middle_0(self):
        assert call(ex.is_gimbal_locked, "ZXZ", (0.5, 0.0, 0.4)), "ZXZ locks when level"
        assert not call(ex.is_gimbal_locked, "ZXZ", (0.5, np.pi / 2, 0.4))


# --------------------------------------------------------------------- 6. euler_rates
class TestEulerRates:
    def test_inverts_rate_matrix(self):
        q = (0.2, 0.5, -0.7)
        w = np.array([0.3, -0.2, 0.9])
        qdot = call(ex.euler_rates, "ZYX", q, w)
        # textbook ZYX equations (q = yaw, pitch, roll)
        _, th, ph = q
        p, qq, r = w
        expected = [(qq * np.sin(ph) + r * np.cos(ph)) / np.cos(th),
                    qq * np.cos(ph) - r * np.sin(ph),
                    p + (qq * np.sin(ph) + r * np.cos(ph)) * np.tan(th)]
        np.testing.assert_allclose(qdot, expected, atol=1e-12)

    def test_raises_at_lock(self):
        with pytest.raises(ValueError):
            call(ex.euler_rates, "ZYX", (0.0, np.pi / 2, 0.0), [0, 0, 1.0])

    def test_rates_blow_up_near_lock(self):
        far = np.abs(call(ex.euler_rates, "ZYX", (0, D(10), 0), [0, 0, 1.0])).max()
        near = np.abs(call(ex.euler_rates, "ZYX", (0, D(89.9), 0), [0, 0, 1.0])).max()
        assert near > 100 * far


# --------------------------------------------------------------------- 7. log / exp
class TestLogExp:
    def test_round_trip(self):
        for _ in range(10):
            phi = rng.normal(size=3)
            phi *= rng.uniform(0.01, 3.0) / np.linalg.norm(phi)
            np.testing.assert_allclose(call(ex.log_so3, call(ex.exp_so3, phi)), phi, atol=1e-9)

    def test_identity(self):
        np.testing.assert_allclose(call(ex.exp_so3, np.zeros(3)), np.eye(3), atol=1e-15)
        np.testing.assert_allclose(call(ex.log_so3, np.eye(3)), np.zeros(3), atol=1e-12)

    def test_half_turn(self):
        R = Rx(np.pi)
        phi = call(ex.log_so3, R)
        assert np.isclose(np.linalg.norm(phi), np.pi)
        np.testing.assert_allclose(call(ex.exp_so3, phi), R, atol=1e-9)

    def test_exp_is_rodrigues(self):
        np.testing.assert_allclose(call(ex.exp_so3, np.array([0, 0, 0.8])), Rz(0.8), atol=1e-12)


# --------------------------------------------------------------------- 8. interpolate
class TestInterpolate:
    def test_endpoints(self):
        A, B = Rz(0.3) @ Ry(0.5), Rx(1.0) @ Rz(-0.4)
        np.testing.assert_allclose(call(ex.interpolate, A, B, 0.0), A, atol=1e-9)
        np.testing.assert_allclose(call(ex.interpolate, A, B, 1.0), B, atol=1e-9)

    def test_constant_speed_shortest_path(self):
        A, B = Rz(0.3) @ Ry(0.5), Rx(1.0) @ Rz(-0.4)
        total = angle_between(A, B)
        Rs = [call(ex.interpolate, A, B, s) for s in np.linspace(0, 1, 11)]
        steps = [angle_between(Rs[i], Rs[i + 1]) for i in range(10)]
        np.testing.assert_allclose(steps, total / 10, atol=1e-9, err_msg="equal steps of the total angle")

    def test_wrap_around_takes_short_way(self):
        A, B = Rz(D(170)), Rz(D(-170))
        mid = call(ex.interpolate, A, B, 0.5)
        np.testing.assert_allclose(mid, Rz(D(180)), atol=1e-9, err_msg="the short way from 170° to −170° passes 180°")
