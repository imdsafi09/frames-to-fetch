"""Tests for Lesson 1.4. Run:  pytest modules/01-spatial-math/04-quaternions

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
    spec = importlib.util.spec_from_file_location(f"lesson_1_4_{name}", HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ex = _load(TARGET)


def call(fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except NotImplementedError:
        pytest.fail(f"{fn.__name__}() is not implemented yet. Open {TARGET}.py and fill it in.", pytrace=False)


rng = np.random.default_rng(14)
D = np.deg2rad
ONE, I, J, K = np.eye(4)


# Independent reference helpers (not taken from the learner's file)
def rodrigues(axis, angle):
    k = np.asarray(axis, float) / np.linalg.norm(axis)
    S = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * S + (1 - np.cos(angle)) * S @ S


def random_unit_q():
    q = rng.normal(size=4)
    return q / np.linalg.norm(q)


def random_axis():
    a = rng.normal(size=3)
    return a / np.linalg.norm(a)


def same_rotation(p, q, atol=1e-9):
    return np.allclose(p, q, atol=atol) or np.allclose(p, -q, atol=atol)


# --------------------------------------------------------------------- 1. q_mul
class TestMul:
    def test_hamilton_rules(self):
        np.testing.assert_allclose(call(ex.q_mul, I, I), -ONE, atol=1e-15, err_msg="i i = -1")
        np.testing.assert_allclose(call(ex.q_mul, I, J), K, atol=1e-15, err_msg="i j = k")
        np.testing.assert_allclose(call(ex.q_mul, J, I), -K, atol=1e-15, err_msg="j i = -k (order matters)")
        np.testing.assert_allclose(call(ex.q_mul, J, K), I, atol=1e-15, err_msg="j k = i")
        np.testing.assert_allclose(call(ex.q_mul, call(ex.q_mul, I, J), K), -ONE, atol=1e-15, err_msg="i j k = -1")

    def test_identity(self):
        q = random_unit_q()
        np.testing.assert_allclose(call(ex.q_mul, ONE, q), q, atol=1e-15)
        np.testing.assert_allclose(call(ex.q_mul, q, ONE), q, atol=1e-15)

    def test_norm_is_multiplicative(self):
        p, q = rng.normal(size=4), rng.normal(size=4)
        assert np.isclose(np.linalg.norm(call(ex.q_mul, p, q)), np.linalg.norm(p) * np.linalg.norm(q))

    def test_associative(self):
        a, b, c = rng.normal(size=4), rng.normal(size=4), rng.normal(size=4)
        np.testing.assert_allclose(call(ex.q_mul, call(ex.q_mul, a, b), c), call(ex.q_mul, a, call(ex.q_mul, b, c)), atol=1e-12)


# --------------------------------------------------------------------- 2. q_conj
class TestConj:
    def test_values(self):
        np.testing.assert_allclose(call(ex.q_conj, np.array([1.0, 2, 3, 4])), [1, -2, -3, -4])

    def test_inverse_of_unit(self):
        q = random_unit_q()
        np.testing.assert_allclose(call(ex.q_mul, q, call(ex.q_conj, q)), ONE, atol=1e-12)


# --------------------------------------------------------------------- 3. q_from_axis_angle
class TestFromAxisAngle:
    def test_half_angle(self):
        q = call(ex.q_from_axis_angle, [0, 0, 1], D(90))
        np.testing.assert_allclose(q, [np.cos(D(45)), 0, 0, np.sin(D(45))], atol=1e-12)

    def test_normalises_axis(self):
        q = call(ex.q_from_axis_angle, [0, 0, 5.0], D(60))
        assert np.isclose(np.linalg.norm(q), 1.0)

    def test_full_turn_is_minus_one(self):
        np.testing.assert_allclose(call(ex.q_from_axis_angle, random_axis(), 2 * np.pi), -ONE, atol=1e-12,
                                   err_msg="a 360° turn gives q = -1: the same rotation as +1")


# --------------------------------------------------------------------- 4. q_rotate
class TestRotate:
    def test_quarter_turn(self):
        q = call(ex.q_from_axis_angle, [0, 0, 1], D(90))
        np.testing.assert_allclose(call(ex.q_rotate, q, [1.0, 0, 0]), [0, 1, 0], atol=1e-12)

    @pytest.mark.parametrize("i", range(5))
    def test_matches_rodrigues(self, i):
        k, th, v = random_axis(), rng.uniform(-np.pi, np.pi), rng.normal(size=3)
        q = call(ex.q_from_axis_angle, k, th)
        np.testing.assert_allclose(call(ex.q_rotate, q, v), rodrigues(k, th) @ v, atol=1e-12)

    def test_minus_q_same_result(self):
        q, v = random_unit_q(), rng.normal(size=3)
        np.testing.assert_allclose(call(ex.q_rotate, -q, v), call(ex.q_rotate, q, v), atol=1e-12)

    def test_composition_order(self):
        # q_AC = q_AB ⊗ q_BC, same order as R_AC = R_AB R_BC
        a, b, v = random_unit_q(), random_unit_q(), rng.normal(size=3)
        lhs = call(ex.q_rotate, call(ex.q_mul, a, b), v)
        rhs = call(ex.q_rotate, a, call(ex.q_rotate, b, v))
        np.testing.assert_allclose(lhs, rhs, atol=1e-12)


# --------------------------------------------------------------------- 5. q_to_R
class TestToR:
    @pytest.mark.parametrize("i", range(5))
    def test_matches_rodrigues(self, i):
        k, th = random_axis(), rng.uniform(-np.pi, np.pi)
        q = np.r_[np.cos(th / 2), np.sin(th / 2) * k]  # built independently of the learner's code
        np.testing.assert_allclose(call(ex.q_to_R, q), rodrigues(k, th), atol=1e-12)

    def test_double_cover(self):
        q = random_unit_q()
        np.testing.assert_allclose(call(ex.q_to_R, -q), call(ex.q_to_R, q), atol=1e-15)


# --------------------------------------------------------------------- 6. R_to_q
class TestFromR:
    @pytest.mark.parametrize("i", range(6))
    def test_round_trip(self, i):
        k, th = random_axis(), rng.uniform(-np.pi, np.pi)
        q = call(ex.R_to_q, rodrigues(k, th))
        assert q[0] >= 0, "return the w ≥ 0 representative"
        np.testing.assert_allclose(np.linalg.norm(q), 1.0, atol=1e-12)
        expected = np.r_[np.cos(th / 2), np.sin(th / 2) * k]
        assert same_rotation(q, expected), f"{q} is not ±{expected}"

    @pytest.mark.parametrize("axis", [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0]])
    def test_half_turns(self, axis):
        # trace R = -1 here, so 1 + tr R = 0: the naive w-first formula divides by zero
        q = call(ex.R_to_q, rodrigues(axis, np.pi))
        assert np.all(np.isfinite(q))
        k = np.asarray(axis, float) / np.linalg.norm(axis)
        assert same_rotation(q, np.r_[0, k], atol=1e-9)

    def test_identity(self):
        np.testing.assert_allclose(call(ex.R_to_q, np.eye(3)), ONE, atol=1e-15)


# --------------------------------------------------------------------- 7. q_angle_between
class TestAngleBetween:
    def test_simple(self):
        a = np.r_[np.cos(D(10)), 0, 0, np.sin(D(10))]  # 20° about z
        b = np.r_[np.cos(D(35)), 0, 0, np.sin(D(35))]  # 70° about z
        assert np.isclose(call(ex.q_angle_between, a, b), D(50))

    def test_double_cover(self):
        q = random_unit_q()
        assert np.isclose(call(ex.q_angle_between, q, -q), 0.0, atol=1e-6), "q and -q are the same orientation"
        a = np.r_[np.cos(D(85)), 0, 0, np.sin(D(85))]   # yaw 170°
        b = np.r_[np.cos(D(-85)), 0, 0, np.sin(D(-85))]  # yaw -170°: dot product is negative
        assert np.isclose(call(ex.q_angle_between, a, b), D(20)), "170° → -170° is a 20° turn"


# --------------------------------------------------------------------- 8. slerp
class TestSlerp:
    def test_endpoints(self):
        a, b = random_unit_q(), random_unit_q()
        if a @ b < 0:
            b = -b
        np.testing.assert_allclose(call(ex.slerp, a, b, 0.0), a, atol=1e-9)
        np.testing.assert_allclose(call(ex.slerp, a, b, 1.0), b, atol=1e-9)

    def test_constant_speed(self):
        a, b = random_unit_q(), random_unit_q()
        qs = [call(ex.slerp, a, b, s) for s in np.linspace(0, 1, 11)]
        total = 2 * np.arccos(min(1.0, abs(a @ b)))
        steps = [2 * np.arccos(min(1.0, abs(qs[i] @ qs[i + 1]))) for i in range(10)]
        np.testing.assert_allclose(steps, total / 10, atol=1e-7)

    def test_short_way(self):
        a = np.r_[np.cos(D(85)), 0, 0, np.sin(D(85))]   # yaw 170°
        b = np.r_[np.cos(D(-85)), 0, 0, np.sin(D(-85))]  # yaw -170°
        mid = call(ex.slerp, a, b, 0.5)
        assert same_rotation(mid, np.r_[0, 0, 0, 1.0]), "the short way from yaw 170° to -170° passes yaw 180°"

    def test_nearly_equal_is_stable(self):
        a = random_unit_q()
        b = a + 1e-9 * rng.normal(size=4)
        b /= np.linalg.norm(b)
        q = call(ex.slerp, a, b, 0.3)
        assert np.all(np.isfinite(q)) and np.isclose(np.linalg.norm(q), 1.0)

    def test_unit_norm(self):
        a, b = random_unit_q(), random_unit_q()
        for s in np.linspace(0, 1, 7):
            assert np.isclose(np.linalg.norm(call(ex.slerp, a, b, s)), 1.0)


# --------------------------------------------------------------------- 9. q_integrate
class TestIntegrate:
    def test_constant_rate_is_exact(self):
        w = np.array([0.3, -1.2, 0.8])
        q = ONE.copy()
        for _ in range(500):
            q = call(ex.q_integrate, q, w, 0.01)
        th = np.linalg.norm(w) * 5.0
        expected = np.r_[np.cos(th / 2), np.sin(th / 2) * w / np.linalg.norm(w)]
        assert same_rotation(q, expected, atol=1e-9)

    def test_body_frame(self):
        # first yaw 90° (about z), then turn about the BODY x axis: that is world y now
        q = np.r_[np.cos(D(45)), 0, 0, np.sin(D(45))]
        q = call(ex.q_integrate, q, [D(90), 0, 0], 1.0)
        R = rodrigues([0, 0, 1], D(90)) @ rodrigues([1, 0, 0], D(90))
        assert same_rotation(q, np.r_[0.5, 0.5, 0.5, 0.5]) and np.allclose(R @ [0, 1, 0], [0, 0, 1])

    def test_zero_rate(self):
        q = random_unit_q()
        np.testing.assert_allclose(call(ex.q_integrate, q, [0, 0, 0], 0.01), q, atol=1e-15)

    def test_stays_unit(self):
        q = ONE.copy()
        for _ in range(2000):
            q = call(ex.q_integrate, q, rng.normal(size=3) * 3, 0.01)
        assert abs(np.linalg.norm(q) - 1) < 1e-12


# --------------------------------------------------------------------- 10. make_continuous
class TestContinuous:
    def test_flips_signs(self):
        yaws = D(np.arange(0, 721, 30))  # two full turns
        qs = np.array([[np.cos(y / 2), 0, 0, np.sin(y / 2)] for y in yaws])
        qs = np.where((qs[:, :1] < 0), -qs, qs)  # w ≥ 0, as a converter would return them
        out = call(ex.make_continuous, qs)
        assert np.all(np.sum(out[1:] * out[:-1], axis=1) >= 0)
        for a, b in zip(out, qs):
            assert same_rotation(a, b)

    def test_does_not_modify_input(self):
        qs = np.array([[1.0, 0, 0, 0], [-1.0, 0, 0, 0]])
        call(ex.make_continuous, qs)
        np.testing.assert_allclose(qs, [[1, 0, 0, 0], [-1, 0, 0, 0]])
