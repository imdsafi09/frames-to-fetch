"""Tests for Lesson 1.1. Run:  pytest modules/01-spatial-math/01-2d-transforms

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
    spec = importlib.util.spec_from_file_location(f"lesson_1_1_{name}", HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ex = _load(TARGET)


def call(fn, *args):
    """Call a learner function; turn NotImplementedError into a friendly skip-like failure."""
    try:
        return fn(*args)
    except NotImplementedError:
        pytest.fail(f"{fn.__name__}() is not implemented yet. Open {TARGET}.py and fill it in.", pytrace=False)


rng = np.random.default_rng(7)
ANGLES = [0.0, np.pi / 6, np.pi / 2, -2.0, 3.0, np.pi]


def random_T():
    th = rng.uniform(-np.pi, np.pi)
    c, s = np.cos(th), np.sin(th)
    x, y = rng.uniform(-5, 5, size=2)
    return np.array([[c, -s, x], [s, c, y], [0, 0, 1.0]])


# --------------------------------------------------------------------- 1. rot2
class TestRot2:
    def test_shape_and_values(self):
        R = call(ex.rot2, np.pi / 6)
        assert R.shape == (2, 2)
        np.testing.assert_allclose(R, [[np.sqrt(3) / 2, -0.5], [0.5, np.sqrt(3) / 2]], atol=1e-12)

    def test_rotating_x_axis_by_90_gives_y_axis(self):
        np.testing.assert_allclose(call(ex.rot2, np.pi / 2) @ [1, 0], [0, 1], atol=1e-12,
                                   err_msg="Rotating x̂ by +90° should give ŷ (counter-clockwise positive).")

    @pytest.mark.parametrize("theta", ANGLES)
    def test_is_a_proper_rotation(self, theta):
        R = call(ex.rot2, theta)
        np.testing.assert_allclose(R.T @ R, np.eye(2), atol=1e-12, err_msg="R^T R should be I")
        assert np.isclose(np.linalg.det(R), 1.0), "det(R) should be +1"

    def test_rotations_add_in_2d(self):
        np.testing.assert_allclose(call(ex.rot2, 0.4) @ call(ex.rot2, 1.1), call(ex.rot2, 1.5), atol=1e-12)


# --------------------------------------------------------------------- 2. se2
class TestSE2:
    def test_structure(self):
        T = call(ex.se2, np.pi / 2, 2.0, 1.0)
        assert T.shape == (3, 3)
        np.testing.assert_allclose(T, [[0, -1, 2], [1, 0, 1], [0, 0, 1]], atol=1e-12)

    def test_identity(self):
        np.testing.assert_allclose(call(ex.se2, 0, 0, 0), np.eye(3), atol=1e-12)

    def test_bottom_row(self):
        np.testing.assert_allclose(call(ex.se2, 1.3, -4, 7)[2], [0, 0, 1], atol=1e-12,
                                   err_msg="The bottom row of a homogeneous transform is always [0, 0, 1].")


# --------------------------------------------------------------------- 3. transform_points
class TestTransformPoints:
    def test_single_point(self):
        T = np.array([[0, -1, 2], [1, 0, 1], [0, 0, 1.0]])
        out = call(ex.transform_points, T, np.array([2.3, 0.0]))
        assert np.shape(out) == (2,), "A single (2,) point should come back as shape (2,)"
        np.testing.assert_allclose(out, [2.0, 3.3], atol=1e-12)

    def test_many_points(self):
        T = random_T()
        P = rng.normal(size=(50, 2))
        out = call(ex.transform_points, T, P)
        assert out.shape == (50, 2)
        expected = (T @ np.c_[P, np.ones(50)].T).T[:, :2]
        np.testing.assert_allclose(out, expected, atol=1e-10)

    def test_distances_are_preserved(self):
        T = random_T()
        P = rng.normal(size=(2, 2))
        out = call(ex.transform_points, T, P)
        assert np.isclose(np.linalg.norm(out[0] - out[1]), np.linalg.norm(P[0] - P[1])), \
            "A rigid transform must not change distances between points."


# --------------------------------------------------------------------- 4. se2_inverse
class TestInverse:
    def test_matches_definition(self):
        for _ in range(10):
            T = random_T()
            np.testing.assert_allclose(call(ex.se2_inverse, T) @ T, np.eye(3), atol=1e-10)
            np.testing.assert_allclose(T @ call(ex.se2_inverse, T), np.eye(3), atol=1e-10)

    def test_translation_is_not_just_minus_t(self):
        T = np.array([[0, -1, 2], [1, 0, 1], [0, 0, 1.0]])
        Ti = call(ex.se2_inverse, T)
        np.testing.assert_allclose(Ti[:2, 2], [-1, 2], atol=1e-12,
                                   err_msg="Inverse translation is -R^T t, not -t.")

    def test_does_not_use_np_linalg_inv(self, monkeypatch):
        def forbidden(*_a, **_k):
            raise AssertionError("se2_inverse should use R^T, not np.linalg.inv")
        monkeypatch.setattr(np.linalg, "inv", forbidden)
        call(ex.se2_inverse, random_T())


# --------------------------------------------------------------------- 5. compose
class TestCompose:
    def test_two(self):
        A, B = random_T(), random_T()
        np.testing.assert_allclose(call(ex.compose, A, B), A @ B, atol=1e-10)

    def test_order(self):
        A, B = random_T(), random_T()
        assert not np.allclose(call(ex.compose, A, B), B @ A), "compose(A, B) must be A @ B (left to right)."

    def test_many_and_empty(self):
        Ts = [random_T() for _ in range(4)]
        np.testing.assert_allclose(call(ex.compose, *Ts), Ts[0] @ Ts[1] @ Ts[2] @ Ts[3], atol=1e-10)
        np.testing.assert_allclose(call(ex.compose), np.eye(3), atol=1e-12)

    def test_lesson_worked_example(self):
        T_W_R = np.array([[0, -1, 2], [1, 0, 1], [0, 0, 1.0]])
        T_R_S = np.array([[1, 0, 0.3], [0, 1, 0], [0, 0, 1.0]])
        np.testing.assert_allclose(call(ex.compose, T_W_R, T_R_S), [[0, -1, 2], [1, 0, 1.3], [0, 0, 1]], atol=1e-12)


# --------------------------------------------------------------------- 6. se2_to_pose
class TestToPose:
    @pytest.mark.parametrize("theta", [0.0, 0.5, 2.5, -2.5, -0.1])
    def test_round_trip(self, theta):
        c, s = np.cos(theta), np.sin(theta)
        T = np.array([[c, -s, 1.5], [s, c, -0.7], [0, 0, 1.0]])
        th, x, y = call(ex.se2_to_pose, T)
        assert np.isclose(th, theta) and np.isclose(x, 1.5) and np.isclose(y, -0.7)

    def test_uses_atan2(self):
        # 135°: plain atan(sin/cos) would wrongly give -45°.
        th, _, _ = call(ex.se2_to_pose, np.array([[-1, -1, 0], [1, -1, 0], [0, 0, np.sqrt(2)]]) / np.sqrt(2))
        assert np.isclose(th, 3 * np.pi / 4), f"expected 135° (2.356 rad), got {th:.3f} rad. Use np.arctan2."

    def test_range(self):
        th, _, _ = call(ex.se2_to_pose, np.array([[-1.0, 0, 0], [0, -1.0, 0], [0, 0, 1]]))
        assert -np.pi < th <= np.pi + 1e-12 and np.isclose(abs(th), np.pi)


# --------------------------------------------------------------------- 7. relative_pose
class TestRelativePose:
    def test_definition(self):
        A, B = random_T(), random_T()
        T_A_B = call(ex.relative_pose, A, B)
        np.testing.assert_allclose(A @ T_A_B, B, atol=1e-10, err_msg="Should satisfy T_W_A @ T_A_B == T_W_B")

    def test_dock_in_front(self):
        robot = np.array([[0, -1, 1], [1, 0, 1], [0, 0, 1.0]])  # at (1, 1), facing +y
        dock = np.array([[1, 0, 1], [0, 1, 3], [0, 0, 1.0]])  # at (1, 3), facing +x
        T = call(ex.relative_pose, robot, dock)
        np.testing.assert_allclose(T[:2, 2], [2, 0], atol=1e-12,
                                   err_msg="The dock is 2 m straight ahead of the robot.")


# --------------------------------------------------------------------- 8. scan_to_world
class TestScanToWorld:
    def test_lesson_worked_example(self):
        T_W_R = np.array([[0, -1, 2], [1, 0, 1], [0, 0, 1.0]])
        T_R_S = np.array([[1, 0, 0.3], [0, 1, 0], [0, 0, 1.0]])
        out = call(ex.scan_to_world, np.array([2.0]), np.array([0.0]), T_W_R, T_R_S)
        np.testing.assert_allclose(out, [[2.0, 3.3]], atol=1e-12)

    def test_drops_missing_returns(self):
        I = np.eye(3)
        out = call(ex.scan_to_world, np.array([1.0, np.inf, 2.0, np.nan]), np.array([0, 0.1, np.pi / 2, 0.3]), I, I)
        assert out.shape == (2, 2), "Beams with inf/nan range hit nothing and must be dropped."
        np.testing.assert_allclose(out, [[1, 0], [0, 2]], atol=1e-12)

    def test_sideways_sensor(self):
        T_W_R = np.eye(3)
        c, s = np.cos(-np.pi / 2), np.sin(-np.pi / 2)
        T_R_S = np.array([[c, -s, 0], [s, c, -0.25], [0, 0, 1.0]])  # on the right side, facing right
        out = call(ex.scan_to_world, np.array([1.0]), np.array([0.0]), T_W_R, T_R_S)
        np.testing.assert_allclose(out, [[0, -1.25]], atol=1e-12)


# --------------------------------------------------------------------- 9. move_in_body_frame
class TestMoveInBodyFrame:
    def test_forward_follows_heading(self):
        T = np.array([[0, -1, 2], [1, 0, 1], [0, 0, 1.0]])  # facing +y
        new = call(ex.move_in_body_frame, T, 1.0, 0.0, 0.0)
        np.testing.assert_allclose(new[:2, 2], [2, 2], atol=1e-12,
                                   err_msg="Driving forward while facing +y should increase y. Pre- or post-multiply?")

    def test_turn_on_the_spot(self):
        T = np.array([[1, 0, 3], [0, 1, 4], [0, 0, 1.0]])
        new = call(ex.move_in_body_frame, T, 0.0, 0.0, np.pi / 2)
        np.testing.assert_allclose(new[:2, 2], [3, 4], atol=1e-12, err_msg="Turning on the spot must not move the robot.")
        assert np.isclose(np.arctan2(new[1, 0], new[0, 0]), np.pi / 2)

    def test_square_returns_home(self):
        T = random_T()
        cur = T
        for _ in range(4):
            cur = call(ex.move_in_body_frame, cur, 1.0, 0.0, np.pi / 2)
        np.testing.assert_allclose(cur, T, atol=1e-10, err_msg="Four (forward 1 m, turn 90°) moves should trace a square back to the start.")
