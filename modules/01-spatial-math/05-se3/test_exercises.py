"""Tests for Lesson 1.5. Run:  pytest modules/01-spatial-math/05-se3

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
    spec = importlib.util.spec_from_file_location(f"lesson_1_5_{name}", HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ex = _load(TARGET)


def call(fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except NotImplementedError:
        pytest.fail(f"{fn.__name__}() is not implemented yet. Open {TARGET}.py and fill it in.", pytrace=False)


rng = np.random.default_rng(15)
D = np.deg2rad


# Independent reference helpers (not taken from the learner's file)
def rodrigues(axis, angle):
    k = np.asarray(axis, float) / np.linalg.norm(axis)
    S = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * S + (1 - np.cos(angle)) * S @ S


def random_R():
    return rodrigues(rng.normal(size=3), rng.uniform(0, np.pi))


def T_of(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def random_T():
    return T_of(random_R(), rng.normal(size=3))


# --------------------------------------------------------------------- 1. make_T
class TestMakeT:
    def test_layout(self):
        R, t = random_R(), np.array([1.0, 2.0, 3.0])
        T = call(ex.make_T, R, t)
        assert T.shape == (4, 4)
        np.testing.assert_allclose(T[:3, :3], R)
        np.testing.assert_allclose(T[:3, 3], t)
        np.testing.assert_allclose(T[3], [0, 0, 0, 1])


# --------------------------------------------------------------------- 2. T_inverse
class TestInverse:
    @pytest.mark.parametrize("i", range(4))
    def test_is_inverse(self, i):
        T = random_T()
        Ti = call(ex.T_inverse, T)
        np.testing.assert_allclose(Ti @ T, np.eye(4), atol=1e-12)
        np.testing.assert_allclose(T @ Ti, np.eye(4), atol=1e-12)

    def test_translation_is_not_just_negated(self):
        T = T_of(rodrigues([0, 0, 1], D(90)), [1.0, 0, 0])
        Ti = call(ex.T_inverse, T)
        np.testing.assert_allclose(Ti[:3, 3], [0, 1, 0], atol=1e-12, err_msg="the inverse translation is -Rᵀt, not -t")

    def test_no_general_inverse(self, monkeypatch):
        def boom(*a, **k):
            raise AssertionError("use Rᵀ, not np.linalg.inv")
        monkeypatch.setattr(np.linalg, "inv", boom)
        call(ex.T_inverse, random_T())


# --------------------------------------------------------------------- 3/4. points vs vectors
class TestApply:
    def test_points(self):
        T = random_T()
        P = rng.normal(size=(6, 3))
        expected = (T @ np.c_[P, np.ones(6)].T).T[:, :3]
        np.testing.assert_allclose(call(ex.transform_points, T, P), expected, atol=1e-12)

    def test_vectors_ignore_translation(self):
        T = random_T()
        V = rng.normal(size=(5, 3))
        np.testing.assert_allclose(call(ex.transform_vectors, T, V), V @ T[:3, :3].T, atol=1e-12)

    def test_difference_of_points_is_a_vector(self):
        T = random_T()
        a, b = rng.normal(size=3), rng.normal(size=3)
        Pa, Pb = call(ex.transform_points, T, np.array([a, b]))
        np.testing.assert_allclose(Pb - Pa, call(ex.transform_vectors, T, np.array([b - a]))[0], atol=1e-12)


# --------------------------------------------------------------------- 5. relative_transform
class TestRelative:
    def test_chain(self):
        T_W_A, T_A_B = random_T(), random_T()
        T_W_B = T_W_A @ T_A_B
        np.testing.assert_allclose(call(ex.relative_transform, T_W_A, T_W_B), T_A_B, atol=1e-12)

    def test_concrete(self):
        # A at (1, 0, 0) yawed 90°; B at (1, 2, 0) with the world's orientation
        T_W_A = T_of(rodrigues([0, 0, 1], D(90)), [1, 0, 0])
        T_W_B = T_of(np.eye(3), [1, 2, 0])
        T_A_B = call(ex.relative_transform, T_W_A, T_W_B)
        np.testing.assert_allclose(T_A_B[:3, 3], [2, 0, 0], atol=1e-12, err_msg="B is 2 m straight ahead of A")
        np.testing.assert_allclose(T_A_B[:3, :3], rodrigues([0, 0, 1], D(-90)), atol=1e-12)


# --------------------------------------------------------------------- 6. pose_error
class TestPoseError:
    def test_values(self):
        Ta = T_of(np.eye(3), [0, 0, 0])
        Tb = T_of(rodrigues([1, 1, 0], D(30)), [3, 4, 0])
        d, a = call(ex.pose_error, Ta, Tb)
        assert np.isclose(d, 5.0) and np.isclose(a, D(30))

    def test_identical(self):
        T = random_T()
        d, a = call(ex.pose_error, T, T)
        assert d < 1e-12 and a < 1e-6


# --------------------------------------------------------------------- 7. lookup
@pytest.fixture
def tree():
    T_world_base = T_of(rodrigues([0, 0, 1], D(30)), [2.0, 1.0, 0.0])
    T_base_arm = T_of(np.eye(3), [0.2, 0.0, 0.4])
    T_arm_camera = T_of(rodrigues([0, 1, 0], D(45)), [0.5, 0.0, 0.1])
    T_camera_tag = T_of(rodrigues([1, 0, 0], D(-20)), [0.0, 0.1, 0.8])
    T_world_shelf = T_of(rodrigues([0, 0, 1], D(-90)), [4.0, 0.0, 0.0])
    t = {"base": ("world", T_world_base), "arm": ("base", T_base_arm), "camera": ("arm", T_arm_camera),
         "tag": ("camera", T_camera_tag), "shelf": ("world", T_world_shelf)}
    return t


class TestLookup:
    def test_down_the_chain(self, tree):
        expected = tree["base"][1] @ tree["arm"][1] @ tree["camera"][1] @ tree["tag"][1]
        np.testing.assert_allclose(call(ex.lookup, tree, "world", "tag"), expected, atol=1e-12)

    def test_up_the_chain(self, tree):
        T_base_tag = tree["arm"][1] @ tree["camera"][1] @ tree["tag"][1]
        np.testing.assert_allclose(call(ex.lookup, tree, "tag", "base"), np.linalg.inv(T_base_tag), atol=1e-12)

    def test_across_branches(self, tree):
        T_world_tag = tree["base"][1] @ tree["arm"][1] @ tree["camera"][1] @ tree["tag"][1]
        expected = np.linalg.inv(tree["shelf"][1]) @ T_world_tag
        np.testing.assert_allclose(call(ex.lookup, tree, "shelf", "tag"), expected, atol=1e-12)

    def test_same_frame_and_root(self, tree):
        np.testing.assert_allclose(call(ex.lookup, tree, "camera", "camera"), np.eye(4), atol=1e-12)
        np.testing.assert_allclose(call(ex.lookup, tree, "world", "world"), np.eye(4), atol=1e-12)

    def test_unknown_frame(self, tree):
        with pytest.raises(ValueError):
            call(ex.lookup, tree, "world", "gripper")

    def test_disconnected(self, tree):
        tree = dict(tree)
        tree["moon_rover"] = ("moon", np.eye(4))
        with pytest.raises(ValueError):
            call(ex.lookup, tree, "world", "moon_rover")


# --------------------------------------------------------------------- 8. optical frame
class TestOptical:
    def test_axes(self):
        T = call(ex.T_body_optical)
        R = T[:3, :3]
        np.testing.assert_allclose(R @ [0, 0, 1], [1, 0, 0], atol=1e-12, err_msg="optical z (along the lens) = body x (forward)")
        np.testing.assert_allclose(R @ [1, 0, 0], [0, -1, 0], atol=1e-12, err_msg="optical x (image right) = body -y")
        np.testing.assert_allclose(R @ [0, 1, 0], [0, 0, -1], atol=1e-12, err_msg="optical y (image down) = body -z")
        np.testing.assert_allclose(T[:3, 3], 0, atol=1e-12)
        assert np.isclose(np.linalg.det(R), 1.0), "must be a proper rotation"

    def test_point_ahead_of_camera(self):
        # a point 2 m in front of the camera and 0.5 m above the axis, in optical coordinates
        p_opt = np.array([0.0, -0.5, 2.0])
        p_body = call(ex.T_body_optical) @ np.r_[p_opt, 1]
        np.testing.assert_allclose(p_body[:3], [2.0, 0.0, 0.5], atol=1e-12)


# --------------------------------------------------------------------- 9. interpolate_pose
class TestInterpolate:
    def test_endpoints(self):
        T0, T1 = random_T(), random_T()
        np.testing.assert_allclose(call(ex.interpolate_pose, T0, T1, 0.0), T0, atol=1e-9)
        np.testing.assert_allclose(call(ex.interpolate_pose, T0, T1, 1.0), T1, atol=1e-9)

    def test_midpoint(self):
        T0 = T_of(np.eye(3), [0, 0, 0])
        T1 = T_of(rodrigues([0, 0, 1], D(120)), [2, 4, 0])
        M = call(ex.interpolate_pose, T0, T1, 0.5)
        np.testing.assert_allclose(M[:3, 3], [1, 2, 0], atol=1e-12)
        np.testing.assert_allclose(M[:3, :3], rodrigues([0, 0, 1], D(60)), atol=1e-9)
        np.testing.assert_allclose(M[3], [0, 0, 0, 1])

    def test_stays_rigid(self):
        T0, T1 = random_T(), random_T()
        M = call(ex.interpolate_pose, T0, T1, 0.37)
        np.testing.assert_allclose(M[:3, :3].T @ M[:3, :3], np.eye(3), atol=1e-9)
        assert np.isclose(np.linalg.det(M[:3, :3]), 1.0)
