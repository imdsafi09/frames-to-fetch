"""Tests for Lesson 2.3. Run:  pytest modules/02-forward-kinematics/03-dh-parameters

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
    spec = importlib.util.spec_from_file_location(f"lesson_2_3_{name}", HERE / f"{name}.py")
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
rng = np.random.default_rng(23)


# Independent elementary transforms
def Rz(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])


def Rx(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1.0]])


def Tr(x, y, z):
    T = np.eye(4)
    T[:3, 3] = x, y, z
    return T


# Six-axis arm: the DH table Universal Robots publishes for the UR5 (metres, radians)
UR5 = np.array([
    [0, 0.089159, 0, np.pi / 2],
    [0, 0, -0.425, 0],
    [0, 0, -0.39225, 0],
    [0, 0.10915, 0, np.pi / 2],
    [0, 0.09465, 0, -np.pi / 2],
    [0, 0.0823, 0, 0],
])
# SCARA: 0.35 m and 0.30 m arms on a 0.40 m column, a quill (P) and a 0.10 m tool
SCARA = np.array([[0, 0.40, 0.35, 0], [0, 0, 0.30, np.pi], [0, 0, 0, 0], [0, 0.10, 0, 0]])


def rand_q(n):
    return rng.uniform(-np.pi, np.pi, n)


# --------------------------------------------------------------------- 1. dh_transform
class TestDHTransform:
    def test_matches_elementary_product(self):
        for _ in range(20):
            th, d, a, al = rng.uniform(-3, 3, 4)
            np.testing.assert_allclose(call(ex.dh_transform, th, d, a, al), Rz(th) @ Tr(0, 0, d) @ Tr(a, 0, 0) @ Rx(al), atol=1e-12)

    def test_zero_is_identity(self):
        np.testing.assert_allclose(call(ex.dh_transform, 0, 0, 0, 0), np.eye(4), atol=1e-15)

    def test_planar_link(self):
        # α = d = 0: the planar link of Lesson 2.2, Rot(θ) Trans(a)
        T = call(ex.dh_transform, D(30), 0, 2.0, 0)
        np.testing.assert_allclose(T[:3, 3], [2 * np.cos(D(30)), 2 * np.sin(D(30)), 0], atol=1e-12)

    def test_twist_tips_z(self):
        T = call(ex.dh_transform, 0, 0, 0, np.pi / 2)
        np.testing.assert_allclose(T[:3, 2], [0, -1, 0], atol=1e-12)


# --------------------------------------------------------------------- 2. fk_dh
class TestFK:
    def test_planar_2r(self):
        l1, l2 = 0.35, 0.30
        for _ in range(10):
            t1, t2 = rand_q(2)
            T = call(ex.fk_dh, [t1, t2], [[0, 0, l1, 0], [0, 0, l2, 0]])
            np.testing.assert_allclose(T[:2, 3], [l1 * np.cos(t1) + l2 * np.cos(t1 + t2), l1 * np.sin(t1) + l2 * np.sin(t1 + t2)], atol=1e-12)

    def test_scara(self):
        # tool straight below the wrist: height 0.40 − d3 − 0.10, and z pointing down
        T = call(ex.fk_dh, [D(30), D(45), 0.15, D(20)], SCARA, "RRPR")
        x = 0.35 * np.cos(D(30)) + 0.30 * np.cos(D(75))
        y = 0.35 * np.sin(D(30)) + 0.30 * np.sin(D(75))
        np.testing.assert_allclose(T[:3, 3], [x, y, 0.15], atol=1e-12)
        np.testing.assert_allclose(T[:3, 2], [0, 0, -1], atol=1e-12)
        # θ4 turns about the DOWNWARD axis: the tool's heading is θ1 + θ2 − θ4
        assert np.isclose(np.arctan2(T[1, 0], T[0, 0]), D(30 + 45 - 20))

    def test_ur5_zero_pose(self):
        # all joints at zero: the arm stretches out along −x
        T = call(ex.fk_dh, np.zeros(6), UR5)
        np.testing.assert_allclose(T[:3, 3], [-0.81725, -0.19145, -0.005491], atol=1e-6)

    def test_offsets_are_added(self):
        dh = UR5.copy()
        dh[1, 0] = -np.pi / 2
        q = rand_q(6)
        q2 = q.copy()
        q2[1] -= np.pi / 2
        np.testing.assert_allclose(call(ex.fk_dh, q, dh), call(ex.fk_dh, q2, UR5), atol=1e-12)

    def test_prismatic_offset(self):
        dh = [[0, 0.2, 0, 0]]
        np.testing.assert_allclose(call(ex.fk_dh, [0.3], dh, "P")[:3, 3], [0, 0, 0.5], atol=1e-12)

    def test_base_and_tool(self):
        Tb, Tt = Tr(1, 2, 3) @ Rz(0.4), Tr(0, 0, 0.1)
        q = rand_q(6)
        np.testing.assert_allclose(call(ex.fk_dh, q, UR5, T_base=Tb, T_tool=Tt), Tb @ call(ex.fk_dh, q, UR5) @ Tt, atol=1e-12)

    def test_unknown_kind(self):
        with pytest.raises(ValueError):
            call(ex.fk_dh, [0.0], [[0, 0, 1, 0]], "X")


# --------------------------------------------------------------------- 3/4. frames and axes
class TestFramesAndAxes:
    def test_frames(self):
        q = rand_q(6)
        F = call(ex.dh_frames, q, UR5)
        assert np.shape(F) == (7, 4, 4)
        np.testing.assert_allclose(F[0], np.eye(4), atol=1e-15)
        np.testing.assert_allclose(F[-1], call(ex.fk_dh, q, UR5), atol=1e-12)
        for i in range(6):
            np.testing.assert_allclose(np.linalg.inv(F[i]) @ F[i + 1], call(ex.dh_transform, q[i] + UR5[i, 0], *UR5[i, 1:]), atol=1e-12)

    def test_axes(self):
        q = rand_q(6)
        P, Z = call(ex.joint_axes, q, UR5)
        assert np.shape(P) == (6, 3) and np.shape(Z) == (6, 3)
        np.testing.assert_allclose(Z[0], [0, 0, 1], atol=1e-15)
        np.testing.assert_allclose(P[1], [0, 0, 0.089159], atol=1e-12)
        # joints 2, 3 and 4 of this arm are always parallel
        np.testing.assert_allclose(np.cross(Z[1], Z[2]), 0, atol=1e-12)
        np.testing.assert_allclose(np.cross(Z[2], Z[3]), 0, atol=1e-12)

    def test_turning_a_joint_turns_about_its_axis(self):
        q = rand_q(6)
        P, Z = call(ex.joint_axes, q, UR5)
        for i in range(6):
            dq = np.zeros(6)
            dq[i] = 0.7
            p0 = call(ex.fk_dh, q, UR5)[:3, 3]
            p1 = call(ex.fk_dh, q + dq, UR5)[:3, 3]
            # the tool keeps its distance from the joint's axis and its height along it
            r = lambda p: np.linalg.norm(np.cross(p - P[i], Z[i]))
            assert np.isclose(r(p0), r(p1)) and np.isclose((p0 - P[i]) @ Z[i], (p1 - P[i]) @ Z[i])


# --------------------------------------------------------------------- 5/6. modified DH
class TestModified:
    def test_mdh_matches_elementary_product(self):
        for _ in range(20):
            al, a, th, d = rng.uniform(-3, 3, 4)
            np.testing.assert_allclose(call(ex.mdh_transform, al, a, th, d), Rx(al) @ Tr(a, 0, 0) @ Rz(th) @ Tr(0, 0, d), atol=1e-12)

    @pytest.mark.parametrize("table", ["UR5", "SCARA", "random"])
    def test_conversion_gives_the_same_arm(self, table):
        dh = {"UR5": UR5, "SCARA": SCARA, "random": rng.uniform(-1, 1, (5, 4))}[table]
        mdh, T_tool = call(ex.std_to_modified, dh)
        assert np.shape(mdh) == np.shape(dh)
        assert mdh[0, 0] == 0 and mdh[0, 1] == 0
        for _ in range(5):
            q = rand_q(len(dh))
            T = np.eye(4)
            for (al, a, th, d), qi in zip(mdh, q):
                T = T @ Rx(al) @ Tr(a, 0, 0) @ Rz(th + qi) @ Tr(0, 0, d)
            np.testing.assert_allclose(T @ T_tool, call(ex.fk_dh, q, dh), atol=1e-12)

    def test_formula_mixup_is_wrong(self):
        # feeding the standard UR5 rows to the modified formula does NOT give the arm
        T = np.eye(4)
        for th, d, a, al in UR5:
            T = T @ Rx(al) @ Tr(a, 0, 0) @ Rz(th) @ Tr(0, 0, d)
        assert np.linalg.norm(T[:3, 3] - call(ex.fk_dh, np.zeros(6), UR5)[:3, 3]) > 0.05


# --------------------------------------------------------------------- 7. common normal
class TestCommonNormal:
    def test_skew(self):
        dist, f1, f2 = call(ex.common_normal, [0, 0, 0], [0, 0, 1], [1, 5, 2], [0, 1, 0])
        assert np.isclose(dist, 1)
        np.testing.assert_allclose(f1, [0, 0, 2], atol=1e-12)
        np.testing.assert_allclose(f2, [1, 0, 2], atol=1e-12)

    def test_random_skew_is_perpendicular_and_shortest(self):
        for _ in range(20):
            p1, u1, p2, u2 = rng.normal(size=(4, 3))
            dist, f1, f2 = call(ex.common_normal, p1, u1, p2, u2)
            v = f2 - f1
            assert abs(v @ u1) < 1e-9 and abs(v @ u2) < 1e-9
            assert np.isclose(np.linalg.norm(v), dist)
            assert np.linalg.norm(np.cross(f1 - p1, u1)) < 1e-9 and np.linalg.norm(np.cross(f2 - p2, u2)) < 1e-9
            t = rng.normal(size=2) * 0.3  # any other pair of points is further apart
            assert np.linalg.norm((f2 + t[1] * u2) - (f1 + t[0] * u1)) >= dist - 1e-12

    def test_intersecting(self):
        dist, f1, f2 = call(ex.common_normal, [0, 0, 0], [1, 0, 0], [2, -3, 0], [0, 2, 0])
        assert dist < 1e-12
        np.testing.assert_allclose(f1, [2, 0, 0], atol=1e-12)
        np.testing.assert_allclose(f2, [2, 0, 0], atol=1e-12)

    def test_parallel(self):
        dist, f1, f2 = call(ex.common_normal, [0, 0, 1], [0, 0, 1], [0.4, 0.3, 7], [0, 0, -2])
        assert np.isclose(dist, 0.5)
        np.testing.assert_allclose(f1, [0, 0, 1], atol=1e-12)
        np.testing.assert_allclose(f2, [0.4, 0.3, 1], atol=1e-12)


# --------------------------------------------------------------------- 8. dh_step
class TestDHStep:
    def check(self, T_prev, p, u):
        params, T = call(ex.dh_step, T_prev, p, u)
        np.testing.assert_allclose(T_prev @ call(ex.dh_transform, *params), T, atol=1e-9)
        np.testing.assert_allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-9)
        np.testing.assert_allclose(T[:3, 2], np.asarray(u) / np.linalg.norm(u), atol=1e-9)
        assert np.linalg.norm(np.cross(T[:3, 3] - p, u)) < 1e-9, "the origin must lie on the new z axis"
        return params, T

    def test_skew(self):
        (th, d, a, al), T = self.check(np.eye(4), [0.3, 1, 1.5], [0, 1, 1])
        assert np.isclose(th, 0) and np.isclose(d, 0.5) and np.isclose(a, 0.3) and np.isclose(al, -np.pi / 4)

    def test_skew_sign_of_a_is_positive(self):
        for _ in range(10):
            (th, d, a, al), _ = self.check(np.eye(4), rng.normal(size=3), rng.normal(size=3))
            assert a > 0

    def test_intersecting(self):
        (th, d, a, al), T = self.check(np.eye(4), [0, 2, 0.4], [0, 1, 0])
        assert np.isclose(d, 0.4) and np.isclose(a, 0)
        np.testing.assert_allclose(T[:3, 0], [-1, 0, 0], atol=1e-12)  # z0 × y = −x
        assert np.isclose(abs(th), np.pi) and np.isclose(al, np.pi / 2)

    def test_parallel(self):
        (th, d, a, al), T = self.check(np.eye(4), [0, 0.5, 3], [0, 0, 1])
        np.testing.assert_allclose([th, d, a, al], [np.pi / 2, 0, 0.5, 0], atol=1e-12)

    def test_same_line(self):
        (th, d, a, al), T = self.check(np.eye(4), [0, 0, 0.25], [0, 0, 1])
        np.testing.assert_allclose([th, d, a, al], [0, 0.25, 0, 0], atol=1e-12)

    def test_from_a_moved_frame(self):
        T_prev = Tr(0.2, -0.1, 0.5) @ Rz(0.7) @ Rx(-0.4)
        for _ in range(10):
            self.check(T_prev, rng.normal(size=3), rng.normal(size=3))

    def test_nearly_parallel_axes_jump(self):
        # tilt the second of two parallel axes 0.4 m apart by 0.1°: the DH frame runs off
        eps = D(0.1)
        (th, d, a, al), _ = self.check(np.eye(4), [0.4, 0, 0], [np.sin(eps), 0, np.cos(eps)])
        assert np.isclose(d, -0.4 / np.tan(eps)) and abs(a) < 1e-9 and np.isclose(abs(al), eps)
        assert d < -200


# --------------------------------------------------------------------- 9. dh_from_axes
class TestFromAxes:
    @pytest.mark.parametrize("name,dh,kinds", [("UR5", UR5, "RRRRRR"), ("SCARA", SCARA, "RRPR")])
    def test_recovers_an_equivalent_arm(self, name, dh, kinds):
        F = call(ex.dh_frames, np.zeros(len(dh)), dh, kinds)
        lines = [(F[i][:3, 3], F[i][:3, 2]) for i in range(1, len(dh) + 1)]
        table, frames = call(ex.dh_from_axes, np.eye(4), lines)
        assert np.shape(table) == np.shape(dh) and np.shape(frames) == (len(dh) + 1, 4, 4)
        for _ in range(5):
            q = rng.uniform(-1, 1, len(dh)) * np.where(np.array(list(kinds)) == "P", 0.1, np.pi)
            A = call(ex.dh_frames, q, dh, kinds)
            B = call(ex.dh_frames, q, table, kinds)
            # the same physical arm: every z axis is the same line, and the last origin is the same point
            # (other origins may slide along their axes: for parallel axes the rule puts d = 0)
            np.testing.assert_allclose(np.abs(np.einsum("ij,ij->i", B[:, :3, 2], A[:, :3, 2])), 1, atol=1e-9)
            np.testing.assert_allclose(np.cross(B[:, :3, 3] - A[:, :3, 3], A[:, :3, 2]), 0, atol=1e-9)
            np.testing.assert_allclose(B[-1, :3, 3], A[-1, :3, 3], atol=1e-9)

    def test_ur5_frames_are_where_the_datasheet_puts_them(self):
        F = call(ex.dh_frames, np.zeros(6), UR5)
        lines = [(F[i][:3, 3], F[i][:3, 2]) for i in range(1, 7)]
        _, frames = call(ex.dh_from_axes, np.eye(4), lines)
        np.testing.assert_allclose(frames[:, :3, 3], F[:, :3, 3], atol=1e-9)

    def test_planar_arm_gives_the_lesson_2_2_table(self):
        lines = [([0.35, 0, 0], [0, 0, 1]), ([0.65, 0, 0], [0, 0, 1])]
        table, _ = call(ex.dh_from_axes, np.eye(4), lines)
        np.testing.assert_allclose(table, [[0, 0, 0.35, 0], [0, 0, 0.30, 0]], atol=1e-12)
