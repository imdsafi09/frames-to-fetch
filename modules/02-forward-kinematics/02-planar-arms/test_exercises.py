"""Tests for Lesson 2.2. Run:  pytest modules/02-forward-kinematics/02-planar-arms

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
    spec = importlib.util.spec_from_file_location(f"lesson_2_2_{name}", HERE / f"{name}.py")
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
rng = np.random.default_rng(22)


def tip_by_sum(thetas, lengths):
    """Independent reference: sum the links using absolute angles."""
    phi = np.cumsum(thetas)
    return np.array([np.sum(lengths * np.cos(phi)), np.sum(lengths * np.sin(phi))]), phi[-1]


# --------------------------------------------------------------------- 1. fk_2r
class TestFK2R:
    @pytest.mark.parametrize("t1,t2,l1,l2,expect", [
        (0, 0, 1, 1, (2, 0, 0)),
        (np.pi / 2, 0, 1, 1, (0, 2, np.pi / 2)),
        (0, np.pi / 2, 1, 1, (1, 1, np.pi / 2)),
        (np.pi / 2, -np.pi / 2, 1, 0.5, (0.5, 1, 0)),
    ])
    def test_cases(self, t1, t2, l1, l2, expect):
        np.testing.assert_allclose(call(ex.fk_2r, t1, t2, l1, l2), expect, atol=1e-12)


# --------------------------------------------------------------------- 2. link_transform
class TestLink:
    def test_revolute(self):
        T = call(ex.link_transform, "R", np.pi / 2, 1.0)
        np.testing.assert_allclose(T, [[0, -1, 0], [1, 0, 1], [0, 0, 1]], atol=1e-12)

    def test_prismatic(self):
        T = call(ex.link_transform, "P", 0.3, 0.5)
        np.testing.assert_allclose(T, [[1, 0, 0.8], [0, 1, 0], [0, 0, 1]], atol=1e-12)

    def test_alpha_comes_first(self):
        T = call(ex.link_transform, "P", 0.3, 0.0, alpha=np.pi / 2)
        np.testing.assert_allclose(T[:2, 2], [0, 0.3], atol=1e-12)

    def test_rotation_before_translation(self):
        # Rot(q) then Trans(l): the link points along the NEW x axis
        T = call(ex.link_transform, "R", D(30), 2.0)
        np.testing.assert_allclose(T[:2, 2], 2 * np.array([np.cos(D(30)), np.sin(D(30))]), atol=1e-12)

    def test_unknown(self):
        with pytest.raises(ValueError):
            call(ex.link_transform, "X", 0.0, 1.0)


# --------------------------------------------------------------------- 3. fk_chain
class TestChain:
    @pytest.mark.parametrize("n", [1, 2, 3, 5])
    def test_matches_sum_of_links(self, n):
        for _ in range(5):
            th = rng.uniform(-np.pi, np.pi, n)
            L = rng.uniform(0.2, 1.0, n)
            T = call(ex.fk_chain, th, "R" * n, L)
            p, phi = tip_by_sum(th, L)
            np.testing.assert_allclose(T[:2, 2], p, atol=1e-12)
            np.testing.assert_allclose(T[:2, :2], [[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]], atol=1e-12)

    def test_agrees_with_fk_2r(self):
        T = call(ex.fk_chain, [0.4, -1.1], "RR", [0.35, 0.30])
        x, y, phi = call(ex.fk_2r, 0.4, -1.1, 0.35, 0.30)
        np.testing.assert_allclose(T[:2, 2], [x, y], atol=1e-12)
        assert np.isclose(np.arctan2(T[1, 0], T[0, 0]), phi)

    def test_polar_rp(self):
        T = call(ex.fk_chain, [D(60), 0.8], "RP", [0.0, 0.0])
        np.testing.assert_allclose(T[:2, 2], 0.8 * np.array([np.cos(D(60)), np.sin(D(60))]), atol=1e-12)

    def test_gantry_pp(self):
        T = call(ex.fk_chain, [0.3, 0.2], "PP", [0.0, 0.0], alphas=[0.0, np.pi / 2])
        np.testing.assert_allclose(T[:2, 2], [0.3, 0.2], atol=1e-12)

    def test_tool(self):
        T_tool = np.array([[1, 0, 0.1], [0, 1, 0], [0, 0, 1.0]])
        T = call(ex.fk_chain, [np.pi / 2], "R", [1.0], T_tool=T_tool)
        np.testing.assert_allclose(T[:2, 2], [0, 1.1], atol=1e-12)


# --------------------------------------------------------------------- 4. joint_origins
class TestOrigins:
    def test_shape_and_ends(self):
        th, L = [0.3, -0.7, 1.2], [0.5, 0.4, 0.2]
        P = call(ex.joint_origins, th, "RRR", L)
        assert np.shape(P) == (4, 2)
        np.testing.assert_allclose(P[0], [0, 0], atol=1e-12)
        np.testing.assert_allclose(P[-1], call(ex.fk_chain, th, "RRR", L)[:2, 2], atol=1e-12)
        np.testing.assert_allclose(P[1], 0.5 * np.array([np.cos(0.3), np.sin(0.3)]), atol=1e-12)


# --------------------------------------------------------------------- 5. absolute angles
def test_absolute_angles():
    np.testing.assert_allclose(call(ex.absolute_angles, [0.1, 0.2, 0.3]), [0.1, 0.3, 0.6])


# --------------------------------------------------------------------- 6/7. workspaces
class TestWorkspace:
    @pytest.mark.parametrize("L,expect", [
        ([1, 1], (0, 2)), ([1, 0.5], (0.5, 1.5)), ([0.5, 0.3, 0.1], (0.1, 0.9)), ([1, 1, 3], (1, 5)),
    ])
    def test_radii(self, L, expect):
        np.testing.assert_allclose(call(ex.workspace_radii, L), expect, atol=1e-12)

    def test_samples_stay_inside(self):
        L = np.array([0.6, 0.25, 0.2])
        lo, hi = call(ex.workspace_radii, L)
        for _ in range(300):
            p, _ = tip_by_sum(rng.uniform(-np.pi, np.pi, 3), L)
            assert lo - 1e-9 <= np.linalg.norm(p) <= hi + 1e-9

    @pytest.mark.parametrize("ls,expect", [((1, 1, 0.5), (0.5, 1.5)), ((1, 0.5, 0.3), (0.8, 1.2)), ((0.35, 0.3, 0.4), None)])
    def test_dexterous(self, ls, expect):
        got = call(ex.dexterous_radii, *ls)
        if expect is None:
            assert got is None
        else:
            np.testing.assert_allclose(got, expect, atol=1e-12)

    def test_dexterous_by_brute_force(self):
        l1, l2, l3 = 1.0, 0.7, 0.2
        inner, outer = call(ex.dexterous_radii, l1, l2, l3)
        for r, ok in [((inner + outer) / 2, True), (outer + 0.02, False), (inner - 0.02, False)]:
            wrists = np.array([r, 0]) - l3 * np.array([np.cos(np.linspace(0, 2 * np.pi, 72)), np.sin(np.linspace(0, 2 * np.pi, 72))]).T
            d = np.linalg.norm(wrists, axis=1)
            all_reachable = np.all((d >= abs(l1 - l2) - 1e-9) & (d <= l1 + l2 + 1e-9))
            assert all_reachable == ok


# --------------------------------------------------------------------- 8. error bound
class TestErrorBound:
    def test_one_link(self):
        assert np.isclose(call(ex.tool_error_bound, [0.7], [1.0], 0.01), 0.01)

    def test_straight_arm(self):
        assert np.isclose(call(ex.tool_error_bound, [0, 0], [1, 1], 0.001), 0.003)

    def test_bounds_random_errors(self):
        th, L, d = np.array([0.4, 1.0, -0.6]), np.array([0.5, 0.4, 0.15]), D(0.1)
        bound = call(ex.tool_error_bound, th, L, d)
        p0, _ = tip_by_sum(th, L)
        worst = max(np.linalg.norm(tip_by_sum(th + rng.uniform(-d, d, 3), L)[0] - p0) for _ in range(500))
        assert worst <= bound * 1.001
        assert worst > 0.5 * bound, "the bound should be reasonably tight"

    def test_per_joint(self):
        # only the base joint is off: the error is (distance to tip) × δ
        th, L = [0.2, 0.9], [1.0, 0.5]
        p, _ = tip_by_sum(th, L)
        assert np.isclose(call(ex.tool_error_bound, th, L, [0.01, 0.0]), 0.01 * np.linalg.norm(p))


# --------------------------------------------------------------------- 9. joint-space paths
class TestPathDeviation:
    def test_single_joint_arc(self):
        assert np.isclose(call(ex.joint_path_deviation, [0.0], [np.pi / 2], [1.0], n=2001), 1 - np.cos(np.pi / 4), atol=1e-6)

    def test_base_rotation_of_2r(self):
        q0, q1 = np.array([0.0, 0.8]), np.array([1.2, 0.8])
        r = np.linalg.norm(tip_by_sum(q0, np.array([1.0, 0.6]))[0])
        assert np.isclose(call(ex.joint_path_deviation, q0, q1, [1.0, 0.6], n=2001), r * (1 - np.cos(0.6)), atol=1e-6)

    def test_no_motion(self):
        assert call(ex.joint_path_deviation, [0.3, 0.4], [0.3, 0.4], [1, 1]) < 1e-12
