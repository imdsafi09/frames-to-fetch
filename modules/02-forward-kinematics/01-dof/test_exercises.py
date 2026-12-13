"""Tests for Lesson 2.1. Run:  pytest modules/02-forward-kinematics/01-dof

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
    spec = importlib.util.spec_from_file_location(f"lesson_2_1_{name}", HERE / f"{name}.py")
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


# --------------------------------------------------------------------- 1/2. Grübler
class TestGrubler:
    @pytest.mark.parametrize("m,N,joints,dof", [
        (3, 4, "RRRR", 1),          # four-bar
        (3, 4, "RRRP", 1),          # slider-crank
        (3, 5, "RRRRR", 2),         # five-bar
        (3, 6, "RRRRRRR", 1),       # Watt six-bar
        (3, 3, "RRR", 0),           # triangle: a structure
        (3, 4, "RRR", 3),           # planar 3R arm
        (6, 7, "RRRRRR", 6),        # 6R industrial arm
        (6, 14, "UUUUUU" "PPPPPP" "SSSSSS", 6),  # Stewart platform (6 UPS legs)
        (3, 5, "RRRRRR", 0),        # parallelogram with a redundant link: Grübler says 0
    ])
    def test_classic_mechanisms(self, m, N, joints, dof):
        assert call(ex.grubler_from_joints, m, N, joints) == dof
        assert call(ex.grubler, m, N, [ex.JOINT_DOF[j] for j in joints]) == dof

    def test_negative_means_overconstrained_structure(self):
        # a four-bar plus two extra bracing links (each adds 1 link and 2 joints): N = 6, J = 8
        assert call(ex.grubler, 3, 6, [1] * 8) == -1

    def test_unknown_joint(self):
        with pytest.raises(ValueError):
            call(ex.grubler_from_joints, 3, 4, "RRRX")


# --------------------------------------------------------------------- 3. numeric mobility
class TestNumericMobility:
    def test_fourbar(self):
        # point model: free points A, B (4 variables); bars O2A, AB, O4B
        O2, O4, A, B = np.array([0, 0.0]), np.array([3, 0.0]), np.array([1, 1.0]), np.array([3.2, 2.0])
        rows = []
        for P, Q, iP, iQ in [(A, O2, 0, None), (B, A, 2, 0), (B, O4, 2, None)]:
            r = np.zeros(4)
            r[iP:iP + 2] = 2 * (P - Q)
            if iQ is not None:
                r[iQ:iQ + 2] = -2 * (P - Q)
            rows.append(r)
        assert call(ex.numeric_mobility, np.array(rows)) == 1

    def test_dependent_rows(self):
        J = np.array([[1.0, 2, 0], [2.0, 4, 0]])
        assert call(ex.numeric_mobility, J) == 2

    def test_tolerance(self):
        J = np.array([[1.0, 0, 0], [0, 1e-14, 0]])
        assert call(ex.numeric_mobility, J) == 2


# --------------------------------------------------------------------- 4/5. four-bar
LINK = dict(ground=3.0, crank=1.0, coupler=3.5, rocker=2.0)


class TestFourbar:
    def test_residual_zero_when_closed(self):
        th2 = D(60)
        A = np.array([np.cos(th2), np.sin(th2)])
        # pick θ4, then build θ3 so that the loop closes, independently of the learner's code
        th4 = D(100)
        B = np.array([3, 0]) + 2 * np.array([np.cos(th4), np.sin(th4)])
        th3 = np.arctan2(*(B - A)[::-1])
        coupler = np.linalg.norm(B - A)
        r = call(ex.fourbar_residual, th2, th3, th4, 3.0, 1.0, coupler, 2.0)
        np.testing.assert_allclose(r, 0, atol=1e-12)

    def test_residual_value(self):
        r = call(ex.fourbar_residual, 0.0, 0.0, 0.0, 3.0, 1.0, 3.5, 2.0)
        np.testing.assert_allclose(r, [1 + 3.5 - 3 - 2, 0], atol=1e-12)

    @pytest.mark.parametrize("th2_deg", [0, 45, 90, 180, 270])
    def test_solve_closes_loop(self, th2_deg):
        th3, th4 = call(ex.solve_fourbar, D(th2_deg), **LINK, guess=(D(20), D(80)))
        A = np.array([np.cos(D(th2_deg)), np.sin(D(th2_deg))])
        B1 = A + 3.5 * np.array([np.cos(th3), np.sin(th3)])
        B2 = np.array([3, 0]) + 2 * np.array([np.cos(th4), np.sin(th4)])
        np.testing.assert_allclose(B1, B2, atol=1e-9)

    def test_two_assemblies(self):
        up = call(ex.solve_fourbar, D(90), **LINK, guess=(D(20), D(80)))
        down = call(ex.solve_fourbar, D(90), **LINK, guess=(D(-60), D(-80)))
        B_up = np.array([3, 0]) + 2 * np.array([np.cos(up[1]), np.sin(up[1])])
        B_down = np.array([3, 0]) + 2 * np.array([np.cos(down[1]), np.sin(down[1])])
        assert B_up[1] > 0 > B_down[1], "the guess picks the open or crossed assembly"

    def test_cannot_assemble(self):
        with pytest.raises(ValueError):
            call(ex.solve_fourbar, 0.0, ground=10.0, crank=1.0, coupler=2.0, rocker=2.0, guess=(0.1, 2.0))


# --------------------------------------------------------------------- 6. Grashof
class TestGrashof:
    @pytest.mark.parametrize("lengths,kind", [
        ((3.0, 1.0, 3.5, 2.0), "crank-rocker"),   # windshield wiper
        ((1.0, 3.0, 3.5, 2.0), "double-crank"),
        ((3.0, 2.0, 3.5, 1.0), "rocker-crank"),
        ((3.0, 2.0, 1.0, 3.5), "double-rocker"),
        ((3.0, 1.5, 2.0, 4.0), "triple-rocker"),  # 1.5 + 4 > 3 + 2
        ((2.0, 1.0, 2.0, 1.0), "change-point"),   # parallelogram
    ])
    def test_kinds(self, lengths, kind):
        assert call(ex.grashof, *lengths) == kind


# --------------------------------------------------------------------- 7. torus distance
class TestTorus:
    def test_wraps(self):
        assert np.isclose(call(ex.torus_distance, [D(179), 0], [D(-179), 0]), D(2))

    def test_both_joints(self):
        assert np.isclose(call(ex.torus_distance, [D(170), D(-170)], [D(-170), D(170)]), np.hypot(D(20), D(20)))

    def test_plain(self):
        assert np.isclose(call(ex.torus_distance, [0.1, 0.2, 0.3], [0.4, 0.6, 0.3]), 0.5)
