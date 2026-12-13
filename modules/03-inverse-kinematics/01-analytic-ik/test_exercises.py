"""Tests for Lesson 3.1. Run:  pytest modules/03-inverse-kinematics/01-analytic-ik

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
    spec = importlib.util.spec_from_file_location(f"lesson_3_1_{name}", HERE / f"{name}.py")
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
rng = np.random.default_rng(31)
L1, L2 = 0.35, 0.30


# ------------------------------------------------------------------ independent references
def fk2(t1, t2, l1=L1, l2=L2):
    return np.array([l1 * np.cos(t1) + l2 * np.cos(t1 + t2), l1 * np.sin(t1) + l2 * np.sin(t1 + t2)])


def fk3(q, lengths):
    a, p = 0.0, np.zeros(2)
    for qi, li in zip(q, lengths):
        a += qi
        p = p + li * np.array([np.cos(a), np.sin(a)])
    return p


def dh(theta, d, a, alpha):
    ct, st, ca, sa = np.cos(theta), np.sin(theta), np.cos(alpha), np.sin(alpha)
    return np.array([[ct, -st * ca, st * sa, a * ct], [st, ct * ca, -ct * sa, a * st], [0, sa, ca, d], [0, 0, 0, 1.0]])


SCARA = [[0, 0.40, 0.35, 0], [0, 0, 0.30, np.pi], [0, 0, 0, 0], [0, 0.10, 0, 0]]


def fk_scara(q):
    T = np.eye(4)
    for (th, d, a, al), qi, kind in zip(SCARA, q, "RRPR"):
        T = T @ (dh(th + qi, d, a, al) if kind == "R" else dh(th, d + qi, a, al))
    return T


def angdiff(a, b):
    return (a - b + np.pi) % (2 * np.pi) - np.pi


def reachable_points(n, l1=L1, l2=L2):
    """Random targets strictly inside the annulus |l1 − l2| < r < l1 + l2."""
    lo, hi = abs(l1 - l2), l1 + l2
    r = rng.uniform(lo + 0.02 * (hi - lo), hi - 0.02 * (hi - lo), n)
    a = rng.uniform(-np.pi, np.pi, n)
    return np.c_[r * np.cos(a), r * np.sin(a)]


# ------------------------------------------------------------------ 1. elbow_cosine
def test_elbow_cosine_extremes():
    assert np.isclose(call(ex.elbow_cosine, L1 + L2, 0, L1, L2), 1.0)
    assert np.isclose(call(ex.elbow_cosine, 0, -(L1 - L2), L1, L2), -1.0)
    assert np.isclose(call(ex.elbow_cosine, 0, np.hypot(L1, L2), L1, L2), 0.0)


def test_elbow_cosine_matches_fk():
    for _ in range(20):
        t1, t2 = rng.uniform(-np.pi, np.pi, 2)
        x, y = fk2(t1, t2)
        assert np.isclose(call(ex.elbow_cosine, x, y, L1, L2), np.cos(t2))


def test_elbow_cosine_out_of_reach():
    assert call(ex.elbow_cosine, 0.8, 0, L1, L2) > 1
    assert call(ex.elbow_cosine, 0.01, 0.0, L1, L2) < -1


# ------------------------------------------------------------------ 2. ik_2r
@pytest.mark.parametrize("sign", [1, -1])
def test_ik_2r_round_trip(sign):
    for x, y in reachable_points(50):
        sol = call(ex.ik_2r, x, y, L1, L2, sign)
        assert sol is not None
        t1, t2 = sol
        assert np.allclose(fk2(t1, t2), [x, y], atol=1e-12)
        assert sign * t2 > 0
        assert -np.pi - 1e-12 <= t1 <= np.pi + 1e-12


def test_ik_2r_other_link_lengths():
    for l1, l2 in [(1.0, 1.0), (0.2, 0.9), (2.0, 0.5)]:
        for x, y in reachable_points(10, l1, l2):
            for sign in (1, -1):
                t1, t2 = call(ex.ik_2r, x, y, l1, l2, sign)
                assert np.allclose(fk2(t1, t2, l1, l2), [x, y], atol=1e-12)


def test_ik_2r_recovers_the_angles():
    for _ in range(30):
        t1 = rng.uniform(-np.pi, np.pi)
        t2 = rng.uniform(0.05, np.pi - 0.05) * rng.choice([-1, 1])
        x, y = fk2(t1, t2)
        s1, s2 = call(ex.ik_2r, x, y, L1, L2, int(np.sign(t2)))
        assert np.isclose(angdiff(s1, t1), 0, atol=1e-10)
        assert np.isclose(s2, t2, atol=1e-10)


def test_ik_2r_elbow_down_for_positive_theta2():
    """Reaching to the right, θ2 > 0 puts the elbow below the shoulder-to-tip line."""
    t1, t2 = call(ex.ik_2r, 0.5, 0.0, L1, L2, 1)
    assert L1 * np.sin(t1) < 0
    t1, t2 = call(ex.ik_2r, 0.5, 0.0, L1, L2, -1)
    assert L1 * np.sin(t1) > 0


def test_ik_2r_out_of_reach_is_none():
    assert call(ex.ik_2r, 0.66, 0, L1, L2, 1) is None
    assert call(ex.ik_2r, 0, 0.6501, L1, L2, -1) is None
    assert call(ex.ik_2r, 0.04, 0, L1, L2, 1) is None  # inside the hole (|l1 − l2| = 0.05)


def test_ik_2r_boundary_points_survive_rounding():
    """Points reached with the arm straight (or folded) must not be lost to round-off."""
    for t1 in rng.uniform(-np.pi, np.pi, 40):
        x, y = fk2(t1, 0.0)
        sol = call(ex.ik_2r, x, y, L1, L2, 1)
        assert sol is not None
        assert np.allclose(fk2(*sol), [x, y], atol=1e-7)
        x, y = fk2(t1, np.pi)
        assert call(ex.ik_2r, x, y, L1, L2, -1) is not None


# ------------------------------------------------------------------ 3. ik_2r_all
def test_ik_2r_all_counts():
    assert call(ex.ik_2r_all, 0.9, 0, L1, L2) == []
    assert len(call(ex.ik_2r_all, *fk2(0.3, 0.0), L1, L2)) == 1
    for x, y in reachable_points(20):
        sols = call(ex.ik_2r_all, x, y, L1, L2)
        assert len(sols) == 2
        assert sols[0][1] > 0 > sols[1][1]
        for s in sols:
            assert np.allclose(fk2(*s), [x, y], atol=1e-12)


def test_ik_2r_all_mirror_property():
    """The two elbows are mirror images of each other in the shoulder-to-tip line."""
    for x, y in reachable_points(20):
        (a1, a2), (b1, b2) = call(ex.ik_2r_all, x, y, L1, L2)
        assert np.isclose(a2, -b2)
        u = np.array([x, y]) / np.hypot(x, y)
        ea = L1 * np.array([np.cos(a1), np.sin(a1)])
        eb = L1 * np.array([np.cos(b1), np.sin(b1)])
        assert np.allclose(2 * (ea @ u) * u - ea, eb, atol=1e-12)


# ------------------------------------------------------------------ 4. ik_3r
@pytest.mark.parametrize("sign", [1, -1])
def test_ik_3r_round_trip(sign):
    lengths = (0.4, 0.3, 0.12)
    for _ in range(40):
        q = rng.uniform(-np.pi, np.pi, 3)
        q[1] = sign * rng.uniform(0.1, 3.0)
        x, y = fk3(q, lengths)
        phi = q.sum()
        sol = call(ex.ik_3r, x, y, phi, lengths, sign)
        assert sol is not None
        assert np.allclose(fk3(sol, lengths), [x, y], atol=1e-12)
        assert np.isclose(angdiff(sum(sol), phi), 0, atol=1e-12)
        assert np.isclose(angdiff(sol[0], q[0]), 0, atol=1e-9)
        assert np.isclose(sol[1], q[1], atol=1e-9)


def test_ik_3r_orientation_limits_reach():
    lengths = (0.4, 0.3, 0.12)
    # The tip at full reach along +x is possible only when pointing along +x.
    assert call(ex.ik_3r, 0.82, 0.0, 0.0, lengths, 1) is not None
    assert call(ex.ik_3r, 0.82, 0.0, np.pi, lengths, 1) is None
    assert call(ex.ik_3r, 0.82, 0.0, D(60), lengths, 1) is None


# ------------------------------------------------------------------ 5. ik_scara
@pytest.mark.parametrize("sign", [1, -1])
def test_ik_scara_matches_dh_fk(sign):
    for _ in range(30):
        q = np.array([rng.uniform(-2.5, 2.5), sign * rng.uniform(0.2, 2.5), rng.uniform(0, 0.25), rng.uniform(-3, 3)])
        T = fk_scara(q)
        x, y, z = T[:3, 3]
        yaw = np.arctan2(T[1, 0], T[0, 0])
        sol = call(ex.ik_scara, x, y, z, yaw, sign)
        assert sol is not None
        sol = np.asarray(sol)
        assert sol.shape == (4,)
        assert np.allclose(fk_scara(sol), T, atol=1e-12)
        assert np.isclose(sol[2], q[2])


def test_ik_scara_unreachable():
    assert call(ex.ik_scara, 0.7, 0.0, 0.1, 0.0) is None


# ------------------------------------------------------------------ 6. wrap_to_nearest
def test_wrap_to_nearest_example():
    assert np.isclose(call(ex.wrap_to_nearest, -3.1, 3.1), 2 * np.pi - 3.1)


def test_wrap_to_nearest_properties():
    for _ in range(50):
        a, ref = rng.uniform(-20, 20, 2)
        w = call(ex.wrap_to_nearest, a, ref)
        assert abs(w - ref) <= np.pi + 1e-12
        k = (w - a) / (2 * np.pi)
        assert np.isclose(k, round(k))


# ------------------------------------------------------------------ 7. choose_solution
def test_choose_solution_closest():
    sols = [(0.2, 1.0), (1.4, -1.0)]
    assert np.allclose(call(ex.choose_solution, sols, [0.1, 0.9]), [0.2, 1.0])
    assert np.allclose(call(ex.choose_solution, sols, [1.3, -0.7]), [1.4, -1.0])
    assert isinstance(call(ex.choose_solution, sols, [0, 0]), np.ndarray)


def test_choose_solution_measures_the_short_way():
    sols = [(-3.1, 0.5), (2.5, 0.5)]
    assert np.allclose(call(ex.choose_solution, sols, [3.1, 0.5]), [-3.1, 0.5])


def test_choose_solution_respects_limits():
    sols = [(0.2, 2.6), (1.4, -1.0)]
    lim = D([[-130, 130], [-145, 145]])
    assert np.allclose(call(ex.choose_solution, sols, [0.2, 2.6], lim), [1.4, -1.0])
    assert call(ex.choose_solution, [(0.2, 2.6)], [0, 0], lim) is None
    assert call(ex.choose_solution, [], [0, 0]) is None


# ------------------------------------------------------------------ 8. track_line
def test_track_line_follows_the_line():
    p0, p1 = np.array([0.45, -0.2]), np.array([0.3, 0.35])
    Q = np.asarray(call(ex.track_line, p0, p1, L1, L2, 1, 60))
    assert Q.shape == (60, 2)
    for s, q in zip(np.linspace(0, 1, 60), Q):
        assert np.allclose(fk2(*q), p0 + s * (p1 - p0), atol=1e-12)
    assert np.all(Q[:, 1] > 0)


def test_track_line_keeps_theta1_continuous():
    """A line passing left of the base makes θ1 cross ±180°: the output must not jump."""
    Q = np.asarray(call(ex.track_line, [-0.4, 0.3], [-0.4, -0.3], L1, L2, -1, 80))
    assert np.all(np.isfinite(Q))
    assert np.max(np.abs(np.diff(Q[:, 0]))) < 0.2
    assert Q[-1, 0] > np.pi  # it carried on past +180° instead of wrapping


def test_track_line_marks_unreachable_rows():
    Q = np.asarray(call(ex.track_line, [0.2, 0.0], [0.9, 0.0], L1, L2, 1, 71))
    xs = np.linspace(0.2, 0.9, 71)
    assert np.all(np.isnan(Q[xs > 0.65 + 1e-9]))
    assert np.all(np.isfinite(Q[xs < 0.65 - 1e-9]))


# ------------------------------------------------------------------ 9. radial_elbow_rate
def test_radial_elbow_rate_matches_finite_difference():
    for r in [0.2, 0.4, 0.6, 0.64]:
        dr = 1e-7
        t_a = np.arccos(np.clip((r ** 2 - L1 ** 2 - L2 ** 2) / (2 * L1 * L2), -1, 1))
        t_b = np.arccos(np.clip(((r + dr) ** 2 - L1 ** 2 - L2 ** 2) / (2 * L1 * L2), -1, 1))
        fd = abs(t_b - t_a) / dr * 0.25
        assert np.isclose(call(ex.radial_elbow_rate, r, 0.25, L1, L2), fd, rtol=1e-4)


def test_radial_elbow_rate_blows_up_at_full_reach():
    rates = [call(ex.radial_elbow_rate, r, 0.1, L1, L2) for r in (0.5, 0.6, 0.64, 0.649, 0.6499)]
    assert all(b > a for a, b in zip(rates, rates[1:]))
    assert rates[-1] > 30 * rates[0]
    assert call(ex.radial_elbow_rate, L1 + L2, 0.1, L1, L2) > 1e6  # inf, or huge after round-off
