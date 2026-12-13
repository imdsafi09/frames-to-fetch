"""Tests for Lesson 7.3. Run:  pytest modules/07-trajectory/03-splines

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
    spec = importlib.util.spec_from_file_location(f"lesson_7_3_{name}", HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ex = _load(TARGET)


def call(fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except NotImplementedError:
        pytest.fail(f"{fn.__name__}() is not implemented yet. Open {TARGET}.py and fill it in.", pytrace=False)


TS = np.array([0.0, 1.0, 2.5, 3.0, 4.5, 6.0])
QS = np.radians([0.0, 40.0, 100.0, 70.0, 120.0, 90.0])


def dense(ts, qs, M, n=6001):
    t = np.linspace(ts[0], ts[-1], n)
    return (t, *call(ex.spline_eval, ts, qs, M, t))


# ---------------------------------------------------------------- 1. thomas
def test_thomas_matches_dense_solver():
    rng = np.random.default_rng(1)
    n = 7
    a, c = rng.uniform(0.5, 1, n), rng.uniform(0.5, 1, n)
    b = 4 + rng.uniform(0, 1, n)
    d = rng.normal(size=n)
    A = np.diag(b) + np.diag(a[1:], -1) + np.diag(c[:-1], 1)
    assert np.allclose(call(ex.thomas, a, b, c, d), np.linalg.solve(A, d))


def test_thomas_several_right_hand_sides():
    a, b, c = np.ones(5), 4 * np.ones(5), np.ones(5)
    d = np.arange(10.0).reshape(5, 2)
    A = np.diag(b) + np.diag(a[1:], -1) + np.diag(c[:-1], 1)
    assert np.allclose(call(ex.thomas, a, b, c, d), np.linalg.solve(A, d))


# ---------------------------------------------------------------- 2-3. the spline
def test_spline_passes_through_knots():
    M = call(ex.spline_moments, TS, QS)
    q, _, _ = call(ex.spline_eval, TS, QS, M, TS)
    assert np.allclose(q, QS)


def test_natural_spline_end_conditions():
    M = call(ex.spline_moments, TS, QS)
    assert abs(M[0]) < 1e-12 and abs(M[-1]) < 1e-12


def test_clamped_spline_end_velocities():
    M = call(ex.spline_moments, TS, QS, 0.3, -0.2)
    _, qd, _ = call(ex.spline_eval, TS, QS, M, np.array([TS[0], TS[-1]]))
    assert np.allclose(qd, [0.3, -0.2])


def test_spline_is_c2():
    M = call(ex.spline_moments, TS, QS, 0.0, 0.0)
    eps = 1e-7
    for tk in TS[1:-1]:
        lo = call(ex.spline_eval, TS, QS, M, tk - eps)
        hi = call(ex.spline_eval, TS, QS, M, tk + eps)
        assert abs(lo[1] - hi[1]) < 1e-5 and abs(lo[2] - hi[2]) < 1e-5


def test_spline_derivatives_consistent():
    M = call(ex.spline_moments, TS, QS)
    t, q, qd, qdd = dense(TS, QS, M)
    assert np.allclose(np.gradient(q, t), qd, atol=2e-3)
    assert np.allclose(np.gradient(qd, t), qdd, atol=5e-3)


def test_spline_reproduces_a_cubic():
    # a clamped spline through samples of a cubic is that cubic
    f = lambda t: 1 + 2 * t - t**2 + 0.3 * t**3
    df = lambda t: 2 - 2 * t + 0.9 * t**2
    M = call(ex.spline_moments, TS, f(TS), df(TS[0]), df(TS[-1]))
    t = np.linspace(0, 6, 101)
    assert np.allclose(call(ex.spline_eval, TS, f(TS), M, t)[0], f(t))


def test_spline_columns():
    Q = np.stack([QS, 2 * QS + 1], axis=1)
    M = call(ex.spline_moments, TS, Q, [0, 0], [0, 0])
    M0 = call(ex.spline_moments, TS, QS, 0, 0)
    assert M.shape == Q.shape and np.allclose(M[:, 0], M0) and np.allclose(M[:, 1], 2 * M0)
    q, qd, qdd = call(ex.spline_eval, TS, Q, M, np.array([0.3, 2.0]))
    assert q.shape == (2, 2)


def test_spline_eval_scalar():
    M = call(ex.spline_moments, TS, QS)
    out = call(ex.spline_eval, TS, QS, M, 1.0)
    assert len(out) == 3 and out[0] == pytest.approx(QS[1])


# ---------------------------------------------------------------- 4. energy
def test_energy_matches_numeric():
    M = call(ex.spline_moments, TS, QS)
    t, _, _, qdd = dense(TS, QS, M, 60001)
    assert call(ex.acceleration_energy, TS, M) == pytest.approx(np.trapezoid(qdd**2, t), rel=1e-4)


def test_natural_spline_minimises_energy():
    # any other C² interpolant (here: the spline plus a bump that vanishes at every knot) has more
    M = call(ex.spline_moments, TS, QS)
    t, _, _, qdd = dense(TS, QS, M, 60001)
    bump = np.sin(np.pi * (t - 1.0) / 1.5) ** 2 * ((t > 1.0) & (t < 2.5))  # zero at knots 1.0 and 2.5
    ddbump = np.gradient(np.gradient(bump, t), t)
    for eps in (0.05, -0.05):
        assert np.trapezoid((qdd + eps * ddbump) ** 2, t) > call(ex.acceleration_energy, TS, M)


# ---------------------------------------------------------------- 5. knot times
def test_knot_times_kinds():
    P = np.array([[0, 0], [1, 0], [1, 4], [2, 4]], float)
    assert np.allclose(call(ex.knot_times, P, 0.0), [0, 1 / 3, 2 / 3, 1])
    assert np.allclose(call(ex.knot_times, P, 1.0, 6.0), [0, 1, 5, 6])
    assert np.allclose(call(ex.knot_times, P, 0.5, 4.0), [0, 1, 3, 4])


def test_knot_times_repeated_point():
    with pytest.raises(ValueError):
        call(ex.knot_times, np.array([0.0, 1.0, 1.0, 2.0]))


# ---------------------------------------------------------------- 6-7. B-splines
def test_bspline_basis_partition_of_unity():
    P = np.ones(7)
    assert np.allclose(call(ex.bspline_eval, P, np.linspace(0, 4, 41)), 1.0)


def test_bspline_known_values():
    P = np.array([0.0, 6.0, 0.0, 0.0])
    assert call(ex.bspline_eval, P, 0.0) == pytest.approx(4.0)  # (0 + 4·6 + 0)/6
    assert call(ex.bspline_eval, P, 1.0) == pytest.approx(1.0)  # (6 + 0 + 0)/6


def test_bspline_local_control():
    rng = np.random.default_rng(3)
    P = rng.normal(size=(10, 2))
    u = np.linspace(0, 7, 701)
    B0 = call(ex.bspline_eval, P, u)
    P2 = P.copy()
    P2[5] += [1.0, -2.0]
    diff = np.linalg.norm(call(ex.bspline_eval, P2, u) - B0, axis=1)
    assert np.all(diff[(u < 2 - 1e-9) | (u > 6 + 1e-9)] < 1e-12) and diff.max() > 0.5


def test_bspline_interpolates():
    Q = np.array([[0, 0], [1, 2], [3, 3], [4, 1], [6, 2]], float)
    P = call(ex.bspline_interpolate, Q)
    assert P.shape == (len(Q) + 2, 2)
    assert np.allclose(call(ex.bspline_eval, P, np.arange(len(Q), dtype=float)), Q)


def test_bspline_interpolation_is_natural_spline():
    qs = np.array([0.0, 2.0, 1.0, 3.0, 2.5, 0.5])
    P = call(ex.bspline_interpolate, qs)
    ts = np.arange(len(qs), dtype=float)
    u = np.linspace(0, len(qs) - 1, 301)
    M = call(ex.spline_moments, ts, qs)
    assert np.allclose(call(ex.bspline_eval, P, u), call(ex.spline_eval, ts, qs, M, u)[0], atol=1e-9)


# ---------------------------------------------------------------- 8. time scaling
def test_time_scale_factor_reaches_limit():
    M = call(ex.spline_moments, TS, QS, 0, 0)
    vm, am = 1.0, 2.0
    k = call(ex.time_scale_factor, TS, QS, M, vm, am)
    ts2 = TS * k
    M2 = call(ex.spline_moments, ts2, QS, 0, 0)
    _, _, qd, qdd = dense(ts2, QS, M2, 20001)
    assert max(np.abs(qd).max() / vm, np.abs(qdd).max() / am) == pytest.approx(1.0, abs=2e-3)


def test_time_scale_scaling_laws():
    M = call(ex.spline_moments, TS, QS, 0, 0)
    k1 = call(ex.time_scale_factor, TS, QS, M, 1e-9 + 100, 1.0)  # acceleration-bound
    k2 = call(ex.time_scale_factor, TS, QS, M, 100, 4.0)
    assert k1 == pytest.approx(2 * k2)


# ---------------------------------------------------------------- 9. planning
def test_plan_joint_path():
    Q = np.radians([[0, 0, 0], [40, -30, 20], [90, -10, 60], [60, 30, 90]])
    vm, am = np.radians([90, 90, 180]), np.radians([180, 180, 360])
    ts, M = call(ex.plan_joint_path, Q, vm, am)
    q, qd, qdd = call(ex.spline_eval, ts, Q, M, ts)
    assert np.allclose(q, Q) and np.allclose(qd[0], 0) and np.allclose(qd[-1], 0, atol=1e-12)
    t = np.linspace(0, ts[-1], 20001)
    _, v, a = call(ex.spline_eval, ts, Q, M, t)
    r = max(np.max(np.abs(v) / vm), np.max(np.abs(a) / am))
    assert r == pytest.approx(1.0, abs=3e-3)


def test_plan_knot_spacing_matters_on_uneven_waypoints():
    Q = np.radians([[0, 0], [5, 5], [100, 60], [105, 65]])
    T = [call(ex.plan_joint_path, Q, 1.0, 2.0, alpha=a)[0][-1] for a in (0.0, 0.5, 1.0)]
    assert T[1] < 0.6 * T[0] and T[1] < 0.6 * T[2]  # centripetal: 3.12 s; uniform 5.89 s; chord 6.49 s
