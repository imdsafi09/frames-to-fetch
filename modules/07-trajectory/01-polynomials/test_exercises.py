"""Tests for Lesson 7.1. Run:  pytest modules/07-trajectory/01-polynomials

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
    spec = importlib.util.spec_from_file_location(f"lesson_7_1_{name}", HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ex = _load(TARGET)


def call(fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except NotImplementedError:
        pytest.fail(f"{fn.__name__}() is not implemented yet. Open {TARGET}.py and fill it in.", pytrace=False)


def ev(c, t, k):
    """k-th derivative of the polynomial c at t, independent of the exercises."""
    c = np.asarray(c, float)
    for _ in range(k):
        c = c[1:] * np.arange(1, len(c))
    return np.polyval(c[::-1], t)


# ------------------------------------------------------------------ 1. cubic_coeffs
def test_cubic_rest_to_rest():
    assert np.allclose(call(ex.cubic_coeffs, 0.0, 1.0, 0.0, 0.0, 1.0), [0, 0, 3, -2])


def test_cubic_meets_its_boundary_conditions():
    c = call(ex.cubic_coeffs, 0.3, -1.2, 0.5, 2.0, 1.7)
    assert np.allclose([ev(c, 0, 0), ev(c, 1.7, 0), ev(c, 0, 1), ev(c, 1.7, 1)], [0.3, -1.2, 0.5, 2.0])


# ------------------------------------------------------------------ 2. quintic_coeffs
def test_quintic_rest_to_rest():
    assert np.allclose(call(ex.quintic_coeffs, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0), [0, 0, 0, 10, -15, 6])


def test_quintic_meets_its_boundary_conditions():
    T = 2.3
    c = call(ex.quintic_coeffs, 1.0, 0.2, -0.4, 0.7, 1.5, -2.0, T)
    got = [ev(c, 0, 0), ev(c, 0, 1), ev(c, 0, 2), ev(c, T, 0), ev(c, T, 1), ev(c, T, 2)]
    assert np.allclose(got, [1.0, -0.4, 1.5, 0.2, 0.7, -2.0])


# ------------------------------------------------------------------ 3. poly_eval
def test_poly_eval_values_and_derivatives():
    c = [1.0, 2.0, -3.0, 0.5]
    q, qd, qdd, j = call(ex.poly_eval, c, 2.0)
    assert np.allclose([q, qd, qdd, j], [1 + 4 - 12 + 4, 2 - 12 + 6, -6 + 6, 3])


def test_poly_eval_on_arrays():
    t = np.linspace(0, 1, 11)
    q, qd, qdd, j = call(ex.poly_eval, [0, 0, 0, 10, -15, 6], t)
    assert q.shape == t.shape and np.allclose(q, 10 * t**3 - 15 * t**4 + 6 * t**5)
    assert np.allclose(j, 60 - 360 * t + 360 * t**2)


# ------------------------------------------------------------------ 4. poly_coeffs
def test_poly_coeffs_reproduces_the_cubic_and_quintic():
    assert np.allclose(call(ex.poly_coeffs, [(0, 0, 0.3), (0, 1, 0.5), (1.7, 0, -1.2), (1.7, 1, 2.0)]), ex.cubic_coeffs(0.3, -1.2, 0.5, 2.0, 1.7))
    conds = [(0, 0, 0), (0, 1, 0), (0, 2, 0), (1, 0, 1), (1, 1, 0), (1, 2, 0)]
    assert np.allclose(call(ex.poly_coeffs, conds), [0, 0, 0, 10, -15, 6])


def test_poly_coeffs_through_a_via_point():
    conds = [(0, 0, 0), (0, 1, 0), (0, 2, 0), (0.6, 0, 1.5), (2, 0, 1), (2, 1, 0), (2, 2, 0)]
    c = call(ex.poly_coeffs, conds)
    assert len(c) == 7
    for t, k, v in conds:
        assert np.isclose(ev(c, t, k), v)


# ------------------------------------------------------------------ 5. rest_to_rest_peaks
@pytest.mark.parametrize("kind", ["cubic", "quintic"])
def test_peaks_match_sampling(kind):
    d, T = -0.8, 1.3
    c = ex.cubic_coeffs(0, d, 0, 0, T) if kind == "cubic" else ex.quintic_coeffs(0, d, 0, 0, 0, 0, T)
    t = np.linspace(0, T, 100001)
    want = [np.abs(ev(c, t, k)).max() for k in (1, 2, 3)]
    assert np.allclose(call(ex.rest_to_rest_peaks, kind, d, T), want, rtol=1e-6)


def test_peaks_scale_with_time():
    v1, a1, j1 = call(ex.rest_to_rest_peaks, "quintic", 1.0, 1.0)
    v2, a2, j2 = call(ex.rest_to_rest_peaks, "quintic", 1.0, 2.0)
    assert np.isclose(v1 / v2, 2) and np.isclose(a1 / a2, 4) and np.isclose(j1 / j2, 8)


# ------------------------------------------------------------------ 6. min_time
def test_min_time_velocity_or_acceleration_limited():
    assert np.isclose(call(ex.min_time, "cubic", 2.0, 1.0, 100.0), 3.0)  # velocity: 1.5 · 2 / 1
    assert np.isclose(call(ex.min_time, "cubic", 2.0, 100.0, 3.0), 2.0)  # acceleration: sqrt(6 · 2 / 3)
    assert np.isclose(call(ex.min_time, "quintic", 1.0, 1.0, 1.0), max(1.875, np.sqrt(10 / np.sqrt(3))))


def test_min_time_synchronises_joints_within_limits():
    deltas, vmax, amax = np.array([1.5, -0.4, 2.5]), np.array([2.0, 2.0, 3.0]), np.array([5.0, 5.0, 4.0])
    T = call(ex.min_time, "quintic", deltas, vmax, amax)
    peaks = np.array([ex.rest_to_rest_peaks("quintic", d, T) for d in deltas])
    assert np.all(peaks[:, 0] <= vmax + 1e-9) and np.all(peaks[:, 1] <= amax + 1e-9)
    assert np.isclose(np.max(np.maximum(peaks[:, 0] / vmax, peaks[:, 1] / amax)), 1.0)  # one limit is reached


# ------------------------------------------------------------------ 7. via_velocities
def test_via_velocities():
    v = call(ex.via_velocities, [0, 1, 3, 2, 2], [0, 1, 2, 4, 5])
    assert np.allclose(v, [0, 1.5, 0, 0, 0])  # 1 then 2: average 1.5; 2 then −0.5: turns back; −0.5 then 0: zero
    v = call(ex.via_velocities, [0, 2, 3], [0, 1, 3])
    assert np.allclose(v, [0, 1.25, 0])


# ------------------------------------------------------------------ 8. piecewise_cubic
def test_piecewise_cubic_passes_through_with_continuous_velocity():
    qs, ts = [0.0, 1.0, 3.0, 2.0], [0.0, 1.0, 2.5, 4.0]
    segs = call(ex.piecewise_cubic, qs, ts)
    assert len(segs) == 3
    vs = ex.via_velocities(qs, ts)
    for i, c in enumerate(segs):
        h = ts[i + 1] - ts[i]
        assert np.isclose(ev(c, 0, 0), qs[i]) and np.isclose(ev(c, h, 0), qs[i + 1])
        assert np.isclose(ev(c, 0, 1), vs[i]) and np.isclose(ev(c, h, 1), vs[i + 1])


def test_piecewise_cubic_with_given_velocities():
    segs = call(ex.piecewise_cubic, [0.0, 1.0, 0.0], [0.0, 1.0, 2.0], [0.0, -1.0, 0.0])
    assert np.isclose(ev(segs[0], 1.0, 1), -1.0) and np.isclose(ev(segs[1], 0.0, 1), -1.0)


# ------------------------------------------------------------------ 9. residual_vibration
def test_no_move_no_vibration():
    assert call(ex.residual_vibration, [0.2], 0.5, 31.4, 0.02, 1.0) == 0.0


def test_quintic_leaves_less_vibration_than_cubic():
    wn, z = 2 * np.pi * 5, 0.02
    rc = call(ex.residual_vibration, ex.cubic_coeffs(0, 0.2, 0, 0, 1.0), 1.0, wn, z, 2.0)
    rq = call(ex.residual_vibration, ex.quintic_coeffs(0, 0.2, 0, 0, 0, 0, 1.0), 1.0, wn, z, 2.0)
    assert np.isclose(rc, 1.863e-3, rtol=0.02) and np.isclose(rq, 2.0e-4, rtol=0.03)
    assert rc > 5 * rq


def test_residual_vibration_falls_as_a_power_of_time():
    wn, z = 2 * np.pi * 5, 0.02
    r = lambda kind, T: ex.residual_vibration(
        ex.cubic_coeffs(0, 0.2, 0, 0, T) if kind == "cubic" else ex.quintic_coeffs(0, 0.2, 0, 0, 0, 0, T), T, wn, z, T + 1.0)
    call(ex.residual_vibration, [0.0], 1.0, wn, z, 0.1)
    # the envelope: the step in acceleration (cubic) gives ~1/T², the step in jerk (quintic) ~1/T³
    assert 2.5 < r("cubic", 0.6) / r("cubic", 1.0) < 3.6
    assert 3.6 < r("quintic", 0.6) / r("quintic", 1.0) < 6.0
