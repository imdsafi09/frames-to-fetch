"""Tests for Lesson 7.2. Run:  pytest modules/07-trajectory/02-velocity-profiles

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
    spec = importlib.util.spec_from_file_location(f"lesson_7_2_{name}", HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ex = _load(TARGET)


def call(fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except NotImplementedError:
        pytest.fail(f"{fn.__name__}() is not implemented yet. Open {TARGET}.py and fill it in.", pytrace=False)


# ---------------------------------------------------------------- 1. trapezoid times
def test_trapezoid_reaches_cruise():
    ta, tc, T, vp = call(ex.trapezoid_times, 1.0, 0.5, 1.0)
    assert ta == pytest.approx(0.5) and tc == pytest.approx(1.5) and T == pytest.approx(2.5) and vp == pytest.approx(0.5)


def test_trapezoid_triangle_when_short():
    ta, tc, T, vp = call(ex.trapezoid_times, 0.1, 0.5, 1.0)
    assert tc == pytest.approx(0.0, abs=1e-12)
    assert ta == pytest.approx(np.sqrt(0.1)) and vp == pytest.approx(np.sqrt(0.1)) and vp < 0.5


def test_trapezoid_negative_delta_same_times():
    assert np.allclose(call(ex.trapezoid_times, -1.0, 0.5, 1.0), call(ex.trapezoid_times, 1.0, 0.5, 1.0))


# ---------------------------------------------------------------- 2. trapezoid eval
@pytest.mark.parametrize("delta,v,a", [(1.0, 0.5, 1.0), (0.1, 0.5, 1.0), (-2.0, 1.0, 3.0)])
def test_trapezoid_eval_ends_and_limits(delta, v, a):
    T = call(ex.trapezoid_times, delta, v, a)[2]
    t = np.linspace(0, T, 4001)
    q, qd, qdd = call(ex.trapezoid_eval, delta, v, a, t)
    assert q[0] == pytest.approx(0, abs=1e-12) and q[-1] == pytest.approx(delta)
    assert qd[0] == pytest.approx(0, abs=1e-12) and qd[-1] == pytest.approx(0, abs=1e-9)
    assert np.abs(qd).max() <= v + 1e-9 and np.abs(qdd).max() <= a + 1e-9
    # velocity is the derivative of position
    assert np.allclose(np.gradient(q, t), qd, atol=2e-3 * max(1, v))


def test_trapezoid_eval_rests_after_T():
    q, qd, qdd = call(ex.trapezoid_eval, 1.0, 0.5, 1.0, np.array([3.0, 10.0]))
    assert np.allclose(q, 1.0) and np.allclose(qd, 0) and np.allclose(qdd, 0)


def test_trapezoid_eval_midpoint_is_half():
    T = call(ex.trapezoid_times, 1.0, 0.5, 1.0)[2]
    q, _, _ = call(ex.trapezoid_eval, 1.0, 0.5, 1.0, np.array([T / 2]))
    assert q[0] == pytest.approx(0.5)


# ---------------------------------------------------------------- 3. duration
def test_trapezoid_for_duration_moves_exactly():
    v = call(ex.trapezoid_for_duration, 1.0, 3.0, 1.0)
    T = call(ex.trapezoid_times, 1.0, v, 1.0)[2]
    assert T == pytest.approx(3.0)


def test_trapezoid_for_duration_too_short():
    with pytest.raises(ValueError):
        call(ex.trapezoid_for_duration, 1.0, 1.5, 1.0)  # triangle needs 2 s


# ---------------------------------------------------------------- 4. sync
def test_sync_axes_common_time_and_phases():
    deltas = [1.0, -0.4, 0.1]
    T, v, a = call(ex.sync_axes, deltas, 0.5, 1.0)
    assert T == pytest.approx(2.5)
    ta = v / a
    assert np.allclose(ta, ta[0])
    assert np.all(v <= 0.5 + 1e-12) and np.all(a <= 1.0 + 1e-12)
    # each axis covers its distance in T with its own (v, a)
    for d, vi, ai in zip(np.abs(deltas), v, a):
        assert vi * (T - vi / ai) == pytest.approx(d)


def test_sync_axes_respects_every_axis():
    # axis 1 is slower on its own (a triangle), but copying its timing would push axis 0 past 0.5 m/s
    T, v, a = call(ex.sync_axes, [1.0, 1.0], [0.5, 1.0], [1.0, 0.5])
    assert np.all(v <= np.array([0.5, 1.0]) + 1e-12) and np.all(a <= np.array([1.0, 0.5]) + 1e-12)
    assert T == pytest.approx(3.0)


def test_sync_axes_per_axis_limits():
    T, v, a = call(ex.sync_axes, [1.0, 1.0], [0.5, 0.25], [1.0, 1.0])
    assert T == pytest.approx(call(ex.trapezoid_times, 1.0, 0.25, 1.0)[2])
    assert v[1] == pytest.approx(0.25) and v[0] == pytest.approx(0.25)


# ---------------------------------------------------------------- 5. S-curve times
def test_scurve_full_seven_segments():
    Tj, Ta, Tv, T, vp, ap = call(ex.scurve_times, 1.0, 1.0, 2.0, 10.0)
    assert Tj == pytest.approx(0.2) and Ta == pytest.approx(0.7) and Tv == pytest.approx(0.3)
    assert T == pytest.approx(1.7) and vp == pytest.approx(1.0) and ap == pytest.approx(2.0)


def test_scurve_without_cruise():
    Tj, Ta, Tv, T, vp, ap = call(ex.scurve_times, 0.1, 1.0, 2.0, 10.0)
    assert Tv == pytest.approx(0, abs=1e-12) and vp < 1.0
    assert vp * (Ta + Tv) == pytest.approx(0.1)


def test_scurve_pure_jerk_short_move():
    Tj, Ta, Tv, T, vp, ap = call(ex.scurve_times, 0.01, 1.0, 2.0, 10.0)
    assert Ta == pytest.approx(2 * Tj) and ap < 2.0
    assert Tj == pytest.approx((0.01 / 20) ** (1 / 3))


def test_scurve_infinite_jerk_is_trapezoid():
    T_s = call(ex.scurve_times, 1.0, 0.5, 1.0, 1e9)[3]
    assert T_s == pytest.approx(2.5, abs=1e-6)


def test_scurve_slower_than_trapezoid():
    assert call(ex.scurve_times, 1.0, 0.5, 1.0, 5.0)[3] > 2.5


# ---------------------------------------------------------------- 6. S-curve eval
@pytest.mark.parametrize("args", [(1.0, 1.0, 2.0, 10.0), (0.1, 1.0, 2.0, 10.0), (0.01, 1.0, 2.0, 10.0), (-2.0, 1.0, 2.0, 2.0)])
def test_scurve_eval_continuous_and_limited(args):
    delta, v, a, j = args
    T = call(ex.scurve_times, *args)[3]
    t = np.linspace(0, T, 6001)
    q, qd, qdd, jk = call(ex.scurve_eval, delta, v, a, j, t)
    assert q[-1] == pytest.approx(delta, abs=1e-9)
    assert abs(qd[-1]) < 1e-6 and abs(qdd[-1]) < 1e-6
    assert np.abs(qd).max() <= v + 1e-9 and np.abs(qdd).max() <= a + 1e-9 and np.abs(jk).max() <= j + 1e-9
    # acceleration is continuous (no steps): neighbouring samples close
    assert np.abs(np.diff(qdd)).max() < 2 * j * (t[1] - t[0]) + 1e-9
    assert np.allclose(np.gradient(qd, t), qdd, atol=0.02 * a)


def test_scurve_eval_scalar():
    q, qd, qdd, jk = call(ex.scurve_eval, 1.0, 1.0, 2.0, 10.0, 0.1)
    assert q == pytest.approx(10 * 0.1**3 / 6) and qd == pytest.approx(0.05) and qdd == pytest.approx(1.0) and jk == pytest.approx(10.0)


# ---------------------------------------------------------------- 7-8. shapers
def test_zv_shaper_values():
    A, t = call(ex.zv_shaper, 2 * np.pi * 5, 0.0)
    assert np.allclose(A, [0.5, 0.5]) and np.allclose(t, [0, 0.1])
    A, t = call(ex.zv_shaper, 10.0, 0.1)
    assert A.sum() == pytest.approx(1.0) and A[1] < A[0]


def test_zvd_shaper_values():
    A, t = call(ex.zvd_shaper, 2 * np.pi * 5, 0.0)
    assert np.allclose(A, [0.25, 0.5, 0.25]) and np.allclose(t, [0, 0.1, 0.2])


def _ring(shaper, wn, zeta, wn_true=None):
    """Residual ringing amplitude of a unit impulse train applied to a mode (independent check)."""
    wn_true = wn if wn_true is None else wn_true
    A, t = shaper
    wd = wn_true * np.sqrt(1 - zeta**2)
    tn = t[-1]
    c = sum(a * np.exp(zeta * wn_true * ti) * np.cos(wd * ti) for a, ti in zip(A, t))
    s = sum(a * np.exp(zeta * wn_true * ti) * np.sin(wd * ti) for a, ti in zip(A, t))
    return np.exp(-zeta * wn_true * tn) * np.hypot(c, s)


def test_shapers_cancel_their_mode():
    wn, z = 2 * np.pi * 4, 0.05
    assert _ring(call(ex.zv_shaper, wn, z), wn, z) < 1e-9
    assert _ring(call(ex.zvd_shaper, wn, z), wn, z) < 1e-9


def test_zvd_more_robust_than_zv():
    wn, z = 2 * np.pi * 4, 0.02
    off = 1.2 * wn
    assert _ring(call(ex.zvd_shaper, wn, z), wn, z, off) < 0.5 * _ring(call(ex.zv_shaper, wn, z), wn, z, off)


# ---------------------------------------------------------------- 9. shape
def test_shape_convolves():
    f = lambda t: np.where(np.asarray(t) >= 0, 1.0, 0.0)
    g = call(ex.shape, f, (np.array([0.5, 0.5]), np.array([0.0, 1.0])))
    assert np.allclose(g(np.array([0.5, 1.5])), [0.5, 1.0])


def test_shaped_move_still_arrives():
    delta, v, a = 1.0, 0.5, 1.0
    T = call(ex.trapezoid_times, delta, v, a)[2]
    pos = lambda t: call(ex.trapezoid_eval, delta, v, a, t)[0]
    sh = call(ex.zv_shaper, 2 * np.pi * 2, 0.05)
    g = call(ex.shape, pos, sh)
    assert float(g(np.array([T + sh[1][-1] + 0.01]))[0]) == pytest.approx(delta)


def test_shaping_kills_residual_vibration():
    wn, z = 2 * np.pi * 3, 0.02
    delta, v, a = 0.2, 0.5, 4.0
    T = call(ex.trapezoid_times, delta, v, a)[2]
    acc = lambda t: float(call(ex.trapezoid_eval, delta, v, a, np.array([t]))[2][0]) if t < T else 0.0
    sh = call(ex.zv_shaper, wn, z)
    acc_s = call(ex.shape, lambda t: np.vectorize(acc)(t), sh)
    plain = ex.residual_vibration(acc, T, wn, z, T + 1.0)
    shaped = ex.residual_vibration(lambda t: float(acc_s(np.array([t]))[0]), T + sh[1][-1], wn, z, T + 1.0)
    assert shaped < 0.02 * plain
