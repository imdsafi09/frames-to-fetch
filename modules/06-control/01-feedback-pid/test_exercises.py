"""Tests for Lesson 6.1. Run:  pytest modules/06-control/01-feedback-pid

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
    spec = importlib.util.spec_from_file_location(f"lesson_6_1_{name}", HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ex = _load(TARGET)


def call(fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except NotImplementedError:
        pytest.fail(f"{fn.__name__}() is not implemented yet. Open {TARGET}.py and fill it in.", pytrace=False)


J, B = 0.05, 0.1
MGL = 9.81 * 1.0 * 0.2


# ------------------------------------------------------------------ 1. pd_gains
def test_pd_gains_formula():
    kp, kd = call(ex.pd_gains, 10.0, 0.7, J, B)
    assert kp == pytest.approx(5.0)
    assert kd == pytest.approx(0.6)


def test_pd_gains_place_the_poles():
    wn, z = 15.0, 0.4
    kp, kd = call(ex.pd_gains, wn, z, J, B)
    poles = np.roots([J, B + kd, kp])
    np.testing.assert_allclose(np.abs(poles), [wn, wn], rtol=1e-9)  # |s| = ωn
    np.testing.assert_allclose(-poles.real / np.abs(poles), [z, z], rtol=1e-9)  # cos of the angle = ζ


# ------------------------------------------------------------------ 2. second_order_specs
def test_specs_known_values():
    po, tp, ts = call(ex.second_order_specs, 0.5, 10.0)
    assert po == pytest.approx(np.exp(-np.pi / np.sqrt(3)), rel=1e-9)  # 16.3%
    assert tp == pytest.approx(np.pi / (10 * np.sqrt(0.75)), rel=1e-9)
    assert ts == pytest.approx(0.8)


def test_specs_no_overshoot_when_critically_damped():
    po, tp, ts = call(ex.second_order_specs, 1.0, 5.0)
    assert po == 0.0 and np.isinf(tp)
    assert ts == pytest.approx(0.8)


def test_specs_overshoot_falls_with_damping():
    pos = [call(ex.second_order_specs, z, 10.0)[0] for z in (0.1, 0.3, 0.5, 0.7, 0.9)]
    assert all(a > b for a, b in zip(pos, pos[1:]))
    assert pos[3] == pytest.approx(0.046, abs=0.001)  # the classic 4.6% at ζ = 0.7


# ------------------------------------------------------------------ 3. closed_loop_poles
def test_poles_pd_are_two():
    p = np.asarray(call(ex.closed_loop_poles, 5.0, 0.0, 0.6, J, B))
    assert p.shape == (2,)
    np.testing.assert_allclose(np.sort(np.abs(p)), [10.0, 10.0], rtol=1e-9)


def test_poles_pid_satisfy_the_cubic():
    kp, ki, kd = 5.0, 10.0, 0.6
    p = np.asarray(call(ex.closed_loop_poles, kp, ki, kd, J, B))
    assert p.shape == (3,)
    for s in p:
        assert abs(J * s**3 + (B + kd) * s**2 + kp * s + ki) < 1e-8
    assert np.all(p.real < 0)


def test_poles_cross_into_right_half_plane_with_too_much_integral():
    assert max(np.asarray(call(ex.closed_loop_poles, 5.0, 60.0, 0.6, J, B)).real) < 0
    assert max(np.asarray(call(ex.closed_loop_poles, 5.0, 80.0, 0.6, J, B)).real) > 0


# ------------------------------------------------------------------ 4. is_stable
def test_routh_limit_on_ki():
    # (b + Kd) Kp / J = 0.7 * 5 / 0.05 = 70
    assert call(ex.is_stable, 5.0, 69.0, 0.6, J, B) is True
    assert call(ex.is_stable, 5.0, 71.0, 0.6, J, B) is False


def test_routh_agrees_with_roots():
    rng = np.random.default_rng(61)
    for _ in range(200):
        kp, ki, kd = rng.uniform(-2, 30), rng.uniform(0, 300), rng.uniform(-0.3, 3)
        if ki < 1e-3:
            continue
        roots = np.roots([J, B + kd, kp, ki])
        assert call(ex.is_stable, kp, ki, kd, J, B) == bool(np.all(roots.real < 0)), (kp, ki, kd)


def test_routh_pd_needs_damping_and_stiffness():
    assert call(ex.is_stable, 5.0, 0.0, 0.6, J, B) is True
    assert call(ex.is_stable, 5.0, 0.0, -0.2, J, B) is False  # Kd below −b: negative damping
    assert call(ex.is_stable, -1.0, 0.0, 0.6, J, B) is False


# ------------------------------------------------------------------ 5. step_metrics
def test_metrics_of_a_known_response():
    t = np.linspace(0, 10, 100001)
    z, wn = 0.5, 4.0
    wd = wn * np.sqrt(1 - z * z)
    y = 1 - np.exp(-z * wn * t) * (np.cos(wd * t) + z / np.sqrt(1 - z * z) * np.sin(wd * t))
    m = call(ex.step_metrics, t, y, 1.0)
    assert m["overshoot"] == pytest.approx(np.exp(-z * np.pi / np.sqrt(1 - z * z)), abs=1e-4)
    assert m["ss_error"] == pytest.approx(0.0, abs=1e-6)
    assert 0.3 < m["rise_time"] < 0.5
    assert 1.5 < m["settling_time"] < 2.2


def test_metrics_downward_step_and_offset():
    t = np.linspace(0, 5, 501)
    y = 2.0 - 1.0 * (1 - np.exp(-3 * t))  # from 2 down towards 1, no overshoot
    m = call(ex.step_metrics, t, y, 1.0, 2.0)
    assert m["overshoot"] == 0.0
    assert m["rise_time"] == pytest.approx(np.log(9) / 3, abs=0.02)
    assert m["settling_time"] == pytest.approx(np.log(50) / 3, abs=0.02)


def test_metrics_never_settling():
    t = np.linspace(0, 5, 501)
    y = 0.8 * (1 - np.exp(-3 * t))  # stops 20% short
    m = call(ex.step_metrics, t, y, 1.0)
    assert np.isinf(m["settling_time"]) and np.isinf(m["rise_time"])
    assert m["ss_error"] == pytest.approx(0.2, abs=1e-4)


# ------------------------------------------------------------------ 6. pid_step
def test_pid_step_terms():
    u, st = call(ex.pid_step, (0.0, None), 1.0, 0.2, 0.01, 2.0, 3.0, 4.0)
    # e = 0.8; integral = 0.008; no derivative on the first call
    assert u == pytest.approx(2.0 * 0.8 + 3.0 * 0.008)
    assert st[0] == pytest.approx(0.008) and st[1] == pytest.approx(0.2)
    u2, st2 = call(ex.pid_step, st, 1.0, 0.25, 0.01, 2.0, 3.0, 4.0)
    # e = 0.75; integral = 0.0155; dy = 5 rad/s
    assert u2 == pytest.approx(2.0 * 0.75 + 3.0 * 0.0155 - 4.0 * 5.0)


def test_pid_step_no_derivative_kick():
    _, st = call(ex.pid_step, (0.0, None), 0.0, 0.0, 0.001, 1.0, 0.0, 10.0)
    u, _ = call(ex.pid_step, st, 1.0, 0.0, 0.001, 1.0, 0.0, 10.0)  # the setpoint jumps, y doesn't move
    assert u == pytest.approx(1.0)  # proportional only: no spike from the derivative


# ------------------------------------------------------------------ 7. filtered_derivative
def test_filtered_derivative_raw_and_filtered():
    assert call(ex.filtered_derivative, 0.0, 0.01, 0.0, 0.001, 0.0) == pytest.approx(10.0)
    d = call(ex.filtered_derivative, 0.0, 0.01, 0.0, 0.001, 0.009)
    assert d == pytest.approx(1.0)  # the jump is spread out: 0.01 / (0.009 + 0.001)


def test_filtered_derivative_tracks_a_ramp():
    d, y_prev, dt = 0.0, 0.0, 0.001
    for k in range(1, 2001):
        y = 2.0 * k * dt  # slope 2
        d = call(ex.filtered_derivative, d, y, y_prev, dt, 0.02)
        y_prev = y
    assert d == pytest.approx(2.0, rel=1e-6)


# ------------------------------------------------------------------ 8. pid_step_antiwindup
def test_antiwindup_limits_and_freezes_the_integral():
    st = (0.5, 0.0, 0.0)
    u, st2 = call(ex.pid_step_antiwindup, st, 2.0, 0.0, 0.01, 10.0, 1.0, 0.0, 3.0)
    assert u == pytest.approx(3.0)  # saturated
    assert st2[0] == pytest.approx(0.5)  # integral frozen: it would only push further into the limit
    u, st3 = call(ex.pid_step_antiwindup, st, 2.0, 0.0, 0.01, 10.0, 1.0, 0.0, 3.0, antiwindup=False)
    assert u == pytest.approx(3.0) and st3[0] == pytest.approx(0.52)


def test_antiwindup_still_integrates_when_it_helps():
    # saturated high, but the error is negative: integrating pulls u back out of the limit
    st = (10.0, 1.0, 0.0)
    u, st2 = call(ex.pid_step_antiwindup, st, 0.9, 1.0, 0.01, 1.0, 1.0, 0.0, 3.0)
    assert u == pytest.approx(3.0)
    assert st2[0] == pytest.approx(10.0 - 0.001)


def test_antiwindup_unsaturated_matches_pid_step():
    s_a, s_b = (0.0, None, 0.0), (0.0, None)
    for y in [0.0, 0.1, 0.25, 0.3]:
        ua, s_a = call(ex.pid_step_antiwindup, s_a, 0.5, y, 0.01, 2.0, 1.0, 0.1, 100.0)
        ub, s_b = call(ex.pid_step, s_b, 0.5, y, 0.01, 2.0, 1.0, 0.1)
        assert ua == pytest.approx(ub)


# ------------------------------------------------------------------ 9. simulate_joint
def test_simulate_pd_reaches_the_target_without_load():
    t, th, u = (np.asarray(a) for a in call(ex.simulate_joint, (5.0, 0.0, 0.6), 1.0, 3.0, 0.001, J, B))
    assert len(t) == len(th) == len(u) == 3001
    assert th[0] == 0.0 and t[-1] == pytest.approx(3.0)
    assert th[-1] == pytest.approx(1.0, abs=1e-3)
    assert th.max() - 1.0 == pytest.approx(0.046, abs=0.01)  # ζ = 0.7


def test_simulate_pd_droops_and_pid_does_not():
    grav = lambda th: -MGL * np.cos(th)
    r = np.radians(30)
    _, th_pd, _ = call(ex.simulate_joint, (5.0, 0.0, 0.6), r, 5.0, 0.001, J, B, grav, 5.0, True, np.radians(-30))
    _, th_pid, _ = call(ex.simulate_joint, (5.0, 10.0, 0.6), r, 5.0, 0.001, J, B, grav, 5.0, True, np.radians(-30))
    assert np.degrees(r - th_pd[-1]) == pytest.approx(22.3, abs=0.3)
    assert abs(np.degrees(r - th_pid[-1])) < 0.1


def test_simulate_respects_the_torque_limit_and_constant_load():
    _, th, u = call(ex.simulate_joint, (5.0, 0.0, 0.6), 0.0, 4.0, 0.001, J, B, -1.0, 2.0)
    assert np.abs(u).max() <= 2.0 + 1e-12
    assert th[-1] == pytest.approx(-0.2, abs=1e-3)  # PD droop = load / Kp
