"""Tests for Lesson 5.4. Run:  pytest modules/05-dynamics/04-physics-engines

By default these check YOUR exercises.py. Set ROBOCOURSE_CHECK_SOLUTIONS=1 to
check solutions.py instead (that's what CI does).

The exercises need only numpy. The last test compares with MuJoCo and is skipped if MuJoCo
isn't installed.
"""

import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).parent
TARGET = "solutions" if os.environ.get("ROBOCOURSE_CHECK_SOLUTIONS") else "exercises"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"lesson_5_4_{name}", HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ex = _load(TARGET)


def call(fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except NotImplementedError:
        pytest.fail(f"{fn.__name__}() is not implemented yet. Open {TARGET}.py and fill it in.", pytrace=False)


G = 9.81


# ------------------------------------------------------------------ 1. penalty_contact_force
def test_penalty_force_spring_and_damper():
    assert call(ex.penalty_contact_force, 0.002, 0.0, 1e5, 100.0) == pytest.approx(200.0)
    assert call(ex.penalty_contact_force, 0.002, 0.5, 1e5, 100.0) == pytest.approx(250.0)


def test_penalty_force_never_pulls():
    assert call(ex.penalty_contact_force, -0.001, -1.0, 1e5, 100.0) == 0.0  # apart
    assert call(ex.penalty_contact_force, 0.001, -5.0, 1e5, 100.0) == 0.0  # separating fast: damper would pull


# ------------------------------------------------------------------ 2. regularized_friction
def test_friction_opposes_sliding_with_coulomb_magnitude():
    f = call(ex.regularized_friction, 2.0, 10.0, 0.5)
    assert f == pytest.approx(-5.0, rel=1e-6)
    f = np.asarray(call(ex.regularized_friction, np.array([3.0, -4.0]), 10.0, 0.5))
    np.testing.assert_allclose(f, [-3.0, 4.0], rtol=1e-6)


def test_friction_is_smooth_near_zero():
    assert call(ex.regularized_friction, 0.0, 10.0, 0.5) == pytest.approx(0.0)
    f = call(ex.regularized_friction, 1e-3, 10.0, 0.5, v_eps=1e-3)
    assert f == pytest.approx(-5.0 / np.sqrt(2))


# ------------------------------------------------------------------ 3. particle_step
def test_particle_free_flight_is_semi_implicit_euler():
    p, v = call(ex.particle_step, np.array([0.0, 1.0]), np.array([1.0, 0.0]), 1.0, 0.01, 1e4, 10.0, 0.5)
    np.testing.assert_allclose(v, [1.0, -0.0981])
    np.testing.assert_allclose(p, [0.01, 1.0 - 0.000981])


def test_particle_comes_to_rest_on_the_ground():
    m, k, c = 2.0, 2e4, 2 * np.sqrt(2e4 * 2.0)  # critically damped contact
    p, v = np.array([0.0, 0.3]), np.array([1.0, 0.0])
    for _ in range(4000):
        p, v = call(ex.particle_step, p, v, m, 0.001, k, c, 0.4)
    assert p[1] == pytest.approx(-m * G / k, rel=0.02)  # sinks by its weight over the stiffness
    assert abs(v[0]) < 0.01 and abs(v[1]) < 1e-3  # friction stopped the slide


def test_particle_slide_distance_matches_coulomb():
    # resting on the ground and sliding at 2 m/s with μ = 0.5: stops after v²/(2 μ g)
    m, k = 1.0, 1e5
    c = 2 * np.sqrt(k * m)
    p, v = np.array([0.0, -m * G / k]), np.array([2.0, 0.0])
    for _ in range(1500):
        p, v = call(ex.particle_step, p, v, m, 0.001, k, c, 0.5)
    assert p[0] == pytest.approx(4.0 / (2 * 0.5 * G), rel=0.02)


# ------------------------------------------------------------------ 4. impulse_collision
def test_impulse_bounce_restitution():
    v = call(ex.impulse_collision, np.array([0.0, -3.0]), np.array([0.0, 1.0]), 0.8, 0.0)
    np.testing.assert_allclose(v, [0.0, 2.4])
    v = call(ex.impulse_collision, np.array([0.5, 2.0]), np.array([0.0, 1.0]), 0.8, 0.5)
    np.testing.assert_allclose(v, [0.5, 2.0])  # moving away: no collision


def test_impulse_friction_slows_or_sticks():
    n = np.array([0.0, 1.0])
    v = call(ex.impulse_collision, np.array([2.0, -2.0]), n, 0.5, 0.2)  # j_n = 3, friction removes 0.6
    np.testing.assert_allclose(v, [1.4, 1.0])
    v = call(ex.impulse_collision, np.array([0.5, -2.0]), n, 0.5, 0.4)  # could remove 1.2 > 0.5: sticks
    np.testing.assert_allclose(v, [0.0, 1.0])


def test_impulse_on_a_slanted_surface():
    n = np.array([-1.0, 1.0]) / np.sqrt(2)
    v = np.asarray(call(ex.impulse_collision, np.array([1.0, 0.0]), n, 1.0, 0.0))
    np.testing.assert_allclose(v, [0.0, 1.0], atol=1e-12)  # a mirror reflection


# ------------------------------------------------------------------ 5. solref_to_spring
def test_solref_to_spring_values():
    k, c = call(ex.solref_to_spring, 0.02, 1.0, 1.0)
    assert k == pytest.approx(2500.0) and c == pytest.approx(100.0)
    k, c = call(ex.solref_to_spring, 0.01, 0.5, 2.0)
    assert k == pytest.approx(2.0 * 200.0**2) and c == pytest.approx(400.0)


def test_solref_damping_ratio_is_dampratio():
    for tc, dr, m in [(0.02, 1.0, 1.0), (0.005, 0.3, 4.0)]:
        k, c = call(ex.solref_to_spring, tc, dr, m)
        assert c / (2 * np.sqrt(k * m)) == pytest.approx(dr)


# ------------------------------------------------------------------ 6. bounce_from_damping
def test_bounce_undamped_and_overdamped():
    e, t = call(ex.bounce_from_damping, 0.0, 100.0)
    assert e == pytest.approx(1.0) and t == pytest.approx(np.pi / 100)
    e, t = call(ex.bounce_from_damping, 1.2, 100.0)
    assert e == 0.0 and t == np.inf


def test_bounce_matches_simulated_spring_damper():
    m, k, zeta = 1.0, 1e5, 0.1
    w = np.sqrt(k / m)
    c = 2 * zeta * w * m
    y, v, h = 0.0, -1.0, 1e-6
    t = 0.0
    while True:  # linear spring-damper from contact until the force would turn into a pull
        a = (-k * y - c * v) / m
        v += h * a
        y += h * v
        t += h
        if y >= 0:
            break
    e, tc = call(ex.bounce_from_damping, zeta, w)
    assert e == pytest.approx(v / 1.0, rel=1e-3) and tc == pytest.approx(t, rel=1e-3)


# ------------------------------------------------------------------ 7. rod_constraint_force
def test_rod_force_hanging_and_swinging():
    f = call(ex.rod_constraint_force, np.array([0.0, -1.0]), np.array([0.0, 0.0]), 2.0)
    np.testing.assert_allclose(f, [0.0, 2 * G])
    f = call(ex.rod_constraint_force, np.array([0.0, -1.0]), np.array([3.0, 0.0]), 2.0)
    np.testing.assert_allclose(f, [0.0, 2 * G + 2 * 9.0])  # weight plus m v²/L


def test_rod_force_keeps_the_acceleration_tangent_to_the_circle():
    rng = np.random.default_rng(54)
    for _ in range(10):
        p, v = rng.normal(size=2), rng.normal(size=2)
        v -= (v @ p) / (p @ p) * p  # moving along the circle
        f = np.asarray(call(ex.rod_constraint_force, p, v, 1.5))
        a = np.array([0.0, -G]) + f / 1.5
        assert v @ v + p @ a == pytest.approx(0.0, abs=1e-12)
        assert abs(f[0] * p[1] - f[1] * p[0]) < 1e-12  # along the rod


# ------------------------------------------------------------------ 8. constrained_pendulum_step
def run_pendulum(beta, steps=5000, h=0.002):
    p, v = np.array([1.0, 0.0]), np.array([0.0, 0.0])
    worst = 0.0
    for _ in range(steps):
        p, v = call(ex.constrained_pendulum_step, p, v, 1.0, 1.0, h, beta)
        worst = max(worst, abs(np.linalg.norm(p) - 1.0))
    return worst


def test_pendulum_rod_drifts_without_stabilisation():
    assert run_pendulum(0.0) > 0.01


def test_baumgarte_keeps_the_rod_length():
    assert run_pendulum(20.0) < 2e-3
    assert run_pendulum(20.0) < 0.1 * run_pendulum(0.0)


# ------------------------------------------------------------------ 9. project_friction_cone
def test_cone_projection_cases():
    np.testing.assert_allclose(call(ex.project_friction_cone, np.array([1.0, 0.0, 5.0]), 0.5), [1.0, 0.0, 5.0])
    np.testing.assert_allclose(call(ex.project_friction_cone, np.array([1.0, 0.0, -5.0]), 0.5), [0.0, 0.0, 0.0])
    f = np.asarray(call(ex.project_friction_cone, np.array([3.0, 4.0, 5.0]), 0.5))
    fn = (5 + 0.5 * 5) / 1.25
    np.testing.assert_allclose(f, [0.5 * fn * 0.6, 0.5 * fn * 0.8, fn])


def test_cone_projection_is_the_closest_point():
    rng = np.random.default_rng(9)
    mu = 0.7
    for _ in range(20):
        f = rng.normal(size=3) * 3
        pr = np.asarray(call(ex.project_friction_cone, f, mu))
        assert np.linalg.norm(pr[:2]) <= mu * pr[2] + 1e-12
        # no point of the cone is closer (sampled)
        for _ in range(200):
            fn = abs(rng.normal()) * 5
            ang, r = rng.uniform(0, 2 * np.pi), rng.uniform(0, mu * fn)
            q = np.array([r * np.cos(ang), r * np.sin(ang), fn])
            assert np.linalg.norm(f - pr) <= np.linalg.norm(f - q) + 1e-9


# ------------------------------------------------------------------ MuJoCo, if installed
def test_mujoco_contact_time_matches_spring_model():
    mujoco = pytest.importorskip("mujoco")
    k, c = call(ex.solref_to_spring, 0.01, 0.2, 1.0)  # direct stiffness and damping as negative solref
    xml = f"""<mujoco><option timestep="0.0002"/><worldbody><geom type="plane" size="1 1 0.1"/>
    <body pos="0 0 0.2"><freejoint/><geom type="sphere" size="0.05" mass="1" solref="{-k} {-c}"/></body></worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    t_in = t_out = None
    while d.time < 1.0 and t_out is None:
        mujoco.mj_step(m, d)
        if t_in is None and d.qpos[2] < 0.05:
            t_in = d.time
        elif t_in is not None and d.qpos[2] >= 0.05:
            t_out = d.time
    _, tc = call(ex.bounce_from_damping, 0.2, np.sqrt(k))
    assert t_out - t_in == pytest.approx(tc, rel=0.1)


def test_mujoco_arm_model_matches_the_lagrangian_mass_matrix():
    mujoco = pytest.importorskip("mujoco")
    m = mujoco.MjModel.from_xml_path(str(HERE / "sim" / "two_link_arm.xml"))
    d = mujoco.MjData(m)
    q2 = 0.7
    d.qpos[:] = [0.3, q2]
    mujoco.mj_forward(m, d)
    M = np.zeros((2, 2))
    try:
        mujoco.mj_fullM(m, d, M)  # MuJoCo 4
    except TypeError:
        mujoco.mj_fullM(m, M, d.qM)  # MuJoCo 3
    L1, m2, lc1, lc2, I1, I2, m1 = 0.4, 2.0, 0.18, 0.14, 0.05, 0.02, 3.0
    m22 = I2 + m2 * lc2**2
    m12 = m22 + m2 * L1 * lc2 * np.cos(q2)
    m11 = I1 + m1 * lc1**2 + I2 + m2 * (L1**2 + lc2**2 + 2 * L1 * lc2 * np.cos(q2))
    np.testing.assert_allclose(M, [[m11, m12], [m12, m22]], atol=1e-12)
