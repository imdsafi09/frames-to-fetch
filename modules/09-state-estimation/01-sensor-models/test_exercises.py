"""Tests for Lesson 9.1. Run:  pytest modules/09-state-estimation/01-sensor-models

By default these check YOUR exercises.py. Set ROBOCOURSE_CHECK_SOLUTIONS=1 to
check solutions.py instead (that's what CI does).
"""

import importlib.util
import math
import os
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).parent
TARGET = "solutions" if os.environ.get("ROBOCOURSE_CHECK_SOLUTIONS") else "exercises"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"lesson_9_1_{name}", HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ex = _load(TARGET)


def call(fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except NotImplementedError:
        pytest.fail(f"{fn.__name__}() is not implemented yet. Open {TARGET}.py and fill it in.", pytrace=False)


# ---------------------------------------------------------------- 1. encoders
def test_encoder_velocity():
    res = 2 * np.pi / 100
    angles = np.array([0.0, 0.5, 1.2, 3.1, 3.3]) * res  # counts 0, 0, 1, 3, 3
    v = call(ex.encoder_velocity, angles, 100, 0.01)
    assert np.allclose(v, np.array([0, 1, 2, 0]) * res / 0.01)
    # negative angles count down with floor: -0.2 counts -> -1
    assert np.allclose(call(ex.encoder_velocity, np.array([0.1, -0.2]) * res, 100, 1.0), [-res])
    # over a long run the average is right
    t = np.arange(0, 10, 0.001)
    v = call(ex.encoder_velocity, 0.7 * t, 2000, 0.001)
    assert len(v) == len(t) - 1 and abs(v.mean() - 0.7) < 0.01


# ---------------------------------------------------------------- 2-3. correlated noise
def test_gauss_markov_statistics():
    x = call(ex.gauss_markov, 200_000, 2.0, 0.5, 0.05, np.random.default_rng(3))
    phi = math.exp(-0.1)
    assert x.shape == (200_000,)
    assert abs(x.std() - 2.0) < 0.06
    assert abs(np.corrcoef(x[:-1], x[1:])[0, 1] - phi) < 0.01
    assert abs(np.corrcoef(x[:-10], x[10:])[0, 1] - phi**10) < 0.02


def test_mean_std_correlated():
    assert call(ex.mean_std_correlated, 3.0, 0.0, 9) == pytest.approx(1.0)
    assert call(ex.mean_std_correlated, 3.0, 1.0, 9) == pytest.approx(3.0)
    assert call(ex.mean_std_correlated, 1.0, 0.5, 2) == pytest.approx(math.sqrt(3) / 2)  # (2 + 2·0.5)/4
    # against a simulation
    rng = np.random.default_rng(0)
    phi, n = 0.9, 20
    x = np.zeros((20000, n))
    x[:, 0] = rng.standard_normal(20000)
    for k in range(1, n):
        x[:, k] = phi * x[:, k - 1] + math.sqrt(1 - phi**2) * rng.standard_normal(20000)
    assert x.mean(axis=1).std() == pytest.approx(call(ex.mean_std_correlated, 1.0, phi, n), rel=0.03)


# ---------------------------------------------------------------- 4-5. Allan deviation
def test_allan_deviation_exact():
    rate = np.array([0.0, 1.0] * 50)
    taus, adev = call(ex.allan_deviation, rate, 0.1, [1, 2, 3])
    assert np.allclose(taus, [0.1, 0.2, 0.3])
    assert adev[0] == pytest.approx(math.sqrt(0.5)) and adev[1] == pytest.approx(0.0)
    # m = 3: blocks average 1/3, 2/3, 1/3, ... (33 blocks, 1 sample dropped)
    assert adev[2] == pytest.approx(math.sqrt(0.5) / 3)


def test_allan_deviation_white_noise():
    rng = np.random.default_rng(1)
    dt, s = 0.01, 0.2
    taus, adev = call(ex.allan_deviation, s * rng.standard_normal(400_000), dt, [1, 10, 100])
    N = s * math.sqrt(dt)  # the noise density: adev = N / sqrt(tau)
    assert np.allclose(adev, N / np.sqrt(taus), rtol=0.05)


def test_allan_params():
    taus = np.logspace(-2, 4, 61)
    N, K = 0.01, 2e-4
    adev = np.sqrt(N**2 / taus + K**2 * taus / 3)
    n, b, k = call(ex.allan_params, taus, adev)
    assert n == pytest.approx(N, rel=0.02) and k == pytest.approx(K, rel=0.02)
    assert b == pytest.approx(adev.min() / 0.664)


# ---------------------------------------------------------------- 6-7. tilt
def test_accel_tilt():
    g = 9.81
    assert np.allclose(call(ex.accel_tilt, (0, 0, g)), (0, 0))
    r, p = 0.3, -0.2
    a = (-g * math.sin(p), g * math.cos(p) * math.sin(r), g * math.cos(p) * math.cos(r))
    assert np.allclose(call(ex.accel_tilt, a), (r, p))
    assert np.allclose(call(ex.accel_tilt, (0, g, 0)), (np.pi / 2, 0))


def test_complementary_step():
    assert call(ex.complementary_step, 0.1, 2.0, 0.5, 0.01, 0.9) == pytest.approx(0.9 * 0.12 + 0.1 * 0.5)
    # a constant gyro bias b leaves a steady error b * alpha * dt / (1 - alpha)
    a, dt, b = 0.98, 0.01, 0.05
    ang = 0.0
    for _ in range(3000):
        ang = call(ex.complementary_step, ang, b, 0.0, dt, a)
    assert ang == pytest.approx(b * a * dt / (1 - a), rel=1e-3)


# ---------------------------------------------------------------- 8-9. lidar
W = (0.7, 0.1, 0.05, 0.15)


def test_beam_model_normalised():
    zmax = 10.0
    z = np.linspace(0, zmax, 200_001)[:-1]
    for z_exp in (0.3, 4.0, 9.9):
        p = call(ex.beam_model, z, z_exp, zmax, W, 0.1, 0.5)
        integral = np.sum(p) * (z[1] - z[0])
        assert integral == pytest.approx(W[0] + W[1] + W[3], rel=2e-3)  # the max term is a point mass


def test_beam_model_pieces():
    zmax = 10.0
    assert call(ex.beam_model, zmax, 4.0, zmax, W, 0.1, 0.5) == pytest.approx(W[2])  # only the max term at z_max
    far = call(ex.beam_model, 8.0, 4.0, zmax, W, 0.1, 0.5)
    assert far == pytest.approx(W[3] / zmax)  # beyond the wall only random readings
    near = call(ex.beam_model, 4.0, 4.0, zmax, W, 0.1, 0.5)
    expected = W[0] / (0.1 * math.sqrt(2 * math.pi)) + W[1] * 0.5 * math.exp(-2) / (1 - math.exp(-2)) + W[3] / zmax
    assert near == pytest.approx(expected, rel=1e-6)
    assert call(ex.beam_model, -1.0, 4.0, zmax, W, 0.1, 0.5) == 0.0
    v = call(ex.beam_model, np.array([1.0, 4.0]), np.array([1.0, 4.0]), zmax, W, 0.1, 0.5)
    assert v.shape == (2,)


def test_scan_log_likelihood():
    zs, ze = np.array([2.0, 3.0, 10.0]), np.array([2.0, 3.1, 5.0])
    ref = _load("solutions").beam_model  # the reference beam model, so this test checks only exercise 9
    expected = sum(math.log(float(ref(z, e, 10.0, W, 0.1, 0.5))) for z, e in zip(zs, ze))
    assert call(ex.scan_log_likelihood, zs, ze, 10.0, W, 0.1, 0.5) == pytest.approx(expected)


# ---------------------------------------------------------------- 10. stereo
def test_stereo_depth_sigma():
    assert call(ex.stereo_depth_sigma, 10.0, 700.0, 0.12, 0.25) == pytest.approx(100 * 0.25 / 84)
    s = call(ex.stereo_depth_sigma, np.array([1.0, 2.0]), 700.0, 0.12, 0.25)
    assert s[1] == pytest.approx(4 * s[0])  # quadruples when the distance doubles
