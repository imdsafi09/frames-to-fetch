"""Tests for Lesson 9.5. Run:  pytest modules/09-state-estimation/05-particle-filters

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
    spec = importlib.util.spec_from_file_location(f"lesson_9_5_{name}", HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ex = _load(TARGET)


def call(fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except NotImplementedError:
        pytest.fail(f"{fn.__name__}() is not implemented yet. Open {TARGET}.py and fill it in.", pytrace=False)


def room():
    """A 3 m × 2 m room with 0.1 m walls, and a 0.4 m box in it."""
    g = np.zeros((20, 30), bool)
    g[0, :] = g[-1, :] = g[:, 0] = g[:, -1] = True
    g[8:12, 18:22] = True
    return g


# ---------------------------------------------------------------- 1-3. weights and resampling
def test_normalize_log_weights():
    w = call(ex.normalize_log_weights, np.array([-1000.0, -1001.0]))
    assert np.allclose(w, [1 / (1 + math.exp(-1)), math.exp(-1) / (1 + math.exp(-1))])
    w = call(ex.normalize_log_weights, np.log([1.0, 2.0, 7.0]))
    assert np.allclose(w, [0.1, 0.2, 0.7])


def test_effective_sample_size():
    assert call(ex.effective_sample_size, np.full(50, 0.02)) == pytest.approx(50)
    assert call(ex.effective_sample_size, np.array([1.0, 0, 0, 0])) == pytest.approx(1)
    assert call(ex.effective_sample_size, np.array([0.5, 0.5, 0, 0])) == pytest.approx(2)
    assert call(ex.effective_sample_size, np.array([2.0, 2.0, 2.0])) == pytest.approx(3)  # normalises first


def test_systematic_resample():
    idx = call(ex.systematic_resample, np.array([0.1, 0.2, 0.3, 0.4]), 0.5)
    assert list(idx) == [1, 2, 3, 3]
    idx = call(ex.systematic_resample, np.array([0.1, 0.2, 0.3, 0.4]), 0.0)
    assert list(idx) == [0, 1, 2, 3]
    w = np.random.default_rng(0).random(1000)
    idx = call(ex.systematic_resample, w, 0.37)
    counts = np.bincount(idx, minlength=1000)
    # low variance: every particle is copied floor(N w) or ceil(N w) times
    assert np.all(np.abs(counts - 1000 * w / w.sum()) < 1)


# ---------------------------------------------------------------- 4. motion
def test_propagate():
    P = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, math.pi / 2], [0.0, 0.0, 3.1]])
    eps = np.array([[0.0, 0.0], [1.0, -1.0], [0.0, 1.0]])
    out = call(ex.propagate, P, (1.0, 0.5), 0.1, (0.2, 0.3), eps)
    assert np.allclose(out[0], [0.1, 0.0, 0.05])
    assert np.allclose(out[1], [1.0, 1.0 + 1.2 * 0.1, math.pi / 2 + 0.2 * 0.1])
    assert out[2, 2] == pytest.approx(3.1 + 0.08 - 2 * math.pi)   # wrapped
    assert np.allclose(P[0], 0)                                    # input not modified


# ---------------------------------------------------------------- 5-7. the map and the scan
def test_raycast():
    g = room()
    assert call(ex.raycast, g, 0.1, 0.5, 1.0, 0.0, 5.0) == pytest.approx(1.3, abs=0.03)   # hits the box at x = 1.8
    assert call(ex.raycast, g, 0.1, 0.5, 1.0, math.pi, 5.0) == pytest.approx(0.4, abs=0.03)  # the left wall's inner face at 0.1
    assert call(ex.raycast, g, 0.1, 0.5, 1.0, math.pi / 2, 5.0) == pytest.approx(0.9, abs=0.03)
    assert call(ex.raycast, g, 0.1, 0.5, 1.0, 0.0, 1.0) == pytest.approx(1.0)                # max range


def test_distance_field():
    g = room()
    D = call(ex.distance_field, g, 0.1)
    assert D.shape == g.shape and np.all(D[g] == 0)
    assert D[10, 5] == pytest.approx(0.5) and D[10, 15] == pytest.approx(0.3) and D[5, 10] == pytest.approx(0.5)
    assert D[2, 2] == pytest.approx(0.2) and D[3, 3] == pytest.approx(0.3)


def test_scan_log_likelihood():
    sol = _load("solutions")
    g = room()
    D = sol.distance_field(g, 0.1)
    angles = np.linspace(-math.pi, math.pi, 12, endpoint=False)
    truth = np.array([0.7, 1.2, 0.3])
    z = np.array([sol.raycast(g, 0.1, truth[0], truth[1], truth[2] + a, 4.0) for a in angles])
    poses = np.array([truth, truth + [0.3, 0, 0], truth + [0, 0, 0.3], [2.5, 0.5, 2.0]])
    ll = call(ex.scan_log_likelihood, D, 0.1, poses, z, angles, 0.1, 4.0, 0.05)
    assert ll.shape == (4,) and np.argmax(ll) == 0 and ll[0] > ll[1] + 5
    assert np.allclose(ll, sol.scan_log_likelihood(D, 0.1, poses, z, angles, 0.1, 4.0, 0.05))
    # a beam at max range adds nothing; an endpoint off the map uses the largest distance
    z2 = z.copy(); z2[0] = 4.0
    assert np.allclose(call(ex.scan_log_likelihood, D, 0.1, poses[:1], z2, angles, 0.1, 4.0, 0.05),
                       sol.scan_log_likelihood(D, 0.1, poses[:1], z2, angles, 0.1, 4.0, 0.05))
    far = call(ex.scan_log_likelihood, D, 0.1, np.array([[0.7, 1.2, 0.3]]), np.array([3.5]), np.array([0.0]), 0.1, 4.0, 0.05)
    p = 0.95 * math.exp(-0.5 * (D.max() / 0.1) ** 2) / (math.sqrt(2 * math.pi) * 0.1) + 0.05 / 4.0
    assert far[0] == pytest.approx(math.log(p))


# ---------------------------------------------------------------- 8-9. estimate and KLD
def test_pf_estimate():
    P = np.array([[0.0, 0.0, math.pi - 0.1], [2.0, 0.0, -math.pi + 0.1], [1.0, 3.0, math.pi]])
    m, C = call(ex.pf_estimate, P, np.array([1.0, 1.0, 2.0]))
    assert np.allclose(m[:2], [1.0, 1.5]) and abs(abs(m[2]) - math.pi) < 1e-9
    assert np.allclose(C, [[0.5, 0.0], [0.0, 2.25]])


def test_kld_sample_count():
    assert call(ex.kld_sample_count, 1) == 1
    assert [call(ex.kld_sample_count, k) for k in (2, 10, 100, 1000)] == [66, 217, 1347, 11060]
    n100 = call(ex.kld_sample_count, 100)
    assert call(ex.kld_sample_count, 100, eps=0.1) < n100
