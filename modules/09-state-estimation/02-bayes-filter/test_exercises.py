"""Tests for Lesson 9.2. Run:  pytest modules/09-state-estimation/02-bayes-filter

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
    spec = importlib.util.spec_from_file_location(f"lesson_9_2_{name}", HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ex = _load(TARGET)


def call(fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except NotImplementedError:
        pytest.fail(f"{fn.__name__}() is not implemented yet. Open {TARGET}.py and fill it in.", pytrace=False)


# ---------------------------------------------------------------- 1-4. probability
def test_bayes_posterior():
    # the door: prior 0.5 open; sensor says "open" with 0.6 if open, 0.3 if closed
    assert np.allclose(call(ex.bayes_posterior, [0.5, 0.5], [0.6, 0.3]), [2 / 3, 1 / 3])
    # a rare feature: 1 % prior, 90 % hit rate, 5 % false alarms -> still only 15 %
    p = call(ex.bayes_posterior, [0.01, 0.99], [0.9, 0.05])
    assert p[0] == pytest.approx(0.009 / (0.009 + 0.0495))
    with pytest.raises(ValueError):
        call(ex.bayes_posterior, [1.0, 0.0], [0.0, 1.0])


def test_marginal_and_conditional():
    J = np.array([[0.1, 0.2], [0.3, 0.4]])
    px, pz, c = call(ex.marginal_and_conditional, J)
    assert np.allclose(px, [0.3, 0.7]) and np.allclose(pz, [0.4, 0.6])
    assert np.allclose(c, [[0.25, 1 / 3], [0.75, 2 / 3]]) and np.allclose(c.sum(axis=0), 1)


def test_gaussian_product():
    m, v = call(ex.gaussian_product, 0.0, 4.0, 10.0, 1.0)
    assert v == pytest.approx(0.8) and m == pytest.approx(8.0)
    m, v = call(ex.gaussian_product, 3.0, 2.0, 5.0, 2.0)
    assert m == pytest.approx(4.0) and v == pytest.approx(1.0)
    # numerically: the product of the densities, normalised
    x = np.linspace(-20, 30, 50001)
    pr = np.exp(-0.5 * x**2 / 4) * np.exp(-0.5 * (x - 10) ** 2 / 1)
    pr /= pr.sum()
    assert np.sum(pr * x) == pytest.approx(8.0, abs=1e-6)


def test_logodds_update():
    l, p = call(ex.logodds_update, 0.0, 0.6, 0.3)
    assert l == pytest.approx(math.log(2)) and p == pytest.approx(2 / 3)
    for _ in range(4):
        l, p = call(ex.logodds_update, l, 0.6, 0.3)
    assert p == pytest.approx(32 / 33)  # five "open" readings: odds 2^5 = 32
    l, p = call(ex.logodds_update, l, 0.4, 0.7)  # then a "closed" reading
    assert p == pytest.approx(1 / (1 + 7 / (4 * 32)))


# ---------------------------------------------------------------- 5-6. the two models
def test_predict():
    b = np.zeros(10); b[2] = 1.0
    assert np.allclose(call(ex.predict, b, 3, [1.0]), np.eye(10)[5])
    p = call(ex.predict, b, 3, [0.1, 0.8, 0.1])
    assert np.allclose(p[[4, 5, 6]], [0.1, 0.8, 0.1]) and p.sum() == pytest.approx(1)
    p = call(ex.predict, b, 8, [0.25, 0.5, 0.25])  # wraps around
    assert np.allclose(p[[9, 0, 1]], [0.25, 0.5, 0.25])
    u = np.full(10, 0.1)
    assert np.allclose(call(ex.predict, u, 4, [0.2, 0.6, 0.2]), u)  # a uniform belief stays uniform


def test_door_likelihood():
    doors = np.array([0, 1, 1, 0], bool)
    assert np.allclose(call(ex.door_likelihood, 1, doors, 0.9, 0.1), [0.1, 0.9, 0.9, 0.1])
    assert np.allclose(call(ex.door_likelihood, 0, doors, 0.9, 0.1), [0.9, 0.1, 0.1, 0.9])


# ---------------------------------------------------------------- 7-9. the filter
def _corridor():
    n = 50
    doors = np.zeros(n, bool)
    doors[[5, 6, 18, 19, 20, 33]] = True
    return n, doors


def test_histogram_filter_localises():
    n, doors = _corridor()
    rng = np.random.default_rng(0)
    x, us, zs = 0, [], []
    for _ in range(60):
        x = (x + 1) % n
        us.append(1)
        zs.append(int(rng.random() < (0.9 if doors[x] else 0.1)))
    bels = call(ex.histogram_filter, np.full(n, 1 / n), us, zs, doors, [1.0], 0.9, 0.1)
    assert bels.shape == (60, n) and np.allclose(bels.sum(axis=1), 1)
    assert np.argmax(bels[-1]) == x and bels[-1][x] > 0.9


def test_histogram_filter_one_step():
    n, doors = _corridor()
    b0 = np.full(n, 1 / n)
    bels = call(ex.histogram_filter, b0, [0], [1], doors, [1.0], 0.9, 0.1)
    expected = np.where(doors, 0.9, 0.1) / np.sum(np.where(doors, 0.9, 0.1))
    assert np.allclose(bels[0], expected)


def test_entropy_bits():
    assert call(ex.entropy_bits, np.full(64, 1 / 64)) == pytest.approx(6.0)
    assert call(ex.entropy_bits, np.eye(8)[3]) == pytest.approx(0.0)
    assert call(ex.entropy_bits, [0.5, 0.5, 0, 0]) == pytest.approx(1.0)


def test_credible_mass():
    b = np.array([0.1, 0.2, 0.3, 0.1, 0.1, 0.2])
    assert call(ex.credible_mass, b, 2, 1) == pytest.approx(0.6)
    assert call(ex.credible_mass, b, 0, 1) == pytest.approx(0.5)  # wraps: cells 5, 0, 1
    assert call(ex.credible_mass, b, 3, 0) == pytest.approx(0.1)
