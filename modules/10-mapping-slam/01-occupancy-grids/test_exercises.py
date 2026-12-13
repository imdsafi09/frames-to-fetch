"""Tests for Lesson 10.1. Run:  pytest modules/10-mapping-slam/01-occupancy-grids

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
    spec = importlib.util.spec_from_file_location(f"lesson_10_1_{name}", HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ex = _load(TARGET)


def call(fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except NotImplementedError:
        pytest.fail(f"{fn.__name__}() is not implemented yet. Open {TARGET}.py and fill it in.", pytrace=False)


# ---------------------------------------------------------------- 1-3
def test_logodds():
    assert call(ex.logodds, 0.5) == pytest.approx(0)
    assert call(ex.logodds, 0.7) == pytest.approx(math.log(7 / 3))
    assert np.allclose(call(ex.logodds, np.array([0.2, 0.8])), [-math.log(4), math.log(4)])


def test_logodds_to_prob():
    assert call(ex.logodds_to_prob, 0.0) == pytest.approx(0.5)
    assert call(ex.logodds_to_prob, math.log(4)) == pytest.approx(0.8)
    big = call(ex.logodds_to_prob, np.array([-1000.0, 1000.0]))
    assert np.all(np.isfinite(big)) and np.allclose(big, [0, 1])
    l = np.linspace(-5, 5, 11)
    assert np.allclose(call(ex.logodds, call(ex.logodds_to_prob, l)), l)


def test_world_to_cell():
    assert call(ex.world_to_cell, 0.25, 0.05, (0.0, 0.0), 0.1) == (0, 2)
    assert call(ex.world_to_cell, -1.0, 2.0, (-2.0, 1.0), 0.5) == (2, 2)
    assert call(ex.world_to_cell, -0.01, 0.0, (0.0, 0.0), 0.1) == (0, -1)
    i, j = call(ex.world_to_cell, np.array([0.05, 0.95]), np.array([0.15, 0.35]), (0.0, 0.0), 0.1)
    assert list(i) == [1, 3] and list(j) == [0, 9]


# ---------------------------------------------------------------- 4-6
def test_bresenham():
    assert call(ex.bresenham, 0, 0, 0, 3) == [(0, 0), (0, 1), (0, 2), (0, 3)]
    assert call(ex.bresenham, 2, 2, 2, 2) == [(2, 2)]
    assert call(ex.bresenham, 0, 0, 3, 3) == [(0, 0), (1, 1), (2, 2), (3, 3)]
    line = call(ex.bresenham, 1, 5, -3, 0)
    assert line[0] == (1, 5) and line[-1] == (-3, 0) and len(line) == 6
    assert all(max(abs(a[0] - b[0]), abs(a[1] - b[1])) == 1 for a, b in zip(line, line[1:]))
    line = call(ex.bresenham, 0, 0, 2, 7)
    assert len(line) == 8 and [c[1] for c in line] == list(range(8))
    assert all(abs(i - 2 * j / 7) <= 0.5 + 1e-9 for i, j in line)    # stays within half a cell of the true line


def test_scan_endpoints():
    pts = call(ex.scan_endpoints, (1.0, 2.0, math.pi / 2), np.array([1.0, 5.0, 2.0]), np.array([0.0, 0.3, -math.pi / 2]), 5.0)
    assert np.allclose(pts, [[1.0, 3.0], [3.0, 2.0]])


def test_ray_cells():
    free, hit = call(ex.ray_cells, (0.05, 0.05, 0.0), 0.5, 0.0, (0.0, 0.0), 0.1, 3.0)
    assert free == [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4)] and hit == (0, 5)
    free, hit = call(ex.ray_cells, (0.05, 0.05, 0.0), 3.0, math.pi / 2, (0.0, 0.0), 0.1, 0.3)
    assert hit is None and free == [(0, 0), (1, 0), (2, 0), (3, 0)]


# ---------------------------------------------------------------- 7-9
def test_integrate_scan():
    L = np.zeros((10, 10))
    angles = np.array([0.0, 0.01, math.pi / 2])
    out = call(ex.integrate_scan, L, (0.05, 0.05, 0.0), np.array([0.5, 0.5, 5.0]), angles, (0.0, 0.0), 0.1, 2.0,
               0.85, -0.4, -2.0, 3.5)
    assert out is L
    assert L[0, 5] == pytest.approx(0.85)                 # hit by two beams, counted once
    assert L[0, 2] == pytest.approx(-0.4)                 # crossed by two beams, counted once
    assert L[5, 0] == pytest.approx(-0.4) and L[9, 0] == pytest.approx(-0.4)   # max range: all free, clipped to the map
    assert L[0, 6] == 0 and L[5, 5] == 0
    for _ in range(10):
        ex.integrate_scan(L, (0.05, 0.05, 0.0), np.array([0.5, 0.5, 5.0]), angles, (0.0, 0.0), 0.1, 2.0, 0.85, -0.4, -2.0, 3.5)
    assert L[0, 5] == pytest.approx(3.5) and L[0, 2] == pytest.approx(-2.0)


def test_integrate_scan_free_does_not_overwrite_hit():
    L = np.zeros((10, 10))
    # beam 1 hits cell (0, 3); beam 2 passes through (0, 3) to (0, 7)
    call(ex.integrate_scan, L, (0.05, 0.05, 0.0), np.array([0.3, 0.7]), np.array([0.0, 0.0]), (0.0, 0.0), 0.1, 2.0, 0.85, -0.4, -5, 5)
    assert L[0, 3] == pytest.approx(0.85) and L[0, 7] == pytest.approx(0.85) and L[0, 5] == pytest.approx(-0.4)


def test_map_entropy():
    assert call(ex.map_entropy, np.zeros((4, 5))) == pytest.approx(20)
    assert call(ex.map_entropy, np.full((2, 2), 1000.0)) == pytest.approx(0, abs=1e-9)
    h = -(0.8 * math.log2(0.8) + 0.2 * math.log2(0.2))
    assert call(ex.map_entropy, np.array([[math.log(4), 0.0]])) == pytest.approx(h + 1)


def test_map_scores():
    truth = np.array([[True, False], [False, False]])
    L = np.array([[2.0, -2.0], [0.0, 2.0]])          # occ (right), free (right), unknown, occ (wrong)
    cov, acc = call(ex.map_scores, L, truth)
    assert cov == pytest.approx(0.75) and acc == pytest.approx(2 / 3)
    cov, acc = call(ex.map_scores, np.zeros((3, 3)), np.zeros((3, 3), bool))
    assert cov == 0 and math.isnan(acc)
